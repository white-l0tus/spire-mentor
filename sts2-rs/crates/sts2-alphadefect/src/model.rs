//! The AlphaDefect Fool model (`fool_<version>.onnx`, the single-frame export of
//! `experiments/advisor/framenet.py`) through tract, or through a remote
//! batched GPU server ([`crate::remote`], `run_eval --infer remote:SOCKET`).
//!
//! Every caller holds a `&Model` and calls [`Model::eval`]; the backend is
//! chosen when the model is opened, so the plan rollouts, the draw-first
//! continuation and the dominance lines all use the same one.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use fool_alphadefect_adapter::obs::{self, Frame};
use tract_onnx::prelude::*;

type Plan = std::sync::Arc<TypedSimplePlan>;

/// The loaded model: tract's optimized plan (the default, the in-game
/// advisor's), or a connection to a remote inference server.
#[derive(Debug)]
pub struct Model {
    backend: Backend,
    calls: AtomicU64,
}

#[derive(Debug)]
enum Backend {
    Tract(Plan),
    #[cfg(unix)]
    Remote(crate::remote::Remote),
}

/// The model's read of one frame.
#[derive(Debug, Clone)]
pub struct Output {
    /// Policy logits over the frame's candidates.
    pub logits: Vec<f32>,
    /// Expected remaining run return, in reward units (floor +0.02, bosses
    /// +0.1 / +0.5 / +1.5 / +2.0, victory +2.0).
    pub value: f32,
    /// The combat head: `[logit of winning this fight, expected further HP
    /// loss as a fraction of max HP]` (meaningful in a fight).
    pub aux: [f32; 2],
    /// Per candidate, the predicted change over the next ~12 steps:
    /// `[value, HP, enemy HP fraction, P(win) logit, P(lose)]` (a fight only).
    pub fh: Vec<[f32; 5]>,
}

impl Output {
    /// The policy: softmax over the candidates.
    #[must_use]
    pub fn probs(&self) -> Vec<f64> {
        let m = self
            .logits
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f64> = self
            .logits
            .iter()
            .map(|&x| f64::from(x - m).exp())
            .collect();
        let z: f64 = e.iter().sum();
        e.iter().map(|x| x / z).collect()
    }

    /// The greedy candidate (the first of equals).
    #[must_use]
    pub fn argmax(&self) -> usize {
        let mut best = 0;
        for (i, &x) in self.logits.iter().enumerate() {
            if x > self.logits[best] {
                best = i;
            }
        }
        best
    }

    /// P(win this fight): the sigmoid of the combat head's logit.
    #[must_use]
    pub fn p_fight(&self) -> f64 {
        1.0 / (1.0 + (-f64::from(self.aux[0])).exp())
    }
}

impl Model {
    /// Load and optimize the model at `path`.
    ///
    /// # Errors
    ///
    /// The file is missing or tract refuses it.
    pub fn load(path: &Path) -> Result<Self, String> {
        let plan = tract_onnx::onnx()
            .model_for_path(path)
            .and_then(|m| m.into_optimized())
            .and_then(|m| m.into_runnable())
            .map_err(|e| format!("{e:#}"))?;
        Ok(Self::with(Backend::Tract(plan)))
    }

    fn with(backend: Backend) -> Self {
        Self {
            backend,
            calls: AtomicU64::new(0),
        }
    }

    /// Connect to a remote inference server (`gpu/infer_server.py`) on the
    /// Unix socket at `socket`.
    ///
    /// A remote model never falls back: once connected, a lost server or a
    /// failed batch ends the process with the reason on stderr (exit code
    /// 75), so no run is played on a different model or silently degraded.
    ///
    /// # Errors
    ///
    /// No server answers at `socket`, or it speaks another frame layout (or
    /// this is not a Unix platform).
    pub fn remote(socket: &Path) -> Result<Self, String> {
        #[cfg(unix)]
        {
            crate::remote::Remote::connect(socket).map(|r| Self::with(Backend::Remote(r)))
        }
        #[cfg(not(unix))]
        {
            Err(format!(
                "remote inference at {} needs a Unix socket",
                socket.display()
            ))
        }
    }

    /// Open the model a backend spec names: `tract` (the ONNX file at
    /// `onnx`) or `remote:SOCKET`.
    ///
    /// # Errors
    ///
    /// An unknown spec, or the backend's own failure ([`Model::load`],
    /// [`Model::remote`]).
    pub fn open(spec: &str, onnx: &Path) -> Result<Self, String> {
        match spec.split_once(':') {
            None if spec == "tract" => Self::load(onnx),
            Some(("remote", sock)) if !sock.is_empty() => Self::remote(Path::new(sock)),
            _ => Err(format!(
                "unknown inference backend {spec:?} (tract | remote:SOCKET)"
            )),
        }
    }

    /// The backend's name: `tract` or `remote:SOCKET`.
    #[must_use]
    pub fn backend(&self) -> String {
        match &self.backend {
            Backend::Tract(_) => "tract".into(),
            #[cfg(unix)]
            Backend::Remote(r) => format!("remote:{}", r.socket().display()),
        }
    }

    /// Model evaluations so far (every backend counts its calls).
    #[must_use]
    pub fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }

    /// Run the model on one encoded frame (privileged features zeroed).
    ///
    /// # Errors
    ///
    /// A frame with no candidates, or a tract failure.
    pub fn eval(&self, f: &Frame) -> Result<Output, String> {
        let c = f.ci.len() / obs::CAND_INTS;
        if c == 0 {
            return Err("a frame with no candidates".into());
        }
        self.calls.fetch_add(1, Ordering::Relaxed);
        match &self.backend {
            Backend::Tract(plan) => eval_tract(plan, f),
            #[cfg(unix)]
            Backend::Remote(r) => Ok(r.eval(f)),
        }
    }
}

impl Model {
    /// [`Self::eval`] over several frames: one round trip to a remote
    /// server (the frames batched with the other clients'), one by one
    /// through tract.
    ///
    /// # Errors
    ///
    /// As [`Self::eval`].
    pub fn eval_many(&self, fs: &[&Frame]) -> Result<Vec<Output>, String> {
        if fs.iter().any(|f| f.ci.len() / obs::CAND_INTS == 0) {
            return Err("a frame with no candidates".into());
        }
        match &self.backend {
            Backend::Tract(_) => fs.iter().map(|f| self.eval(f)).collect(),
            #[cfg(unix)]
            Backend::Remote(r) => {
                self.calls.fetch_add(fs.len() as u64, Ordering::Relaxed);
                Ok(r.eval_many(fs))
            }
        }
    }
}

/// One frame through tract (privileged features zeroed).
fn eval_tract(plan: &Plan, f: &Frame) -> Result<Output, String> {
    let s = f.ti.len() / obs::TOK_INTS;
    let c = f.ci.len() / obs::CAND_INTS;
    let ints = |v: &[i32]| v.iter().map(|&x| i64::from(x)).collect::<Vec<i64>>();
    let e = |e: tract_ndarray::ShapeError| e.to_string();
    let inputs: TVec<TValue> = tvec!(
        tract_ndarray::Array1::from(ints(&f.header))
            .into_tensor()
            .into(),
        tract_ndarray::Array2::from_shape_vec((s, obs::TOK_INTS), ints(&f.ti))
            .map_err(e)?
            .into_tensor()
            .into(),
        tract_ndarray::Array2::from_shape_vec((s, obs::TOK_FEATS), f.tf.clone())
            .map_err(e)?
            .into_tensor()
            .into(),
        tract_ndarray::Array2::from_shape_vec((s, obs::TOK_PRIV), vec![0f32; s * obs::TOK_PRIV])
            .map_err(e)?
            .into_tensor()
            .into(),
        tract_ndarray::Array2::from_shape_vec((c, obs::CAND_INTS), ints(&f.ci))
            .map_err(e)?
            .into_tensor()
            .into(),
        tract_ndarray::Array2::from_shape_vec((c, obs::CAND_FEATS), f.cf.clone())
            .map_err(e)?
            .into_tensor()
            .into(),
    );
    let out = plan.run(inputs).map_err(|e| format!("{e:#}"))?;
    let view = |i: usize| -> Result<Vec<f32>, String> {
        Ok(out[i]
            .to_plain_array_view::<f32>()
            .map_err(|e| format!("{e:#}"))?
            .iter()
            .copied()
            .collect())
    };
    let logits = view(0)?;
    let value = view(1)?.first().copied().unwrap_or(0.0);
    let aux = view(2)?;
    let fh = view(3)?;
    if logits.len() != c || fh.len() != c * 5 || aux.len() != 2 {
        return Err(format!(
            "model output shapes: {} logits, {} fh, {} aux for {c} candidates",
            logits.len(),
            fh.len(),
            aux.len()
        ));
    }
    Ok(Output {
        logits,
        value,
        aux: [aux[0], aux[1]],
        fh: fh.as_chunks::<5>().0.to_vec(),
    })
}
