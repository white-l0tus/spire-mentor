//! The AlphaDefect Fool model (`fool_<version>.onnx`, the single-frame export of
//! `experiments/advisor/framenet.py`) through tract, through ONNX Runtime
//! ([`ort_rt`]: its CPU or DirectML execution provider, the library loaded at
//! run time), through a remote batched GPU server ([`crate::remote`],
//! `run_eval --infer remote:SOCKET`), or compiled for the GPU and run in this
//! process ([`crate::aoti`], `run_eval --infer aoti:DIR`).
//!
//! The in-game advisor opens it with [`Model::load_preferred`]
//! (`STS2_INFER_BACKEND`): ONNX Runtime when its library is there, tract
//! otherwise, and tract again should ONNX Runtime fail mid-run.
//!
//! Every caller holds a `&Model` and calls [`Model::eval`]; the backend is
//! chosen when the model is opened, so the plan rollouts, the draw-first
//! continuation and the dominance lines all use the same one.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

mod ort_rt;

use crate::aoti::domain_calc::{Calc, Obs, CAND_DC, GLOB_DC};
use fool_alphadefect_adapter::obs::{self, tac, Frame};
use rayon::prelude::*;
use tract_onnx::prelude::*;

type Plan = std::sync::Arc<TypedSimplePlan>;

/// The loaded model: tract's optimized plan (the default, the in-game
/// advisor's), a connection to a remote inference server, or a compiled
/// package.
#[derive(Debug)]
pub struct Model {
    backend: Backend,
    calls: AtomicU64,
    /// Wall time inside the model (tract's run, or the remote round
    /// trip: sending, the server's batching wait, the GPU, the answer).
    /// Tract runs made side by side count their wall time once.
    eval_ns: AtomicU64,
    /// Model invocations: tract runs, or remote round trips.
    trips: AtomicU64,
    /// Outputs of frames already evaluated ([`FrameCache`]).
    cache: std::sync::Mutex<FrameCache>,
    tactical: Tactical,
    /// [`Self::obs_format`].
    format: ObsFormat,
}

/// The tactical extension block a model reads: a schema version of the
/// adapter's (`tac::TAC_VERS`), or none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tactical {
    /// 0 for no block.
    pub ver: u32,
    /// The model named its version. One that only says that it reads the block
    /// (an ONNX export, a server or a manifest from before version 2) is
    /// version 1.
    pub stated: bool,
    /// The node cap of version 3's turn search (`tactical_calc_cap`), when the
    /// model or the caller names one ([`Self::turn_cap`]).
    pub cap: Option<usize>,
}

/// The observation formats a model can read: the adapter's
/// [`obs::FORMAT_VERSION`] (27) and [`obs::FORMAT_NECRO`] (28). Their frames
/// have the same widths; 28's values and combat-stat records differ.
pub const OBS_FORMATS: [i32; 2] = [obs::FORMAT_VERSION, obs::FORMAT_NECRO];

/// The observation format (header 0) of the frames a model reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObsFormat {
    /// One of [`OBS_FORMATS`].
    pub ver: i32,
    /// The model named it. One that does not (an ONNX export, a remote
    /// server, a manifest without `obs_format`) is read as format 27.
    pub stated: bool,
}

impl Default for ObsFormat {
    /// A model that names no format.
    fn default() -> Self {
        Self {
            ver: obs::FORMAT_VERSION,
            stated: false,
        }
    }
}

impl ObsFormat {
    /// A model that names format `ver`.
    ///
    /// # Errors
    ///
    /// A format that is not one of [`OBS_FORMATS`].
    pub fn stated(ver: i64) -> Result<Self, String> {
        OBS_FORMATS
            .into_iter()
            .find(|&f| i64::from(f) == ver)
            .map(|ver| Self { ver, stated: true })
            .ok_or_else(|| format!("observation format {ver}, this build has {OBS_FORMATS:?}"))
    }

    /// `ver` in place of the assumed format.
    ///
    /// # Errors
    ///
    /// Not one of [`OBS_FORMATS`], or another than the model states.
    pub fn asked(self, ver: i32) -> Result<Self, String> {
        Self::stated(ver.into())?;
        if self.stated && self.ver != ver {
            return Err(format!(
                "observation format {ver} for a model of format {}",
                self.ver
            ));
        }
        Ok(Self { ver, ..self })
    }
}

impl Tactical {
    /// A model that says whether it reads the block, not in which version.
    #[must_use]
    pub fn unstated(on: bool) -> Self {
        Self {
            ver: if on { tac::TAC_VER } else { 0 },
            ..Self::default()
        }
    }

    /// A model that names version `ver`.
    ///
    /// # Errors
    ///
    /// A version this build does not encode.
    pub fn stated(ver: u32) -> Result<Self, String> {
        if ver != 0 && !tac::TAC_VERS.contains(&ver) {
            return Err(format!(
                "tactical block version {ver}, this build has {:?}",
                tac::TAC_VERS
            ));
        }
        Ok(Self {
            ver,
            stated: true,
            cap: None,
        })
    }

    /// `ver` in place of the assumed version.
    ///
    /// # Errors
    ///
    /// A version this build does not encode, another than the model states, or
    /// a block for a model that reads none (and the reverse).
    pub fn asked(self, ver: u32) -> Result<Self, String> {
        Self::stated(ver)?;
        if (ver == 0) != (self.ver == 0) {
            return Err(format!(
                "tactical block version {ver} for a model that reads {}",
                if self.ver == 0 { "none" } else { "one" }
            ));
        }
        if self.stated && self.ver != ver {
            return Err(format!(
                "tactical block version {ver} for a model of version {}",
                self.ver
            ));
        }
        Ok(Self { ver, ..self })
    }

    /// The block with `cap` as its turn search's node cap. Unlike the version
    /// this may differ from what the model was trained on: the columns mean
    /// the same at every cap, a smaller one leaves more of them at 0.
    ///
    /// # Errors
    ///
    /// A version without the search, or a cap out of the adapter's range.
    pub fn capped(self, cap: u64) -> Result<Self, String> {
        if self.ver < tac::TAC_VER_TURN {
            return Err(format!(
                "a turn search cap for tactical block version {}, which has no search",
                self.ver
            ));
        }
        let ok = usize::try_from(cap).ok().filter(|c| (1..=tac::TURN_CAP_MAX).contains(c));
        let cap = ok.ok_or_else(|| format!("turn search cap {cap}, want 1 to {}", tac::TURN_CAP_MAX))?;
        Ok(Self {
            cap: Some(cap),
            ..self
        })
    }

    /// The node cap frames are encoded with: the adapter's default unless one
    /// is named.
    #[must_use]
    pub fn turn_cap(&self) -> usize {
        self.cap.unwrap_or(tac::TURN_CAP)
    }

    /// Switch a host's latches to this block.
    pub fn arm(&self, obs: &mut obs::ObsState) {
        obs.set_tactical(self.ver);
        obs.set_turn_cap(self.turn_cap());
    }
}

/// The candidate rows of a frame's tactical block in version `ver`.
///
/// # Errors
///
/// No block, or one of another width (a zero or cut block would be a
/// different input, silently).
pub(crate) fn tactical_rows(f: &Frame, ver: u32) -> Result<std::slice::ChunksExact<'_, f32>, String> {
    let (n, w) = (f.num_cands(), tac::cand_width(ver));
    if f.xg.len() != tac::GLOB || f.xc.len() != n * w {
        return Err(format!(
            "tactical block: {} global values and {} candidate values for {n} candidates, want {} and {} (the host's tactical switch is off, or on another version?)",
            f.xg.len(),
            f.xc.len(),
            tac::GLOB,
            n * w
        ));
    }
    Ok(f.xc.chunks_exact(w))
}

/// Frames already evaluated and what the model said: a frame the model
/// was given before (the rules' continuations re-read the same positions
/// many times) is answered from here, not evaluated again. The model is a
/// function of the frame, so this changes nothing but the time (a remote
/// server's batch-dependent float noise aside). Keyed by two independent
/// 64-bit hashes of everything the model reads; cleared when full.
/// `STS2_MODEL_CACHE=off` turns it off.
#[derive(Debug)]
struct FrameCache {
    on: bool,
    map: std::collections::HashMap<(u64, u64), Output>,
    hits: u64,
}

/// The exit code of a process that lost its batching backend (`EX_TEMPFAIL`).
pub const EXIT_MODEL_LOST: i32 = 75;

/// Entries kept before the cache starts over (an Output is under 1 KB).
const CACHE_CAP: usize = 16_384;

pub(crate) fn frame_key(f: &Frame) -> (u64, u64) {
    use std::hash::{Hash, Hasher};
    let h = |salt: u64| {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        salt.hash(&mut h);
        f.header.hash(&mut h);
        f.ti[f.tok_base * obs::TOK_INTS..].hash(&mut h);
        for x in &f.tf[f.tok_base * obs::TOK_FEATS..] {
            x.to_bits().hash(&mut h);
        }
        f.ci[f.cand_base * obs::CAND_INTS..].hash(&mut h);
        for x in &f.cf[f.cand_base * obs::CAND_FEATS..] {
            x.to_bits().hash(&mut h);
        }
        // The tactical block (empty when off, and then nothing is hashed).
        for x in f.xg.iter().chain(&f.xc) {
            x.to_bits().hash(&mut h);
        }
        h.finish()
    };
    (h(0x5EED_0001), h(0x5EED_0002))
}

#[derive(Debug)]
enum Backend {
    Tract(Plan, Signature),
    Ort(Box<OrtRt>),
    #[cfg(unix)]
    Remote(crate::remote::Remote),
    Aoti(crate::aoti::Aoti),
}

/// ONNX Runtime, and tract behind it: the first failed run (a lost GPU, a
/// refused frame) switches the model to tract for good, with one line on
/// stderr, so the game keeps its advice.
#[derive(Debug)]
struct OrtRt {
    ort: ort_rt::OrtModel,
    path: PathBuf,
    /// Why ONNX Runtime was given up, once it was.
    failed: OnceLock<String>,
    /// Tract's plan, loaded when ONNX Runtime fails.
    tract: OnceLock<Result<(Plan, Signature), String>>,
}

impl OrtRt {
    /// One frame: through ONNX Runtime until it fails, then through tract.
    fn eval(&self, f: &Frame) -> Result<Output, String> {
        if self.failed.get().is_none() {
            let (p, scatter) = prepare(f, self.ort.sig)?;
            let c = p.c;
            let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.ort.run(p)))
                .unwrap_or_else(|_| Err("panicked".into()))
                .and_then(|raw| finish(c, scatter.as_deref(), raw));
            match run {
                Ok(o) => return Ok(o),
                Err(e) => {
                    if self.failed.set(e.clone()).is_ok() {
                        eprintln!(
                            "alphadefect: {} failed ({e}); the model runs on tract from now on",
                            self.ort.ep().name()
                        );
                    }
                }
            }
        }
        match self.tract.get_or_init(|| tract_plan(&self.path)) {
            Ok((plan, sig)) => eval_tract(plan, f, *sig),
            Err(e) => Err(format!(
                "{} failed ({}) and tract did not load: {e}",
                self.ort.ep().name(),
                self.failed.get().map_or("", String::as_str)
            )),
        }
    }

    /// The backend answering now: ONNX Runtime's provider, or tract.
    fn name(&self) -> &'static str {
        if self.failed.get().is_some() {
            "tract"
        } else {
            self.ort.ep().name()
        }
    }

    /// Whether frames may run side by side (the CPU sessions), not one at
    /// a time (DirectML's one session).
    fn side_by_side(&self) -> bool {
        self.failed.get().is_some() || self.ort.ep() == ort_rt::Ep::Cpu
    }
}

/// A backend [`Model::load_chain`] tries, best first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Want {
    Ort(ort_rt::Ep),
    Tract,
}

/// The backends `spec` (`STS2_INFER_BACKEND`) asks for, best first, each
/// failure falling to the next: `auto` (or nothing) is DirectML then the CPU
/// provider on Windows, the CPU provider elsewhere, then tract; `ort-dml`
/// is DirectML, the CPU provider, tract; `ort-cpu` the CPU provider then
/// tract; `tract` tract alone. `None` for an unknown spec.
fn chain(spec: &str) -> Option<Vec<Want>> {
    use ort_rt::Ep::{Cpu, DirectMl};
    Some(match spec.trim().to_ascii_lowercase().as_str() {
        "" | "auto" if cfg!(windows) => vec![Want::Ort(DirectMl), Want::Ort(Cpu), Want::Tract],
        "" | "auto" => vec![Want::Ort(Cpu), Want::Tract],
        "ort-dml" => vec![Want::Ort(DirectMl), Want::Ort(Cpu), Want::Tract],
        "ort-cpu" => vec![Want::Ort(Cpu), Want::Tract],
        "tract" => vec![Want::Tract],
        _ => return None,
    })
}

/// Most threads [`tract_pool`] takes without `STS2_TRACT_THREADS`.
const TRACT_THREADS_CAP: usize = 8;

/// `STS2_TRACT_THREADS` when it is a number, else half the logical cores up
/// to [`TRACT_THREADS_CAP`] (the game runs beside the advisor); at least one.
fn tract_threads(var: Option<&str>, cores: usize) -> usize {
    var.and_then(|v| v.trim().parse().ok())
        .unwrap_or_else(|| (cores / 2).min(TRACT_THREADS_CAP))
        .max(1)
}

/// The threads [`Model::eval_many`] runs tract on (its own pool, not rayon's
/// global one). `None` if the OS refused them: the frames then run one by one.
fn tract_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let var = std::env::var("STS2_TRACT_THREADS").ok();
        let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        rayon::ThreadPoolBuilder::new()
            .num_threads(tract_threads(var.as_deref(), cores))
            .thread_name(|i| format!("tract-{i}"))
            .build()
            .ok()
    })
    .as_ref()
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
    /// Optional v4 survival head logits: `[4 milestones, 56 floor bins]`
    /// (`[act1_boss, act2_boss, act3_boss1, win]` + death floor 0..54 + clear bin 55).
    pub surv: Option<Vec<f32>>,
}

/// Decoded v4 survival-head predictions for the current position.
#[derive(Clone, Debug, PartialEq)]
pub struct SurvivalRead {
    /// Probability of clearing Act 1 boss, Act 2 boss, Act 3 first boss, and the run.
    pub milestones: [f64; 4],
    /// Expected final floor (`sum_{k=0..54} k * p_k + clear_floor * p_55`,
    /// with the clear floor the decode was given).
    pub expected_floor: f64,
    /// The clear bin's share of the floor distribution: the run's win
    /// probability as the floors tell it, beside `milestones[3]`. On a
    /// `survival_mode = "hazard"` model it is the product of the survival
    /// rates of the floors still ahead (the export writes the bins as that
    /// decode's log probabilities).
    pub p_clear: f64,
}

/// Number of milestone logits in `surv` (Act 1 boss, Act 2 boss, Act 3 boss 1, win).
pub const SURV_MILESTONES: usize = 4;
/// Number of floor distribution bins in `surv` (death floor 0..54 + clear bin 55).
pub const SURV_BINS: usize = 56;
/// The floor the clear bin (`SURV_BINS - 1`) counts as in a standard A10 run:
/// the floor a won run ends on, past Act 3's second boss. Other runs end
/// elsewhere ([`crate::clear_floor`]).
pub(crate) const SURV_CLEAR_FLOOR: f64 = 49.0;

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

    /// The first finite candidate within 1e-4 of the best logit.
    #[must_use]
    pub fn argmax(&self) -> usize {
        let best = self.logits.iter().copied().filter(|x| x.is_finite()).fold(f32::NEG_INFINITY, f32::max);
        self.logits.iter().position(|&x| x.is_finite() && f64::from(best) - f64::from(x) <= 1e-4)
            .expect("greedy evaluation requires a finite candidate")
    }

    /// P(win this fight): the sigmoid of the combat head's logit.
    #[must_use]
    pub fn p_fight(&self) -> f64 {
        1.0 / (1.0 + (-f64::from(self.aux[0])).exp())
    }

    /// Decode the optional v4 survival head into milestone probabilities and
    /// expected floor, for a run that ends on floor 49.
    #[must_use]
    pub fn survival(&self) -> Option<SurvivalRead> {
        self.survival_with_clear_floor(SURV_CLEAR_FLOOR)
    }

    /// [`Self::survival`] for a run that wins on floor `clear_floor`
    /// ([`crate::clear_floor`]): the clear bin counts as that floor, the death
    /// floors as themselves. A `clear_floor` that is no number reads as 49.
    #[must_use]
    pub fn survival_with_clear_floor(&self, clear_floor: f64) -> Option<SurvivalRead> {
        let clear_floor = if clear_floor.is_finite() {
            clear_floor
        } else {
            SURV_CLEAR_FLOOR
        };
        let surv = self.surv.as_deref()?;
        if surv.len() != SURV_MILESTONES + SURV_BINS {
            return None;
        }
        let sig = |x: f32| 1.0 / (1.0 + (-f64::from(x)).exp());
        let milestones = [sig(surv[0]), sig(surv[1]), sig(surv[2]), sig(surv[3])];
        let bins = &surv[SURV_MILESTONES..];
        let m = bins.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f64> = bins.iter().map(|&x| f64::from(x - m).exp()).collect();
        let z: f64 = exps.iter().sum();
        if !z.is_finite() || z <= 0.0 {
            return None;
        }
        let expected_floor = exps
            .iter()
            .enumerate()
            .map(|(i, &e)| {
                let floor = if i + 1 == SURV_BINS {
                    clear_floor
                } else {
                    i as f64
                };
                (e / z) * floor
            })
            .sum();
        Some(SurvivalRead {
            milestones,
            expected_floor,
            p_clear: exps[SURV_BINS - 1] / z,
        })
    }
}

impl Model {
    /// Load and optimize the model at `path`.
    ///
    /// # Errors
    ///
    /// The file is missing or tract refuses it.
    pub fn load(path: &Path) -> Result<Self, String> {
        let (plan, sig) = tract_plan(path)?;
        Ok(Self::with(Backend::Tract(plan, sig)))
    }

    /// Load the model at `path` on the backend `STS2_INFER_BACKEND` asks for
    /// (`auto`, the default: ONNX Runtime when its library loads, DirectML
    /// first on Windows; `ort-dml`; `ort-cpu`; `tract`), falling back down
    /// [`chain`] to tract: the in-game advisor's load. Beside the model, one
    /// line saying what was not used and why, when a backend asked for (an
    /// ONNX Runtime one) was not.
    ///
    /// # Errors
    ///
    /// Tract refuses the model too ([`Model::load`]).
    pub fn load_preferred(path: &Path) -> Result<(Self, Option<String>), String> {
        let spec = std::env::var("STS2_INFER_BACKEND").unwrap_or_default();
        Self::load_chain(&spec, path)
    }

    /// The model at `path` on ONNX Runtime's `ep`, tract behind it
    /// ([`OrtRt`]); nothing ONNX Runtime does here may take the advisor down
    /// (a panic is an error).
    fn load_ort(path: &Path, ep: ort_rt::Ep) -> Result<Self, String> {
        let pool = tract_pool().map_or(1, rayon::ThreadPool::current_num_threads);
        std::panic::catch_unwind(|| ort_rt::OrtModel::open(path, ep, pool))
            .unwrap_or_else(|_| Err("panicked".into()))
            .map(|ort| {
                Self::with(Backend::Ort(Box::new(OrtRt {
                    ort,
                    path: path.to_path_buf(),
                    failed: OnceLock::new(),
                    tract: OnceLock::new(),
                })))
            })
            .map_err(|e| format!("{}: {e}", ep.name()))
    }

    /// [`Self::load_preferred`] for `spec` in place of `STS2_INFER_BACKEND`
    /// (an unknown spec reads as `auto`, and says so).
    ///
    /// # Errors
    ///
    /// As [`Self::load_preferred`].
    pub fn load_chain(spec: &str, path: &Path) -> Result<(Self, Option<String>), String> {
        let mut why = Vec::new();
        let wants = chain(spec).unwrap_or_else(|| {
            why.push(format!("unknown STS2_INFER_BACKEND {spec:?}, read as auto"));
            chain("auto").expect("auto")
        });
        for want in wants {
            let ep = match want {
                Want::Tract => break,
                Want::Ort(ep) => ep,
            };
            match Self::load_ort(path, ep) {
                Ok(model) => {
                    let note = (!why.is_empty())
                        .then(|| format!("{} on {}", why.join("; "), ep.name()));
                    return Ok((model, note));
                }
                Err(e) => why.push(e),
            }
        }
        let model = Self::load(path)?;
        let note = (!why.is_empty()).then(|| format!("{}; the model runs on tract", why.join("; ")));
        Ok((model, note))
    }

    fn with(backend: Backend) -> Self {
        let format = match &backend {
            Backend::Aoti(a) => a.obs_format(),
            _ => ObsFormat::default(),
        };
        let tactical = match &backend {
            Backend::Tract(_, sig) => Tactical::unstated(sig.tactical_calc),
            // The same file when ONNX Runtime has fallen back to tract.
            Backend::Ort(o) => Tactical::unstated(o.ort.sig.tactical_calc),
            #[cfg(unix)]
            Backend::Remote(r) => r.tactical(),
            Backend::Aoti(a) => a.tactical(),
        };
        Self {
            backend,
            tactical,
            format,
            calls: AtomicU64::new(0),
            eval_ns: AtomicU64::new(0),
            trips: AtomicU64::new(0),
            cache: std::sync::Mutex::new(FrameCache {
                on: std::env::var("STS2_MODEL_CACHE").map_or(true, |v| v != "off" && v != "0"),
                // Keys are frame hashes: unbounded cardinality, capped by CACHE_CAP.
                #[allow(clippy::disallowed_methods)]
                map: std::collections::HashMap::new(),
                hits: 0,
            }),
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

    /// [`Self::remote`] for `workers` threads over one connection, a model for
    /// each (its own counters and frame cache): what they ask at the same time
    /// is sent together ([`crate::remote::Remote::connect_shared`]). A worker
    /// with no more work drops its model.
    ///
    /// # Errors
    ///
    /// As [`Self::remote`].
    pub fn remote_shared(socket: &Path, workers: usize) -> Result<Vec<Self>, String> {
        #[cfg(unix)]
        {
            Ok(crate::remote::Remote::connect_shared(socket, workers)?
                .into_iter()
                .map(|r| Self::with(Backend::Remote(r)))
                .collect())
        }
        #[cfg(not(unix))]
        {
            let _ = workers;
            Self::remote(socket).map(|m| vec![m])
        }
    }

    /// The compiled model at `spec` (`DIR[:GPU]` or `DIR:cpu`,
    /// [`crate::aoti`]) for `workers` threads, a model for each: what they ask
    /// at the same time runs as one batch. A worker with no more work drops
    /// its model. As with [`Self::remote`] there is no fallback: a failed call
    /// ends the process.
    ///
    /// # Errors
    ///
    /// The export or its library does not load.
    pub fn aoti(spec: &str, workers: usize) -> Result<Vec<Self>, String> {
        let clients = crate::aoti::Aoti::open(spec, workers)?;
        Ok(clients
            .into_iter()
            .map(|a| Self::with(Backend::Aoti(a)))
            .collect())
    }

    /// The model a batching backend spec names (`remote:SOCKET` or
    /// `aoti:DIR[:GPU]`) for `workers` threads at a time, a model for each.
    ///
    /// # Errors
    ///
    /// Another spec, or as [`Self::remote_shared`] and [`Self::aoti`].
    pub fn open_shared(spec: &str, workers: usize) -> Result<Vec<Self>, String> {
        match spec.split_once(':') {
            Some(("remote", sock)) if !sock.is_empty() => {
                Self::remote_shared(Path::new(sock), workers)
            }
            Some(("aoti", dir)) if !dir.is_empty() => Self::aoti(dir, workers),
            _ => Err(format!(
                "{spec:?} does not batch (remote:SOCKET | aoti:DIR[:GPU])"
            )),
        }
    }

    /// A shared backend's round trips and the frames they carried, over all
    /// its workers ([`Self::open_shared`]).
    #[must_use]
    pub fn shared_trips(&self) -> Option<(u64, u64)> {
        match &self.backend {
            #[cfg(unix)]
            Backend::Remote(r) => r.shared_trips(),
            Backend::Aoti(a) => Some(a.trips()),
            _ => None,
        }
    }

    /// Open the model a backend spec names: `tract`, `ort-cpu` or `ort-dml`
    /// (the ONNX file at `onnx`; an ONNX Runtime one that does not open is
    /// an error, not tract), `auto` ([`Self::load_chain`], its note on
    /// stderr), `remote:SOCKET` or `aoti:DIR[:GPU]`.
    ///
    /// # Errors
    ///
    /// An unknown spec, or the backend's own failure ([`Model::load`],
    /// [`Model::remote`], [`Model::aoti`]).
    pub fn open(spec: &str, onnx: &Path) -> Result<Self, String> {
        match spec.split_once(':') {
            None if spec == "tract" => Self::load(onnx),
            None if spec == "ort-cpu" => Self::load_ort(onnx, ort_rt::Ep::Cpu),
            None if spec == "ort-dml" => Self::load_ort(onnx, ort_rt::Ep::DirectMl),
            None if spec == "auto" => Self::load_chain(spec, onnx).map(|(m, note)| {
                if let Some(note) = note {
                    eprintln!("alphadefect: {note}");
                }
                m
            }),
            Some(("remote", sock)) if !sock.is_empty() => Self::remote(Path::new(sock)),
            Some(("aoti", dir)) if !dir.is_empty() => Ok(Self::aoti(dir, 1)?.remove(0)),
            _ => Err(format!(
                "unknown inference backend {spec:?} (tract | ort-cpu | ort-dml | auto | remote:SOCKET | aoti:DIR[:GPU|:cpu])"
            )),
        }
    }

    /// The backend takes the tactical extension block ([`Self::tactical`]).
    #[must_use]
    pub fn tactical_calc(&self) -> bool {
        self.tactical.ver != 0
    }

    /// The tactical extension block the backend takes: the hosts that encode
    /// its frames must have it on in this version (`ObsState::set_tactical`). A
    /// remote `ADINFER2` server, a compiled checkpoint with `tactical_calc` and
    /// an ONNX export with the `glob_tc` / `cand_tc` inputs take one.
    #[must_use]
    pub fn tactical(&self) -> Tactical {
        self.tactical
    }

    /// Give a model that does not state its block's version `ver` instead of
    /// the version 1 that is assumed ([`Tactical::asked`]). The frames tell
    /// nothing of it, so this is the caller's word.
    ///
    /// # Errors
    ///
    /// The model states another version, or reads no block.
    pub fn ask_tactical(&mut self, ver: u32) -> Result<(), String> {
        self.tactical = self.tactical.asked(ver)?;
        Ok(())
    }

    /// Cap version 3's turn search at `cap` nodes ([`Tactical::capped`]).
    ///
    /// # Errors
    ///
    /// The model reads a version without the search, or `cap` is out of range.
    pub fn ask_turn_cap(&mut self, cap: u64) -> Result<(), String> {
        self.tactical = self.tactical.capped(cap)?;
        Ok(())
    }

    /// The observation format of the frames the model reads: the hosts that
    /// encode them must write it (`ObsState::set_format`). Only a compiled
    /// checkpoint's manifest states one; the others are read as format 27
    /// unless the caller says otherwise ([`Self::ask_obs_format`]).
    #[must_use]
    pub fn obs_format(&self) -> ObsFormat {
        self.format
    }

    /// Give a model that does not state its format `ver` instead of 27
    /// ([`ObsFormat::asked`]).
    ///
    /// # Errors
    ///
    /// The model states another format, or `ver` is none this build has.
    pub fn ask_obs_format(&mut self, ver: i32) -> Result<(), String> {
        self.format = self.format.asked(ver)?;
        if let Backend::Aoti(a) = &mut self.backend {
            a.set_obs_format(self.format);
        }
        Ok(())
    }

    /// The backend answering now: `tract`, `ort-cpu`, `ort-dml`,
    /// `remote:SOCKET` or `aoti:DIR[:GPU]`.
    #[must_use]
    pub fn backend(&self) -> String {
        match &self.backend {
            Backend::Tract(..) => "tract".into(),
            Backend::Ort(o) => o.name().into(),
            #[cfg(unix)]
            Backend::Remote(r) => format!("remote:{}", r.socket().display()),
            Backend::Aoti(a) => format!("aoti:{}", a.spec()),
        }
    }

    /// Model evaluations so far (every backend counts its calls).
    #[must_use]
    pub fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }

    /// Wall nanoseconds spent inside the model so far.
    #[must_use]
    pub fn eval_ns(&self) -> u64 {
        self.eval_ns.load(Ordering::Relaxed)
    }

    /// Model invocations so far (a remote batch of frames is one).
    #[must_use]
    pub fn trips(&self) -> u64 {
        self.trips.load(Ordering::Relaxed)
    }

    /// Frames answered from the cache so far.
    #[must_use]
    pub fn cache_hits(&self) -> u64 {
        self.cache_guard().hits
    }

    /// Turn the frame cache on or off (the default: on unless
    /// `STS2_MODEL_CACHE=off`).
    pub fn set_cache(&self, on: bool) {
        let mut c = self.cache_guard();
        c.on = on;
        c.map.clear();
    }

    fn cache_guard(&self) -> std::sync::MutexGuard<'_, FrameCache> {
        self.cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn cached(&self, k: (u64, u64)) -> Option<Output> {
        let mut c = self.cache_guard();
        if !c.on {
            return None;
        }
        let o = c.map.get(&k).cloned();
        if o.is_some() {
            c.hits += 1;
        }
        o
    }

    fn remember(&self, k: (u64, u64), o: &Output) {
        let mut c = self.cache_guard();
        if !c.on {
            return;
        }
        if c.map.len() >= CACHE_CAP {
            c.map.clear();
        }
        c.map.insert(k, o.clone());
    }

    /// Run `f`, which makes `trips` model invocations, and count them.
    fn timed<T>(&self, trips: u64, f: impl FnOnce() -> T) -> T {
        let t = std::time::Instant::now();
        let out = f();
        self.eval_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.trips.fetch_add(trips, Ordering::Relaxed);
        out
    }

    /// Run the model on one encoded frame (privileged features zeroed).
    ///
    /// # Errors
    ///
    /// A frame with no candidates, or a tract failure.
    pub fn eval(&self, f: &Frame) -> Result<Output, String> {
        if f.num_cands() == 0 {
            return Err("a frame with no candidates".into());
        }
        self.calls.fetch_add(1, Ordering::Relaxed);
        let k = frame_key(f);
        if let Some(o) = self.cached(k) {
            return Ok(o);
        }
        let o = self.timed(1, || match &self.backend {
            Backend::Tract(plan, sig) => eval_tract(plan, f, *sig),
            Backend::Ort(o) => o.eval(f),
            #[cfg(unix)]
            Backend::Remote(r) => Ok(r.eval(f)),
            Backend::Aoti(a) => Ok(aoti_eval(a, &[f]).remove(0)),
        })?;
        self.remember(k, &o);
        Ok(o)
    }
}

impl Model {
    /// [`Self::eval`] over several frames: one round trip to a remote
    /// server or one batch of the compiled model (the frames batched with the
    /// other clients'), side by side on
    /// [`tract_pool`] through tract or ONNX Runtime's CPU sessions, one by
    /// one through DirectML. A frame repeated in `fs` is run once.
    ///
    /// # Errors
    ///
    /// As [`Self::eval`].
    pub fn eval_many(&self, fs: &[&Frame]) -> Result<Vec<Output>, String> {
        if fs.iter().any(|f| f.num_cands() == 0) {
            return Err("a frame with no candidates".into());
        }
        match &self.backend {
            Backend::Tract(plan, sig) => {
                self.eval_side_by_side(fs, true, |f| eval_tract(plan, f, *sig))
            }
            Backend::Ort(o) => self.eval_side_by_side(fs, o.side_by_side(), |f| o.eval(f)),
            #[cfg(unix)]
            Backend::Remote(r) => Ok(self.eval_together(fs, |fs| r.eval_many(fs))),
            Backend::Aoti(a) => Ok(self.eval_together(fs, |fs| aoti_eval(a, fs))),
        }
    }

    /// The batching half of [`Self::eval_many`]: the distinct frames the cache
    /// lacks, in one call of `run`.
    fn eval_together(&self, fs: &[&Frame], run: impl Fn(&[&Frame]) -> Vec<Output>) -> Vec<Output> {
        self.calls.fetch_add(fs.len() as u64, Ordering::Relaxed);
        let keys: Vec<(u64, u64)> = fs.iter().map(|f| frame_key(f)).collect();
        let mut out: Vec<Option<Output>> = keys.iter().map(|&k| self.cached(k)).collect();
        let (unique_idx, scatter) = dedup_batch_misses(&keys, &out);
        if !unique_idx.is_empty() {
            let send: Vec<&Frame> = unique_idx.iter().map(|&i| fs[i]).collect();
            let got = self.timed(1, || run(&send));
            for (&i, o) in unique_idx.iter().zip(&got) {
                self.remember(keys[i], o);
            }
            for (orig_i, uniq_i) in scatter {
                out[orig_i] = Some(got[uniq_i].clone());
            }
        }
        out.into_iter().map(|o| o.expect("answered")).collect()
    }

    /// The local half of [`Self::eval_many`]: `run` over each distinct frame
    /// the cache lacks, on [`tract_pool`] when there are several and
    /// `parallel`, the answers in `fs`'s order. `calls`, `trips` and the
    /// cache hits move as they would for one [`Self::eval`] per frame (with
    /// the cache off, a repeat is still run, and counted, once).
    fn eval_side_by_side(
        &self,
        fs: &[&Frame],
        parallel: bool,
        run: impl Fn(&Frame) -> Result<Output, String> + Sync,
    ) -> Result<Vec<Output>, String> {
        self.calls.fetch_add(fs.len() as u64, Ordering::Relaxed);
        let keys: Vec<(u64, u64)> = fs.iter().map(|f| frame_key(f)).collect();
        let mut out: Vec<Option<Output>> = keys.iter().map(|&k| self.cached(k)).collect();
        let (unique_idx, scatter) = dedup_batch_misses(&keys, &out);
        if !unique_idx.is_empty() {
            let one = |&i: &usize| run(fs[i]);
            let pool = (parallel && unique_idx.len() > 1).then(tract_pool).flatten();
            let got: Vec<Output> = self.timed(unique_idx.len() as u64, || match pool {
                Some(pool) => pool.install(|| unique_idx.par_iter().map(one).collect()),
                None => unique_idx.iter().map(one).collect::<Result<_, _>>(),
            })?;
            for (&i, o) in unique_idx.iter().zip(&got) {
                self.remember(keys[i], o);
            }
            let mut cache = self.cache_guard();
            if cache.on {
                cache.hits += (scatter.len() - unique_idx.len()) as u64;
            }
            drop(cache);
            for (orig_i, uniq_i) in scatter {
                out[orig_i] = Some(got[uniq_i].clone());
            }
        }
        Ok(out.into_iter().map(|o| o.expect("answered")).collect())
    }
}

/// The compiled model's read of `fs`. Any failure ends the process, as a lost
/// server does ([`crate::remote::Remote::eval`]): no run goes on without it.
fn aoti_eval(a: &crate::aoti::Aoti, fs: &[&Frame]) -> Vec<Output> {
    a.eval_many(fs).unwrap_or_else(|e| {
        eprintln!(
            "compiled inference failed ({}): {e}; stopping (no fallback)",
            a.spec()
        );
        std::process::exit(EXIT_MODEL_LOST)
    })
}

/// Collapse duplicate cache-miss frame keys within a single `eval_many` batch.
/// Returns `(unique_orig_indices, (orig_index, unique_pos) pairs)` preserving
/// first-seen order so the backend evaluates each distinct frame once.
fn dedup_batch_misses(keys: &[(u64, u64)], out: &[Option<Output>]) -> (Vec<usize>, Vec<(usize, usize)>) {
    let mut unique_idx = Vec::new();
    let mut scatter = Vec::new();
    let mut seen = std::collections::HashMap::new();
    for (i, &k) in keys.iter().enumerate() {
        if out[i].is_some() {
            continue;
        }
        let u = match seen.get(&k) {
            Some(&u) => u,
            None => {
                let u = unique_idx.len();
                seen.insert(k, u);
                unique_idx.push(i);
                u
            }
        };
        scatter.push((i, u));
    }
    (unique_idx, scatter)
}

/// First representative in input order, class size, and compact index per original action.
pub(crate) struct Classes {
    pub(crate) reps: Vec<usize>,
    pub(crate) counts: Vec<f32>,
    scatter: Vec<usize>,
}

pub(crate) fn candidate_classes(ti: &[i32], tf: &[f32], ci: &[i32], cf: &[f32]) -> Classes {
    use std::collections::BTreeMap;
    let tokens = ti.as_chunks::<{ obs::TOK_INTS }>().0;
    let feats: Vec<_> = tf
        .as_chunks::<{ obs::TOK_FEATS }>()
        .0
        .iter()
        .map(|row| row.map(f32::to_bits))
        .collect();
    let mut children = vec![Vec::new(); tokens.len()];
    for (i, token) in tokens.iter().enumerate() {
        if let Some(kids) = children.get_mut(token[3] as usize) {
            kids.push((token[0], token[1], &feats[i]));
        }
    }
    for kids in &mut children {
        kids.sort_unstable();
    }
    let mut classes = Classes {
        reps: vec![],
        counts: vec![],
        scatter: vec![],
    };
    let mut seen = BTreeMap::new();
    for (i, (cand, features)) in ci
        .chunks_exact(obs::CAND_INTS)
        .zip(cf.as_chunks::<{ obs::CAND_FEATS }>().0)
        .enumerate()
    {
        // A compares by content (including its children as a multiset). B is an index.
        let a = cand[1] as usize;
        let content = tokens.get(a).map(|token| (token, &feats[a], &children[a]));
        let invalid_a = if content.is_none() {
            cand[1].max(-1)
        } else {
            -1
        };
        let key = (
            cand[0],
            cand[2],
            cand[3],
            cand[4],
            features.map(f32::to_bits),
            content,
            invalid_a,
        );
        let index = *seen.entry(key).or_insert_with(|| {
            classes.counts.push(0.0);
            classes.reps.push(i);
            classes.reps.len() - 1
        });
        classes.scatter.push(index);
        classes.counts[index] += 1.0;
    }
    classes
}

/// The frame arrays every export takes: `header`, the token ints, features and
/// privileged features, the candidate ints and features.
const FRAME_INPUTS: usize = 6;

/// What an export reads beyond the [`FRAME_INPUTS`], told by its input names
/// (`experiments/advisor/framenet.py`): after the frame arrays, in this order,
/// each part when the checkpoint has it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Signature {
    /// `cand_mult`: one row per candidate class, with the class's size.
    pub(crate) dedup: bool,
    /// `glob_dc`, `cand_dc`: the domain calculator ([`crate::aoti::domain_calc`]).
    pub(crate) domain_calc: bool,
    /// `glob_tc`, `cand_tc`: the frame's tactical block.
    pub(crate) tactical_calc: bool,
}

impl Signature {
    /// The signature of a model with inputs `names`.
    ///
    /// # Errors
    ///
    /// Fewer than the frame arrays, or another input after them (an unknown
    /// name, half a pair, or out of order).
    pub(crate) fn of(names: &[&str]) -> Result<Self, String> {
        let bad = || {
            format!(
                "expected six frame inputs, then optionally cand_mult, glob_dc with cand_dc and glob_tc with cand_tc, in that order; the model has {names:?}"
            )
        };
        let mut rest = names.get(FRAME_INPUTS..).ok_or_else(bad)?;
        let mut take = |want: &[&str]| {
            let found = rest.starts_with(want);
            if found {
                rest = &rest[want.len()..];
            }
            found
        };
        let sig = Self {
            dedup: take(&["cand_mult"]),
            domain_calc: take(&["glob_dc", "cand_dc"]),
            tactical_calc: take(&["glob_tc", "cand_tc"]),
        };
        if rest.is_empty() {
            Ok(sig)
        } else {
            Err(bad())
        }
    }
}

/// Load and optimize the model at `path` for tract; what it reads.
fn tract_plan(path: &Path) -> Result<(Plan, Signature), String> {
    let model = tract_onnx::onnx()
        .model_for_path(path)
        .map_err(|e| format!("{e:#}"))?;
    let inputs = model.input_outlets().map_err(|e| e.to_string())?;
    let names: Vec<&str> = inputs
        .iter()
        .map(|o| model.node(o.node).name.as_str())
        .collect();
    let sig = Signature::of(&names)?;
    let plan = model
        .into_optimized()
        .and_then(|m| m.into_runnable())
        .map_err(|e| format!("{e:#}"))?;
    Ok((plan, sig))
}

/// A frame's inputs as the export takes them (the privileged token
/// features, zeros, are left to the backend): `s` tokens, `c` candidates
/// (one per class when deduplicated), and in `extra` the inputs after the
/// frame arrays, in the model's order: shape and values.
pub(crate) struct Prepared {
    s: usize,
    c: usize,
    header: Vec<i64>,
    ti: Vec<i64>,
    tf: Vec<f32>,
    ci: Vec<i64>,
    cf: Vec<f32>,
    extra: Vec<(Vec<usize>, Vec<f32>)>,
}

/// The export's outputs, flat, before the classes are scattered back.
pub(crate) struct Raw {
    logits: Vec<f32>,
    value: Vec<f32>,
    aux: Vec<f32>,
    fh: Vec<f32>,
    surv: Option<Vec<f32>>,
}

/// A frame's inputs for a model that reads `sig`, and with `sig.dedup` each
/// candidate's class. The calculators' candidate rows of a class are its first
/// candidate's, as the training batches keep them.
///
/// # Errors
///
/// A frame whose arrays disagree, or without the tactical block a model that
/// reads it needs (a zero block would be a different input, silently).
fn prepare(f: &Frame, sig: Signature) -> Result<(Prepared, Option<Vec<usize>>), String> {
    let s = f.num_tokens();
    let ti = &f.ti[f.tok_base * obs::TOK_INTS..];
    let tf = &f.tf[f.tok_base * obs::TOK_FEATS..];
    let ci = &f.ci[f.cand_base * obs::CAND_INTS..];
    let cf = &f.cf[f.cand_base * obs::CAND_FEATS..];
    if tf.len() != s * obs::TOK_FEATS || cf.len() != f.num_cands() * obs::CAND_FEATS {
        return Err("frame feature row count mismatch".into());
    }
    let ints = |v: &[i32]| v.iter().map(|&x| i64::from(x)).collect::<Vec<i64>>();
    let classes = sig.dedup.then(|| candidate_classes(ti, tf, ci, cf));
    let (ci, cf) = if let Some(classes) = &classes {
        let cand_rows = ci.as_chunks::<{ obs::CAND_INTS }>().0;
        let feats = cf.as_chunks::<{ obs::CAND_FEATS }>().0;
        (
            classes
                .reps
                .iter()
                .flat_map(|&i| cand_rows[i].map(i64::from))
                .collect::<Vec<_>>(),
            classes.reps.iter().flat_map(|&i| feats[i]).collect(),
        )
    } else {
        (ints(ci), cf.to_vec())
    };
    let c = ci.len() / obs::CAND_INTS;
    let (reps, counts, scatter) = match classes {
        Some(Classes {
            reps,
            counts,
            scatter,
        }) => (reps, Some(counts), Some(scatter)),
        None => ((0..c).collect(), None, None),
    };
    let mut extra = Vec::new();
    if let Some(counts) = counts {
        extra.push((vec![c], counts));
    }
    if sig.domain_calc {
        let mut calc = Calc::default();
        calc.compute(&Obs::of(f)?);
        extra.push((vec![GLOB_DC], calc.glob.to_vec()));
        let rows = reps.iter().flat_map(|&i| calc.cand[i]).collect();
        extra.push((vec![c, CAND_DC], rows));
    }
    if sig.tactical_calc {
        // An export does not say its version: the frame's width goes in, and the
        // model refuses one that is not its input's.
        let wide = f.num_cands() > 0 && f.xc.len() == f.num_cands() * tac::CAND_TURN;
        let ver = if wide { tac::TAC_VER_TURN } else { tac::TAC_VER };
        let rows: Vec<&[f32]> = tactical_rows(f, ver)?.collect();
        extra.push((vec![tac::GLOB], f.xg.clone()));
        let rows = reps.iter().flat_map(|&i| rows[i]).copied().collect();
        extra.push((vec![c, tac::cand_width(ver)], rows));
    }
    Ok((
        Prepared {
            s,
            c,
            header: ints(&f.header),
            ti: ints(ti),
            tf: tf.to_vec(),
            ci,
            cf,
            extra,
        },
        scatter,
    ))
}

/// The [`Output`] of a frame's `c` (class) candidates' `raw` outputs, the
/// classes scattered back to the frame's candidates.
fn finish(c: usize, scatter: Option<&[usize]>, raw: Raw) -> Result<Output, String> {
    let Raw {
        logits,
        value,
        aux,
        fh,
        surv,
    } = raw;
    let value = value.first().copied().unwrap_or(0.0);
    if logits.len() != c || fh.len() != c * 5 || aux.len() != 2 {
        return Err(format!(
            "model output shapes: {} logits, {} fh, {} aux for {c} candidates",
            logits.len(),
            fh.len(),
            aux.len()
        ));
    }
    let fh = fh.as_chunks::<5>().0;
    let (logits, fh) = match scatter {
        Some(scatter) => (
            scatter.iter().map(|&i| logits[i]).collect(),
            scatter.iter().map(|&i| fh[i]).collect(),
        ),
        None => (logits, fh.to_vec()),
    };
    if let Some(s) = &surv {
        if s.len() != SURV_MILESTONES + SURV_BINS {
            return Err(format!(
                "model survival output shape: {} (expected {})",
                s.len(),
                SURV_MILESTONES + SURV_BINS
            ));
        }
    }
    Ok(Output {
        logits,
        value,
        aux: [aux[0], aux[1]],
        fh,
        surv,
    })
}

/// One frame through tract (privileged features zeroed).
fn eval_tract(plan: &Plan, f: &Frame, sig: Signature) -> Result<Output, String> {
    let (p, scatter) = prepare(f, sig)?;
    let Prepared {
        s,
        c,
        header,
        ti,
        tf,
        ci,
        cf,
        extra,
    } = p;
    let e = |e: tract_ndarray::ShapeError| e.to_string();
    let mut inputs: TVec<TValue> = tvec!(
        tract_ndarray::Array1::from(header).into_tensor().into(),
        tract_ndarray::Array2::from_shape_vec((s, obs::TOK_INTS), ti)
            .map_err(e)?
            .into_tensor()
            .into(),
        tract_ndarray::Array2::from_shape_vec((s, obs::TOK_FEATS), tf)
            .map_err(e)?
            .into_tensor()
            .into(),
        tract_ndarray::Array2::from_shape_vec((s, obs::TOK_PRIV), vec![0f32; s * obs::TOK_PRIV])
            .map_err(e)?
            .into_tensor()
            .into(),
        tract_ndarray::Array2::from_shape_vec((c, obs::CAND_INTS), ci)
            .map_err(e)?
            .into_tensor()
            .into(),
        tract_ndarray::Array2::from_shape_vec((c, obs::CAND_FEATS), cf)
            .map_err(e)?
            .into_tensor()
            .into(),
    );
    for (shape, values) in extra {
        inputs.push(
            tract_ndarray::ArrayD::from_shape_vec(shape, values)
                .map_err(e)?
                .into_tensor()
                .into(),
        );
    }
    let out = plan.run(inputs).map_err(|e| format!("{e:#}"))?;
    let view = |i: usize| -> Result<Vec<f32>, String> {
        Ok(out[i]
            .to_plain_array_view::<f32>()
            .map_err(|e| format!("{e:#}"))?
            .iter()
            .copied()
            .collect())
    };
    let raw = Raw {
        logits: view(0)?,
        value: view(1)?,
        aux: view(2)?,
        fh: view(3)?,
        surv: if out.len() >= 5 { Some(view(4)?) } else { None },
    };
    finish(c, scatter.as_deref(), raw)
}

#[cfg(test)]
#[path = "../tests/support/signature_onnx.rs"]
pub(crate) mod signature_onnx;

#[cfg(test)]
mod tactical_tests {
    use super::*;

    /// A version can be named for a model that only says it reads the block.
    #[test]
    fn the_tactical_version_asked_for() {
        let t = |ver, stated| Tactical { ver, stated, cap: None };
        assert_eq!(Tactical::unstated(true), t(1, false));
        assert_eq!(Tactical::unstated(false), t(0, false));
        assert_eq!(t(1, false).asked(2), Ok(t(2, false)));
        assert_eq!(t(1, false).asked(1), Ok(t(1, false)));
        assert_eq!(t(2, true).asked(2), Ok(t(2, true)));
        assert_eq!(t(0, false).asked(0), Ok(t(0, false)));
        assert_eq!(t(1, false).asked(3), Ok(t(3, false)));
        for (model, ver) in [(t(1, true), 2), (t(2, true), 1), (t(2, true), 3), (t(0, false), 1), (t(1, false), 0), (t(1, false), 4)] {
            assert!(model.asked(ver).is_err(), "{model:?} {ver}");
        }
        assert_eq!(Tactical::stated(3), Ok(t(3, true)));
        assert!(Tactical::stated(4).is_err());
    }

    /// Only version 3 has a search to cap; the hosts get the version and the cap.
    #[test]
    fn the_turn_search_cap() {
        let v3 = Tactical::stated(3).unwrap();
        let mut host = obs::ObsState::default();
        for (block, cap) in [(v3, 1024), (v3.capped(256).unwrap(), 256), (v3.capped(1024).unwrap(), 1024)] {
            assert_eq!(block.turn_cap(), cap);
            block.arm(&mut host);
            assert_eq!((host.tactical_ver(), host.turn_cap()), (3, cap));
        }
        Tactical::unstated(true).arm(&mut host);
        assert_eq!((host.tactical_ver(), host.turn_cap()), (1, 1024));
        for bad in [0, 65537, u64::MAX] {
            assert!(v3.capped(bad).is_err(), "{bad}");
        }
        for ver in 0..=2 {
            assert!(Tactical::stated(ver).unwrap().capped(256).is_err(), "{ver}");
        }
    }
}

#[cfg(test)]
mod dedup_tests {
    use super::*;

    #[test]
    fn greedy_upgrade_copies() {
        let out = Output {
            logits: vec![f32::NEG_INFINITY, 0.9998, 0.99999, 1.0],
            value: 0.0, aux: [0.0; 2], fh: vec![], surv: None,
        };
        assert_eq!(out.argmax(), 2);
    }

    #[test]
    fn eval_many_dedups_batch_misses() {
        let cached = Output {
            logits: vec![1.0],
            value: 0.5,
            aux: [0.0; 2],
            fh: vec![],
            surv: None,
        };
        // Batch: [A(miss), B(hit), A(miss dup), C(miss), C(miss dup), A(miss dup)]
        let keys = [(1, 10), (2, 20), (1, 10), (3, 30), (3, 30), (1, 10)];
        let out = vec![None, Some(cached), None, None, None, None];
        let (unique_idx, scatter) = dedup_batch_misses(&keys, &out);
        assert_eq!(unique_idx, vec![0, 3]);
        assert_eq!(scatter, vec![(0, 0), (2, 0), (3, 1), (4, 1), (5, 0)]);

        // All hits -> empty send
        let all_hit = vec![
            Some(Output { logits: vec![0.0], value: 0.0, aux: [0.0; 2], fh: vec![], surv: None });
            2
        ];
        let (u2, s2) = dedup_batch_misses(&[(1, 1), (1, 1)], &all_hit);
        assert!(u2.is_empty());
        assert!(s2.is_empty());
    }

    /// A model whose plan is never run: the tests give their own `run`.
    fn idle_model() -> Model {
        let mut m = TypedModel::default();
        let x = m.add_source("x", f32::fact([1])).unwrap();
        m.select_output_outlets(&[x]).unwrap();
        let model = Model::with(Backend::Tract(
            m.into_runnable().unwrap(),
            Signature::default(),
        ));
        model.set_cache(true);
        model
    }

    /// A frame with one token and two candidates, told apart by `tag`.
    fn tagged_frame(tag: u8) -> Frame {
        let mut f = Frame::default();
        f.ti = vec![0; obs::TOK_INTS];
        f.tf = vec![0.0; obs::TOK_FEATS];
        f.ci = vec![0; 2 * obs::CAND_INTS];
        f.cf = vec![0.0; 2 * obs::CAND_FEATS];
        f.cf[0] = f32::from(tag) / 8.0;
        f
    }

    #[test]
    fn eval_many_side_by_side_keeps_order_and_runs_a_repeat_once() {
        let model = idle_model();
        let frames: Vec<Frame> = [1, 2, 1, 3, 3, 4, 1].map(tagged_frame).into();
        let fs: Vec<&Frame> = frames.iter().collect();
        let ran = std::sync::Mutex::new(Vec::new());
        let run = |f: &Frame| {
            ran.lock().unwrap().push(f.cf[0]);
            Ok(Output {
                logits: vec![f.cf[0], 0.0],
                value: f.cf[0],
                aux: [0.0; 2],
                fh: vec![],
                surv: None,
            })
        };
        let got = model.eval_side_by_side(&fs, true, run).unwrap();
        let values: Vec<f32> = got.iter().map(|o| o.value).collect();
        assert_eq!(values, frames.iter().map(|f| f.cf[0]).collect::<Vec<_>>());
        let mut once = ran.lock().unwrap().clone();
        once.sort_by(f32::total_cmp);
        assert_eq!(once, [0.125, 0.25, 0.375, 0.5]);
        assert_eq!((model.calls(), model.trips(), model.cache_hits()), (7, 4, 3));

        // All cached now: nothing runs.
        model.eval_side_by_side(&fs, true, run).unwrap();
        assert_eq!(ran.lock().unwrap().len(), 4);
        assert_eq!((model.calls(), model.trips(), model.cache_hits()), (14, 4, 10));

        // A failed run fails the batch, and nothing of it is kept.
        model.set_cache(true);
        let bad = model.eval_side_by_side(&fs, true, |_| Err("no".into()));
        assert_eq!(bad.unwrap_err(), "no");
        model.eval_side_by_side(&fs, true, run).unwrap();
        assert_eq!(ran.lock().unwrap().len(), 8);
    }

    #[test]
    fn backend_chains() {
        use ort_rt::Ep::{Cpu, DirectMl};
        let ort_first = if cfg!(windows) {
            vec![Want::Ort(DirectMl), Want::Ort(Cpu), Want::Tract]
        } else {
            vec![Want::Ort(Cpu), Want::Tract]
        };
        assert_eq!(chain("").unwrap(), ort_first);
        assert_eq!(chain(" Auto ").unwrap(), ort_first);
        assert_eq!(
            chain("ort-dml").unwrap(),
            [Want::Ort(DirectMl), Want::Ort(Cpu), Want::Tract]
        );
        assert_eq!(chain("ORT-CPU").unwrap(), [Want::Ort(Cpu), Want::Tract]);
        assert_eq!(chain("tract").unwrap(), [Want::Tract]);
        assert!(chain("cuda").is_none());
    }

    #[test]
    fn tract_thread_count() {
        assert_eq!(tract_threads(None, 32), TRACT_THREADS_CAP);
        assert_eq!(tract_threads(None, 12), 6);
        assert_eq!(tract_threads(None, 1), 1);
        assert_eq!(tract_threads(Some(" 12 "), 4), 12);
        assert_eq!(tract_threads(Some("0"), 16), 1);
        assert_eq!(tract_threads(Some("many"), 4), 2);
    }

    /// The real model: `eval_many` against one `eval` per frame, bit for bit.
    #[test]
    #[ignore = "requires STS2_AD_LIVE_MODEL"]
    fn tract_eval_many_matches_eval_bitwise() {
        let path = std::env::var("STS2_AD_LIVE_MODEL").unwrap();
        let (one_by_one, batched) = (
            Model::load(Path::new(&path)).unwrap(),
            Model::load(Path::new(&path)).unwrap(),
        );
        let frames: Vec<Frame> = [1, 2, 3, 1, 4, 5, 6, 7, 2].map(tagged_frame).into();
        let fs: Vec<&Frame> = frames.iter().collect();
        let bits = |o: &Output| {
            let mut v = o.logits.clone();
            v.push(o.value);
            v.extend(o.aux);
            v.extend(o.fh.concat());
            v.extend(o.surv.iter().flatten());
            v.into_iter().map(f32::to_bits).collect::<Vec<_>>()
        };
        for cache in [true, false] {
            one_by_one.set_cache(cache);
            batched.set_cache(cache);
            let want: Vec<_> = fs.iter().map(|f| bits(&one_by_one.eval(f).unwrap())).collect();
            let got: Vec<_> = batched.eval_many(&fs).unwrap().iter().map(bits).collect();
            assert_eq!(got, want);
            assert_ne!(want[0], want[1], "the frames must be told apart");
        }
        assert_eq!(one_by_one.calls(), batched.calls());
        // Cache on: seven runs each. Off: `eval` runs all nine, a batch seven.
        assert_eq!((one_by_one.trips(), batched.trips()), (16, 14));
    }

    #[test]
    fn survival_head_decodes_milestones_and_expected_floor() {
        let mut surv = vec![-20.0f32; SURV_MILESTONES + SURV_BINS];
        surv[0] = 2.0;   // act1_boss
        surv[1] = 1.0;   // act2_boss
        surv[2] = 0.0;   // act3_boss1 -> 0.5
        surv[3] = -1.0;  // win
        // Put equal mass on floor 30 and clear bin (55 -> 49.0): mean = 39.5.
        surv[SURV_MILESTONES + 30] = 0.0;
        surv[SURV_MILESTONES + SURV_BINS - 1] = 0.0;
        let out = Output {
            logits: vec![0.0],
            value: 0.0,
            aux: [0.0; 2],
            fh: vec![],
            surv: Some(surv),
        };
        let read = out.survival().expect("decoded survival");
        assert!((read.milestones[2] - 0.5).abs() < 1e-6);
        assert!(read.milestones[0] > read.milestones[1] && read.milestones[1] > read.milestones[2]);
        assert!((read.expected_floor - 39.5).abs() < 1e-3);
        // The clear bin's half, not the win milestone.
        assert!((read.p_clear - 0.5).abs() < 1e-6);
        assert!((read.milestones[3] - 0.268_941).abs() < 1e-5);
    }

    #[test]
    fn signature_is_told_by_input_names() {
        let base = [
            "header",
            "tok_ints",
            "tok_feats",
            "tok_priv",
            "cand_ints",
            "cand_feats",
        ];
        let of = |rest: &[&str]| Signature::of(&[base.as_slice(), rest].concat());
        let sig = |dedup, domain_calc, tactical_calc| Signature {
            dedup,
            domain_calc,
            tactical_calc,
        };
        assert_eq!(of(&[]), Ok(sig(false, false, false)));
        assert_eq!(of(&["cand_mult"]), Ok(sig(true, false, false)));
        assert_eq!(
            of(&["cand_mult", "glob_dc", "cand_dc"]),
            Ok(sig(true, true, false))
        );
        assert_eq!(
            of(&["cand_mult", "glob_tc", "cand_tc"]),
            Ok(sig(true, false, true))
        );
        assert_eq!(
            of(&["cand_mult", "glob_dc", "cand_dc", "glob_tc", "cand_tc"]),
            Ok(sig(true, true, true))
        );
        for bad in [
            &["other"][..],
            &["cand_mult", "glob_dc"],
            &["cand_mult", "cand_dc", "glob_dc"],
            &["cand_mult", "glob_tc", "cand_tc", "glob_dc", "cand_dc"],
            &["glob_dc", "cand_dc", "cand_mult"],
        ] {
            assert!(of(bad).is_err(), "{bad:?}");
        }
        assert!(Signature::of(&base[..5]).is_err());
    }

    #[test]
    fn prepare_appends_the_calculator_rows_of_the_representatives() {
        let mut f = tagged_frame(0);
        f.xg = (0..tac::GLOB).map(|i| i as f32).collect();
        f.xc = (0..2 * tac::CAND).map(|i| 100.0 + i as f32).collect();
        let all = Signature {
            dedup: true,
            domain_calc: true,
            tactical_calc: true,
        };
        // The two candidates are one class: the first one's rows.
        let (p, scatter) = prepare(&f, all).unwrap();
        assert_eq!((p.c, scatter), (1, Some(vec![0, 0])));
        let shapes: Vec<_> = p.extra.iter().map(|(shape, _)| shape.clone()).collect();
        assert_eq!(
            shapes,
            [
                vec![1],
                vec![GLOB_DC],
                vec![1, CAND_DC],
                vec![tac::GLOB],
                vec![1, tac::CAND]
            ]
        );
        assert_eq!(p.extra[0].1, [2.0]);
        assert_eq!(p.extra[3].1, f.xg);
        assert_eq!(p.extra[4].1, f.xc[..tac::CAND]);
        // A v3 signature takes the class sizes alone, the block or not.
        let v3 = Signature {
            dedup: true,
            ..Signature::default()
        };
        assert_eq!(prepare(&f, v3).unwrap().0.extra, [(vec![1], vec![2.0])]);
        assert!(prepare(&f, Signature::default())
            .unwrap()
            .0
            .extra
            .is_empty());
        f.xg.clear();
        f.xc.clear();
        assert_eq!(prepare(&f, v3).unwrap().0.extra.len(), 1);
        assert!(prepare(&f, all).err().unwrap().contains("tactical block"));
    }

    /// The Silent's model as tract loads it: merged candidates and both
    /// calculators. `STS2_SILENT_MODEL` names the file.
    #[test]
    fn the_silents_model_reads_both_calculators() {
        let Some(path) = std::env::var_os("STS2_SILENT_MODEL") else {
            eprintln!("skipped: STS2_SILENT_MODEL is not set");
            return;
        };
        let (_, sig) = tract_plan(Path::new(&path)).expect("the model loads");
        let want = Signature {
            dedup: true,
            domain_calc: true,
            tactical_calc: true,
        };
        assert_eq!(sig, want);
    }

    /// ONNX Runtime given up mid-run: tract reads the same file the same way.
    #[test]
    #[ignore = "requires ORT_DYLIB_PATH"]
    fn a_model_fallen_back_to_tract_keeps_its_signature() {
        let file = signature_onnx::write(signature_onnx::Graph::DcTc);
        let model = Model::load_ort(file.path(), ort_rt::Ep::Cpu).unwrap();
        model.set_cache(false);
        let mut f = tagged_frame(0);
        f.header[0] = obs::FORMAT_VERSION;
        f.xg = vec![0.25; tac::GLOB];
        f.xc = vec![0.5; 2 * tac::CAND];
        let want = model.eval(&f).unwrap();
        let Backend::Ort(o) = &model.backend else {
            panic!("not on ONNX Runtime")
        };
        let sig = o.ort.sig;
        o.failed.set("forced".into()).unwrap();
        let got = model.eval(&f).unwrap();
        assert_eq!(model.backend(), "tract");
        assert!(model.tactical_calc());
        assert_eq!(o.tract.get().unwrap().as_ref().unwrap().1, sig);
        assert!(sig.domain_calc && sig.tactical_calc && sig.dedup);
        for (a, b) in want.logits.iter().zip(&got.logits) {
            assert!((a - b).abs() < 1e-5);
        }
        assert!((want.value - got.value).abs() < 1e-5);
    }

    #[test]
    fn class_keys_and_multiplicities() {
        let ti = [1, 2, 0, -1, 4, 1, 2, 0, -1, 4, 5, 6, 0, 0, 7, 5, 6, 0, 1, 8];
        let tf = [0.; 4 * obs::TOK_FEATS];
        let ci = [
            1, 0, 0, 2, 3, 1, 1, 0, 2, 3, 1, 1, 1, 2, 3, 1, -1, 0, 2, 3, 1, -2, 0, 2, 3, 1, 9, 0,
            2, 3, 1, 8, 0, 2, 3, 1, 0, 0, 2, 3,
        ];
        let mut cf = [0.; 8 * obs::CAND_FEATS];
        cf[7 * obs::CAND_FEATS] = -0.0;
        let cls = candidate_classes(&ti, &tf, &ci, &cf);
        assert_eq!(cls.reps, [0, 2, 3, 5, 6, 7]);
        assert_eq!(cls.scatter, [0, 0, 1, 2, 2, 3, 4, 5]);
        assert_eq!(cls.counts, [2., 1., 2., 1., 1., 1.]);
        let mut tf = tf;
        tf[3 * obs::TOK_FEATS] = -0.0;
        assert_eq!(candidate_classes(&ti, &tf, &ci, &cf).reps.len(), 7);
        assert!(candidate_classes(&[], &[], &[], &[]).reps.is_empty());
    }

    /// Generate the inputs with check_framenet.py CKPT MODEL --rust-fixture FILE.
    #[test]
    #[ignore = "requires CAND_MULT_MODEL and CAND_MULT_FIXTURE"]
    fn tract_vs_forward_all() {
        use serde_json::Value;
        let path = std::env::var("CAND_MULT_MODEL").unwrap();
        let model = Model::open("tract", Path::new(&path)).unwrap();
        let data = std::fs::read(std::env::var("CAND_MULT_FIXTURE").unwrap()).unwrap();
        let fixtures: Vec<Value> = serde_json::from_slice(&data).unwrap();
        let mut worst = [0f32; 4];
        for x in fixtures {
            let ints = |name: &str| {
                serde_json::from_value::<Vec<Vec<i32>>>(x[name].clone())
                    .unwrap()
                    .concat()
            };
            let floats = |name: &str| {
                serde_json::from_value::<Vec<Vec<f32>>>(x[name].clone())
                    .unwrap()
                    .concat()
            };
            let list = |name: &str| serde_json::from_value::<Vec<f32>>(x[name].clone()).unwrap();
            let mut f = Frame::default();
            f.header
                .copy_from_slice(&serde_json::from_value::<Vec<i32>>(x["header"].clone()).unwrap());
            f.ti = ints("tok_ints");
            f.tf = floats("tok_feats");
            f.ci = ints("cand_ints");
            f.cf = floats("cand_feats");
            if matches!(&model.backend, Backend::Tract(_, sig) if sig.dedup) {
                let cls = candidate_classes(&f.ti, &f.tf, &f.ci, &f.cf);
                assert_eq!(
                    cls.scatter,
                    serde_json::from_value::<Vec<usize>>(x["scatter"].clone()).unwrap()
                );
            }
            let out = model.eval(&f).unwrap();
            let actual = [
                out.logits,
                vec![out.value],
                out.aux.to_vec(),
                out.fh.concat(),
            ];
            let expected = [
                list("logits"),
                vec![x["value"].as_f64().unwrap() as f32],
                list("aux"),
                floats("fh"),
            ];
            for (w, (a, b)) in worst.iter_mut().zip(actual.into_iter().zip(expected)) {
                assert_eq!(a.len(), b.len());
                for (v, r) in a.into_iter().zip(b) {
                    let d = (v - r).abs();
                    assert!(d < 1e-4, "{v} vs {r}");
                    *w = w.max(d);
                }
            }
        }
        eprintln!("tract vs forward_all [logits, value, aux, fh]: {worst:?}");
    }
}
