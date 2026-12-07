//! The model through ONNX Runtime ([`super::Model::load_preferred`],
//! `ort-cpu` / `ort-dml`): the library is loaded at run time (`ort`'s
//! `load-dynamic`), from `ORT_DYLIB_PATH` or beside the executable, so a
//! machine without it still runs on tract.
//!
//! The CPU execution provider keeps a pool of sessions (`ort` runs a session
//! through `&mut`): [`super::Model::eval_many`] runs its frames side by side
//! on the tract pool's threads, each on its own session. DirectML keeps one
//! session and runs one frame at a time (the provider does not take
//! concurrent runs).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError, TryLockError};

use fool_alphadefect_adapter::obs;
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue};
use ort::value::Tensor;

use super::{Prepared, Raw};

/// The execution provider a session runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Ep {
    Cpu,
    DirectMl,
}

impl Ep {
    /// The backend's name: `ort-cpu` or `ort-dml`.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Cpu => "ort-cpu",
            Self::DirectMl => "ort-dml",
        }
    }
}

/// Sessions on one execution provider.
pub(crate) struct OrtModel {
    ep: Ep,
    /// The export takes `cand_mult` (a seventh input): candidates deduplicated.
    pub(crate) dedup: bool,
    /// The export has the survival head (a fifth output).
    surv: bool,
    sessions: Vec<Mutex<Session>>,
    next: AtomicUsize,
}

impl std::fmt::Debug for OrtModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OrtModel")
            .field("ep", &self.ep)
            .field("dedup", &self.dedup)
            .field("sessions", &self.sessions.len())
            .finish_non_exhaustive()
    }
}

/// `ORT_DYLIB_PATH`, else the platform's `onnxruntime` library beside the
/// executable (`onnxruntime.dll`, `libonnxruntime.so`).
pub(crate) fn dylib_path() -> PathBuf {
    if let Some(p) = std::env::var_os("ORT_DYLIB_PATH").filter(|p| !p.is_empty()) {
        return p.into();
    }
    let name = format!(
        "{}onnxruntime{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|d| d.join(&name)))
        .unwrap_or_else(|| name.into())
}

/// The process's ONNX Runtime environment (one per process), the library
/// loaded from [`dylib_path`] on first use; or why it is not there.
fn environment() -> Result<&'static Environment, String> {
    static ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
    ENV.get_or_init(|| {
        let path = dylib_path();
        if path.is_absolute() && !path.is_file() {
            return Err(format!("no onnxruntime library at {}", path.display()));
        }
        // The DirectML beside onnxruntime.dll, not the older one in System32.
        #[cfg(windows)]
        if let Some(dml) = path.parent().map(|d| d.join("DirectML.dll")) {
            if dml.is_file() {
                let _ = ort::util::preload_dylib(dml);
            }
        }
        let logger: ort::logging::LoggerFunction =
            std::sync::Arc::new(|level, _category, _id, _location, message| {
                if matches!(
                    level,
                    ort::logging::LogLevel::Error | ort::logging::LogLevel::Fatal
                ) {
                    eprintln!("onnxruntime: {message}");
                }
            });
        ort::init_from(&path)
            .map_err(|e| e.to_string())?
            .with_name("sts2-alphadefect")
            .with_logger(logger)
            .build()
            .map_err(|e| e.to_string())
    })
    .as_ref()
    .map_err(Clone::clone)
}

/// `var` when it is a positive number, else `default`.
fn count(var: &str, default: usize) -> usize {
    std::env::var(var)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default)
}

impl OrtModel {
    /// Sessions of the model at `path` on `ep`: for the CPU,
    /// `STS2_ORT_SESSIONS` of them (else `pool`, the tract pool's size), each
    /// on `STS2_ORT_INTRA` threads (else one); for DirectML, one.
    pub(crate) fn open(path: &Path, ep: Ep, pool: usize) -> Result<Self, String> {
        if ep == Ep::DirectMl && !cfg!(windows) {
            return Err("DirectML runs on Windows only".into());
        }
        let env = environment()?;
        let (n, intra) = match ep {
            Ep::Cpu => (count("STS2_ORT_SESSIONS", pool), count("STS2_ORT_INTRA", 1)),
            Ep::DirectMl => (1, 1),
        };
        let sessions = (0..n)
            .map(|_| session(env, path, ep, intra).map(Mutex::new))
            .collect::<Result<Vec<_>, _>>()?;
        let first = lock(&sessions[0]);
        let inputs = first.inputs();
        let dedup = match inputs.len() {
            6 => false,
            7 if inputs[6].name() == "cand_mult" => true,
            _ => {
                return Err("expected six frame inputs and optional seventh input cand_mult".into())
            }
        };
        let outputs = first.outputs().len();
        if outputs < 4 {
            return Err(format!(
                "expected at least four outputs, the model has {outputs}"
            ));
        }
        drop(first);
        Ok(Self {
            ep,
            dedup,
            surv: outputs >= 5,
            sessions,
            next: AtomicUsize::new(0),
        })
    }

    pub(crate) fn ep(&self) -> Ep {
        self.ep
    }

    /// A free session, else the caller's own (waiting for it): a thread of
    /// the tract pool starts at its index, so the pool's threads each find
    /// their own session free.
    fn session(&self) -> MutexGuard<'_, Session> {
        let n = self.sessions.len();
        let start = rayon::current_thread_index()
            .unwrap_or_else(|| self.next.fetch_add(1, Ordering::Relaxed))
            % n;
        (0..n)
            .find_map(|k| match self.sessions[(start + k) % n].try_lock() {
                Ok(g) => Some(g),
                Err(TryLockError::Poisoned(p)) => Some(p.into_inner()),
                Err(TryLockError::WouldBlock) => None,
            })
            .unwrap_or_else(|| lock(&self.sessions[start]))
    }

    /// One prepared frame through a session.
    pub(crate) fn run(&self, p: Prepared) -> Result<Raw, String> {
        let e = |e: ort::Error| e.to_string();
        let Prepared {
            s,
            c,
            header,
            ti,
            tf,
            ci,
            cf,
            counts,
        } = p;
        let mut inputs: Vec<SessionInputValue<'_>> = vec![
            Tensor::from_array(([header.len()], header))
                .map_err(e)?
                .into(),
            Tensor::from_array(([s, obs::TOK_INTS], ti))
                .map_err(e)?
                .into(),
            Tensor::from_array(([s, obs::TOK_FEATS], tf))
                .map_err(e)?
                .into(),
            Tensor::from_array(([s, obs::TOK_PRIV], vec![0f32; s * obs::TOK_PRIV]))
                .map_err(e)?
                .into(),
            Tensor::from_array(([c, obs::CAND_INTS], ci))
                .map_err(e)?
                .into(),
            Tensor::from_array(([c, obs::CAND_FEATS], cf))
                .map_err(e)?
                .into(),
        ];
        if self.dedup {
            let counts = counts.ok_or("the model takes cand_mult")?;
            inputs.push(Tensor::from_array(([c], counts)).map_err(e)?.into());
        }
        let mut session = self.session();
        let out = session.run(inputs.as_slice()).map_err(e)?;
        let view = |i: usize| -> Result<Vec<f32>, String> {
            Ok(out[i].try_extract_tensor::<f32>().map_err(e)?.1.to_vec())
        };
        Ok(Raw {
            logits: view(0)?,
            value: view(1)?,
            aux: view(2)?,
            fh: view(3)?,
            surv: if self.surv { Some(view(4)?) } else { None },
        })
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One session of the model at `path` on `ep`, `intra` threads per run.
fn session(env: &Environment, path: &Path, ep: Ep, intra: usize) -> Result<Session, String> {
    let e = |e: ort::Error<_>| e.to_string();
    let mut b = Session::builder(env)
        .map_err(|e| e.to_string())?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(e)?
        .with_intra_threads(intra)
        .map_err(e)?
        .with_inter_threads(1)
        .map_err(e)?;
    if intra > 1 {
        // The game runs beside the advisor: idle threads sleep.
        b = b.with_intra_op_spinning(false).map_err(e)?;
    }
    match ep {
        Ep::Cpu => {}
        #[cfg(windows)]
        Ep::DirectMl => {
            b = b
                .with_memory_pattern(false)
                .map_err(e)?
                .with_parallel_execution(false)
                .map_err(e)?
                .with_execution_providers([ort::ep::DirectML::default().build().error_on_failure()])
                .map_err(e)?;
        }
        #[cfg(not(windows))]
        Ep::DirectMl => return Err("DirectML runs on Windows only".into()),
    }
    b.commit_from_file(path).map_err(|e| e.to_string())
}
