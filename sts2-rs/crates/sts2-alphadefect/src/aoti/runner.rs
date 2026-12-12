//! The compiled model behind [`crate::model::Model`] (`--infer aoti:DIR`):
//! many threads' frames in one batch, one library call.
//!
//! Each worker holds an [`Aoti`] and makes one synchronous call at a time. It
//! encodes its own frames ([`Encoded`]). One batch runs at a time: while it
//! does, new calls wait, and the next batch starts when every worker is
//! waiting, when the calls hold as many frames as the largest bucket, or
//! [`DEADLINE`] after the first call could have gone. One of the waiting
//! workers packs the batch, runs it and hands out the answers, so there is no
//! extra thread. This is `remote/mux.rs` with the library in place of the
//! server's socket.
//!
//! The encoded frames, the buckets' buffers and the library's are all reused.

use std::collections::{HashMap, VecDeque};
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use fool_alphadefect_adapter::obs::Frame;

use super::bucket::{split, Data, Manifest, Packer};
use super::collate::{Contract, Encoded};
use super::ffi::{Lib, Package, Shape};
use crate::model::Output;

/// The longest a call waits for the other workers' calls once the model is
/// free.
const DEADLINE: Duration = Duration::from_micros(500);

/// The most distinct candidates a decision has been seen with: a Crystal
/// Sphere's cells and tools.
const WIDEST_DECISION: usize = 194;

/// A bucket in use: its package and its host buffers.
#[derive(Debug)]
struct Stage {
    package: Package,
    packer: Packer,
    input_shapes: Vec<Shape>,
    outputs: Vec<(Shape, Data)>,
    /// Where the logits and the value are among the outputs, and a row of
    /// the logits.
    logits: usize,
    value: usize,
    width: usize,
}

/// The exported model on one device.
#[derive(Debug)]
pub struct Engine {
    dir: PathBuf,
    device: i32,
    manifest: Manifest,
    lib: Arc<Lib>,
    /// By bucket, loaded on its first batch.
    stages: Vec<Option<Stage>>,
    /// Library calls, and the frames they carried.
    runs: u64,
    frames: u64,
}

impl Engine {
    /// Open the export in `dir` on GPU `device` (the CPU when negative; the
    /// manifest's kind of device when not given), and load its smallest
    /// bucket. The others load on their first batch.
    ///
    /// # Errors
    ///
    /// A manifest this build cannot serve, a missing file, or the library's
    /// refusal.
    pub fn open(dir: &Path, device: Option<i32>) -> Result<Self, String> {
        let manifest = Manifest::load(dir)?;
        for b in &manifest.buckets {
            let path = dir.join(&b.file);
            if !path.is_file() {
                return Err(format!("{}: no such package", path.display()));
            }
        }
        let mut engine = Self {
            dir: dir.to_path_buf(),
            device: device.unwrap_or(if manifest.cuda { 0 } else { -1 }),
            stages: manifest.buckets.iter().map(|_| None).collect(),
            manifest,
            lib: Lib::open(dir)?,
            runs: 0,
            frames: 0,
        };
        let widest = engine.manifest.buckets.iter().map(|b| b.dims.cands).max();
        if widest < Some(WIDEST_DECISION) {
            eprintln!(
                "aoti: {}: no bucket takes over {} candidates of a frame; a Crystal Sphere has up to {WIDEST_DECISION}, and such a decision will end the run",
                dir.display(),
                widest.unwrap_or(0)
            );
        }
        engine.stage(0)?;
        Ok(engine)
    }

    #[must_use]
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// Bucket `i`, loaded.
    fn stage(&mut self, i: usize) -> Result<&mut Stage, String> {
        if self.stages[i].is_none() {
            let b = &self.manifest.buckets[i];
            let package = Package::load(&self.lib, &self.dir.join(&b.file), self.device)?;
            let output = |name: &str| {
                let found = b.outputs.iter().position(|t| t.name == name);
                found.expect("the manifest's outputs are checked")
            };
            let (logits, value) = (output("logits"), output("v_pub"));
            self.stages[i] = Some(Stage {
                package,
                packer: Packer::new(b),
                input_shapes: b.inputs.iter().map(Shape::of).collect(),
                outputs: b
                    .outputs
                    .iter()
                    .map(|t| (Shape::of(t), Data::zeros(t)))
                    .collect(),
                logits,
                value,
                width: b.outputs[logits].shape[1],
            });
        }
        Ok(self.stages[i].as_mut().expect("loaded above"))
    }

    /// The model's read of `frames`, in order: one library call, or more when
    /// they fit no bucket together.
    ///
    /// # Errors
    ///
    /// A frame larger than every bucket, a failed call, or an answer that is
    /// not a number.
    pub fn run(&mut self, frames: &[&Encoded]) -> Result<Vec<Output>, String> {
        let parts: Vec<_> = split(&self.manifest.buckets, frames).collect::<Result<_, _>>()?;
        let mut out = Vec::with_capacity(frames.len());
        for (range, bucket) in parts {
            let part = &frames[range];
            let stage = self.stage(bucket)?;
            stage
                .run(part, &mut out)
                .map_err(|e| format!("bucket {}: {e}", self.manifest.buckets[bucket].id))?;
            self.runs += 1;
            self.frames += part.len() as u64;
        }
        Ok(out)
    }
}

impl Stage {
    fn run(&mut self, frames: &[&Encoded], out: &mut Vec<Output>) -> Result<(), String> {
        self.packer.pack(frames);
        let inputs = self.packer.inputs.iter_mut().map(|t| &mut t.data);
        self.package.run(
            self.input_shapes.iter().zip(inputs),
            self.outputs.iter_mut().map(|(s, d)| (&*s, d)),
        )?;
        for (i, e) in frames.iter().enumerate() {
            let (value, row) = (self.outputs[self.value].1.float(i), i * self.width);
            // A duplicate of an earlier candidate has no logit of its own.
            let mut logits = vec![f32::NEG_INFINITY; e.candidates()];
            let scores = &self.outputs[self.logits].1;
            for (rank, &slot) in e.scored().iter().enumerate() {
                let at = row + self.packer.column(e, rank);
                logits[slot as usize] = scores.float(at);
            }
            let finite = e.scored().iter().all(|&i| logits[i as usize].is_finite());
            if !finite || !value.is_finite() {
                return Err(format!("not a number: value {value}, logits {logits:?}"));
            }
            out.push(Output {
                fh: vec![[0.0; 5]; logits.len()],
                logits,
                value,
                aux: [0.0; 2],
                surv: None,
            });
        }
        Ok(())
    }
}

/// One worker's call: its encoded frames.
#[derive(Debug)]
struct Call {
    id: u64,
    frames: Vec<Encoded>,
}

/// A call's answer, with its frames to be reused.
type Answer = (Vec<Encoded>, Vec<Output>);

#[derive(Debug)]
struct State {
    /// The clients not dropped yet.
    workers: usize,
    /// The calls not started yet.
    pending: VecDeque<Call>,
    /// The answers not picked up yet, by call.
    done: HashMap<u64, Answer>,
    next_id: u64,
    /// A batch is running.
    busy: bool,
    /// Since when a call could have gone: the first waiting call's start, or
    /// the last batch's end if that is later.
    since: Instant,
    /// Why the model is lost, once it is: every call fails.
    failed: Option<String>,
}

impl State {
    /// Whether the waiting calls go now (the model is free).
    fn due(&self, max_frames: usize) -> bool {
        self.pending.len() >= self.workers
            || self.since.elapsed() >= DEADLINE
            || self.pending.iter().map(|c| c.frames.len()).sum::<usize>() >= max_frames
    }

    /// The next batch: the oldest calls, whole, up to `max_frames` frames
    /// unless the first has more.
    fn take_batch(&mut self, max_frames: usize) -> Vec<Call> {
        let mut batch: Vec<Call> = Vec::new();
        let mut frames = 0;
        while let Some(c) = self.pending.front() {
            if !batch.is_empty() && frames + c.frames.len() > max_frames {
                break;
            }
            frames += c.frames.len();
            batch.extend(self.pending.pop_front());
        }
        batch
    }
}

#[derive(Debug)]
struct Shared {
    /// As the command line names it.
    spec: String,
    contract: Contract,
    max_frames: usize,
    state: Mutex<State>,
    wake: Condvar,
    /// Held by the worker that set [`State::busy`].
    engine: Mutex<Engine>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `DIR[:GPU]` or `DIR:cpu`: the directory, and the device if one is named.
fn parse_spec(spec: &str) -> (&Path, Option<i32>) {
    let named = spec.rsplit_once(':').and_then(|(dir, dev)| {
        let dev = if dev == "cpu" {
            Some(-1)
        } else {
            dev.parse().ok()
        };
        dev.filter(|_| !dir.is_empty())
            .map(|d| (Path::new(dir), Some(d)))
    });
    named.unwrap_or((Path::new(spec), None))
}

/// A worker's access to the compiled model.
#[derive(Debug)]
pub struct Aoti {
    shared: Arc<Shared>,
    /// Encoded frames to write over.
    spare: Mutex<Vec<Vec<Encoded>>>,
}

impl Aoti {
    /// The export at `spec` (`DIR[:GPU]`, `DIR:cpu`) for `workers` threads: a
    /// client for each, whose concurrent calls run as one batch. A worker
    /// that has no more work drops its client, so that the others stop
    /// waiting for its calls.
    ///
    /// # Errors
    ///
    /// As [`Engine::open`].
    pub fn open(spec: &str, workers: usize) -> Result<Vec<Self>, String> {
        let (dir, device) = parse_spec(spec);
        let engine = Engine::open(dir, device).map_err(|e| format!("aoti: {e}"))?;
        let shared = Arc::new(Shared {
            spec: spec.into(),
            contract: engine.manifest.contract,
            max_frames: engine.manifest.max_frames(),
            state: Mutex::new(State {
                workers,
                pending: VecDeque::new(),
                // Keyed by call id; holds at most one entry per worker.
                #[allow(clippy::disallowed_methods)]
                done: HashMap::new(),
                next_id: 0,
                busy: false,
                since: Instant::now(),
                failed: None,
            }),
            wake: Condvar::new(),
            engine: Mutex::new(engine),
        });
        Ok((0..workers)
            .map(|_| Self {
                shared: Arc::clone(&shared),
                spare: Mutex::new(Vec::new()),
            })
            .collect())
    }

    /// The directory and device, as given.
    #[must_use]
    pub fn spec(&self) -> &str {
        &self.shared.spec
    }

    /// The model takes the tactical extension block: every frame it is given
    /// must carry it.
    #[must_use]
    pub fn tactical_calc(&self) -> bool {
        self.shared.contract.tactical_calc
    }

    /// The library calls so far, over all the workers, and the frames they
    /// carried.
    #[must_use]
    pub fn trips(&self) -> (u64, u64) {
        let e = lock(&self.shared.engine);
        (e.runs, e.frames)
    }

    /// The model's read of each frame, in the next batch.
    ///
    /// # Errors
    ///
    /// A frame the model does not take. A failed call is every worker's, then
    /// and from then on: there is no fallback.
    pub fn eval_many(&self, fs: &[&Frame]) -> Result<Vec<Output>, String> {
        if fs.is_empty() {
            return Ok(Vec::new());
        }
        let mut frames = lock(&self.spare).pop().unwrap_or_default();
        frames.resize_with(fs.len(), Encoded::default);
        for (e, f) in frames.iter_mut().zip(fs) {
            e.encode(f, &self.shared.contract)?;
        }
        let (frames, out) = self.shared.exchange(frames)?;
        lock(&self.spare).push(frames);
        Ok(out)
    }
}

impl Shared {
    /// One call. Blocks until it is answered.
    fn exchange(&self, frames: Vec<Encoded>) -> Result<Answer, String> {
        let mut st = lock(&self.state);
        let id = st.next_id;
        st.next_id += 1;
        if st.pending.is_empty() {
            st.since = Instant::now();
        }
        st.pending.push_back(Call { id, frames });
        loop {
            if let Some(out) = st.done.remove(&id) {
                return Ok(out);
            }
            if let Some(why) = &st.failed {
                return Err(why.clone());
            }
            if st.busy {
                st = self.wake.wait(st).unwrap_or_else(PoisonError::into_inner);
            } else if st.due(self.max_frames) {
                let batch = st.take_batch(self.max_frames);
                st.busy = true;
                drop(st);
                let answers = self.run(batch);
                st = lock(&self.state);
                st.busy = false;
                st.since = Instant::now();
                match answers {
                    Ok(a) => st.done.extend(a),
                    Err(e) => st.failed = Some(e),
                }
                self.wake.notify_all();
            } else {
                let left = DEADLINE.saturating_sub(st.since.elapsed());
                st = self
                    .wake
                    .wait_timeout(st, left)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            }
        }
    }

    /// The calls of `batch`, run together.
    fn run(&self, batch: Vec<Call>) -> Result<Vec<(u64, Answer)>, String> {
        let frames: Vec<&Encoded> = batch.iter().flat_map(|c| &c.frames).collect();
        // A panic would leave the other workers waiting.
        let outs = std::panic::catch_unwind(AssertUnwindSafe(|| lock(&self.engine).run(&frames)))
            .unwrap_or_else(|_| Err("panicked".into()))?;
        let mut outs = outs.into_iter();
        Ok(batch
            .into_iter()
            .map(|c| {
                let out = outs.by_ref().take(c.frames.len()).collect();
                (c.id, (c.frames, out))
            })
            .collect())
    }
}

impl Drop for Aoti {
    fn drop(&mut self) {
        lock(&self.shared.state).workers -= 1;
        // The calls waiting may be all that is left to wait for.
        self.shared.wake.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn specs() {
        let p = |s: &'static str| parse_spec(s);
        assert_eq!(p("/m/v1"), (Path::new("/m/v1"), None));
        assert_eq!(p("/m/v1:cpu"), (Path::new("/m/v1"), Some(-1)));
        assert_eq!(p("/m/v1:3"), (Path::new("/m/v1"), Some(3)));
        assert_eq!(p("/m/a:b"), (Path::new("/m/a:b"), None));
        assert_eq!(p("C:\\m"), (Path::new("C:\\m"), None));
    }
}
