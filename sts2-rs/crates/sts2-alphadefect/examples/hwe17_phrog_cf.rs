//! Counterfactual rollout verifier for one fight: seed `HWE17AHQMJ2B`
//! (NECROBINDER, A10, Standard, v0.115.0), Act 1 floor 9 `PHROG_PARASITE_ELITE`.
//!
//! The question is whether the swings of AIow's displayed win rate during the
//! fight were luck (draws, enemy moves) or error of the survival head. The
//! tool:
//!
//! 1. replays the recorded run to the fight and through it, following the
//!    script taken from `godot_run2.log` ([`DEFAULT_SCRIPT`]) and comparing
//!    every floor with the `.run` history;
//! 2. keeps the run as it stood at every decision `t` of the fight, with the
//!    model's read of it;
//! 3. rolls the model's greedy policy out from those positions with the hidden
//!    future redrawn ([`reseed_counterfactual`]):
//!    * pass A: full runs from a won fight at a grid of end HP and potion
//!      states, the curve `W_after(hp_end, pot_used)`;
//!    * pass B: fights from every `t`, combined with pass A into the
//!      Rao-Blackwellized run win rate;
//!    * pass C: full runs from the turn starts and the largest jumps of the
//!      displayed win rate (a direct check of pass B), and the draw / enemy
//!      move ablations at the largest turn boundaries.
//!
//! Rollout `k` uses the same seed at every `t` and in every mode (common
//! random numbers), so a transition that consumes no randomness and was the
//! policy's own move has `ΔP_MC = 0` exactly.
//!
//! The library's `Model` drops the survival head on the AOTI and remote
//! backends, so `aoti:` here is a small batcher of its own over the library's
//! public AOTI pieces. The export must have the head:
//!
//! ```text
//! python -m sts2eval.export_aoti necrobinder.pt DIR --device cuda --no-skip-aux
//! hwe17_phrog_cf --infer aoti:DIR:0 --calib necrobinder.calib --run-file 1797436467.run --out out.json
//! ```
//!
//! `--infer aoti:DIR:0,1,2,3` uses several GPUs, `aoti:DIR:cpu` the CPU.
//! `--infer remote:SOCKET` plays through `gpu/infer_server.py` (policy and
//! value only: the win-rate columns are null), `--infer dummy` through a hash
//! of the frame (no model, for smoke tests).

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use fool_alphadefect_adapter::decision::Choice;
use fool_alphadefect_adapter::host::HostFrame;
use fool_alphadefect_adapter::obs::{self, Frame, ObsState};
use fool_alphadefect_adapter::run::RunChoice;
use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_alphadefect::aoti::bucket::{split, Data, Dtype, Manifest, Packer};
use sts2_alphadefect::aoti::collate::{Contract, Encoded};
use sts2_alphadefect::aoti::ffi::{Lib, Package, Shape};
use sts2_alphadefect::backend::candidate_key;
use sts2_alphadefect::model::Model;
use sts2_core::potions::{CharacterId, PotionKind};
use sts2_core::run_manager::{Phase, RunAction, RunManager};
use sts2_core::run_rng_set::splitmix64;
use sts2_core::{card_by_uid, CardUid, CombatState, GameMode, GameVersion};

const SEED: &str = "HWE17AHQMJ2B";
const VERSION: GameVersion = GameVersion::V0_115_0;
const FIGHT_FLOOR: i32 = 9;

/// The recorded run, one decision a line, in the labels of [`describe`]
/// (`@k` is the k-th living enemy). Card plays, targets, selections, potions,
/// map votes and reward picks are from `godot_run2.log`; the shop's two buys,
/// the event options and the rest option are from `1797436467.run`, which does
/// not order the buys (the order here is the policy's). A line
/// that only clears a screen (leave, confirm) is filled in by the replay.
const DEFAULT_SCRIPT: &str = r"
# F1 Neow: Lost Coffer
event LOST_COFFER
reward_cards
card MELANCHOLY
reward_potion EXPLOSIVE_AMPOULE
map 4 1
# F2 NIBBITS_WEAK, 7 turns
play MELANCHOLY
end
play BODYGUARD
play DEFEND_NECROBINDER
play STRIKE_NECROBINDER @0
end
play STRIKE_NECROBINDER @0
play STRIKE_NECROBINDER @0
end
play DEFEND_NECROBINDER
play DEFEND_NECROBINDER
play BODYGUARD
end
play DEFEND_NECROBINDER
play UNLEASH @0
play STRIKE_NECROBINDER @0
end
play STRIKE_NECROBINDER @0
play STRIKE_NECROBINDER @0
end
play DEFEND_NECROBINDER
play STRIKE_NECROBINDER @0
play STRIKE_NECROBINDER @0
reward_cards
card DREDGE
map 4 2
# F3 shop
buy_card REAP
buy_potion ATTACK_POTION
map 4 3
# F4 SLIMES_WEAK, 8 turns
potion ATTACK_POTION
choose GRAVEBLAST
play REAP @0
play GRAVEBLAST @0
choose REAP
end
play REAP @0
end
play BODYGUARD
play STRIKE_NECROBINDER @0
end
play SLIMED
play DREDGE
choose DEFEND_NECROBINDER
choose DEFEND_NECROBINDER
choose STRIKE_NECROBINDER
end
play SLIMED
play MELANCHOLY
play STRIKE_NECROBINDER @0
end
play DEFEND_NECROBINDER
play DEFEND_NECROBINDER
end
play SLIMED
end
play MELANCHOLY
play BODYGUARD
play DEFEND_NECROBINDER
play STRIKE_NECROBINDER @0
reward_potion LUCKY_TONIC
reward_cards
card DREDGE
map 3 4
# F5 Sapphire Seed
event EAT
pick BODYGUARD
map 3 5
# F6 FUZZY_WURM_CRAWLER_WEAK, 6 turns
play DEFEND_NECROBINDER
play STRIKE_NECROBINDER @0
play STRIKE_NECROBINDER @0
end
play DREDGE
choose STRIKE_NECROBINDER
choose STRIKE_NECROBINDER
choose DEFEND_NECROBINDER
play UNLEASH @0
play STRIKE_NECROBINDER @0
end
play MELANCHOLY
play BODYGUARD
end
play BODYGUARD
play DEFEND_NECROBINDER
play STRIKE_NECROBINDER @0
end
play DREDGE
choose STRIKE_NECROBINDER
choose STRIKE_NECROBINDER
choose BODYGUARD
play BODYGUARD
play STRIKE_NECROBINDER @0
end
play BODYGUARD
play STRIKE_NECROBINDER @0
play UNLEASH @0
reward_cards
skip_card
map 4 6
# F7 CUBEX_CONSTRUCT_NORMAL, 3 turns
play REAP @0
end
play DREDGE
choose REAP
choose DEFEND_NECROBINDER
choose UNLEASH
play DEFEND_NECROBINDER
play UNLEASH @0
end
potion EXPLOSIVE_AMPOULE
play REAP @0
reward_cards
skip_card
map 3 7
# F8 rest site: smith
rest SMITH
pick MELANCHOLY
map 3 8
# F9 PHROG_PARASITE_ELITE, 9 turns, lost
play STRIKE_NECROBINDER @0
play DEFEND_NECROBINDER
end
play REAP @0
end
play BODYGUARD
play STRIKE_NECROBINDER @0
play UNLEASH @0
end
play MELANCHOLY
play DEFEND_NECROBINDER
end
play UNLEASH @0
play STRIKE_NECROBINDER @0
play DEFEND_NECROBINDER
end
play REAP @1
end
play BODYGUARD
play STRIKE_NECROBINDER @0
play STRIKE_NECROBINDER @0
end
play REAP @0
end
play STRIKE_NECROBINDER @0
potion LUCKY_TONIC
play STRIKE_NECROBINDER @0
end
";

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("hwe17_phrog_cf: {msg}");
    std::process::exit(2)
}

fn usage() -> ! {
    die(
        "usage: hwe17_phrog_cf --infer aoti:DIR[:GPU[,GPU..]|:cpu] | remote:SOCKET | dummy \
         [--calib necrobinder.calib] [--run-file 1797436467.run] [--out /tmp/hwe17_cf_out.json] \
         [--replay log|greedy] [--force-log SCRIPT.json] [--replay-overrides OVERRIDES.json] \
         [--passes abc | --replay-only | --self-test] \
         [--combat-k 512] [--post-k 512] [--full-k 256] [--ablate-k COMBAT_K] [--post-bases 64] \
         [--top-jumps 8] [--top-turn-jumps 6] [--hp-grid 1,5,10,...,56] \
         [--concurrent N] [--cf-seed 20261216] [--obs-format 28] [--tactical-calc 2] \
         [--max-steps 6000] [--cache-frames 4000000]",
    )
}

#[derive(Clone, PartialEq, Eq)]
enum Replay {
    Log,
    Greedy,
}

struct Args {
    infer: String,
    calib: Option<PathBuf>,
    run_file: Option<PathBuf>,
    out: PathBuf,
    replay: Replay,
    force_log: Option<PathBuf>,
    overrides: Option<PathBuf>,
    passes: String,
    replay_only: bool,
    self_test: bool,
    combat_k: usize,
    post_k: usize,
    full_k: usize,
    ablate_k: Option<usize>,
    post_bases: usize,
    top_jumps: usize,
    top_turn_jumps: usize,
    hp_grid: Vec<i32>,
    concurrent: usize,
    cf_seed: u64,
    obs_format: i32,
    tactical: u32,
    max_steps: usize,
    cache_frames: usize,
}

fn parse_args() -> Args {
    let mut a = Args {
        infer: String::new(),
        calib: None,
        run_file: None,
        out: PathBuf::from("/tmp/hwe17_cf_out.json"),
        replay: Replay::Log,
        force_log: None,
        overrides: None,
        passes: "abc".into(),
        replay_only: false,
        self_test: false,
        combat_k: 512,
        post_k: 512,
        full_k: 256,
        ablate_k: None,
        post_bases: 64,
        top_jumps: 8,
        top_turn_jumps: 6,
        hp_grid: vec![1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 56],
        concurrent: 0,
        cf_seed: 20_261_216,
        obs_format: 28,
        tactical: 2,
        max_steps: 6000,
        cache_frames: 4_000_000,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        match v[i].as_str() {
            "--replay-only" => {
                a.replay_only = true;
                i += 1;
                continue;
            }
            "--self-test" => {
                a.self_test = true;
                i += 1;
                continue;
            }
            _ => {}
        }
        let x = v.get(i + 1).cloned().unwrap_or_else(|| usage());
        fn num<T: std::str::FromStr>(s: &str) -> T {
            s.parse().unwrap_or_else(|_| usage())
        }
        match v[i].as_str() {
            "--infer" => a.infer = x,
            "--calib" => a.calib = Some(x.into()),
            "--run-file" => a.run_file = Some(x.into()),
            "--out" => a.out = x.into(),
            "--replay" => {
                a.replay = match x.as_str() {
                    "log" => Replay::Log,
                    "greedy" => Replay::Greedy,
                    _ => usage(),
                }
            }
            "--force-log" => a.force_log = Some(x.into()),
            "--replay-overrides" => a.overrides = Some(x.into()),
            "--passes" => a.passes = x.to_lowercase(),
            "--combat-k" => a.combat_k = num(&x),
            "--post-k" => a.post_k = num(&x),
            "--full-k" => a.full_k = num(&x),
            "--ablate-k" => a.ablate_k = Some(num(&x)),
            "--post-bases" => a.post_bases = num(&x),
            "--top-jumps" => a.top_jumps = num(&x),
            "--top-turn-jumps" => a.top_turn_jumps = num(&x),
            "--hp-grid" => {
                a.hp_grid = x.split(',').map(|s| num(s.trim())).collect();
                a.hp_grid.sort_unstable();
                a.hp_grid.dedup();
            }
            "--concurrent" => a.concurrent = num(&x),
            "--cf-seed" => a.cf_seed = num(&x),
            "--obs-format" => a.obs_format = num(&x),
            "--tactical-calc" => a.tactical = num(&x),
            "--max-steps" => a.max_steps = num(&x),
            "--cache-frames" => a.cache_frames = num(&x),
            _ => usage(),
        }
        i += 2;
    }
    if a.infer.is_empty() || a.hp_grid.is_empty() {
        usage();
    }
    a
}

// ---------------------------------------------------------------- calibration

#[derive(Clone, Copy)]
struct Fit {
    intercept: f64,
    logit_p_run: f64,
    f: f64,
    f2: f64,
}

/// AIow's `Sts2Net.SurvCalib.CalibratePRun` (standard mode), operation for
/// operation: `f = floor / 50`, `logit` of `p` clipped to `[1e-6, 1 - 1e-6]`,
/// the sigmoid's argument clipped to `[-35, 35]`.
struct Calib {
    combat: Fit,
    ooc: Fit,
}

impl Calib {
    fn load(path: &Path) -> Result<Self, String> {
        let at = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        let doc: Value =
            serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| at(&e))?)
                .map_err(|e| at(&e))?;
        if doc["version"] != 1 {
            return Err(at(&"not a version 1 calibration file"));
        }
        let fit = |k: &str| -> Result<Fit, String> {
            let o = &doc["modes"]["standard"]["p_run"][k];
            let g = |n: &str| {
                o[n].as_f64()
                    .ok_or_else(|| at(&format!("modes.standard.p_run.{k}.{n} is missing")))
            };
            Ok(Fit {
                intercept: g("intercept")?,
                logit_p_run: g("logit_p_run")?,
                f: g("f")?,
                f2: g("f2")?,
            })
        };
        Ok(Self {
            combat: fit("combat")?,
            ooc: fit("ooc")?,
        })
    }

    fn p_run(&self, p: f64, combat: bool, floor: i32) -> f64 {
        let w = if combat { self.combat } else { self.ooc };
        let c = p.clamp(1e-6, 1.0 - 1e-6);
        let logit = (c / (1.0 - c)).ln();
        let f = f64::from(floor) / 50.0;
        let z: f64 = w.intercept + w.logit_p_run * logit + w.f * f + w.f2 * (f * f);
        1.0 / (1.0 + (-z.clamp(-35.0, 35.0)).exp())
    }
}

fn sigmoid(x: f32) -> f64 {
    1.0 / (1.0 + (-f64::from(x)).exp())
}

// ------------------------------------------------------------------ inference

/// One frame's answer.
#[derive(Debug, Default)]
struct Out {
    logits: Vec<f32>,
    value: f32,
    /// The survival head's 60 logits (AOTI exports with `--no-skip-aux`).
    surv: Option<Vec<f32>>,
    /// The v5 combat risk head's raw outputs (the same exports, if trained).
    aux_v5: Option<Vec<f32>>,
    /// The old combat head's win logit (`remote:` servers send it).
    aux_win_logit: Option<f32>,
}

impl Out {
    /// The first finite candidate within 1e-4 of the best logit, as
    /// `model::Output::argmax` and AIow's `PolicyValueNet.Greedy`.
    fn argmax(&self) -> Result<usize, String> {
        let best = self
            .logits
            .iter()
            .copied()
            .filter(|x| x.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        self.logits
            .iter()
            .position(|&x| x.is_finite() && f64::from(best) - f64::from(x) <= 1e-4)
            .ok_or_else(|| "no finite logit".into())
    }

    fn probs(&self) -> Vec<f64> {
        let m = self.logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f64> = self.logits.iter().map(|&x| f64::from(x - m).exp()).collect();
        let z: f64 = e.iter().sum();
        e.iter().map(|x| x / z).collect()
    }
}

struct AotiReq {
    enc: Encoded,
    tx: mpsc::SyncSender<Result<Out, String>>,
}

/// The queue the workers' frames wait in; one engine thread per device takes
/// whatever is there, up to the largest bucket, as its next batch.
struct AotiPool {
    q: Mutex<VecDeque<AotiReq>>,
    cv: Condvar,
    contract: Contract,
    max_frames: usize,
    batches: AtomicU64,
    frames: AtomicU64,
}

impl AotiPool {
    fn open(spec: &str, obs_format: i32, tactical: u32) -> Result<Arc<Self>, String> {
        let (dir, devs) = match spec.rsplit_once(':') {
            Some((d, "cpu")) if !d.is_empty() => (d, Some(vec![-1])),
            Some((d, list))
                if !d.is_empty()
                    && !list.is_empty()
                    && list.split(',').all(|x| x.parse::<i32>().is_ok()) =>
            {
                (d, Some(list.split(',').filter_map(|x| x.parse().ok()).collect()))
            }
            _ => (spec, None),
        };
        let dir = PathBuf::from(dir);
        let manifest = Manifest::load(&dir)?;
        let devices: Vec<i32> = devs.unwrap_or_else(|| vec![if manifest.cuda { 0 } else { -1 }]);
        if manifest.obs_format.stated && manifest.obs_format.ver != obs_format {
            return Err(format!(
                "the export reads observation format {}, --obs-format is {obs_format}",
                manifest.obs_format.ver
            ));
        }
        if manifest.tactical.ver != tactical {
            return Err(format!(
                "the export reads tactical block version {}, --tactical-calc is {tactical}",
                manifest.tactical.ver
            ));
        }
        for b in &manifest.buckets {
            if !b.outputs.iter().any(|t| t.name == "surv") {
                return Err(format!(
                    "{}: bucket {} has no `surv` output, so there is no win rate to verify: \
                     export again with `python -m sts2eval.export_aoti ... --no-skip-aux`",
                    dir.display(),
                    b.id
                ));
            }
        }
        let mut contract = manifest.contract;
        contract.obs_format = obs_format;
        let pool = Arc::new(Self {
            q: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
            contract,
            max_frames: manifest.max_frames(),
            batches: AtomicU64::new(0),
            frames: AtomicU64::new(0),
        });
        let lib = Lib::open(&dir)?;
        for dev in devices {
            let (ready_tx, ready_rx) = mpsc::channel();
            let (pool2, dir2, man2, lib2) = (Arc::clone(&pool), dir.clone(), manifest.clone(), Arc::clone(&lib));
            std::thread::Builder::new()
                .name(format!("aoti-{dev}"))
                .spawn(move || pool2.engine(&dir2, &man2, &lib2, dev, &ready_tx))
                .map_err(|e| e.to_string())?;
            ready_rx.recv().map_err(|e| e.to_string())??;
        }
        Ok(pool)
    }

    fn engine(
        &self,
        dir: &Path,
        manifest: &Manifest,
        lib: &Arc<Lib>,
        device: i32,
        ready: &mpsc::Sender<Result<(), String>>,
    ) {
        type Stage = (Package, Packer, Vec<Shape>, Vec<(Shape, Data)>);
        let mut stages: Vec<Option<Stage>> = manifest.buckets.iter().map(|_| None).collect();
        let load = |i: usize| -> Result<Stage, String> {
            let b = &manifest.buckets[i];
            let package = Package::load(lib, &dir.join(&b.file), device)?;
            let mut outputs = Vec::new();
            for t in &b.outputs {
                let n: usize = t.shape.iter().product();
                let data = match t.dtype {
                    Dtype::F32 => Data::F32(vec![0.0; n]),
                    Dtype::Bf16 => Data::Bf16(vec![0; n]),
                    d => return Err(format!("output {}: dtype {d:?}", t.name)),
                };
                outputs.push((Shape::of(t), data));
            }
            Ok((package, Packer::new(b), b.inputs.iter().map(Shape::of).collect(), outputs))
        };
        match load(0) {
            Ok(s) => {
                stages[0] = Some(s);
                let _ = ready.send(Ok(()));
            }
            Err(e) => {
                let _ = ready.send(Err(format!("aoti device {device}: {e}")));
                return;
            }
        }
        loop {
            let batch: Vec<AotiReq> = {
                let mut q = self.q.lock().expect("queue");
                while q.is_empty() {
                    q = self.cv.wait(q).expect("queue");
                }
                let n = q.len().min(self.max_frames);
                q.drain(..n).collect()
            };
            let run = std::panic::catch_unwind(AssertUnwindSafe(|| -> Result<Vec<Out>, String> {
                let frames: Vec<&Encoded> = batch.iter().map(|r| &r.enc).collect();
                let parts: Vec<_> = split(&manifest.buckets, &frames).collect::<Result<_, _>>()?;
                let mut out = Vec::with_capacity(frames.len());
                for (range, bi) in parts {
                    if stages[bi].is_none() {
                        stages[bi] = Some(load(bi)?);
                    }
                    let (package, packer, shapes, outputs) = stages[bi].as_mut().expect("loaded");
                    let part = &frames[range];
                    packer.pack(part);
                    package.run(
                        shapes.iter().zip(packer.inputs.iter_mut().map(|t| &mut t.data)),
                        outputs.iter_mut().map(|(s, d)| (&*s, d)),
                    )?;
                    let b = &manifest.buckets[bi];
                    let read = |k: usize, at: usize| -> f32 {
                        match &outputs[k].1 {
                            Data::F32(v) => v[at],
                            Data::Bf16(v) => f32::from_bits(u32::from(v[at]) << 16),
                            _ => f32::NAN,
                        }
                    };
                    let find = |name: &str| b.outputs.iter().position(|t| t.name == name);
                    let (lg, vp) = (find("logits").expect("logits"), find("v_pub").expect("v_pub"));
                    let (sv, ax) = (find("surv"), find("aux_v5"));
                    let row = |k: usize, i: usize| -> Vec<f32> {
                        let w: usize = b.outputs[k].shape[1..].iter().product();
                        (0..w).map(|j| read(k, i * w + j)).collect()
                    };
                    for (i, e) in part.iter().enumerate() {
                        let mut logits = vec![f32::NEG_INFINITY; e.candidates()];
                        let width = b.outputs[lg].shape[1];
                        for (rank, &slot) in e.scored().iter().enumerate() {
                            let col = if e.candidates() > b.dims.cands { rank } else { slot as usize };
                            logits[slot as usize] = read(lg, i * width + col);
                        }
                        let value = read(vp, i);
                        if !value.is_finite() || !e.scored().iter().all(|&s| logits[s as usize].is_finite()) {
                            return Err(format!("not a number: value {value}, logits {logits:?}"));
                        }
                        out.push(Out {
                            logits,
                            value,
                            surv: sv.map(|k| row(k, i)),
                            aux_v5: ax.map(|k| row(k, i)),
                            aux_win_logit: None,
                        });
                    }
                }
                Ok(out)
            }))
            .unwrap_or_else(|_| Err("panicked".into()));
            match run {
                Ok(outs) => {
                    self.batches.fetch_add(1, Ordering::Relaxed);
                    self.frames.fetch_add(outs.len() as u64, Ordering::Relaxed);
                    for (r, o) in batch.into_iter().zip(outs) {
                        let _ = r.tx.send(Ok(o));
                    }
                }
                Err(e) => {
                    for r in batch {
                        let _ = r.tx.send(Err(format!("aoti device {device}: {e}")));
                    }
                }
            }
        }
    }

    fn eval(&self, f: &Frame) -> Result<Out, String> {
        let mut enc = Encoded::default();
        enc.encode(f, &self.contract)?;
        let (tx, rx) = mpsc::sync_channel(1);
        self.q.lock().expect("queue").push_back(AotiReq { enc, tx });
        self.cv.notify_one();
        rx.recv().map_err(|e| e.to_string())?
    }
}

/// Answers by frame. The rollouts of neighbouring decisions share most of
/// their frames (common random numbers), and a frame answered once is answered
/// the same way again whatever batch it would have been in.
struct Cache {
    shards: Vec<Mutex<HashMap<(u64, u64), Arc<Out>>>>,
    cap: usize,
    hits: AtomicU64,
    misses: AtomicU64,
}

fn frame_key(f: &Frame) -> (u64, u64) {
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
        for x in f.xg.iter().chain(&f.xc) {
            x.to_bits().hash(&mut h);
        }
        h.finish()
    };
    (h(0x5EED_0001), h(0x5EED_0002))
}

enum Backend {
    Aoti(Arc<AotiPool>),
    Remote,
    Dummy,
}

/// One worker's way to the model.
struct Evaluator {
    backend: Arc<Backend>,
    remote: Option<Model>,
    cache: Arc<Cache>,
}

impl Evaluator {
    fn eval(&self, f: &Frame, n: usize) -> Result<Arc<Out>, String> {
        let key = frame_key(f);
        let shard = &self.cache.shards[(key.0 as usize) % self.cache.shards.len()];
        if let Some(o) = shard.lock().expect("cache").get(&key) {
            self.cache.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(Arc::clone(o));
        }
        self.cache.misses.fetch_add(1, Ordering::Relaxed);
        let out = match &*self.backend {
            Backend::Aoti(p) => p.eval(f)?,
            Backend::Remote => {
                let o = self.remote.as_ref().expect("a remote model").eval(f)?;
                Out {
                    logits: o.logits,
                    value: o.value,
                    surv: None,
                    aux_v5: None,
                    aux_win_logit: Some(o.aux[0]),
                }
            }
            Backend::Dummy => Out {
                logits: (0..n)
                    // Noise over a lean towards the first candidates (card
                    // plays come before "end"), so that some fights are won.
                    .map(|i| 2.5 * (splitmix64(key.0 ^ i as u64) >> 40) as f32 / (1u64 << 24) as f32 - i as f32)
                    .collect(),
                value: (key.1 >> 40) as f32 / (1u64 << 24) as f32,
                ..Out::default()
            },
        };
        if out.logits.len() != n {
            return Err(format!(
                "{} logits for {n} choices (frame: {} candidates, header {:?})",
                out.logits.len(),
                f.num_cands(),
                f.header
            ));
        }
        let out = Arc::new(out);
        let mut s = shard.lock().expect("cache");
        if s.len() >= self.cache.cap {
            s.clear();
        }
        // The first answer stands, should two workers have asked at once.
        Ok(Arc::clone(s.entry(key).or_insert(out)))
    }
}

// -------------------------------------------------------------- reseeding

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cf {
    /// Everything hidden is redrawn: the unknown draw order, every combat
    /// stream, every run stream, the master seed, unseen rooms, relic bags.
    AllRng,
    /// Only the unknown draw order and the `shuffle` stream (reshuffles).
    DrawOnly,
    /// Only the `monster_ai` stream.
    IntentOnly,
}

/// Redraw the hidden future of a run standing on a player decision of a fight.
///
/// Nothing the player sees changes, the enemies' announced intents included
/// (they are stored on the creatures; the streams only decide later rolls).
/// The result is a function of the public state and `seed`: the unknown part
/// of the draw pile is sorted by what the cards are before it is shuffled.
///
/// `DrawOnly` and `IntentOnly` take their parts from the `AllRng` world of the
/// same seed, so the three modes are coupled: `DrawOnly` has `AllRng`'s draw
/// order and `IntentOnly` has its `monster_ai` stream.
fn reseed_counterfactual(rm: &mut RunManager, cf_seed: u64, mode: Cf) {
    let s = splitmix64(cf_seed ^ 0x4857_4531_3743_4600);
    let redraw = |rm: &mut RunManager| {
        if let Some(c) = rm.combat.as_mut().filter(|c| !c.is_over) {
            sts2_core::blindfold::blindfold_root_by_state(c, s);
        }
        // After the fight's own redraw: this replaces the fight's copy of the
        // run streams (the live one) along with the run's.
        rm.redeal_hidden_future(s);
    };
    if mode == Cf::AllRng {
        redraw(rm);
        return;
    }
    let mut all = rm.clone();
    redraw(&mut all);
    let from = all.combat.expect("a fight");
    let c = rm.combat.as_mut().expect("a fight");
    if mode == Cf::DrawOnly {
        c.player.draw = from.player.draw;
        c.run_rng.shuffle = from.run_rng.shuffle;
    } else {
        c.run_rng.monster_ai = from.run_rng.monster_ai;
    }
}

// ------------------------------------------------------- reading a position

fn card_name(c: &CombatState, uid: CardUid) -> String {
    card_by_uid(&c.cards, uid).map_or_else(
        || "?".into(),
        |k| {
            let up = if k.upgraded { "+" } else { "" };
            format!("{}{up}", k.card_id.to_python_name())
        },
    )
}

fn creature<'a>(c: &'a CombatState, id: u32) -> Option<&'a sts2_core::Creature> {
    c.creatures.iter().find(|x| x.id.get() == id)
}

fn powers_of(c: &CombatState, uids: &[impl std::fmt::Debug + Copy]) -> Vec<String> {
    // Power uids index the store by id.
    uids.iter()
        .filter_map(|u| {
            let digits: String = format!("{u:?}").chars().filter(char::is_ascii_digit).collect();
            let id = std::num::NonZeroU32::new(digits.parse().ok()?)?;
            let p = c.powers.get_by_id(id)?;
            Some(format!("{:?}:{}", p.kind, p.amount))
        })
        .collect()
}

fn player_view(c: &CombatState) -> (i32, i32, i32, Vec<String>) {
    match c.player.creature_uid.and_then(|u| creature(c, u.0.get())) {
        Some(p) => (p.current_hp, p.max_hp, p.block, powers_of(c, &p.powers)),
        None => (
            c.player.current_hp,
            c.player.max_hp,
            c.player.block,
            powers_of(c, &c.player.powers),
        ),
    }
}

fn enemies_view(c: &CombatState) -> Vec<Value> {
    c.enemy_uids
        .iter()
        .filter_map(|u| creature(c, u.0.get()))
        .map(|e| {
            json!({"id": e.monster_id.0.to_string(), "uid": e.id.get(), "hp": e.current_hp,
                   "max_hp": e.max_hp, "block": e.block,
                   "intent": e.intent.as_ref().map(|i| format!("{i:?}")),
                   "powers": powers_of(c, &e.powers)})
        })
        .collect()
}

fn osty_view(c: &CombatState) -> Value {
    match c.player.pet_uid.and_then(|u| creature(c, u.0.get())) {
        Some(o) => json!({"hp": o.current_hp, "max_hp": o.max_hp, "powers": powers_of(c, &o.powers)}),
        None => Value::Null,
    }
}

fn pile(c: &CombatState, uids: &[CardUid]) -> Vec<String> {
    uids.iter().map(|&u| card_name(c, u)).collect()
}

fn potion_names(p: &[PotionKind]) -> Vec<String> {
    p.iter().map(|k| format!("{k:?}")).collect()
}

/// A candidate, as the script names it.
fn describe(rm: &RunManager, host: &Host, f: &HostFrame, i: usize) -> String {
    let act = host.actions().get(i).copied();
    let key = || act.map_or(Value::Null, |a| candidate_key(rm, &a));
    let base = |id: &str| id.rsplit('.').next().unwrap_or(id).to_string();
    match &f.choices[i] {
        RunChoice::Map { row, col } => return format!("map {col} {row}"),
        RunChoice::Event { key, .. } => {
            let k = key.trim_end_matches(".title");
            return format!("event {}", base(k));
        }
        RunChoice::RewardPotion(k) => return format!("reward_potion {}", k.python_name()),
        RunChoice::RewardRelic { relic, .. } => {
            return format!("reward_relic {}", relic.to_python_name())
        }
        RunChoice::RewardCards(_) => return "reward_cards".into(),
        RunChoice::RewardLeave => return "reward_leave".into(),
        RunChoice::CardSkip => return "skip_card".into(),
        RunChoice::DeckConfirm => return "deck_confirm".into(),
        // No relic of this run adds a rest option: the list is heal, smith.
        RunChoice::Rest(0) => return "rest HEAL".into(),
        RunChoice::Rest(1) => return "rest SMITH".into(),
        _ => {}
    }
    if let (RunChoice::Combat(Choice::Core(_)), Some(c)) = (&f.choices[i], rm.combat.as_ref()) {
        let target = |t: Option<u32>| -> String {
            let Some(t) = t else { return String::new() };
            let mut k = 0;
            for (idx, u) in c.enemy_uids.iter().enumerate() {
                let alive = creature(c, u.0.get()).is_some_and(|e| e.current_hp > 0);
                if idx == t as usize {
                    return format!(" @{k}");
                }
                k += usize::from(alive);
            }
            format!(" @?{t}")
        };
        match act {
            Some(RunAction::PlayCard { hand_idx, target: t }) => {
                let name = c
                    .player
                    .hand
                    .get(hand_idx)
                    .and_then(|&u| card_by_uid(&c.cards, u))
                    .map_or("?", |k| k.card_id.to_python_name());
                return format!("play {name}{}", target(t));
            }
            Some(RunAction::EndTurn) => return "end".into(),
            Some(RunAction::DrinkPotion { potion_slot, .. }) => {
                let name = c.player.potions.get(potion_slot).map_or("?", |k| k.python_name());
                return format!("potion {name}");
            }
            _ => {}
        }
    }
    let k = key();
    if let Some(name) = k["choose"][0].as_str() {
        return format!("choose {name}");
    }
    if k == json!("confirm") {
        return "confirm".into();
    }
    if let Some(name) = k["buy_card"][0].as_str() {
        return format!("buy_card {name}");
    }
    if let Some(name) = k["buy_potion"].as_str() {
        return format!("buy_potion {name}");
    }
    if let Some(name) = k["buy_relic"].as_str() {
        return format!("buy_relic {name}");
    }
    for field in ["deck_gone", "deck_new"] {
        if let Some(name) = k[field][0].as_str() {
            return format!("pick {name}");
        }
    }
    match act {
        Some(RunAction::PickCardReward { idx: Some(j) }) => {
            let mut probe = rm.clone();
            let before = probe.run_state.master_deck.len();
            let _ = probe.take_action(RunAction::PickCardReward { idx: Some(j) });
            if let Some(c) = probe.run_state.master_deck.get(before) {
                return format!("card {}", c.card_id.to_python_name());
            }
        }
        Some(RunAction::LeaveShop) => return "leave_shop".into(),
        _ => {}
    }
    format!("other {:?} {act:?} {k}", f.choices[i])
}

// --------------------------------------------------------------- the replay

fn run_config() -> RunConfig {
    RunConfig {
        seed: SEED.into(),
        ascension: 10,
        stall_turns: 20,
        loop_cut: true,
        route_summary: true,
    }
}

fn new_run(args: &Args) -> (Host, RunManager) {
    let mut carry = ObsState::default();
    carry.set_format(args.obs_format);
    carry.set_tactical(args.tactical);
    Host::new_run_as(carry, &run_config(), GameMode::Standard, CharacterId::Necrobinder)
        .unwrap_or_else(|e| die(format!("new run: {e}")))
}

fn load_script(args: &Args) -> Vec<String> {
    let mut lines: Vec<String> = match &args.force_log {
        Some(p) => {
            let text = std::fs::read_to_string(p).unwrap_or_else(|e| die(format!("{}: {e}", p.display())));
            serde_json::from_str(&text).unwrap_or_else(|e| die(format!("{}: {e}", p.display())))
        }
        None => DEFAULT_SCRIPT
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(str::to_string)
            .collect(),
    };
    if let Some(p) = &args.overrides {
        // {"<line number>": "replacement" | ["several", "lines"] | null}
        let text = std::fs::read_to_string(p).unwrap_or_else(|e| die(format!("{}: {e}", p.display())));
        let map: BTreeMap<String, Value> =
            serde_json::from_str(&text).unwrap_or_else(|e| die(format!("{}: {e}", p.display())));
        let mut by: BTreeMap<usize, Value> = BTreeMap::new();
        for (k, v) in map {
            by.insert(k.parse().unwrap_or_else(|_| die(format!("override key {k}"))), v);
        }
        for (k, v) in by.into_iter().rev() {
            if k >= lines.len() {
                die(format!("override {k} of a {}-line script", lines.len()));
            }
            let new: Vec<String> = match v {
                Value::Null => Vec::new(),
                Value::String(s) => vec![s],
                v => serde_json::from_value(v).unwrap_or_else(|e| die(format!("override {k}: {e}"))),
            };
            lines.splice(k..=k, new);
        }
    }
    lines
}

fn copy_frame(f: &Frame) -> Frame {
    Frame {
        header: f.header,
        ti: f.ti.clone(),
        tf: f.tf.clone(),
        tp: f.tp.clone(),
        ci: f.ci.clone(),
        cf: f.cf.clone(),
        f: f.f,
        p: f.p,
        tok_base: f.tok_base,
        cand_base: f.cand_base,
        xg: f.xg.clone(),
        xc: f.xc.clone(),
    }
}

/// The run as it stood at a decision of the fight, after the host observed it.
struct Snap {
    host: Host,
    rm: RunManager,
    frame: Frame,
    n: usize,
}

struct Decision {
    info: Value,
    /// The candidate that was played.
    act: usize,
    label: String,
    turn: u16,
    p_hat: Option<f64>,
    value: f64,
}

struct Trace {
    snaps: Vec<Mutex<Snap>>,
    decisions: Vec<Decision>,
    replay: Value,
    terminal: Value,
}

/// The floor as the game counts it (`RunState.TotalFloor`; Neow is 1). The
/// engine's `total_floor` leaves out each act's first room.
fn floor_of(rm: &RunManager) -> i32 {
    rm.run_state.total_floor + i32::from(rm.run_state.act_index)
}

fn in_fight(rm: &RunManager) -> bool {
    rm.phase() == Phase::Combat && rm.combat.as_ref().is_some_and(|c| !c.is_over)
}

fn head_json(o: &Out, f: &Frame, calib: Option<&Calib>) -> (Value, Option<f64>) {
    let (combat, floor) = (f.header[11] != 0, f.header[7]);
    let raw = o.surv.as_ref().map(|s| sigmoid(s[3]));
    let cal = raw.map(|p| calib.map_or(p, |c| c.p_run(p, combat, floor)));
    (
        json!({"p_run_raw": raw, "p_run_calib": cal, "v_scalar": o.value,
               "aux_win": o.aux_win_logit.map(sigmoid), "aux_v5": o.aux_v5,
               "surv_logits": o.surv, "header_floor": floor, "header_in_combat": combat}),
        cal,
    )
}

fn replay_and_trace(args: &Args, ev: &Evaluator, calib: Option<&Calib>) -> Trace {
    let script = load_script(args);
    let history: Value = match &args.run_file {
        Some(p) => serde_json::from_str(
            &std::fs::read_to_string(p).unwrap_or_else(|e| die(format!("{}: {e}", p.display()))),
        )
        .unwrap_or_else(|e| die(format!("{}: {e}", p.display()))),
        None => Value::Null,
    };
    let (mut host, mut rm) = new_run(args);
    let mut stepped = false;
    let mut p = 0usize;
    let mut steps = 0usize;
    let mut forced: Vec<Value> = Vec::new();
    let mut agree = 0usize;
    let mut scored = 0usize;
    let mut floors: Vec<Value> = Vec::new();
    let mut mismatches: Vec<String> = Vec::new();
    let mut fight_rounds: BTreeMap<i32, (String, u16)> = BTreeMap::new();
    let mut checked_floor = 0i32;
    let mut snaps = Vec::new();
    let mut decisions: Vec<Decision> = Vec::new();
    let mut terminal = Value::Null;
    loop {
        let f = host
            .observe(&mut rm, stepped)
            .unwrap_or_else(|e| die(format!("replay: observe at step {steps}: {e}")));
        let floor = floor_of(&rm);
        if in_fight(&rm) {
            let c = rm.combat.as_ref().expect("fight");
            let enc = sts2_wire::emit::run_manager::combat_encounter_id(&rm)
                .unwrap_or("?")
                .to_string();
            fight_rounds.insert(floor, (enc, c.round));
        }
        let over = f.choices.is_empty() || f.frame.header[4] != 0;
        let fight_done = !decisions.is_empty() && (over || !in_fight(&rm));
        let labels: Vec<String> = if over {
            Vec::new()
        } else {
            (0..f.choices.len()).map(|i| describe(&rm, &host, &f, i)).collect()
        };
        // A floor is finished when the next map node is on offer (or the run is over).
        let floor_done = over || labels.iter().any(|l| l.starts_with("map "));
        if floor_done && floor > checked_floor && floor >= 1 {
            checked_floor = floor;
            let rs = &rm.run_state;
            let hist = &history["map_point_history"][0][(floor - 1) as usize];
            let st = &hist["player_stats"][0];
            let fight = fight_rounds.get(&floor);
            let row = json!({"floor": floor, "hp": rs.current_hp.max(0), "max_hp": rs.max_hp, "gold": rs.gold,
                "deck": rs.master_deck.iter().map(|c| format!("{}{}", c.card_id.to_python_name(), if c.upgraded {"+"} else {""})).collect::<Vec<_>>(),
                "relics": rs.relics.iter().map(|r| r.to_python_name().to_string()).collect::<Vec<_>>(),
                "potions": potion_names(&rs.potions),
                "encounter": fight.map(|x| x.0.clone()), "turns": fight.map(|x| x.1)});
            if !history.is_null() {
                let mut check = |what: &str, got: Value, want: &Value| {
                    if !want.is_null() && got != *want {
                        mismatches.push(format!("floor {floor} {what}: replay {got}, history {want}"));
                    }
                };
                check("hp", json!(rs.current_hp.max(0)), &st["current_hp"]);
                check("max_hp", json!(rs.max_hp), &st["max_hp"]);
                check("gold", json!(rs.gold), &st["current_gold"]);
                if let Some((enc, round)) = fight {
                    let want = hist["rooms"][0]["model_id"]
                        .as_str()
                        .map(|s| s.trim_start_matches("ENCOUNTER.").to_string());
                    check("encounter", json!(enc.trim_start_matches("ENCOUNTER.")), &json!(want));
                    check("turns", json!(round), &hist["rooms"][0]["turns_taken"]);
                }
            }
            eprintln!(
                "  F{floor}: hp {}/{} gold {} potions {:?} deck {} {}",
                rs.current_hp.max(0),
                rs.max_hp,
                rs.gold,
                potion_names(&rs.potions),
                rs.master_deck.len(),
                fight.map_or(String::new(), |x| format!("{} {}T", x.0, x.1)),
            );
            floors.push(row);
        }
        if fight_done || over {
            if !decisions.is_empty() {
                let won = rm.run_state.current_hp > 0 && f.frame.header[4] == 0;
                terminal = json!({"win": won, "hp_end": rm.run_state.current_hp.max(0),
                                  "script_lines_used": p, "script_lines": script.len()});
            }
            break;
        }
        // A selection with one possible answer is resolved by the engine
        // without a screen; the game still logs it as a choice.
        while script.get(p).is_some_and(|l| l.starts_with("choose ") || l.starts_with("pick "))
            && !labels.iter().any(|l| l.starts_with("choose ") || l.starts_with("pick "))
        {
            eprintln!("  line {p} floor {floor}: `{}` was resolved by the engine (no screen)", script[p]);
            p += 1;
        }
        let n = f.choices.len();
        // AIow shows a win rate at a forced move too.
        let out = if n > 1 || (in_fight(&rm) && floor == FIGHT_FLOOR) {
            Some(ev.eval(&f.frame, n).unwrap_or_else(|e| die(format!("replay: model: {e}"))))
        } else {
            None
        };
        let greedy = out.as_ref().map_or(0, |o| o.argmax().unwrap_or_else(|e| die(e)));
        let act = if args.replay == Replay::Greedy {
            if p < script.len() && labels.iter().any(|l| *l == script[p]) {
                if labels[greedy] != script[p] {
                    forced.push(json!({"line": p, "floor": floor, "history": script[p], "greedy": labels[greedy], "followed": "greedy"}));
                    eprintln!("  DIVERGED (greedy replay) line {p} floor {floor}: history `{}`, greedy `{}`", script[p], labels[greedy]);
                }
                p += 1;
            }
            greedy
        } else if let Some(i) = script.get(p).and_then(|want| labels.iter().position(|l| l == want)) {
            if n > 1 {
                scored += 1;
                if labels[greedy] == script[p] {
                    agree += 1;
                } else {
                    let pr = out.as_ref().expect("scored").probs();
                    eprintln!(
                        "  DIVERGED line {p} floor {floor}: history `{}` (p {:.3}), greedy `{}` (p {:.3}); following history",
                        script[p], pr[i], labels[greedy], pr[greedy]
                    );
                    forced.push(json!({"line": p, "floor": floor, "history": script[p], "p_history": pr[i],
                                       "greedy": labels[greedy], "p_greedy": pr[greedy], "followed": "history"}));
                }
            }
            p += 1;
            i
        } else if n == 1 {
            0
        } else if let Some(i) = labels
            .iter()
            .position(|l| matches!(l.as_str(), "reward_leave" | "leave_shop" | "deck_confirm" | "confirm"))
        {
            i
        } else {
            die(format!(
                "replay: floor {floor}, step {steps}, script line {p} `{}` is not on offer.\ncandidates: {labels:#?}",
                script.get(p).map_or("<end of script>", String::as_str)
            ))
        };
        if in_fight(&rm) && floor == FIGHT_FLOOR {
            let c = rm.combat.as_ref().expect("fight");
            let t = decisions.len();
            let (hp, max_hp, block, powers) = player_view(c);
            let (head, p_hat) = out.as_ref().map_or((Value::Null, None), |o| head_json(o, &f.frame, calib));
            let top3: Vec<Value> = out.as_ref().map_or(Vec::new(), |o| {
                let pr = o.probs();
                let mut order: Vec<usize> = (0..n).filter(|&j| o.logits[j].is_finite()).collect();
                order.sort_by(|&x, &y| pr[y].total_cmp(&pr[x]));
                order.iter().take(3).map(|&j| json!([labels[j], pr[j]])).collect()
            });
            let infection = |u: &[CardUid]| pile(c, u).iter().filter(|x| x.starts_with("INFECTION")).count();
            let info = json!({
                "t": t, "turn": c.round, "player_hp": hp, "player_max_hp": max_hp, "player_block": block,
                "player_powers": powers, "energy": c.player.energy, "osty_hp": osty_view(c)["hp"], "osty": osty_view(c),
                "potions": potion_names(&c.player.potions), "enemies": enemies_view(c),
                "hand": pile(c, &c.player.hand),
                "draw_pile_len": c.player.draw.len(), "discard_pile_len": c.player.discard.len(),
                "exhaust_pile_len": c.player.exhaust.len(),
                "infection_in_hand": infection(&c.player.hand), "infection_in_draw": infection(&c.player.draw),
                "infection_in_discard": infection(&c.player.discard),
                "action_str": labels[act], "greedy_action": labels[greedy], "is_greedy": labels[act] == labels[greedy],
                "n_candidates": n, "top3": top3, "head": head,
            });
            decisions.push(Decision {
                info,
                act,
                label: labels[act].clone(),
                turn: c.round,
                p_hat,
                value: out.as_ref().map_or(f64::NAN, |o| f64::from(o.value)),
            });
            snaps.push(Mutex::new(Snap {
                host: host.clone(),
                rm: rm.clone(),
                frame: copy_frame(&f.frame),
                n,
            }));
        }
        host.step(&mut rm, act)
            .unwrap_or_else(|e| die(format!("replay: step {steps} `{}`: {e}", labels[act])));
        stepped = true;
        steps += 1;
        if steps > 5000 {
            die("replay: no end after 5000 steps");
        }
    }
    if decisions.is_empty() {
        die(format!("replay: the run never reached a fight on floor {FIGHT_FLOOR}"));
    }
    classify_transitions(&snaps, &mut decisions);
    if let Some(deck) = history["players"][0]["deck"].as_array() {
        let norm = |s: String| s;
        let mut want: Vec<String> = deck
            .iter()
            .map(|c| {
                let up = if c["current_upgrade_level"].as_i64().unwrap_or(0) > 0 { "+" } else { "" };
                norm(format!("{}{up}", c["id"].as_str().unwrap_or("?").trim_start_matches("CARD.")))
            })
            .collect();
        let mut got: Vec<String> = rm
            .run_state
            .master_deck
            .iter()
            .map(|c| format!("{}{}", c.card_id.to_python_name(), if c.upgraded { "+" } else { "" }))
            .collect();
        want.sort();
        got.sort();
        if want != got {
            mismatches.push(format!("final deck: replay {got:?}, history {want:?}"));
        }
    }
    if args.replay == Replay::Log && p != script.len() {
        mismatches.push(format!("the fight ended at script line {p} of {}", script.len()));
    }
    for m in &mismatches {
        eprintln!("  PARITY MISMATCH: {m}");
    }
    eprintln!(
        "replay: {} fight decisions, {} floors checked, {} mismatches with the .run history; \
         policy agreed with the history on {agree}/{scored} choices",
        decisions.len(),
        floors.len(),
        mismatches.len()
    );
    Trace {
        snaps,
        decisions,
        replay: json!({"mode": if args.replay == Replay::Log { "log" } else { "greedy" },
                       "floors": floors, "mismatches": mismatches, "divergences": forced,
                       "policy_agreement": [agree, scored], "script": script}),
        terminal,
    }
}

/// `t -> t+1`: the end of a turn, a step that drew cards or consumed a combat
/// stream, or neither. Read off the engine by replaying the step on a copy.
fn classify_transitions(snaps: &[Mutex<Snap>], decisions: &mut [Decision]) {
    for (snap, d) in snaps.iter().zip(decisions.iter_mut()) {
        let s = snap.lock().expect("snap");
        let (mut host, mut rm) = (s.host.clone(), s.rm.clone());
        let before = rm.combat.clone().expect("fight");
        host.step(&mut rm, d.act).unwrap_or_else(|e| die(format!("classify: {e}")));
        host.observe(&mut rm, true).unwrap_or_else(|e| die(format!("classify: {e}")));
        let after = rm.combat.as_ref().expect("the fight object");
        let (b, a) = (
            before.run_rng.combat_counter_fingerprint(),
            after.run_rng.combat_counter_fingerprint(),
        );
        const NAMES: [&str; 9] = [
            "shuffle", "monster_ai", "combat_targets", "combat_card_selection", "combat_energy_costs",
            "combat_orbs", "combat_card_generation", "combat_potion_generation", "niche",
        ];
        let mut consumed: Vec<String> = NAMES
            .iter()
            .zip(b.iter().zip(&a))
            .filter(|(_, (x, y))| x != y)
            .map(|(n, (x, y))| format!("{n}+{}", i64::from(*y) - i64::from(*x)))
            .collect();
        if before.rng.counter() != after.rng.counter() {
            consumed.push(format!("legacy+{}", i64::from(after.rng.counter()) - i64::from(before.rng.counter())));
        }
        let drawn = i64::from(after.cards_drawn) - i64::from(before.cards_drawn);
        let kind = if d.label == "end" {
            "TURN_BOUNDARY"
        } else if drawn > 0 || !consumed.is_empty() {
            "WITHIN_TURN_RNG"
        } else {
            "DET_ACTION"
        };
        d.info["transition_type"] = json!(kind);
        d.info["cards_drawn"] = json!(drawn);
        d.info["rng_consumed"] = json!(consumed);
    }
}

// ----------------------------------------------------- self-test (invariance)

/// Everything the player can see of a position, read from the engine.
fn public_engine_view(rm: &RunManager) -> Value {
    let c = rm.combat.as_ref().expect("fight");
    let sorted = |u: &[CardUid]| {
        let mut v: Vec<u32> = u.iter().map(|x| x.get()).collect();
        v.sort_unstable();
        v
    };
    let rs = &rm.run_state;
    json!({
        "round": c.round, "energy": c.player.energy, "stars": c.player.stars, "player": format!("{:?}", player_view(c)),
        "osty": osty_view(c), "enemies": enemies_view(c),
        "hand": c.player.hand.iter().map(|x| x.get()).collect::<Vec<_>>(),
        "draw_set": sorted(&c.player.draw), "discard": sorted(&c.player.discard), "exhaust": sorted(&c.player.exhaust),
        "cards": format!("{:?}", &c.cards[..]), "creatures": c.creatures.iter().map(|x| format!("{x:?}")).collect::<Vec<_>>(),
        "powers": format!("{:?}", c.powers.as_slice()),
        "combat_potions": potion_names(&c.player.potions), "potions": potion_names(&rs.potions),
        "relics": format!("{:?}", rs.relics), "gold": rs.gold, "hp": rs.current_hp, "max_hp": rs.max_hp,
        "deck": format!("{:?}", rs.master_deck), "floor": rs.total_floor,
    })
}

/// What the model reads of a frame, with the token records in a canonical
/// order (the privileged features and records left out).
fn public_frame_view(f: &Frame) -> (Vec<i32>, Vec<Vec<i64>>, usize, Vec<u32>) {
    let n = f.ti.len() / obs::TOK_INTS;
    let mut rows = Vec::new();
    for i in f.tok_base..n {
        let ints = &f.ti[i * obs::TOK_INTS..(i + 1) * obs::TOK_INTS];
        if ints[0] == obs::Tok::FutureContent as i32 || ints[0] == 20 {
            continue;
        }
        let mut row: Vec<i64> = ints.iter().enumerate().filter(|(j, _)| *j != 3).map(|(_, &x)| i64::from(x)).collect();
        row.extend(f.tf[i * obs::TOK_FEATS..(i + 1) * obs::TOK_FEATS].iter().map(|x| i64::from(x.to_bits())));
        rows.push(row);
    }
    rows.sort();
    let c = f.ci.len() / obs::CAND_INTS - f.cand_base;
    let xs = f.xg.iter().chain(&f.xc).map(|x| x.to_bits()).collect();
    (f.header.to_vec(), rows, c, xs)
}

fn self_test(tr: &Trace) {
    const N: u64 = 64;
    let mut failures: Vec<String> = Vec::new();
    let mut draw_orders_varied = 0usize;
    let mut draw_orders_possible = 0usize;
    let mut boundaries = 0usize;
    let mut hands_varied_all = 0usize;
    let mut hands_varied_draw = 0usize;
    let mut intents_varied_intent = 0usize;
    let mut intents_varied_all = 0usize;
    for (t, snap) in tr.snaps.iter().enumerate() {
        let s = snap.lock().expect("snap");
        let c0 = s.rm.combat.as_ref().expect("fight");
        let engine0 = public_engine_view(&s.rm);
        let frame0 = {
            let (mut h, mut r) = (s.host.clone(), s.rm.clone());
            public_frame_view(&h.reobserve(&mut r).unwrap_or_else(|e| die(e)).frame)
        };
        let order = |c: &CombatState| pile(c, &c.player.draw);
        let mut orders: BTreeSet<Vec<String>> = BTreeSet::new();
        let mut distinct_names: Vec<String> = order(c0);
        distinct_names.sort();
        distinct_names.dedup();
        let is_end = tr.decisions[t].label == "end";
        // Where the realized step leads.
        let next = |rm0: &RunManager, act: usize| -> (Vec<String>, Vec<String>, [u32; 9], bool) {
            let (mut h, mut r) = (s.host.clone(), rm0.clone());
            h.step(&mut r, act).unwrap_or_else(|e| die(format!("self-test t={t}: {e}")));
            let _ = h.observe(&mut r, true);
            let c = r.combat.as_ref().expect("fight");
            let mut hand = pile(c, &c.player.hand);
            hand.sort();
            let intents = c
                .enemy_uids
                .iter()
                .filter_map(|u| creature(c, u.0.get()))
                .map(|e| format!("{:?}", e.intent))
                .collect();
            (hand, intents, c.run_rng.combat_counter_fingerprint(), c.is_over)
        };
        let act = tr.decisions[t].act;
        let real = is_end.then(|| next(&s.rm, act));
        let (mut ha, mut hd, mut ii, mut ia) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        for k in 0..N {
            for mode in [Cf::AllRng, Cf::DrawOnly, Cf::IntentOnly] {
                let mut r = s.rm.clone();
                reseed_counterfactual(&mut r, k, mode);
                if public_engine_view(&r) != engine0 {
                    let (a, b) = (public_engine_view(&r), engine0.clone());
                    let keys: Vec<String> = b.as_object().expect("object").keys().filter(|x| a[x.as_str()] != b[x.as_str()]).cloned().collect();
                    failures.push(format!("t={t} seed {k} {mode:?}: public engine state changed: {keys:?}"));
                }
                let fv = {
                    let (mut h, mut rr) = (s.host.clone(), r.clone());
                    public_frame_view(&h.reobserve(&mut rr).unwrap_or_else(|e| die(e)).frame)
                };
                if fv != frame0 {
                    let what = if fv.0 != frame0.0 { "header" } else if fv.1 != frame0.1 { "tokens" } else if fv.2 != frame0.2 { "candidate count" } else { "tactical block" };
                    failures.push(format!("t={t} seed {k} {mode:?}: the encoded frame changed ({what})"));
                }
                let c = r.combat.as_ref().expect("fight");
                match mode {
                    Cf::AllRng => {
                        orders.insert(order(c));
                        let mut again = s.rm.clone();
                        reseed_counterfactual(&mut again, k, mode);
                        if order(again.combat.as_ref().expect("fight")) != order(c) || again.run_state.rng != r.run_state.rng {
                            failures.push(format!("t={t} seed {k}: the redraw is not a function of the seed"));
                        }
                        if r.run_state.rng.seed == s.rm.run_state.rng.seed {
                            failures.push(format!("t={t} seed {k}: the master seed was not redrawn"));
                        }
                    }
                    Cf::DrawOnly => {
                        if c.run_rng.monster_ai != c0.run_rng.monster_ai || r.run_state.rng != s.rm.run_state.rng {
                            failures.push(format!("t={t} seed {k}: DrawOnly touched another stream"));
                        }
                    }
                    Cf::IntentOnly => {
                        if c.player.draw != c0.player.draw || c.run_rng.shuffle != c0.run_rng.shuffle || r.run_state.rng != s.rm.run_state.rng {
                            failures.push(format!("t={t} seed {k}: IntentOnly touched the draws"));
                        }
                        if c.run_rng.monster_ai == c0.run_rng.monster_ai {
                            failures.push(format!("t={t} seed {k}: IntentOnly kept the monster_ai stream"));
                        }
                    }
                }
                if let Some((hand, intents, _, over)) = &real {
                    let (h2, i2, _, _) = next(&r, act);
                    match mode {
                        Cf::AllRng => {
                            ha.insert(h2);
                            ia.insert(i2);
                        }
                        Cf::DrawOnly => {
                            hd.insert(h2);
                        }
                        Cf::IntentOnly => {
                            if !over && h2 != *hand {
                                failures.push(format!("t={t} seed {k}: IntentOnly drew another hand {h2:?}, realized {hand:?}"));
                            }
                            ii.insert(i2);
                        }
                    }
                    let _ = intents;
                }
            }
        }
        if distinct_names.len() > 1 {
            draw_orders_possible += 1;
            draw_orders_varied += usize::from(orders.len() > 1);
        }
        if is_end {
            boundaries += 1;
            hands_varied_all += usize::from(ha.len() > 1);
            hands_varied_draw += usize::from(hd.len() > 1);
            intents_varied_intent += usize::from(ii.len() > 1);
            intents_varied_all += usize::from(ia.len() > 1);
            eprintln!(
                "  t={t} turn {} end: distinct next hands {} (all) / {} (draw_only), distinct next intents {} (all) / {} (intent_only)",
                tr.decisions[t].turn, ha.len(), hd.len(), ia.len(), ii.len()
            );
        }
    }
    eprintln!(
        "self-test: {} positions x {N} seeds x 3 modes; draw order varied at {draw_orders_varied}/{draw_orders_possible} positions with a mixed pile; \
         of {boundaries} turn ends, next hand varied at {hands_varied_all} (all_rng) and {hands_varied_draw} (draw_only), \
         next intents varied at {intents_varied_all} (all_rng) and {intents_varied_intent} (intent_only)",
        tr.snaps.len()
    );
    if draw_orders_varied == 0 || hands_varied_all == 0 || hands_varied_draw == 0 {
        failures.push("the draw redraw shows no variation".into());
    }
    if failures.is_empty() {
        eprintln!("self-test: PASS (no public state or encoded frame changed)");
    } else {
        for f in failures.iter().take(40) {
            eprintln!("  FAIL {f}");
        }
        die(format!("self-test: {} failures", failures.len()));
    }
}

// ----------------------------------------------------------------- rollouts

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    All,
    DrawOnly,
    IntentOnly,
    /// The turn's end with both redrawn, then everything after it redrawn:
    /// the control of the two below, which differs from them in nothing else.
    StepAll,
    /// The turn's end with the next draws redrawn and the enemy stream
    /// realized, then everything after it redrawn.
    StepDraw,
    /// The turn's end with the enemy stream redrawn and the draws realized,
    /// then everything after it redrawn.
    StepIntent,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Mode::All => "all_rng",
            Mode::DrawOnly => "draw_only",
            Mode::IntentOnly => "intent_only",
            Mode::StepAll => "step_all_resampled",
            Mode::StepDraw => "step_draw_resampled",
            Mode::StepIntent => "step_intent_resampled",
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Job {
    /// From decision `t` to the end of the fight.
    Combat { t: usize, k: usize, mode: Mode },
    /// From decision `t` to the end of the run.
    Full { t: usize, k: usize },
    /// From a won fight with the given HP and potion to the end of the run.
    Post { grid: usize, hp: i32, keep: bool, k: usize },
}

#[derive(Clone, Debug, Default)]
struct Res {
    fight_win: bool,
    hp_end: i32,
    pot_used: bool,
    run_win: bool,
    floor: i32,
    stuck: bool,
    steps: usize,
    err: Option<String>,
}

fn cf_seed(args: &Args, stream: u64, k: usize) -> u64 {
    splitmix64(args.cf_seed ^ splitmix64(stream << 40 | k as u64))
}

/// The number of legal candidates of a decision. Read off the frame: when the
/// host's loop cut forces "end turn", the frame has that one candidate while
/// `choices` still lists them all.
fn legal(f: &HostFrame) -> usize {
    if f.choices.is_empty() {
        0
    } else {
        f.frame.num_cands()
    }
}

/// A run being played out by the greedy policy.
struct Game {
    host: Host,
    rm: RunManager,
    frame: Frame,
    n: usize,
    steps: usize,
}

impl Game {
    fn from(s: &Mutex<Snap>) -> Self {
        let s = s.lock().expect("snap");
        Self {
            host: s.host.clone(),
            rm: s.rm.clone(),
            frame: copy_frame(&s.frame),
            n: s.n,
            steps: 0,
        }
    }

    fn over(&self) -> bool {
        self.n == 0 || self.frame.header[4] != 0
    }

    fn step(&mut self, act: usize) -> Result<(), String> {
        self.host.step(&mut self.rm, act).map_err(|e| format!("step: {e}"))?;
        let f = self.host.observe(&mut self.rm, true).map_err(|e| format!("observe: {e}"))?;
        self.n = legal(&f);
        self.frame = f.frame;
        self.steps += 1;
        Ok(())
    }

    fn greedy(&self, ev: &Evaluator) -> Result<usize, String> {
        if self.n > 1 {
            ev.eval(&self.frame, self.n)?.argmax()
        } else {
            Ok(0)
        }
    }

    fn fighting(&self) -> bool {
        !self.over() && floor_of(&self.rm) == FIGHT_FLOOR && in_fight(&self.rm)
    }

    fn finish_fight(&mut self, ev: &Evaluator, max: usize) -> Result<(), String> {
        while self.fighting() {
            let a = self.greedy(ev)?;
            self.step(a)?;
            if self.steps > max {
                return Err("step cap".into());
            }
        }
        Ok(())
    }

    fn fight_result(&self, r: &mut Res) {
        let rs = &self.rm.run_state;
        r.fight_win = rs.current_hp > 0
            && self.frame.header[15] == 0
            && (self.frame.header[4] == 0 || self.frame.header[5] != 0);
        r.hp_end = if r.fight_win { rs.current_hp } else { 0 };
        r.pot_used = !rs.potions.contains(&PotionKind::LuckyTonic);
        r.stuck = self.frame.header[15] != 0;
    }

    fn finish_run(&mut self, ev: &Evaluator, max: usize, r: &mut Res) -> Result<(), String> {
        while !self.over() {
            let a = self.greedy(ev)?;
            self.step(a)?;
            if self.steps > max {
                r.stuck = true;
                break;
            }
        }
        r.stuck |= self.frame.header[15] != 0;
        r.run_win = !r.stuck && self.frame.header[5] != 0;
        r.floor = self.frame.header[7];
        Ok(())
    }
}

/// A won fight one move before its end, from a rollout.
struct Base {
    snap: Mutex<Snap>,
    act: usize,
}

fn harvest_one(args: &Args, tr: &Trace, ev: &Evaluator, t: usize, k: usize) -> Result<Option<Base>, String> {
    let mut g = Game::from(&tr.snaps[t]);
    reseed_counterfactual(&mut g.rm, cf_seed(args, 1, k), Cf::AllRng);
    loop {
        let act = g.greedy(ev)?;
        let before = Snap {
            host: g.host.clone(),
            rm: g.rm.clone(),
            frame: copy_frame(&g.frame),
            n: g.n,
        };
        g.step(act)?;
        if !g.fighting() {
            let mut r = Res::default();
            g.fight_result(&mut r);
            return Ok((r.fight_win && !r.stuck).then(|| Base {
                snap: Mutex::new(before),
                act,
            }));
        }
        if g.steps > args.max_steps {
            return Ok(None);
        }
    }
}

fn set_potion(rm: &mut RunManager, keep: bool) {
    let rs = &mut rm.run_state;
    while !rs.potions.is_empty() {
        let _ = rs.remove_potion_from_belt(0);
    }
    if keep {
        rs.add_potion_to_belt(PotionKind::LuckyTonic);
    }
}

fn run_job(job: Job, args: &Args, tr: &Trace, bases: &[Base], ev: &Evaluator) -> Res {
    let mut r = Res::default();
    let done = (|| -> Result<(), String> {
        match job {
            Job::Combat { t, k, mode } => {
                let mut g = Game::from(&tr.snaps[t]);
                let seed = cf_seed(args, 0, k);
                match mode {
                    Mode::All => reseed_counterfactual(&mut g.rm, seed, Cf::AllRng),
                    Mode::DrawOnly => reseed_counterfactual(&mut g.rm, seed, Cf::DrawOnly),
                    Mode::IntentOnly => reseed_counterfactual(&mut g.rm, seed, Cf::IntentOnly),
                    Mode::StepAll | Mode::StepDraw | Mode::StepIntent => {
                        let part = match mode {
                            Mode::StepAll => Cf::AllRng,
                            Mode::StepDraw => Cf::DrawOnly,
                            _ => Cf::IntentOnly,
                        };
                        reseed_counterfactual(&mut g.rm, seed, part);
                        g.step(tr.decisions[t].act)?;
                        if g.fighting() {
                            reseed_counterfactual(&mut g.rm, seed, Cf::AllRng);
                        }
                    }
                }
                g.finish_fight(ev, args.max_steps)?;
                g.fight_result(&mut r);
                r.steps = g.steps;
            }
            Job::Full { t, k } => {
                let mut g = Game::from(&tr.snaps[t]);
                reseed_counterfactual(&mut g.rm, cf_seed(args, 0, k), Cf::AllRng);
                g.finish_fight(ev, args.max_steps)?;
                g.fight_result(&mut r);
                if r.fight_win {
                    g.finish_run(ev, args.max_steps, &mut r)?;
                } else {
                    r.floor = FIGHT_FLOOR;
                }
                r.steps = g.steps;
            }
            Job::Post { hp, keep, k, .. } => {
                for attempt in 0..16u64 {
                    let base = &bases[(k + attempt as usize) % bases.len()];
                    let mut g = Game::from(&base.snap);
                    reseed_counterfactual(&mut g.rm, cf_seed(args, 2 + attempt, k), Cf::AllRng);
                    g.step(base.act)?;
                    g.finish_fight(ev, args.max_steps)?;
                    g.fight_result(&mut r);
                    if !r.fight_win {
                        // The redraw turned the winning move into another outcome.
                        continue;
                    }
                    g.rm.run_state.current_hp = hp.min(g.rm.run_state.max_hp);
                    set_potion(&mut g.rm, keep);
                    let f = g.host.reobserve(&mut g.rm).map_err(|e| format!("reobserve: {e}"))?;
                    g.n = legal(&f);
                    g.frame = f.frame;
                    r.hp_end = hp;
                    r.pot_used = !keep;
                    g.finish_run(ev, args.max_steps, &mut r)?;
                    r.steps = g.steps;
                    return Ok(());
                }
                return Err("no base position stayed won in 16 redraws".into());
            }
        }
        Ok(())
    })();
    if let Err(e) = done {
        r.err = Some(e);
    }
    r
}

/// `f(i, evaluator)` for `i` in `0..n`, on one thread per evaluator.
fn parallel<T: Send>(
    what: &str,
    n: usize,
    evs: &mut Vec<Evaluator>,
    pool_stats: &(dyn Fn() -> String + Sync),
    f: impl Fn(usize, &Evaluator) -> T + Sync,
) -> Vec<T> {
    let out: Vec<Mutex<Option<T>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let finished = AtomicBool::new(false);
    let t0 = Instant::now();
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for ev in evs.iter() {
            let (out, next, done, f) = (&out, &next, &done, &f);
            // An `Evaluator` with a remote model is handed to one thread only.
            let ev = SendRef(ev);
            handles.push(
                std::thread::Builder::new()
                    .stack_size(16 << 20)
                    .spawn_scoped(s, move || {
                        let ev = ev;
                        let _scope = sts2_e2e::build::Scope::enter(VERSION);
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= n {
                                break;
                            }
                            let v = f(i, ev.0);
                            *out[i].lock().expect("slot") = Some(v);
                            done.fetch_add(1, Ordering::Relaxed);
                        }
                    })
                    .expect("a worker thread"),
            );
        }
        let (done, finished) = (&done, &finished);
        let monitor = s.spawn(move || {
            let mut last = Instant::now();
            while !finished.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(100));
                if last.elapsed() > Duration::from_secs(15) {
                    last = Instant::now();
                    eprintln!(
                        "  {what}: {}/{n} rollouts, {:.0}s {}",
                        done.load(Ordering::Relaxed),
                        t0.elapsed().as_secs_f64(),
                        pool_stats()
                    );
                }
            }
        });
        for h in handles {
            if h.join().is_err() {
                finished.store(true, Ordering::Relaxed);
                die(format!("{what}: a worker thread panicked"));
            }
        }
        finished.store(true, Ordering::Relaxed);
        let _ = monitor.join();
    });
    eprintln!("  {what}: {n} rollouts in {:.1}s {}", t0.elapsed().as_secs_f64(), pool_stats());
    out.into_iter()
        .map(|m| m.into_inner().expect("slot").expect("every job ran"))
        .collect()
}

/// A shared reference to an evaluator for the one thread that uses it.
struct SendRef<'a>(&'a Evaluator);
// SAFETY: each evaluator goes to exactly one scoped thread, and `Model` is
// `Send`; nothing else touches it while the thread runs.
#[allow(unsafe_code)]
unsafe impl Send for SendRef<'_> {}

// --------------------------------------------------------------- aggregation

fn mean_se(x: &[f64]) -> (Option<f64>, Option<f64>) {
    let n = x.len();
    if n == 0 {
        return (None, None);
    }
    let m = x.iter().sum::<f64>() / n as f64;
    if n < 2 {
        return (Some(m), None);
    }
    let v = x.iter().map(|a| (a - m) * (a - m)).sum::<f64>() / (n - 1) as f64;
    (Some(m), Some((v / n as f64).sqrt()))
}

fn bits(x: impl Iterator<Item = bool>) -> String {
    x.map(|b| if b { '1' } else { '0' }).collect()
}

/// The pass A curve: per (potion kept, grid point) the run outcomes by `k`.
struct WAfter {
    grid: Vec<i32>,
    /// `[used as usize][grid index][k]`: won, lost, or no result.
    wins: [Vec<Vec<Option<bool>>>; 2],
}

impl WAfter {
    fn interp(grid: &[i32], w: &[f64], hp: i32) -> f64 {
        let last = grid.len() - 1;
        if hp <= grid[0] {
            return w[0];
        }
        if hp >= grid[last] {
            return w[last];
        }
        let j = grid.iter().position(|&g| g >= hp).expect("inside the grid");
        let (a, b) = (grid[j - 1], grid[j]);
        w[j - 1] + (w[j] - w[j - 1]) * f64::from(hp - a) / f64::from(b - a)
    }

    fn means(&self, idx: Option<&[usize]>) -> [Vec<f64>; 2] {
        let one = |ks: &Vec<Option<bool>>| {
            let (mut n, mut s) = (0.0, 0.0);
            let mut add = |v: Option<bool>| {
                if let Some(w) = v {
                    n += 1.0;
                    s += f64::from(u8::from(w));
                }
            };
            match idx {
                Some(ix) => ix.iter().for_each(|&i| add(ks[i])),
                None => ks.iter().for_each(|&v| add(v)),
            }
            if n > 0.0 {
                s / n
            } else {
                f64::NAN
            }
        };
        [
            self.wins[0].iter().map(one).collect(),
            self.wins[1].iter().map(one).collect(),
        ]
    }
}

fn combat_stats(res: &[&Res], w: Option<&WAfter>, seed: u64) -> Value {
    let ok: Vec<&&Res> = res.iter().filter(|r| r.err.is_none()).collect();
    let win: Vec<f64> = ok.iter().map(|r| f64::from(u8::from(r.fight_win))).collect();
    let hp_all: Vec<f64> = ok.iter().map(|r| f64::from(r.hp_end)).collect();
    let hp_win: Vec<f64> = ok.iter().filter(|r| r.fight_win).map(|r| f64::from(r.hp_end)).collect();
    let pot: Vec<f64> = ok.iter().map(|r| f64::from(u8::from(r.pot_used))).collect();
    let (pf, pf_se) = mean_se(&win);
    let (rb, rb_se) = match w {
        Some(w) if !ok.is_empty() => {
            let of = |m: &[Vec<f64>; 2], r: &Res| {
                if r.fight_win {
                    WAfter::interp(&w.grid, &m[usize::from(r.pot_used)], r.hp_end)
                } else {
                    0.0
                }
            };
            let m0 = w.means(None);
            let point = ok.iter().map(|r| of(&m0, r)).sum::<f64>() / ok.len() as f64;
            // Both sources of noise: the fights, and the rollouts behind the curve.
            let post_k = w.wins[0].first().map_or(0, Vec::len);
            let mut s = seed;
            let mut draw = |n: usize| {
                s = splitmix64(s.wrapping_add(0x9E37_79B9_7F4A_7C15));
                (s % n as u64) as usize
            };
            let mut boots = Vec::with_capacity(400);
            for _ in 0..400 {
                let ks: Vec<usize> = (0..post_k).map(|_| draw(post_k)).collect();
                let m = w.means(Some(&ks));
                let sum: f64 = (0..ok.len()).map(|_| of(&m, ok[draw(ok.len())])).sum();
                let b = sum / ok.len() as f64;
                if b.is_finite() {
                    boots.push(b);
                }
            }
            let (bm, _) = mean_se(&boots);
            let se = bm.map(|bm| {
                (boots.iter().map(|b| (b - bm) * (b - bm)).sum::<f64>() / boots.len().max(2) as f64).sqrt()
            });
            (point.is_finite().then_some(point), se)
        }
        _ => (None, None),
    };
    let errs: Vec<&String> = res.iter().filter_map(|r| r.err.as_ref()).collect();
    json!({
        "k": ok.len(), "errors": errs.len(), "first_error": errs.first(),
        "p_fight": pf, "p_fight_se": pf_se,
        "e_hp_end_win": mean_se(&hp_win).0, "e_hp_end_all": mean_se(&hp_all).0, "e_hp_end_all_se": mean_se(&hp_all).1,
        "p_pot_used": mean_se(&pot).0, "stuck": ok.iter().filter(|r| r.stuck).count(),
        "p_run_rb": rb, "p_run_rb_se": rb_se,
        // By rollout index k (the common random numbers), for paired differences.
        "raw": {"ok": bits(res.iter().map(|r| r.err.is_none())), "win": bits(res.iter().map(|r| r.fight_win)),
                "hp_end": res.iter().map(|r| r.hp_end).collect::<Vec<_>>(), "pot_used": bits(res.iter().map(|r| r.pot_used))},
    })
}

fn full_stats(res: &[&Res]) -> Value {
    let ok: Vec<&&Res> = res.iter().filter(|r| r.err.is_none()).collect();
    let win: Vec<f64> = ok.iter().map(|r| f64::from(u8::from(r.run_win))).collect();
    let (p, se) = mean_se(&win);
    let errs: Vec<&String> = res.iter().filter_map(|r| r.err.as_ref()).collect();
    json!({
        "k": ok.len(), "errors": errs.len(), "first_error": errs.first(),
        "p_run_direct": p, "p_run_direct_se": se,
        "stuck": ok.iter().filter(|r| r.stuck).count(),
        "e_floor": mean_se(&ok.iter().map(|r| f64::from(r.floor)).collect::<Vec<_>>()).0,
        "raw": {"ok": bits(res.iter().map(|r| r.err.is_none())), "win": bits(res.iter().map(|r| r.run_win)),
                "fight_win": bits(res.iter().map(|r| r.fight_win)),
                "hp_end": res.iter().map(|r| r.hp_end).collect::<Vec<_>>(), "pot_used": bits(res.iter().map(|r| r.pot_used))},
    })
}

fn write_json(path: &Path, v: &Value) {
    let tmp = path.with_extension("tmp");
    let text = serde_json::to_string(v).expect("json");
    if let Err(e) = std::fs::write(&tmp, text).and_then(|()| std::fs::rename(&tmp, path)) {
        die(format!("{}: {e}", path.display()));
    }
}

fn main() {
    let args = parse_args();
    let t0 = Instant::now();
    let _scope = sts2_e2e::build::Scope::enter(VERSION);
    sts2_core::event_log::arm_new_combats(true);
    sts2_advisor::serve::install_engine();
    let calib = args.calib.as_ref().map(|p| Calib::load(p).unwrap_or_else(|e| die(e)));

    let (backend, default_workers) = if args.infer == "dummy" {
        let cores = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
        (Backend::Dummy, cores.saturating_sub(2).max(1))
    } else if let Some(spec) = args.infer.strip_prefix("aoti:") {
        let pool = AotiPool::open(spec, args.obs_format, args.tactical).unwrap_or_else(|e| die(e));
        (Backend::Aoti(pool), 512)
    } else if args.infer.starts_with("remote:") {
        (Backend::Remote, 128)
    } else {
        usage()
    };
    let workers = if args.concurrent > 0 { args.concurrent } else { default_workers };
    let backend = Arc::new(backend);
    let cache = Arc::new(Cache {
        shards: (0..256).map(|_| Mutex::new(HashMap::new())).collect(),
        cap: (args.cache_frames / 256).max(1),
        hits: AtomicU64::new(0),
        misses: AtomicU64::new(0),
    });
    let open_evaluators = |n: usize| -> Vec<Evaluator> {
        let mut models: Vec<Option<Model>> = match &*backend {
            Backend::Remote => {
                let mut ms = Model::open_shared(&args.infer, n).unwrap_or_else(|e| die(e));
                for m in &mut ms {
                    m.ask_obs_format(args.obs_format).unwrap_or_else(|e| die(e));
                    if args.tactical != 0 {
                        m.ask_tactical(args.tactical).unwrap_or_else(|e| die(e));
                    }
                }
                ms.into_iter().map(Some).collect()
            }
            _ => (0..n).map(|_| None).collect(),
        };
        models
            .drain(..)
            .map(|remote| Evaluator {
                backend: Arc::clone(&backend),
                remote,
                cache: Arc::clone(&cache),
            })
            .collect()
    };
    let stats = {
        let (backend, cache) = (Arc::clone(&backend), Arc::clone(&cache));
        move || {
            let (h, m) = (cache.hits.load(Ordering::Relaxed), cache.misses.load(Ordering::Relaxed));
            match &*backend {
                Backend::Aoti(p) => {
                    let (b, f) = (p.batches.load(Ordering::Relaxed), p.frames.load(Ordering::Relaxed));
                    format!("[{f} frames in {b} batches ({:.1}/batch), {h} cache hits]", f as f64 / b.max(1) as f64)
                }
                _ => format!("[{m} frames, {h} cache hits]"),
            }
        }
    };

    eprintln!("replaying {SEED} to floor {FIGHT_FLOOR} ...");
    let tr = {
        let evs = open_evaluators(1);
        replay_and_trace(&args, &evs[0], calib.as_ref())
    };
    let big_t = tr.snaps.len();
    for d in &tr.decisions {
        eprintln!(
            "  t={:2} T{} {:28} {:15} p_hat {} v {:+.3}",
            d.info["t"],
            d.turn,
            d.label,
            d.info["transition_type"].as_str().unwrap_or("?"),
            d.p_hat.map_or("  -   ".into(), |p| format!("{:6.2}%", p * 100.0)),
            d.value
        );
    }

    let mut doc = json!({
        "meta": {
            "seed": SEED, "character": "NECROBINDER", "game_version": "v0.115.0", "fight_floor": FIGHT_FLOOR,
            "infer": args.infer, "obs_format": args.obs_format, "tactical_calc": args.tactical,
            "calib": args.calib, "cf_seed": args.cf_seed,
            "combat_k": args.combat_k, "post_k": args.post_k, "full_k": args.full_k,
            "engine": {"core": sts2_core::SRC_HASH, "content": sts2_content::SRC_HASH},
        },
        "replay": tr.replay.clone(),
        "terminal": tr.terminal.clone(),
        "decisions": tr.decisions.iter().map(|d| d.info.clone()).collect::<Vec<_>>(),
    });
    if args.replay_only {
        write_json(&args.out, &doc);
        eprintln!("wrote {} ({:.1}s)", args.out.display(), t0.elapsed().as_secs_f64());
        return;
    }
    if args.self_test {
        self_test(&tr);
        return;
    }
    if args.replay != Replay::Log || tr.replay["mismatches"].as_array().is_some_and(|m| !m.is_empty()) {
        die("the rollouts start from the recorded fight: run them with --replay log and a replay that has no parity mismatch");
    }

    let mut evs = open_evaluators(workers);
    let has = |c: char| args.passes.contains(c);

    // Pass A.
    let mut w_after: Option<WAfter> = None;
    if has('a') && args.post_k > 0 {
        let mut bases: Vec<Base> = Vec::new();
        let chunk = (args.post_bases * 2).max(16);
        let mut tried = 0;
        while bases.len() < args.post_bases && tried < chunk * 16 {
            let got = parallel("pass A bases", chunk, &mut evs, &stats, |i, ev| {
                // From the fight's start; from every decision in turn if the
                // policy never wins from there.
                let t = if bases.is_empty() && tried >= chunk * 4 { (tried + i) % big_t } else { 0 };
                harvest_one(&args, &tr, ev, t, tried + i)
            });
            tried += chunk;
            for g in got {
                match g {
                    Ok(Some(b)) if bases.len() < args.post_bases => bases.push(b),
                    Ok(_) => {}
                    Err(e) => die(format!("pass A bases: {e}")),
                }
            }
            if bases.is_empty() && tried >= chunk * 12 {
                break;
            }
        }
        if bases.is_empty() {
            eprintln!("  WARNING: pass A skipped: none of {tried} rollouts won the fight, so there is no post-fight position (and no Rao-Blackwellized win rate)");
            doc["w_after"] = json!({"skipped": format!("none of {tried} rollouts won the fight")});
        } else {
        eprintln!("  pass A: {} won positions from {tried} rollouts", bases.len());
        let g = args.hp_grid.len();
        let mut jobs = Vec::new();
        for k in 0..args.post_k {
            for keep in [true, false] {
                for (grid, &hp) in args.hp_grid.iter().enumerate() {
                    jobs.push(Job::Post { grid, hp, keep, k });
                }
            }
        }
        let res = parallel("pass A", jobs.len(), &mut evs, &stats, |i, ev| {
            run_job(jobs[i], &args, &tr, &bases, ev)
        });
        let mut wins = [vec![vec![None; args.post_k]; g], vec![vec![None; args.post_k]; g]];
        let mut errs: Vec<String> = Vec::new();
        for (j, r) in jobs.iter().zip(&res) {
            let Job::Post { grid, keep, k, .. } = *j else { continue };
            match &r.err {
                None => wins[usize::from(!keep)][grid][k] = Some(r.run_win),
                Some(e) => errs.push(e.clone()),
            }
        }
        let w = WAfter { grid: args.hp_grid.clone(), wins };
        let table = |used: usize| -> Vec<Value> {
            w.grid
                .iter()
                .enumerate()
                .map(|(i, hp)| {
                    let x: Vec<f64> = w.wins[used][i].iter().flatten().map(|&b| f64::from(u8::from(b))).collect();
                    let (p, se) = mean_se(&x);
                    json!({"hp": hp, "n": x.len(), "wins": x.iter().sum::<f64>() as u64, "p": p, "se": se,
                           "ok": bits(w.wins[used][i].iter().map(Option::is_some)),
                           "win": bits(w.wins[used][i].iter().map(|v| v.unwrap_or(false)))})
                })
                .collect()
        };
        doc["w_after"] = json!({"hp_grid": w.grid, "bases": bases.len(), "post_k": args.post_k,
                                "pot_kept": table(0), "pot_used": table(1),
                                "errors": errs.len(), "first_error": errs.first()});
        w_after = Some(w);
        }
        write_json(&args.out, &doc);
    }

    // The jumps of the displayed win rate (of the value head, for a backend
    // without the survival head).
    let signal: Vec<f64> = tr.decisions.iter().map(|d| d.p_hat.unwrap_or(d.value)).collect();
    let mut by_jump: Vec<usize> = (0..big_t.saturating_sub(1)).collect();
    by_jump.sort_by(|&a, &b| {
        let j = |t: usize| (signal[t + 1] - signal[t]).abs();
        j(b).total_cmp(&j(a))
    });
    let top: Vec<usize> = by_jump.iter().copied().take(args.top_jumps).collect();
    let top_turn: Vec<usize> = by_jump
        .iter()
        .copied()
        .filter(|&t| tr.decisions[t].label == "end")
        .take(args.top_turn_jumps)
        .collect();
    let mut full_ts: BTreeSet<usize> = BTreeSet::new();
    let mut seen_turn = 0u16;
    for (t, d) in tr.decisions.iter().enumerate() {
        if d.turn != seen_turn {
            seen_turn = d.turn;
            full_ts.insert(t);
        }
    }
    let turn_starts: Vec<usize> = full_ts.iter().copied().collect();
    for &t in &top {
        full_ts.insert(t);
        full_ts.insert(t + 1);
    }
    doc["selection"] = json!({"turn_starts": turn_starts, "top_jumps": top, "top_turn_jumps": top_turn, "full_ts": full_ts});

    // Pass B, and the ablations of pass C.
    let mut jobs: Vec<Job> = Vec::new();
    if has('b') {
        for t in 0..big_t {
            jobs.extend((0..args.combat_k).map(|k| Job::Combat { t, k, mode: Mode::All }));
        }
    }
    let ablate_k = args.ablate_k.unwrap_or(args.combat_k);
    if has('c') {
        for &t in &top_turn {
            for mode in [Mode::DrawOnly, Mode::IntentOnly, Mode::StepAll, Mode::StepDraw, Mode::StepIntent] {
                jobs.extend((0..ablate_k).map(|k| Job::Combat { t, k, mode }));
            }
        }
    }
    if !jobs.is_empty() {
        let res = parallel("pass B + ablations", jobs.len(), &mut evs, &stats, |i, ev| {
            run_job(jobs[i], &args, &tr, &[], ev)
        });
        let mut groups: BTreeMap<(usize, &'static str), Vec<&Res>> = BTreeMap::new();
        for (j, r) in jobs.iter().zip(&res) {
            if let Job::Combat { t, mode, .. } = *j {
                groups.entry((t, mode.name())).or_default().push(r);
            }
        }
        let mut ablations = Vec::new();
        for t in 0..big_t {
            if let Some(g) = groups.get(&(t, "all_rng")) {
                doc["decisions"][t]["pass_b"] = combat_stats(g, w_after.as_ref(), t as u64);
            }
            if top_turn.contains(&t) && has('c') {
                let mut a = json!({"t": t});
                for mode in [Mode::DrawOnly, Mode::IntentOnly, Mode::StepAll, Mode::StepDraw, Mode::StepIntent] {
                    if let Some(g) = groups.get(&(t, mode.name())) {
                        a[mode.name()] = combat_stats(g, w_after.as_ref(), t as u64);
                    }
                }
                ablations.push(a);
            }
        }
        doc["ablations"] = json!(ablations);
        write_json(&args.out, &doc);
    }

    // Pass C: direct full runs.
    if has('c') && args.full_k > 0 {
        let ts: Vec<usize> = full_ts.iter().copied().filter(|&t| t < big_t).collect();
        let jobs: Vec<Job> = ts
            .iter()
            .flat_map(|&t| (0..args.full_k).map(move |k| Job::Full { t, k }))
            .collect();
        let res = parallel("pass C full runs", jobs.len(), &mut evs, &stats, |i, ev| {
            run_job(jobs[i], &args, &tr, &[], ev)
        });
        for &t in &ts {
            let g: Vec<&Res> = jobs
                .iter()
                .zip(&res)
                .filter(|(j, _)| matches!(j, Job::Full { t: x, .. } if *x == t))
                .map(|(_, r)| r)
                .collect();
            doc["decisions"][t]["pass_c"] = full_stats(&g);
        }
    }
    doc["meta"]["seconds"] = json!(t0.elapsed().as_secs_f64());
    write_json(&args.out, &doc);
    eprintln!("wrote {} in {:.1}s {}", args.out.display(), t0.elapsed().as_secs_f64(), stats());
}
