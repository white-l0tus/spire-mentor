//! Counterfactual win rates of out-of-combat moves: `Q_win(s, a)` labels for
//! the OOC pilot.
//!
//! The model plays greedy runs. Of a run's out-of-combat decisions with at
//! least two distinct candidates, some are sampled (`--p-*` by kind, then at
//! most `--max-per-run`, spread over the whole run). At each, up to
//! `--cands` candidates are taken in `--worlds` worlds and the model plays
//! on greedily **to the run's end**: the label is whether the run was won.
//!
//! - **Worlds** are copies of the run with the hidden future redrawn from
//!   public information only ([`reseed_ooc`]). A world's seed depends on the
//!   decision and the world's index, never on the candidate, so candidates
//!   are paired world by world (common random numbers).
//! - **Where the redraw does not reach.** With an event open the redraw waits
//!   for the event to end, and what a reward screen, a chest or an unopened
//!   card reward already rolled stays. Such decisions are sampled like the
//!   others and carry the reason in `fork_refusal`
//!   ([`sts2_alphadefect::ooc_search::can_fork_at`]; `null`: the world is
//!   redrawn from public information alone).
//! - **Distinct candidates** are those of [`frame_keys`], except that map
//!   nodes and Crystal Sphere cells are told apart by their place: the frame
//!   keys name a node by its room type only, so two monster nodes would be
//!   one candidate ([`cand_keys`]).
//! - **The cap** takes the sampled decisions with the lowest hashes, not the
//!   first ones, so late floors are as likely as early ones. `p_incl` is the
//!   decision's chance of being in the file.
//!
//! # Files
//!
//! `--out X.jsonl` (one line per sampled decision) comes with
//! `X.frames.bin` and `X.runs.jsonl` (one line per finished run). A frame's
//! bytes are those of `fool-envd`'s single-frame pipe: `Frame::serialize`,
//! then with the tactical block on a `u32` length and `{"tac": ..}`. Python
//! reads them with `sts2env.protocol.parse(buf[offset:offset + len])`
//! (`tactical_calc_ver=2` for block version 2). Started again with the same
//! `--out`, finished runs and written decisions are skipped.
//!
//! In a candidate's `world_wins`, `null` is a rollout with no outcome (an
//! engine error or `--max-steps`); `win_rate` is over `worlds_done`.
//! `act` is the frame header's, counted from 0. `root_p_run_raw` is `null`
//! over `remote:`, whose replies carry no survival head.
//!
//! ```text
//! cargo +1.99.1 run --release --example ooc_qwin_collect -- --seeds W1.json \
//!     --start 0 --count 200 --shard 0/1 --character defect \
//!     --infer remote:SOCK --concurrent 16 --out qwin.jsonl
//! ```

use std::collections::BTreeSet;
use std::fs::{File, OpenOptions};
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use fool_alphadefect_adapter::host::HostFrame;
use fool_alphadefect_adapter::obs::{self, Frame, Kind, ObsState};
use fool_alphadefect_adapter::run::RunChoice;
use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_alphadefect::ad_search::{decision_seed, first_index, frame_keys, hdr, merged_prior, Key};
use sts2_alphadefect::ad_world::reseed_ooc;
use sts2_alphadefect::model::{Model, Output};
use sts2_alphadefect::ooc_search::{can_fork_at, Evaluator, Reseed};
use sts2_core::potions::CharacterId;
use sts2_core::run_manager::RunManager;
use sts2_core::run_rng_set::splitmix64;
use sts2_core::{GameMode, GameVersion};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// Header columns [`hdr`] does not name.
const MAX_HP: usize = 9;
const GOLD: usize = 10;

const HELP: &str =
    "ooc_qwin_collect: Q_win(s, a) of out-of-combat decisions by CRN rollouts to the run's end

  --seeds FILE           seed file, {\"seeds\": [..]}            [W1.json]
  --start N --count N    the seeds taken                        [0, 1]
  --shard K/N            of those, every N-th (by seed index)   [0/1]
  --character NAME       fool|ironclad|silent|defect|regent|necrobinder  [defect]
  --game-version V       v0.114.0|v0.115.0                      [v0.115.0]
  --game-mode MODE       standard|dread                         [standard]
  --dread                the same as --game-mode dread
  --infer SPEC           remote:SOCK|aoti:DIR[:GPU]|tract|ort-cpu  [tract]
  --model ONNX           the model of tract / ort-cpu
  --obs-format 27|28     as the model was trained (default: what it states)
  --tactical-calc 0|1|2  version of the tactical block (default: what it states)
  --concurrent N         root runs at a time (remote or aoti)   [1]
  --eval-batch N         most frames of one inference call      [128]
  --out FILE.jsonl       with FILE.frames.bin and FILE.runs.jsonl beside it  [ooc_qwin.jsonl]

sampling (decisions with at least 2 distinct candidates):
  --p-card-reward 1.0  --p-map 0.60  --p-event 0.50  --p-shop 0.40  --p-card-select 0.50
  --p-other 0.25         rest sites, rewards, chests, bundles, Crystal Sphere
  --max-per-run 12       most decisions of a run, drawn evenly from the sampled ones
  --max-decisions N      stop after N decisions in all (smoke tests)

rollouts:
  --cands 12             most candidates: the model's move and the next by prior
  --worlds 16            worlds per candidate, the same for every candidate
  --max-steps 2500       most engine steps of a rollout
";

#[derive(Clone, Debug)]
struct Probs {
    card_reward: f64,
    map: f64,
    event: f64,
    shop: f64,
    card_select: f64,
    other: f64,
}

impl Probs {
    /// The sampling probability of a decision of kind `kind` (header 1).
    fn of(&self, kind: i32) -> f64 {
        const CARD_REWARD: i32 = Kind::CardReward as i32;
        const MAP: i32 = Kind::Map as i32;
        const EVENT: i32 = Kind::Event as i32;
        const SHOP: i32 = Kind::Shop as i32;
        const CARD_SELECT: i32 = Kind::CardSelect as i32;
        match kind {
            CARD_REWARD => self.card_reward,
            MAP => self.map,
            EVENT => self.event,
            SHOP => self.shop,
            CARD_SELECT => self.card_select,
            _ => self.other,
        }
    }
}

#[derive(Clone, Debug)]
struct Args {
    seeds: PathBuf,
    start: usize,
    count: usize,
    shard: (usize, usize),
    model: PathBuf,
    infer: String,
    out: PathBuf,
    character: CharacterId,
    game_version: GameVersion,
    game_mode: GameMode,
    obs_format: Option<i32>,
    tactical_calc: Option<u32>,
    concurrent: usize,
    eval_batch: usize,
    p: Probs,
    max_per_run: usize,
    max_decisions: usize,
    cands: usize,
    worlds: usize,
    max_steps: usize,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            seeds: "W1.json".into(),
            start: 0,
            count: 1,
            shard: (0, 1),
            model: "model.onnx".into(),
            infer: "tract".into(),
            out: "ooc_qwin.jsonl".into(),
            character: CharacterId::Defect,
            game_version: GameVersion::V0_115_0,
            game_mode: GameMode::Standard,
            obs_format: None,
            tactical_calc: None,
            concurrent: 1,
            eval_batch: 128,
            p: Probs {
                card_reward: 1.0,
                map: 0.60,
                event: 0.50,
                shop: 0.40,
                card_select: 0.50,
                other: 0.25,
            },
            max_per_run: 12,
            max_decisions: usize::MAX,
            cands: 12,
            worlds: 16,
            max_steps: 2500,
        }
    }
}

fn parse_character(s: &str) -> Result<CharacterId, String> {
    Ok(match s.to_ascii_lowercase().as_str() {
        "fool" => CharacterId::Fool,
        "ironclad" => CharacterId::Ironclad,
        "silent" => CharacterId::Silent,
        "defect" => CharacterId::Defect,
        "regent" => CharacterId::Regent,
        "necrobinder" => CharacterId::Necrobinder,
        o => return Err(format!("unknown character {o}")),
    })
}

fn character_name(c: CharacterId) -> String {
    format!("{c:?}").to_ascii_lowercase()
}

/// The command line; `None` asks for the help.
fn parse(argv: &[String]) -> Result<Option<Args>, String> {
    fn num<T: std::str::FromStr>(flag: &str, x: &str) -> Result<T, String> {
        x.parse().map_err(|_| format!("{flag}: bad value {x:?}"))
    }
    let mut a = Args::default();
    let mut it = argv.iter();
    while let Some(flag) = it.next() {
        let flag = flag.as_str();
        match flag {
            "--help" | "-h" => return Ok(None),
            "--dread" => {
                a.game_mode = GameMode::Dread;
                continue;
            }
            _ => {}
        }
        let x = it.next().ok_or_else(|| format!("{flag}: no value"))?;
        let prob = || -> Result<f64, String> {
            let p: f64 = num(flag, x)?;
            (0.0..=1.0)
                .contains(&p)
                .then_some(p)
                .ok_or_else(|| format!("{flag}: {x} is not in 0..=1"))
        };
        match flag {
            "--seeds" => a.seeds = x.into(),
            "--start" => a.start = num(flag, x)?,
            "--count" => a.count = num(flag, x)?,
            "--shard" => {
                let (k, n) = x.split_once('/').ok_or("--shard wants K/N")?;
                a.shard = (num(flag, k)?, num(flag, n)?);
                if a.shard.0 >= a.shard.1 {
                    return Err(format!("--shard {x}: K must be below N"));
                }
            }
            "--model" => a.model = x.into(),
            "--infer" => a.infer.clone_from(x),
            "--out" => a.out = x.into(),
            "--character" => a.character = parse_character(x)?,
            "--game-version" => a.game_version = x.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--game-mode" => {
                a.game_mode = GameMode::parse(x).ok_or_else(|| format!("{flag}: {x}"))?;
            }
            "--obs-format" => a.obs_format = Some(num(flag, x)?),
            "--tactical-calc" => a.tactical_calc = Some(num(flag, x)?),
            "--concurrent" => a.concurrent = num::<usize>(flag, x)?.max(1),
            "--eval-batch" => a.eval_batch = num::<usize>(flag, x)?.max(1),
            "--p-card-reward" => a.p.card_reward = prob()?,
            "--p-map" => a.p.map = prob()?,
            "--p-event" => a.p.event = prob()?,
            "--p-shop" => a.p.shop = prob()?,
            "--p-card-select" => a.p.card_select = prob()?,
            "--p-other" => a.p.other = prob()?,
            "--max-per-run" => a.max_per_run = num(flag, x)?,
            "--max-decisions" => a.max_decisions = num(flag, x)?,
            "--cands" => a.cands = num::<usize>(flag, x)?.max(2),
            "--worlds" => a.worlds = num::<usize>(flag, x)?.max(1),
            "--max-steps" => a.max_steps = num::<usize>(flag, x)?.max(1),
            o => return Err(format!("unknown argument {o}")),
        }
    }
    Ok(Some(a))
}

// ───────────────────────────── sampling ─────────────────────────────

/// A decision's random bits: a function of (seed, step, floor) and what they
/// are for, so that a rerun, another shard layout or another `--concurrent`
/// samples the same decisions.
fn decision_hash(seed: &str, step: usize, floor: i32, salt: u64) -> u64 {
    let s = seed
        .bytes()
        .fold(splitmix64(salt), |h, b| splitmix64(h ^ u64::from(b)));
    splitmix64(splitmix64(s ^ step as u64) ^ u64::from(floor as u32))
}

const SALT_SAMPLE: u64 = 0x5A3D_0001;
const SALT_PRIORITY: u64 = 0x5A3D_0002;

/// Whether a decision with sampling probability `p` is sampled.
fn sampled(seed: &str, step: usize, floor: i32, p: f64) -> bool {
    let u = (decision_hash(seed, step, floor, SALT_SAMPLE) >> 11) as f64 / (1u64 << 53) as f64;
    u < p
}

/// Add an item to the at most `k` of lowest priority.
fn keep_lowest<T>(kept: &mut Vec<(u64, T)>, k: usize, priority: u64, item: impl FnOnce() -> T) {
    if kept.len() >= k {
        let Some(worst) = (0..kept.len()).max_by_key(|&i| kept[i].0) else {
            return;
        };
        if kept[worst].0 <= priority {
            return;
        }
        kept.swap_remove(worst);
    }
    kept.push((priority, item()));
}

/// The seed of world `world` at the decision with seed `dec`. Every
/// candidate's world `world` is this one: there is no candidate to pass.
fn world_seed(dec: u32, world: usize) -> u32 {
    dec.wrapping_add(world as u32)
}

// ──────────────────────────── candidates ────────────────────────────

/// Every candidate's key: [`frame_keys`], with the key's tag set for the
/// candidates whose frame key leaves out their place. A map node's says its
/// room type only (the node's record is told apart by its features), so two
/// nodes of one type would merge although they are different paths; the same
/// for the Crystal Sphere's cells.
fn cand_keys(f: &HostFrame) -> Vec<Key> {
    let mut keys = frame_keys(&f.frame);
    for (k, c) in keys.iter_mut().zip(&f.choices) {
        match c {
            RunChoice::Map { row, col } => k.4 = 1 + (*row * 64 + *col) as u32,
            RunChoice::Cell { x, y, big } => {
                k.4 = 1 + ((*x * 64 + *y) * 2 + i32::from(*big)) as u32;
            }
            _ => {}
        }
    }
    keys
}

/// A candidate to roll out.
#[derive(Clone, Debug, PartialEq)]
struct Branch {
    /// Its index in the root frame (of equal candidates the first, or the
    /// model's own move).
    idx: usize,
    key: Key,
    /// The probability of every candidate with its key.
    prior: f64,
    is_best: bool,
}

/// The model's move `best` and the likeliest other distinct candidates, at
/// most `n`, by prior.
fn branches(keys: &[Key], probs: &[f64], best: usize, n: usize) -> Vec<Branch> {
    let prior = merged_prior(probs, keys);
    let mut out: Vec<Branch> = first_index(keys)
        .into_iter()
        .map(|(key, idx)| {
            let is_best = key == keys[best];
            Branch {
                idx: if is_best { best } else { idx },
                prior: prior[&key],
                key,
                is_best,
            }
        })
        .collect();
    out.sort_by(|a, b| (b.is_best.cmp(&a.is_best)).then(b.prior.total_cmp(&a.prior)));
    out.truncate(n.max(1));
    out
}

// ───────────────────────────── rollouts ─────────────────────────────

/// The model's move, as the root run and `run_eval --mode greedy` take it.
fn greedy(o: &Output) -> Result<usize, String> {
    if o.logits.iter().any(|x| x.is_finite()) {
        Ok(o.argmax())
    } else {
        Err("no finite logit".into())
    }
}

/// What the reply to a frame of `c` candidates takes of a socket's send
/// buffer: the payload and the kernel's bookkeeping.
fn reply_cost(c: usize) -> usize {
    (16 + 24 * c + 320).next_power_of_two() + 256
}

/// The frames of each inference call: at most `most`, and few enough that
/// their replies fit a Unix socket's buffer (212 KB), as the whole call is
/// written before the first reply is read.
fn calls(cands: &[usize], most: usize) -> Vec<std::ops::Range<usize>> {
    const REPLIES: usize = 190_000;
    let mut out = Vec::new();
    let (mut from, mut cost) = (0, 0);
    for (i, &c) in cands.iter().enumerate() {
        let k = reply_cost(c);
        if i > from && (i - from >= most || cost + k > REPLIES) {
            out.push(from..i);
            (from, cost) = (i, 0);
        }
        cost += k;
    }
    if from < cands.len() {
        out.push(from..cands.len());
    }
    out
}

fn eval_all(model: &impl Evaluator, frames: &[&Frame], most: usize) -> Result<Vec<Output>, String> {
    let cands: Vec<usize> = frames.iter().map(|f| f.num_cands()).collect();
    let mut out = Vec::with_capacity(frames.len());
    for r in calls(&cands, most) {
        out.extend(model.eval_many(&frames[r])?);
    }
    Ok(out)
}

/// How a rollout ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum End {
    Run {
        win: bool,
        floor: i32,
    },
    /// The engine failed or got stuck.
    Error,
    /// [`Args::max_steps`].
    Cut,
}

/// One candidate in one world, under way.
struct Traj {
    rm: RunManager,
    host: Host,
    /// The decision it stands on (`None` before the first step).
    frame: Option<HostFrame>,
    cand: usize,
    world: usize,
    steps: usize,
}

/// The root's world `world`: its copy, the hidden future redrawn.
fn world_of(rm: &RunManager, host: &Host, dec: u32, world: usize) -> (RunManager, Host) {
    let mut rm = rm.clone();
    reseed_ooc(&mut rm, world_seed(dec, world));
    (rm, host.clone())
}

impl Traj {
    /// Take candidate `i`, then every one-candidate frame after it. `Some`
    /// when the rollout is over.
    fn advance(&mut self, i: usize, max_steps: usize) -> Option<End> {
        let got = std::panic::catch_unwind(AssertUnwindSafe(|| -> Result<Option<End>, String> {
            let mut i = i;
            loop {
                self.host.step(&mut self.rm, i)?;
                self.steps += 1;
                let f = self.host.observe(&mut self.rm, true)?;
                let h = &f.frame.header;
                if h[hdr::DONE] != 0 {
                    return Ok(Some(End::Run {
                        win: h[hdr::VICTORY] != 0,
                        floor: h[hdr::FLOOR],
                    }));
                }
                if h[hdr::STUCK] != 0 || f.choices.is_empty() {
                    return Ok(Some(End::Error));
                }
                if self.steps >= max_steps {
                    return Ok(Some(End::Cut));
                }
                if f.choices.len() > 1 {
                    self.frame = Some(f);
                    return Ok(None);
                }
                i = 0;
            }
        }));
        match got {
            Ok(Ok(end)) => end,
            Ok(Err(_)) | Err(_) => Some(End::Error),
        }
    }
}

/// Every (candidate, world) to its end, `[candidate][world]`: all walked in
/// lockstep, the live ones' frames in one batch per round. Also the frames
/// given to the model.
fn roll_out(
    rm: &RunManager,
    host: &Host,
    first: &[usize],
    dec: u32,
    model: &impl Evaluator,
    args: &Args,
) -> Result<(Vec<Vec<End>>, u64), String> {
    let mut ends = vec![vec![End::Error; args.worlds]; first.len()];
    let mut live: Vec<Box<Traj>> = Vec::with_capacity(first.len() * args.worlds);
    for world in 0..args.worlds {
        let (wrm, whost) = world_of(rm, host, dec, world);
        for (cand, &i) in first.iter().enumerate() {
            let mut t = Box::new(Traj {
                rm: wrm.clone(),
                host: whost.clone(),
                frame: None,
                cand,
                world,
                steps: 0,
            });
            match t.advance(i, args.max_steps) {
                Some(end) => ends[cand][world] = end,
                None => live.push(t),
            }
        }
    }
    let mut evals = 0;
    while !live.is_empty() {
        let frames: Vec<&Frame> = live
            .iter()
            .map(|t| &t.frame.as_ref().expect("a live rollout").frame)
            .collect();
        evals += frames.len() as u64;
        let mut got = eval_all(model, &frames, args.eval_batch)?.into_iter();
        live.retain_mut(|t| {
            let end = match greedy(&got.next().expect("an answer per frame")) {
                Ok(i) => t.advance(i, args.max_steps),
                Err(_) => Some(End::Error),
            };
            if let Some(end) = end {
                ends[t.cand][t.world] = end;
            }
            end.is_none()
        });
    }
    Ok((ends, evals))
}

// ────────────────────────────── output ──────────────────────────────

/// A frame's bytes as `fool-envd`'s single-frame pipe sends them
/// (`session::Output::bytes`), which `sts2env.protocol.parse` reads.
fn frame_bytes(f: &Frame, tac_ver: u32) -> Vec<u8> {
    let mut b = f.serialize();
    if let Some(tac) = obs::tac_json(f, tac_ver) {
        let extra = json!({ "tac": tac }).to_string();
        b.extend((extra.len() as u32).to_le_bytes());
        b.extend(extra.as_bytes());
    }
    b
}

fn cand_json(b: &Branch, o: &Output, choice: &RunChoice, ends: &[End]) -> Value {
    let done: Vec<(bool, i32)> = ends
        .iter()
        .filter_map(|e| match e {
            End::Run { win, floor } => Some((*win, *floor)),
            _ => None,
        })
        .collect();
    let wins = done.iter().filter(|x| x.0).count();
    let mean = |s: f64| (!done.is_empty()).then(|| s / done.len() as f64);
    let per_world = |g: fn(bool, i32) -> i32| -> Vec<Option<i32>> {
        ends.iter()
            .map(|e| match e {
                End::Run { win, floor } => Some(g(*win, *floor)),
                _ => None,
            })
            .collect()
    };
    json!({
        "cand_idx": b.idx,
        "key": format!("{:?}", b.key),
        "choice": format!("{choice:?}"),
        "logit": o.logits[b.idx],
        "prior": b.prior,
        "is_best": b.is_best,
        "worlds_done": done.len(),
        "wins": wins,
        "win_rate": mean(wins as f64),
        "mean_floor": mean(done.iter().map(|x| f64::from(x.1)).sum()),
        "world_wins": per_world(|w, _| i32::from(w)),
        "world_floors": per_world(|_, f| f),
        "errors": ends.iter().filter(|e| **e == End::Error).count(),
        "truncated": ends.iter().filter(|e| **e == End::Cut).count(),
    })
}

/// The three output files, written to by every thread.
struct Sink {
    lines: File,
    frames: File,
    runs: File,
    frames_len: u64,
}

/// What an earlier start already wrote.
#[derive(Default)]
struct Done {
    runs: BTreeSet<String>,
    decisions: BTreeSet<(String, u64)>,
}

fn beside(out: &Path, ext: &str) -> PathBuf {
    out.with_extension(ext)
}

/// Open a JSONL file to append to, a line cut off by a kill dropped, and its
/// records.
fn open_lines(path: &Path) -> Result<(File, Vec<Value>), String> {
    let e = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut f = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)
        .map_err(e)?;
    let mut text = Vec::new();
    f.read_to_end(&mut text).map_err(e)?;
    let whole = text.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
    let mut recs = Vec::new();
    for line in text[..whole]
        .split(|&b| b == b'\n')
        .filter(|l| !l.is_empty())
    {
        recs.push(serde_json::from_slice(line).map_err(|x| format!("{}: {x}", path.display()))?);
    }
    f.set_len(whole as u64).map_err(e)?;
    f.seek(SeekFrom::End(0)).map_err(e)?;
    Ok((f, recs))
}

impl Sink {
    fn open(out: &Path) -> Result<(Self, Done), String> {
        let path = beside(out, "frames.bin");
        let e = |e: std::io::Error| format!("{}: {e}", path.display());
        let frames = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(e)?;
        frames
            .try_lock()
            .map_err(|x| format!("{}: another process writes to it ({x})", path.display()))?;
        let frames_len = frames.metadata().map_err(e)?.len();
        let (lines, recs) = open_lines(out)?;
        let (runs, run_recs) = open_lines(&beside(out, "runs.jsonl"))?;
        let mut done = Done::default();
        for r in &recs {
            let n = |k: &str| r[k].as_u64();
            let (Some(seed), Some(step), Some(at), Some(len)) = (
                r["seed"].as_str(),
                n("step"),
                n("frame_offset"),
                n("frame_len"),
            ) else {
                return Err(format!("{}: not a file of this tool", out.display()));
            };
            if at + len > frames_len {
                return Err(format!(
                    "{} is shorter than {} says",
                    path.display(),
                    out.display()
                ));
            }
            done.decisions.insert((seed.to_string(), step));
        }
        for r in &run_recs {
            done.runs.extend(r["seed"].as_str().map(str::to_string));
        }
        let sink = Self {
            lines,
            frames,
            runs,
            frames_len,
        };
        Ok((sink, done))
    }

    /// One decision: its frame first, then the line that points at it.
    fn decision(&mut self, rec: &mut Value, frame: &[u8]) -> std::io::Result<()> {
        self.frames.write_all(frame)?;
        rec["frame_offset"] = json!(self.frames_len);
        rec["frame_len"] = json!(frame.len());
        self.frames_len += frame.len() as u64;
        self.lines.write_all(format!("{rec}\n").as_bytes())
    }

    fn run(&mut self, rec: &Value) -> std::io::Result<()> {
        self.runs.write_all(format!("{rec}\n").as_bytes())
    }
}

// ─────────────────────────────── runs ───────────────────────────────

/// A sampled decision of the greedy run, kept until the run is over.
struct Root {
    step: usize,
    p: f64,
    rm: RunManager,
    host: Host,
    frame: HostFrame,
    keys: Vec<Key>,
    out: Output,
    best: usize,
}

/// The greedy run of one seed.
struct Walk {
    win: bool,
    floor: i32,
    steps: usize,
    /// Out-of-combat decisions with two or more distinct candidates.
    eligible: usize,
    /// Of those, the ones sampled, before [`Args::max_per_run`].
    accepted: usize,
    /// The ones to roll out, in the run's order.
    roots: Vec<Root>,
}

fn walk(seed: &str, args: &Args, carry: ObsState, model: &impl Evaluator) -> Result<Walk, String> {
    let (mut host, mut rm) = Host::new_run_as(
        carry,
        &RunConfig {
            seed: seed.to_string(),
            ascension: 10,
            stall_turns: 20,
            loop_cut: true,
            route_summary: true,
        },
        args.game_mode,
        args.character,
    )?;
    let mut kept: Vec<(u64, Root)> = Vec::new();
    let (mut eligible, mut accepted, mut step) = (0, 0, 0);
    let last = loop {
        let f = host
            .observe(&mut rm, step > 0)
            .map_err(|e| format!("observe: {e}"))?;
        let h = f.frame.header;
        if h[hdr::STUCK] != 0 {
            return Err("stuck".into());
        }
        if f.choices.is_empty() || h[hdr::DONE] != 0 {
            break h;
        }
        let mut take = 0;
        if f.choices.len() > 1 {
            let o = model
                .eval_many(&[&f.frame])
                .map_err(|e| format!("model: {e}"))?
                .remove(0);
            take = greedy(&o)?;
            let fighting = rm.combat.as_ref().is_some_and(|c| !c.is_over)
                && rm.phase() == sts2_core::run_manager::Phase::Combat;
            let ooc =
                h[hdr::IN_COMBAT] == 0 && h[hdr::DECISION] != Kind::Combat as i32 && !fighting;
            let keys = if ooc { cand_keys(&f) } else { Vec::new() };
            if keys.iter().any(|k| *k != keys[0]) {
                eligible += 1;
                let (floor, p) = (h[hdr::FLOOR], args.p.of(h[hdr::DECISION]));
                if sampled(seed, step, floor, p) {
                    accepted += 1;
                    let priority = decision_hash(seed, step, floor, SALT_PRIORITY);
                    keep_lowest(&mut kept, args.max_per_run, priority, || Root {
                        step,
                        p,
                        rm: rm.clone(),
                        host: host.clone(),
                        frame: f,
                        keys,
                        out: o,
                        best: take,
                    });
                }
            }
        }
        host.step(&mut rm, take).map_err(|e| format!("step: {e}"))?;
        step += 1;
    };
    let mut roots: Vec<Root> = kept.into_iter().map(|x| x.1).collect();
    roots.sort_by_key(|r| r.step);
    Ok(Walk {
        win: last[hdr::VICTORY] != 0,
        floor: last[hdr::FLOOR],
        steps: step,
        eligible,
        accepted,
        roots,
    })
}

/// Roll a sampled decision out; its record, less the frame's place.
fn decide(
    seed: &str,
    idx: usize,
    w: &Walk,
    r: &Root,
    model: &impl Evaluator,
    args: &Args,
) -> Result<Value, String> {
    let t0 = Instant::now();
    let bs = branches(&r.keys, &r.out.probs(), r.best, args.cands);
    let first: Vec<usize> = bs.iter().map(|b| b.idx).collect();
    let dec = decision_seed(seed, r.step);
    let (ends, evals) = roll_out(&r.rm, &r.host, &first, dec, model, args)?;
    let h = &r.frame.frame.header;
    let surv = r.out.survival();
    let cap = args.max_per_run as f64 / w.accepted.max(1) as f64;
    Ok(json!({
        "seed": seed,
        "seed_idx": idx,
        "character": character_name(args.character),
        "game_mode": args.game_mode.as_str(),
        "game_version": args.game_version.as_str(),
        "floor": h[hdr::FLOOR],
        "act": h[hdr::ACT],
        "hp": h[hdr::HP],
        "max_hp": h[MAX_HP],
        "gold": h[GOLD],
        "decision_kind": r.frame.kind,
        "decision_code": h[hdr::DECISION],
        "step": r.step,
        "fork_refusal": can_fork_at(&r.host, &r.rm, Reseed::Public).err().map(|e| format!("{e:?}")),
        "p_sample": r.p,
        "p_incl": r.p * cap.min(1.0),
        "obs_format": h[hdr::FORMAT],
        "tac_ver": r.host.obs_state().tactical_ver(),
        "n_raw_cands": r.out.logits.len(),
        "n_distinct": first_index(&r.keys).len(),
        "best_idx": r.best,
        "root_value_pub": r.out.value,
        "root_p_run_raw": surv.as_ref().map(|s| s.milestones[3]),
        "root_p_clear_raw": surv.as_ref().map(|s| s.p_clear),
        "root_run_win": i32::from(w.win),
        "root_run_floor": w.floor,
        "raw_logits": r.out.logits,
        "n_worlds": args.worlds,
        "world_seed0": world_seed(dec, 0),
        "cands": bs.iter().zip(&ends)
            .map(|(b, e)| cand_json(b, &r.out, &r.frame.choices[b.idx], e))
            .collect::<Vec<_>>(),
        "evals": evals,
        "ms": (t0.elapsed().as_secs_f64() * 1000.0).round(),
    }))
}

/// What the threads share.
struct Shared<'a> {
    args: &'a Args,
    sink: Mutex<Sink>,
    done: Done,
    /// Decisions started, up to [`Args::max_decisions`].
    started: AtomicUsize,
    evals: AtomicUsize,
    t0: Instant,
}

impl Shared<'_> {
    /// Room for one more decision under `--max-decisions`.
    fn claim(&self) -> bool {
        self.started
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                (n < self.args.max_decisions).then_some(n + 1)
            })
            .is_ok()
    }

    fn sink(&self) -> std::sync::MutexGuard<'_, Sink> {
        self.sink.lock().expect("the output files")
    }

    /// One seed: the greedy run, then its sampled decisions. `false` once
    /// `--max-decisions` is reached (the run is then not marked finished).
    fn play(&self, idx: usize, seed: &str, model: &Model) -> bool {
        let t0 = Instant::now();
        let mut carry = ObsState::default();
        carry.set_format(model.obs_format().ver);
        carry.set_tactical(model.tactical().ver);
        let walked =
            std::panic::catch_unwind(AssertUnwindSafe(|| walk(seed, self.args, carry, model)))
                .unwrap_or_else(|_| Err("engine panicked".into()));
        let w = match walked {
            Ok(w) => w,
            Err(e) => {
                eprintln!("[{idx}] {seed}: {e}");
                let rec = json!({"seed": seed, "seed_idx": idx, "err": e});
                self.sink().run(&rec).expect("write");
                return true;
            }
        };
        for r in &w.roots {
            if self
                .done
                .decisions
                .contains(&(seed.to_string(), r.step as u64))
            {
                continue;
            }
            if !self.claim() {
                return false;
            }
            // Only the model can fail here: nothing after it would work.
            let mut rec = decide(seed, idx, &w, r, model, self.args).unwrap_or_else(|e| {
                eprintln!("ooc_qwin_collect: {seed} step {}: {e}", r.step);
                std::process::exit(sts2_alphadefect::model::EXIT_MODEL_LOST)
            });
            let evals = rec["evals"].as_u64().unwrap_or(0) as usize;
            self.evals.fetch_add(evals, Ordering::Relaxed);
            let bytes = frame_bytes(&r.frame.frame, r.host.obs_state().tactical_ver());
            self.sink().decision(&mut rec, &bytes).expect("write");
        }
        let rec = json!({
            "seed": seed, "seed_idx": idx, "win": i32::from(w.win), "floor": w.floor,
            "steps": w.steps, "eligible": w.eligible, "accepted": w.accepted,
            "sampled": w.roots.len(), "err": null,
            "s": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
        });
        self.sink().run(&rec).expect("write");
        let evals = self.evals.load(Ordering::Relaxed) as f64;
        eprintln!(
            "[{idx}] {seed}: win={} floor={} sampled {} of {}/{} decisions ({:.1}s; {:.0} frames/s in all)",
            w.win,
            w.floor,
            w.roots.len(),
            w.accepted,
            w.eligible,
            t0.elapsed().as_secs_f64(),
            evals / self.t0.elapsed().as_secs_f64(),
        );
        true
    }
}

/// A model per thread. Over a socket each has a connection of its own: a
/// thread's call is a full batch already, and the server joins the calls of
/// its clients, where one shared connection carries one batch at a time.
fn open_models(args: &Args) -> Result<Vec<Model>, String> {
    let n = args.concurrent;
    let mut models = if args.infer.starts_with("remote:") {
        (0..n)
            .map(|_| Model::open(&args.infer, &args.model))
            .collect::<Result<Vec<_>, _>>()?
    } else if n > 1 {
        Model::open_shared(&args.infer, n)?
    } else {
        vec![Model::open(&args.infer, &args.model)?]
    };
    for m in &mut models {
        if let Some(v) = args.tactical_calc {
            m.ask_tactical(v)
                .map_err(|e| format!("--tactical-calc {v}: {e}"))?;
        }
        if let Some(v) = args.obs_format {
            m.ask_obs_format(v)
                .map_err(|e| format!("--obs-format {v}: {e}"))?;
        }
    }
    Ok(models)
}

fn seeds_of(path: &Path) -> Result<Vec<String>, String> {
    let e = |e: String| format!("{}: {e}", path.display());
    let raw = std::fs::read_to_string(path).map_err(|x| e(x.to_string()))?;
    let v: Value = serde_json::from_str(&raw).map_err(|x| e(x.to_string()))?;
    v["seeds"]
        .as_array()
        .ok_or_else(|| e("no seeds".into()))?
        .iter()
        .map(|s| {
            Ok(s.as_str()
                .ok_or_else(|| e("a seed is no string".into()))?
                .to_string())
        })
        .collect()
}

fn run(args: &Args) -> Result<(), String> {
    let _scope = sts2_e2e::build::Scope::enter(args.game_version);
    sts2_advisor::serve::install_engine();
    let seeds = seeds_of(&args.seeds)?;
    let (sink, done) = Sink::open(&args.out)?;
    let end = (args.start + args.count).min(seeds.len());
    let todo: Vec<(usize, &str)> = seeds
        .iter()
        .enumerate()
        .take(end)
        .skip(args.start)
        .filter(|(i, s)| i % args.shard.1 == args.shard.0 && !done.runs.contains(*s))
        .map(|(i, s)| (i, s.as_str()))
        .collect();
    let mut models = open_models(args).map_err(|e| format!("model: {e}"))?;
    eprintln!(
        "ooc_qwin_collect: {} {} {} fmt={} tac={} {} | {} runs to play ({} finished, {} decisions on file), {} at a time, {} worlds x up to {} candidates",
        character_name(args.character),
        args.game_mode.as_str(),
        args.game_version.as_str(),
        models[0].obs_format().ver,
        models[0].tactical().ver,
        models[0].backend(),
        todo.len(),
        done.runs.len(),
        done.decisions.len(),
        args.concurrent,
        args.worlds,
        args.cands,
    );
    models.truncate(todo.len().max(1));
    let shared = Shared {
        args,
        sink: Mutex::new(sink),
        done,
        started: AtomicUsize::new(0),
        evals: AtomicUsize::new(0),
        t0: Instant::now(),
    };
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for model in models {
            let (shared, next, todo) = (&shared, &next, &todo);
            std::thread::Builder::new()
                .name("qwin".into())
                .stack_size(16 << 20)
                .spawn_scoped(s, move || {
                    let _scope = sts2_e2e::build::Scope::enter(args.game_version);
                    while let Some(&(idx, seed)) = todo.get(next.fetch_add(1, Ordering::Relaxed)) {
                        if !shared.play(idx, seed, &model) {
                            break;
                        }
                    }
                })
                .expect("a thread");
        }
    });
    eprintln!(
        "ooc_qwin_collect: {} decisions, {} frames in {:.1}s",
        shared.started.load(Ordering::Relaxed),
        shared.evals.load(Ordering::Relaxed),
        shared.t0.elapsed().as_secs_f64(),
    );
    Ok(())
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let args = match parse(&argv) {
        Ok(Some(a)) => a,
        Ok(None) => {
            print!("{HELP}");
            return;
        }
        Err(e) => {
            eprintln!("ooc_qwin_collect: {e}\n\n{HELP}");
            std::process::exit(2)
        }
    };
    if let Err(e) = run(&args) {
        eprintln!("ooc_qwin_collect: {e}");
        std::process::exit(2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sts2_alphadefect::ad_search::Desc;
    use sts2_core::hashing::run_hash;

    /// A policy that needs no model: a hash of the frame picks the move.
    struct Hashed;

    impl Evaluator for Hashed {
        fn eval_many(&self, frames: &[&Frame]) -> Result<Vec<Output>, String> {
            Ok(frames
                .iter()
                .map(|f| {
                    let h = f
                        .header
                        .iter()
                        .chain(&f.ti)
                        .chain(&f.ci)
                        .fold(7, |h, &x| splitmix64(h ^ u64::from(x as u32)));
                    Output {
                        logits: (0..f.num_cands())
                            .map(|i| (splitmix64(h ^ i as u64) % 1000) as f32 / 250.0)
                            .collect(),
                        value: 0.0,
                        aux: [0.0; 2],
                        fh: Vec::new(),
                        surv: None,
                    }
                })
                .collect())
        }
    }

    fn args() -> Args {
        Args {
            worlds: 4,
            cands: 12,
            max_per_run: 100,
            p: Probs {
                card_reward: 1.0,
                map: 1.0,
                event: 1.0,
                shop: 1.0,
                card_select: 1.0,
                other: 1.0,
            },
            ..Args::default()
        }
    }

    fn walked(seed: &str) -> Walk {
        walk(seed, &args(), ObsState::default(), &Hashed).expect("a run")
    }

    fn root_of(w: &Walk, kind: Kind) -> &Root {
        w.roots
            .iter()
            .find(|r| r.frame.frame.header[hdr::DECISION] == kind as i32)
            .expect("such a decision")
    }

    /// World `w` of a decision is one world, whichever candidate is taken in
    /// it; other worlds and other decisions differ, and the root is not
    /// touched.
    #[test]
    fn a_world_is_the_same_for_every_candidate() {
        let _v = sts2_e2e::build::Scope::enter(GameVersion::V0_115_0);
        let w = walked("QWIN_CRN");
        let r = root_of(&w, Kind::Map);
        let dec = decision_seed("QWIN_CRN", r.step);
        let before = run_hash(&r.rm);
        let hash = |world| run_hash(&world_of(&r.rm, &r.host, dec, world).0);
        let worlds: BTreeSet<u64> = (0..16).map(hash).collect();
        assert_eq!(worlds.len(), 16, "two worlds are the same");
        assert_eq!((0..16).map(hash).collect::<BTreeSet<_>>(), worlds);
        assert_eq!(run_hash(&r.rm), before);
        let seeds = |step| -> BTreeSet<u32> {
            let dec = decision_seed("QWIN_CRN", step);
            (0..16).map(|w| world_seed(dec, w)).collect()
        };
        assert!(seeds(r.step).is_disjoint(&seeds(r.step + 1)));
    }

    /// A candidate's outcomes do not depend on the candidates rolled out
    /// beside it, nor on how the frames are split into calls.
    #[test]
    fn rollouts_are_paired_and_reproducible() {
        let _v = sts2_e2e::build::Scope::enter(GameVersion::V0_115_0);
        let w = walked("QWIN_CRN");
        let r = root_of(&w, Kind::CardReward);
        let a = args();
        let dec = decision_seed("QWIN_CRN", r.step);
        let first: Vec<usize> = branches(&r.keys, &r.out.probs(), r.best, a.cands)
            .iter()
            .map(|b| b.idx)
            .collect();
        assert!(first.len() > 1);
        let go = |first: &[usize], a: &Args| {
            roll_out(&r.rm, &r.host, first, dec, &Hashed, a)
                .expect("rollouts")
                .0
        };
        let all = go(&first, &a);
        assert!(
            all.iter().flatten().all(|e| matches!(e, End::Run { .. })),
            "{all:?}"
        );
        for (c, &i) in first.iter().enumerate() {
            let alone = Args {
                eval_batch: 3,
                ..a.clone()
            };
            assert_eq!(go(&[i], &alone)[0], all[c]);
        }
        let cut = Args {
            max_steps: 2,
            ..a.clone()
        };
        assert!(go(&first, &cut).iter().flatten().all(|e| *e == End::Cut));
    }

    /// Sampling is a function of (seed, step, floor), at the rate asked for,
    /// and each kind has its own.
    #[test]
    fn sampling_is_deterministic_and_stratified() {
        let n = |p: f64| {
            (0..8000)
                .filter(|&s| sampled("SEED", s, (s / 9) as i32, p))
                .count() as f64
                / 8000.0
        };
        assert_eq!((n(0.0), n(1.0)), (0.0, 1.0));
        for p in [0.25, 0.4, 0.5, 0.6] {
            assert!((n(p) - p).abs() < 0.025, "{} of {p}", n(p));
        }
        // What a lower rate samples, a higher one does too.
        assert!((0..500).all(|s| !sampled("A", s, 3, 0.25) || sampled("A", s, 3, 0.6)));
        let h = |seed, step, floor| decision_hash(seed, step, floor, SALT_SAMPLE);
        assert_eq!(h("A", 5, 3), h("A", 5, 3));
        let all = [h("A", 5, 3), h("B", 5, 3), h("A", 6, 3), h("A", 5, 4)];
        assert_eq!(all.iter().collect::<BTreeSet<_>>().len(), 4);
        let p = Args::default().p;
        let of = |k: Kind| p.of(k as i32);
        assert_eq!(
            [
                Kind::CardReward,
                Kind::Map,
                Kind::Event,
                Kind::Shop,
                Kind::CardSelect,
                Kind::RestSite,
                Kind::Rewards
            ]
            .map(of),
            [1.0, 0.6, 0.5, 0.4, 0.5, 0.25, 0.25]
        );
    }

    /// The cap keeps decisions from all over a run, whatever order they come
    /// in.
    #[test]
    fn the_cap_is_not_the_first_decisions() {
        let pick = |steps: &[usize]| {
            let mut kept = Vec::new();
            for &s in steps {
                keep_lowest(
                    &mut kept,
                    12,
                    decision_hash("SEED", s, 0, SALT_PRIORITY),
                    || s,
                );
            }
            kept.into_iter().map(|x| x.1).collect::<BTreeSet<_>>()
        };
        let steps: Vec<usize> = (0..200).collect();
        let a = pick(&steps);
        assert_eq!(a.len(), 12);
        assert!(
            a.iter().any(|&s| s < 100) && a.iter().any(|&s| s >= 100),
            "{a:?}"
        );
        let back: Vec<usize> = steps.iter().rev().copied().collect();
        assert_eq!(pick(&back), a);
        let mut none = Vec::new();
        keep_lowest(&mut none, 0, 1, || 1);
        assert!(none.is_empty());
    }

    #[test]
    fn branches_hold_the_best_and_merge_copies() {
        let key = |v: i32| Key(7, v, Desc::None, Desc::None, 0);
        // Candidates 1 and 3 are copies; the model's move is the second copy.
        let keys = [key(10), key(11), key(12), key(11), key(13)];
        let probs = [0.3, 0.1, 0.05, 0.15, 0.4];
        let idx = |n| -> Vec<usize> {
            branches(&keys, &probs, 3, n)
                .iter()
                .map(|b| b.idx)
                .collect()
        };
        assert_eq!(idx(12), [3, 4, 0, 2]);
        assert_eq!(idx(2), [3, 4]);
        let b = branches(&keys, &probs, 3, 12);
        assert!((b[0].prior - 0.25).abs() < 1e-12);
        assert_eq!(b.iter().filter(|b| b.is_best).count(), 1);
    }

    /// Every node of a map decision is a candidate, also where the frame
    /// keys of two are the same.
    #[test]
    fn map_nodes_of_one_type_stay_apart() {
        let _v = sts2_e2e::build::Scope::enter(GameVersion::V0_115_0);
        let (mut seen, mut merged) = (0, 0);
        for seed in ["QWIN_A", "QWIN_B", "QWIN_C", "QWIN_D"] {
            for r in &walked(seed).roots {
                let nodes = |keys: &[Key]| {
                    first_index(keys)
                        .iter()
                        .filter(|(_, i)| matches!(r.frame.choices[*i], RunChoice::Map { .. }))
                        .count()
                };
                let all = r
                    .frame
                    .choices
                    .iter()
                    .filter(|c| matches!(c, RunChoice::Map { .. }))
                    .count();
                if all > 0 {
                    seen += 1;
                    assert_eq!(nodes(&r.keys), all);
                    merged += usize::from(nodes(&frame_keys(&r.frame.frame)) < all);
                }
            }
        }
        assert!(seen > 0 && merged > 0, "{merged} of {seen}");
    }

    #[test]
    fn calls_fit_the_reply_buffer() {
        let sizes = |c: &[usize], most| -> Vec<usize> {
            calls(c, most).into_iter().map(|r| r.len()).collect()
        };
        assert!(sizes(&[], 8).is_empty());
        assert_eq!(sizes(&[5; 20], 8), [8, 8, 4]);
        assert_eq!(sizes(&[10; 192], 128), [128, 64]);
        // Crystal Sphere boards: big replies.
        assert!(sizes(&[194; 192], 128)
            .iter()
            .all(|&n| n * reply_cost(194) < 212_992));
        // One frame always goes.
        assert_eq!(sizes(&[100_000, 1], 8), [1, 1]);
    }

    /// The bytes on file are the pipe's: the header first, and the tactical
    /// block after the empty labels.
    #[test]
    fn frame_bytes_are_the_single_frame_pipes() {
        let mut f = Frame::default();
        f.header[0] = 27;
        f.header[3] = 1;
        f.ci.extend([0; obs::CAND_INTS]);
        f.cf.extend([0.5; obs::CAND_FEATS]);
        let bare = f.serialize();
        assert_eq!(frame_bytes(&f, 0), bare);
        f.xg = vec![0.1; obs::tac::GLOB];
        f.xc = vec![0.25; obs::tac::CAND];
        let b = frame_bytes(&f, 2);
        assert_eq!(b[..bare.len()], bare);
        let (n, extra) = b[bare.len()..].split_at(4);
        assert_eq!(
            u32::from_le_bytes(n.try_into().unwrap()) as usize,
            extra.len()
        );
        let v: Value = serde_json::from_slice(extra).unwrap();
        assert_eq!(v["tac"]["ver"], 2);
        assert_eq!(v["tac"]["g"][0].as_f64().map(|x| x as f32), Some(0.1));
        assert_eq!(v["tac"]["c"].as_array().map(Vec::len), Some(1));
    }

    /// A restart drops a line cut off by a kill and knows what is done.
    #[test]
    fn a_restart_resumes_after_the_last_whole_line() {
        let dir = std::env::temp_dir().join(format!("ooc_qwin_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("a.jsonl");
        let (mut s, done) = Sink::open(&out).unwrap();
        assert!(done.runs.is_empty() && done.decisions.is_empty());
        assert!(Sink::open(&out).is_err(), "two writers");
        s.decision(&mut json!({"seed": "A", "step": 4}), b"12345")
            .unwrap();
        s.decision(&mut json!({"seed": "A", "step": 9}), b"678")
            .unwrap();
        s.lines.write_all(b"{\"seed\": \"A\", \"st").unwrap();
        s.run(&json!({"seed": "B"})).unwrap();
        drop(s);
        let (mut s, done) = Sink::open(&out).unwrap();
        let want = [4, 9].map(|k| ("A".to_string(), k));
        assert_eq!(done.decisions, BTreeSet::from(want));
        assert_eq!(done.runs, BTreeSet::from(["B".to_string()]));
        s.decision(&mut json!({"seed": "A", "step": 11}), b"9")
            .unwrap();
        drop(s);
        let last = std::fs::read_to_string(&out).unwrap();
        let last: Value = serde_json::from_str(last.lines().last().unwrap()).unwrap();
        assert_eq!(
            (&last["frame_offset"], &last["frame_len"]),
            (&json!(8), &json!(1))
        );
        assert_eq!(
            std::fs::read(dir.join("a.frames.bin")).unwrap(),
            b"123456789"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_command_line() {
        let p = |s: &str| parse(&s.split_whitespace().map(str::to_string).collect::<Vec<_>>());
        let a = p(
            "--dread --character silent --p-map 0.1 --shard 1/4 --infer remote:s --concurrent 8",
        )
        .unwrap()
        .unwrap();
        assert!(a.game_mode == GameMode::Dread && a.character == CharacterId::Silent);
        assert_eq!((a.p.map, a.shard, a.concurrent), (0.1, (1, 4), 8));
        let d = p("").unwrap().unwrap();
        assert_eq!(
            (d.max_per_run, d.cands, d.worlds, d.max_steps),
            (12, 12, 16, 2500)
        );
        assert!(p("--help").unwrap().is_none());
        for bad in [
            "--p-map 1.5",
            "--shard 4/4",
            "--worlds",
            "--nope 1",
            "--character x",
        ] {
            assert!(p(bad).is_err(), "{bad}");
        }
    }
}
