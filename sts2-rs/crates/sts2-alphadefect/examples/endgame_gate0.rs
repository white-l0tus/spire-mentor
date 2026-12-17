//! Gate 0 of the endgame rollout leaf (design v5 §4.2 third item, §5.1 rank 5):
//! in the fights `run_eval` lost, is there a move at the turn two before the
//! death that the policy's own continuation would have won with?
//!
//! For each losing run of the `--tapes` files (`run_eval --record-actions`,
//! JSONL or `.gz`, `-` for stdin):
//!
//! 1. the tape is replayed as `run_eval` played it (`Host::observe` /
//!    `Host::step`), checked against the record (every action taken, the floor,
//!    each fight's floor and entry HP), and the run must end inside a fight;
//! 2. the first decision of the turn `--turns-before` turns before the death
//!    turn is restored (turn 1, `clamped`, when the fight was not longer);
//! 3. the top `--k` candidates by the policy's prior (equal moves as one, the
//!    tape's move always among them) are each played once in `--worlds` worlds
//!    of the fight search's reseed ([`ad_world::reseed`], seeds
//!    `decision_seed + w`: the same worlds for every candidate, nothing hidden
//!    carried over), then the greedy policy plays the fight out;
//! 4. the win rates are compared, paired over the worlds.
//!
//! The verdict is the design's: `GO` when at least 25% of the states have a
//! move other than the tape's that wins half of the worlds or more, `NO-GO`
//! under 10%, else `GRAY`. That rate takes the best of several noisy win rates,
//! so it reads high; `holdout` picks the move on one half of the worlds and
//! scores it on the other (not part of the verdict).
//!
//! A record's build and mode are its `game_version` / `game_mode`; a
//! `run_eval` record without them is a standard v0.114.0 run (only later
//! builds and other modes are written), anything else defaults to v0.115.0.
//! `--game-version` and `--game-mode` / `--dread` override the records.
//!
//! The rollouts of one state run in lockstep and ask the model together
//! ([`Model::eval_many`]); `--concurrent N` also audits N runs at a time over
//! one batching model, as `run_eval` does. With `--concurrent` the states and
//! the summary are the same as one at a time (up to the model's batch float
//! noise).
//!
//! ```text
//! cargo +1.99.1 run --release --example endgame_gate0 -- --tapes runs.jsonl \
//!     --infer aoti:DIR --concurrent 8 --out states.jsonl --summary-json gate0.json
//! ```

use std::collections::BTreeMap;
use std::io::{Read as _, Write as _};
use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use fool_alphadefect_adapter::obs::{Frame, ObsState};
use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_alphadefect::ad_search::{decision_seed, first_index, frame_keys};
use sts2_alphadefect::ad_world;
use sts2_alphadefect::model::{Model, Tactical};
use sts2_core::run_manager::{Phase, RunAction, RunManager};
use sts2_core::{GameMode, GameVersion};

/// The frame header's game-over, act and floor fields, and the host's
/// stuck/truncated one.
const HDR_OVER: usize = 4;
const HDR_ACT: usize = 6;
const HDR_FLOOR: usize = 7;
const HDR_STUCK: usize = 15;

#[derive(Debug)]
struct Args {
    tapes: Vec<PathBuf>,
    model: PathBuf,
    infer: String,
    game_version: Option<GameVersion>,
    game_mode: Option<GameMode>,
    turns_before: u16,
    k: usize,
    worlds: usize,
    max_states: usize,
    max_rollout_steps: usize,
    concurrent: usize,
    out: Option<PathBuf>,
    summary_json: Option<PathBuf>,
    verbose: bool,
}

const USAGE: &str =
    "endgame_gate0 --tapes FILE [FILE...] [--model ONNX] [--infer tract|remote:SOCKET|aoti:DIR[:GPU|:cpu]] \
     [--game-version v0.115.0|v0.114.0] [--game-mode standard|dread | --dread] [--turns-before 2] [--k 4] \
     [--worlds 16] [--max-states 200] [--max-rollout-steps 200] [--concurrent 1] [--out JSONL] \
     [--summary-json FILE] [-v]";

fn parse_from(v: &[String]) -> Result<Args, String> {
    let mut a = Args {
        tapes: Vec::new(),
        model: PathBuf::from("fool_v32260.onnx"),
        infer: "tract".into(),
        game_version: None,
        game_mode: None,
        turns_before: 2,
        k: 4,
        worlds: 16,
        max_states: 200,
        max_rollout_steps: 200,
        concurrent: 1,
        out: None,
        summary_json: None,
        verbose: false,
    };
    let mut i = 0;
    while i < v.len() {
        let flag = v[i].as_str();
        i += 1;
        match flag {
            "-v" | "--verbose" => a.verbose = true,
            "--dread" => a.game_mode = Some(GameMode::Dread),
            // Every value up to the next `--flag`.
            "--tapes" => {
                let n = a.tapes.len();
                while i < v.len() && !v[i].starts_with("--") && v[i] != "-v" {
                    a.tapes.push(PathBuf::from(&v[i]));
                    i += 1;
                }
                if a.tapes.len() == n {
                    return Err("--tapes needs a file".into());
                }
            }
            _ => {
                let value = v.get(i).ok_or_else(|| format!("{flag} needs a value"))?;
                i += 1;
                let bad = || format!("bad value for {flag}: {value}");
                let int = || value.parse::<usize>().map_err(|_| bad());
                match flag {
                    "--model" => a.model = PathBuf::from(value),
                    "--infer" => a.infer.clone_from(value),
                    "--game-version" => {
                        a.game_version = Some(version(value).ok_or_else(bad)?);
                    }
                    "--game-mode" => a.game_mode = Some(mode(value).ok_or_else(bad)?),
                    "--turns-before" => a.turns_before = value.parse().map_err(|_| bad())?,
                    "--k" => a.k = int()?,
                    "--worlds" => a.worlds = int()?,
                    "--max-states" => a.max_states = int()?,
                    "--max-rollout-steps" => a.max_rollout_steps = int()?,
                    "--concurrent" => a.concurrent = int()?,
                    "--out" => a.out = Some(PathBuf::from(value)),
                    "--summary-json" => a.summary_json = Some(PathBuf::from(value)),
                    _ => return Err(format!("unknown flag {flag}")),
                }
            }
        }
    }
    if a.tapes.is_empty() {
        return Err("--tapes is required".into());
    }
    if a.k < 2 || a.worlds == 0 || a.max_states == 0 || a.max_rollout_steps == 0 {
        return Err(
            "--k needs 2 or more; --worlds, --max-states, --max-rollout-steps 1 or more".into(),
        );
    }
    let batches = a.infer.starts_with("remote:") || a.infer.starts_with("aoti:");
    if a.concurrent == 0 || (a.concurrent > 1 && !batches) {
        return Err("--concurrent needs --infer remote:SOCKET or aoti:DIR".into());
    }
    Ok(a)
}

fn version(s: &str) -> Option<GameVersion> {
    match s.parse() {
        Ok(v @ (GameVersion::V0_114_0 | GameVersion::V0_115_0)) => Some(v),
        _ => None,
    }
}

fn mode(s: &str) -> Option<GameMode> {
    match GameMode::parse(s) {
        Some(m @ (GameMode::Standard | GameMode::Dread)) => Some(m),
        _ => None,
    }
}

/// The policy: the greedy read of each frame.
struct Read {
    probs: Vec<f64>,
    greedy: usize,
    v_pub: f32,
}

trait Policy {
    fn read(&self, frames: &[&Frame]) -> Result<Vec<Read>, String>;
    /// The tactical block the frames carry.
    fn block(&self) -> Tactical {
        Tactical::default()
    }
}

impl Policy for Model {
    fn read(&self, frames: &[&Frame]) -> Result<Vec<Read>, String> {
        Ok(self
            .eval_many(frames)?
            .iter()
            .map(|o| Read {
                probs: o.probs(),
                greedy: o.argmax(),
                v_pub: o.value,
            })
            .collect())
    }

    fn block(&self) -> Tactical {
        self.tactical()
    }
}

/// One losing run of a tape file.
#[derive(Clone, Debug)]
struct Tape {
    /// The tape file and the record's line in it.
    file: String,
    line: usize,
    seed: String,
    version: GameVersion,
    mode: GameMode,
    actions: Vec<usize>,
    /// The record, for the replay's checks.
    record: Value,
}

/// Why a record is not replayed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Skip {
    Unreadable,
    Won,
    Errored,
    Stuck,
    NoActions,
    OtherBuild,
}

impl Skip {
    fn name(self) -> &'static str {
        match self {
            Skip::Unreadable => "unreadable",
            Skip::Won => "won",
            Skip::Errored => "errored",
            Skip::Stuck => "stuck",
            Skip::NoActions => "no_actions",
            Skip::OtherBuild => "unsupported_version_or_mode",
        }
    }
}

/// A tape line as a losing run, or why it is not one.
fn tape_of(line: &str, file: &str, n: usize, args: &Args) -> Result<Tape, Skip> {
    let r: Value = serde_json::from_str(line).map_err(|_| Skip::Unreadable)?;
    let truthy = |v: &Value| {
        v.as_bool()
            .unwrap_or_else(|| v.as_i64().is_some_and(|x| x != 0))
    };
    let won = r
        .get("won")
        .or_else(|| r.get("win"))
        .ok_or(Skip::Unreadable)?;
    if truthy(won) {
        return Err(Skip::Won);
    }
    if ["err", "error"]
        .iter()
        .any(|k| r.get(*k).is_some_and(|v| !v.is_null()))
    {
        return Err(Skip::Errored);
    }
    if r.get("stuck").is_some_and(truthy) {
        return Err(Skip::Stuck);
    }
    let actions: Vec<usize> = r
        .get("actions")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .and_then(|a| {
            a.iter()
                .map(|x| x.as_u64().and_then(|x| usize::try_from(x).ok()))
                .collect()
        })
        .ok_or(Skip::NoActions)?;
    let seed = r
        .get("seed")
        .and_then(Value::as_str)
        .ok_or(Skip::Unreadable)?
        .to_string();
    let game_version = match (args.game_version, r.get("game_version")) {
        (Some(v), _) => v,
        (None, Some(v)) => v.as_str().and_then(version).ok_or(Skip::OtherBuild)?,
        // `run_eval` writes the build only after v0.114.0.
        (None, None) if r.get("mode").is_some() => GameVersion::V0_114_0,
        (None, None) => GameVersion::V0_115_0,
    };
    let game_mode = match (args.game_mode, r.get("game_mode")) {
        (Some(m), _) => m,
        (None, Some(m)) => m.as_str().and_then(mode).ok_or(Skip::OtherBuild)?,
        (None, None) => GameMode::Standard,
    };
    Ok(Tape {
        file: file.to_string(),
        line: n,
        seed,
        version: game_version,
        mode: game_mode,
        actions,
        record: r,
    })
}

/// The text of a tape file: `-` is stdin, `.gz` is unpacked.
fn read_tape_file(path: &std::path::Path) -> Result<String, String> {
    let fail = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut text = String::new();
    if path.as_os_str() == "-" {
        std::io::stdin().read_to_string(&mut text).map_err(fail)?;
    } else if path.extension().is_some_and(|e| e == "gz") {
        flate2::read::MultiGzDecoder::new(std::fs::File::open(path).map_err(fail)?)
            .read_to_string(&mut text)
            .map_err(fail)?;
    } else {
        text = std::fs::read_to_string(path).map_err(fail)?;
    }
    Ok(text)
}

/// The turn to restore and whether the fight was too short for it.
fn target_turn(death_turn: u16, turns_before: u16) -> (u16, bool) {
    (
        death_turn.saturating_sub(turns_before).max(1),
        death_turn <= turns_before,
    )
}

/// The snapshot of `turns` (ascending) to restore for `target`: the last turn
/// not after it, else the first.
fn pick_turn(turns: &[u16], target: u16) -> Option<usize> {
    (!turns.is_empty()).then(|| turns.iter().rposition(|&t| t <= target).unwrap_or(0))
}

fn fighting(rm: &RunManager) -> bool {
    rm.phase() == Phase::Combat && rm.combat.as_ref().is_some_and(|c| !c.is_over)
}

/// Current over maximum HP of the enemies alive.
fn enemy_hp_frac(c: &sts2_core::CombatState) -> Option<f64> {
    let (hp, max) = c
        .enemy_uids
        .iter()
        .filter_map(|u| c.creatures.iter().find(|x| x.id == u.0))
        .filter(|x| x.current_hp > 0)
        .fold((0i64, 0i64), |(h, m), x| {
            (h + i64::from(x.current_hp), m + i64::from(x.max_hp))
        });
    (max > 0).then(|| hp as f64 / max as f64)
}

/// The first decision of one turn of a fight.
struct Snap {
    host: Host,
    rm: RunManager,
    step: usize,
    turn: u16,
    act: i32,
    floor: i32,
    /// Candidates on offer (a later decision of the turn replaces a forced one).
    n: usize,
}

/// The state a losing run is audited at.
struct State {
    snap: Snap,
    seed: String,
    played: usize,
    room: &'static str,
    /// Boss fights of Act 3 up to and with this one.
    act3_bosses: usize,
    death_turn: u16,
    clamped: bool,
    enemy_hp_frac_at_death: Option<f64>,
}

impl State {
    fn boss3_first(&self) -> bool {
        self.room == "Boss" && self.snap.act == 2 && self.act3_bosses == 1
    }

    fn category(&self) -> &'static str {
        match (self.room, self.snap.act, self.act3_bosses) {
            ("Boss", 2, 1) => "Boss3_first",
            ("Boss", 2, _) => "Boss3_second",
            ("Boss", ..) => "Boss_other",
            ("Elite", ..) => "Elite",
            _ => "Monster",
        }
    }
}

/// What a replayed tape came to.
enum Replayed {
    /// Died in a fight.
    Fatal(Box<State>),
    /// Lost outside a fight.
    OutsideFight,
    /// The engine did not play the tape back.
    Mismatch(String),
}

/// Replay `tape` as `run_eval` played it, keeping each turn's first decision of
/// the fight under way, and restore the turn `turns_before` the death turn.
fn replay(tape: &Tape, tactical: Tactical, turns_before: u16) -> Replayed {
    std::panic::catch_unwind(AssertUnwindSafe(|| {
        replay_inner(tape, tactical, turns_before).unwrap_or_else(Replayed::Mismatch)
    }))
    .unwrap_or_else(|_| Replayed::Mismatch("engine panicked".into()))
}

fn replay_inner(tape: &Tape, tactical: Tactical, turns_before: u16) -> Result<Replayed, String> {
    let cfg = RunConfig {
        seed: tape.seed.clone(),
        ascension: 10,
        stall_turns: 20,
        loop_cut: true,
        route_summary: true,
    };
    let mut carry = ObsState::default();
    tactical.arm(&mut carry);
    let (mut host, mut rm) = Host::new_run_after_mode(carry, &cfg, tape.mode)?;
    let mut steps = 0usize;
    let mut stepped = false;
    // The fight under way: its floor, room and snapshots.
    let mut in_fight = false;
    let mut fight_floor = 0i32;
    let mut room = "Monster";
    let mut snaps: Vec<Snap> = Vec::new();
    // `(floor, entry HP)` of every fight, and the Act 3 boss fights so far.
    let mut fights: Vec<(i64, i64)> = Vec::new();
    let mut act3_bosses = 0usize;
    let (floor, over_won) = loop {
        let f = host
            .observe(&mut rm, stepped)
            .map_err(|e| format!("observe at step {steps}: {e}"))?;
        let h = &f.frame.header;
        if f.choices.is_empty() || h[HDR_OVER] != 0 {
            break (h[HDR_FLOOR], rm.run_state.player_won);
        }
        let now = fighting(&rm);
        if now && (!in_fight || h[HDR_FLOOR] != fight_floor) {
            let c = rm.combat.as_ref().expect("a fight");
            room = if c.is_boss {
                "Boss"
            } else if c.is_elite {
                "Elite"
            } else {
                "Monster"
            };
            act3_bosses += usize::from(room == "Boss" && h[HDR_ACT] == 2);
            fight_floor = h[HDR_FLOOR];
            fights.push((i64::from(fight_floor), i64::from(rm.run_state.current_hp)));
            snaps.clear();
        }
        in_fight = now;
        if now {
            let turn = rm.combat.as_ref().expect("a fight").turn_number();
            let n = f.choices.len();
            let replaces_forced = match snaps.last() {
                Some(s) if s.turn == turn => Some(s.n < 2 && n > 1),
                _ => None,
            };
            if replaces_forced != Some(false) {
                if replaces_forced == Some(true) {
                    snaps.pop();
                }
                snaps.push(Snap {
                    host: host.clone(),
                    rm: rm.clone(),
                    step: steps,
                    turn,
                    act: h[HDR_ACT],
                    floor: h[HDR_FLOOR],
                    n,
                });
            }
        }
        let Some(&a) = tape.actions.get(steps) else {
            return Err(format!("the tape ends at step {steps} and the run goes on"));
        };
        host.step(&mut rm, a)
            .map_err(|e| format!("step {steps}: {e}"))?;
        stepped = true;
        steps += 1;
    };
    // The record's own account of the run.
    if steps != tape.actions.len() {
        return Err(format!(
            "the run ended at step {steps} of {}",
            tape.actions.len()
        ));
    }
    if over_won {
        return Err("the replay won".into());
    }
    let r = &tape.record;
    if let Some(want) = r.get("floor").and_then(Value::as_i64) {
        if want != i64::from(floor) {
            return Err(format!("floor {floor}, the record's {want}"));
        }
    }
    if let Some(want) = r.get("fights").and_then(Value::as_array) {
        let want: Vec<(i64, i64)> = want
            .iter()
            .map(|f| {
                (
                    f["floor"].as_i64().unwrap_or(-1),
                    f["hp0"].as_i64().unwrap_or(-1),
                )
            })
            .collect();
        if want != fights {
            return Err(format!("fights {fights:?}, the record's {want:?}"));
        }
    }
    // Died with the fight still under way.
    let dead = rm
        .combat
        .as_ref()
        .is_some_and(|c| !(c.is_over && c.player_won));
    if !(in_fight && dead) || snaps.is_empty() {
        return Ok(Replayed::OutsideFight);
    }
    let c = rm.combat.as_ref().expect("the fatal fight");
    let last = snaps.last().map_or(1, |s| s.turn);
    let death_turn = c.turn_number().max(last);
    let (target, clamped) = target_turn(death_turn, turns_before);
    let turns: Vec<u16> = snaps.iter().map(|s| s.turn).collect();
    let at = pick_turn(&turns, target).ok_or("no decision in the fatal fight")?;
    let at_death = enemy_hp_frac(c);
    let snap = snaps.swap_remove(at);
    let played = tape.actions[snap.step];
    Ok(Replayed::Fatal(Box::new(State {
        snap,
        seed: tape.seed.clone(),
        played,
        room,
        act3_bosses,
        death_turn,
        clamped,
        enemy_hp_frac_at_death: at_death,
    })))
}

/// The candidates to evaluate: the top `k` by prior, equal moves (one of
/// `keys`) as one with their priors summed, the played move among them (in the
/// last place when it is not in the top). `(candidate index, prior)`, by prior.
fn candidates<K: PartialEq>(
    keys: &[(K, usize)],
    key_of: &[K],
    probs: &[f64],
    played: usize,
    k: usize,
) -> Vec<(usize, f64)> {
    let mut all: Vec<(usize, f64)> = keys
        .iter()
        .map(|(key, first)| {
            let prior = key_of
                .iter()
                .zip(probs)
                .filter(|(x, _)| *x == key)
                .map(|(_, p)| p)
                .sum();
            // The played copy stands for its group.
            let rep = if key_of[played] == *key {
                played
            } else {
                *first
            };
            (rep, prior)
        })
        .collect();
    all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let at = all.iter().position(|c| c.0 == played);
    if let Some(at) = at.filter(|&at| at >= k) {
        all.swap(k - 1, at);
    }
    all.truncate(k);
    all
}

/// One candidate in one world.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Outcome {
    won: bool,
    end_hp: i32,
    pots_used: i32,
    steps: usize,
    /// Cut by `--max-rollout-steps` or the host's stall limits: a loss.
    capped: bool,
}

struct Rollout {
    host: Host,
    rm: RunManager,
    out: Outcome,
    done: bool,
}

impl Rollout {
    fn step(&mut self, i: usize) -> Result<(), String> {
        self.out.pots_used += i32::from(matches!(
            self.host.actions().get(i),
            Some(RunAction::DrinkPotion { .. })
        ));
        self.host.step(&mut self.rm, i)?;
        self.out.steps += 1;
        Ok(())
    }

    /// `over`: the fight is over (won, unless the run is lost).
    fn finish(&mut self, over: bool, capped: bool) {
        let rs = &self.rm.run_state;
        let lost = rs.is_over && !rs.player_won
            || self
                .rm
                .combat
                .as_ref()
                .is_some_and(|c| c.is_over && !c.player_won);
        self.done = true;
        self.out.capped = capped;
        self.out.end_hp = rs.current_hp.max(0);
        self.out.won = over && !capped && !lost && rs.current_hp > 0;
    }
}

/// Play `first` from the state in each world, then the greedy policy until the
/// fight is over: one outcome per `(candidate, world)`, `[candidate][world]`.
/// The rollouts run in lockstep, so the model reads them together.
fn rollouts(
    state: &State,
    firsts: &[usize],
    worlds: usize,
    max_steps: usize,
    policy: &dyn Policy,
) -> Result<Vec<Vec<Outcome>>, String> {
    let floor = state.snap.floor;
    let dec = decision_seed(&state.seed, state.snap.step);
    let mut all: Vec<Rollout> = Vec::with_capacity(firsts.len() * worlds);
    for &first in firsts {
        for w in 0..worlds {
            let mut host = state.snap.host.clone();
            let mut rm = state.snap.rm.clone();
            ad_world::reseed(&mut rm, dec.wrapping_add(w as u32));
            // The clone stands on the decision it observed; encoding it again
            // leaves the latches as they are.
            host.reobserve(&mut rm)?;
            let mut r = Rollout {
                host,
                rm,
                out: Outcome::default(),
                done: false,
            };
            r.step(first)?;
            all.push(r);
        }
    }
    loop {
        // The rollouts waiting for the model, with their frames.
        let mut waiting: Vec<(usize, Frame)> = Vec::new();
        for (j, r) in all.iter_mut().enumerate() {
            // Forced moves are taken at once, as `run_eval` takes them.
            while !r.done {
                if !fighting(&r.rm) {
                    r.finish(true, false);
                    break;
                }
                if r.out.steps >= max_steps {
                    r.finish(false, true);
                    break;
                }
                let f = r.host.observe(&mut r.rm, true)?;
                // The next fight under way: this one was won.
                let left = !fighting(&r.rm) || f.frame.header[HDR_FLOOR] != floor;
                if f.frame.header[HDR_STUCK] != 0 {
                    r.finish(false, true);
                } else if f.choices.is_empty() || f.frame.header[HDR_OVER] != 0 || left {
                    r.finish(left, false);
                } else if f.choices.len() == 1 {
                    r.step(0)?;
                } else {
                    waiting.push((j, f.frame));
                    break;
                }
            }
        }
        if waiting.is_empty() {
            break;
        }
        let frames: Vec<&Frame> = waiting.iter().map(|(_, f)| f).collect();
        let reads = policy.read(&frames)?;
        for ((j, _), read) in waiting.iter().zip(reads) {
            all[*j].step(read.greedy)?;
        }
    }
    let mut it = all.into_iter().map(|r| r.out);
    Ok(firsts
        .iter()
        .map(|_| it.by_ref().take(worlds).collect())
        .collect())
}

/// Mean and t of `alt - played` over the worlds. No spread: an infinite t with
/// the mean's sign, 0 for no difference.
fn paired(alt: &[bool], played: &[bool]) -> (f64, f64) {
    let d: Vec<f64> = alt
        .iter()
        .zip(played)
        .map(|(&a, &p)| f64::from(i32::from(a) - i32::from(p)))
        .collect();
    let n = d.len() as f64;
    if d.is_empty() {
        return (0.0, 0.0);
    }
    let mean = d.iter().sum::<f64>() / n;
    let var = if d.len() > 1 {
        d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)
    } else {
        0.0
    };
    let t = if var > 0.0 {
        mean / (var / n).sqrt()
    } else if d.len() > 1 && mean != 0.0 {
        f64::INFINITY.copysign(mean)
    } else {
        0.0
    };
    (mean, t)
}

fn rate(w: &[bool]) -> f64 {
    w.iter().filter(|&&x| x).count() as f64 / w.len().max(1) as f64
}

/// The alternative (not the played one) with the most wins in the worlds
/// `pick` takes; ties to the higher prior (the earlier).
fn best_alt(wins: &[Vec<bool>], played: usize, pick: impl Fn(usize) -> bool) -> Option<usize> {
    let count = |w: &[bool]| w.iter().enumerate().filter(|(i, &x)| pick(*i) && x).count();
    (0..wins.len())
        .filter(|&c| c != played)
        .max_by_key(|&c| (count(&wins[c]), std::cmp::Reverse(c)))
}

/// Two-fold hold-out: the alternative picked on one half of the worlds, its
/// and the played move's win rates on the other, both ways averaged.
fn holdout(wins: &[Vec<bool>], played: usize) -> Option<(f64, f64)> {
    let n = wins.get(played)?.len();
    if n < 2 {
        return None;
    }
    let mut sum = (0.0, 0.0);
    for half in 0..2 {
        let alt = best_alt(wins, played, |w| w % 2 == half)?;
        let other = |c: usize| {
            let w: Vec<bool> = wins[c].iter().skip(1 - half).step_by(2).copied().collect();
            rate(&w)
        };
        sum.0 += other(alt);
        sum.1 += other(played);
    }
    Some((sum.0 / 2.0, sum.1 / 2.0))
}

/// What a state's numbers come to, for the summary.
#[derive(Clone, Debug, Default)]
struct Row {
    category: &'static str,
    enemy_hp_frac: f64,
    enemy_hp_frac_at_death: f64,
    clamped: bool,
    played_wr: f64,
    /// 0 with no alternative on offer.
    best_alt_wr: f64,
    has_alt: bool,
    paired_diff: f64,
    beats_2se: bool,
    /// `(alternative, played)` on the held-out worlds.
    holdout: Option<(f64, f64)>,
    capped: usize,
}

impl Row {
    fn alt_ge_50(&self) -> bool {
        self.has_alt && self.best_alt_wr >= 0.5
    }
}

fn mean(it: impl Iterator<Item = f64>) -> Value {
    let v: Vec<f64> = it.collect();
    if v.is_empty() {
        Value::Null
    } else {
        json!(v.iter().sum::<f64>() / v.len() as f64)
    }
}

/// The headline numbers of a set of states.
fn group(rows: &[&Row]) -> Value {
    let frac = |num: usize, den: usize| {
        if den == 0 {
            Value::Null
        } else {
            json!(num as f64 / den as f64)
        }
    };
    let n = rows.len();
    let low: Vec<&&Row> = rows.iter().filter(|r| r.played_wr < 0.5).collect();
    json!({
        "states": n,
        "alt_ge_50_rate": frac(rows.iter().filter(|r| r.alt_ge_50()).count(), n),
        "played_lt_50_states": low.len(),
        "alt_ge_50_when_played_lt_50": frac(low.iter().filter(|r| r.alt_ge_50()).count(), low.len()),
        // The share of all states where the played move is under half and an
        // alternative is not: the part a rollout leaf could turn around.
        "alt_ge_50_and_played_lt_50_rate": frac(low.iter().filter(|r| r.alt_ge_50()).count(), n),
        "alt_beats_played_2se_rate": frac(rows.iter().filter(|r| r.beats_2se).count(), n),
        "mean_played_wr": mean(rows.iter().map(|r| r.played_wr)),
        "mean_best_alt_wr": mean(rows.iter().filter(|r| r.has_alt).map(|r| r.best_alt_wr)),
        "mean_gain": mean(rows.iter().filter(|r| r.has_alt).map(|r| r.paired_diff)),
        "holdout": {
            "alt_ge_50_rate": frac(rows.iter().filter(|r| r.holdout.is_some_and(|h| h.0 >= 0.5)).count(), n),
            "mean_alt_wr": mean(rows.iter().filter_map(|r| r.holdout.map(|h| h.0))),
            "mean_gain": mean(rows.iter().filter_map(|r| r.holdout.map(|h| h.0 - h.1))),
        },
    })
}

fn verdict(rows: &[Row]) -> &'static str {
    if rows.is_empty() {
        return "NO-DATA";
    }
    let rate = rows.iter().filter(|r| r.alt_ge_50()).count() as f64 / rows.len() as f64;
    if rate >= 0.25 {
        "GO"
    } else if rate < 0.10 {
        "NO-GO"
    } else {
        "GRAY"
    }
}

fn summary(rows: &[Row]) -> Value {
    let by = |f: &dyn Fn(&Row) -> bool| group(&rows.iter().filter(|r| f(r)).collect::<Vec<_>>());
    let mut rooms = serde_json::Map::new();
    for name in [
        "Boss3_first",
        "Boss3_second",
        "Boss_other",
        "Elite",
        "Monster",
    ] {
        rooms.insert(name.into(), by(&|r| r.category == name));
    }
    let mut v = group(&rows.iter().collect::<Vec<_>>());
    v["states_audited"] = json!(rows.len());
    v["clamped_states"] = json!(rows.iter().filter(|r| r.clamped).count());
    v["capped_rollouts"] = json!(rows.iter().map(|r| r.capped).sum::<usize>());
    v["by_room_type"] = Value::Object(rooms);
    v["by_enemy_hp_frac"] = json!({
        "close_le_0.25": by(&|r| r.enemy_hp_frac <= 0.25),
        "over_0.25": by(&|r| r.enemy_hp_frac > 0.25),
    });
    // The design's "close loss": the enemies' HP when the run died.
    v["by_enemy_hp_frac_at_death"] = json!({
        "close_le_0.25": by(&|r| r.enemy_hp_frac_at_death <= 0.25),
        "over_0.25": by(&|r| r.enemy_hp_frac_at_death > 0.25),
    });
    v["verdict"] = json!(verdict(rows));
    v
}

/// The move as text: the engine's action, with the card it plays.
fn describe(host: &Host, rm: &RunManager, i: usize) -> String {
    let Some(a) = host.actions().get(i) else {
        return format!("candidate {i}");
    };
    let card = match (a, rm.combat.as_ref()) {
        (RunAction::PlayCard { hand_idx, .. }, Some(c)) => c
            .player
            .hand
            .get(*hand_idx)
            .and_then(|&u| sts2_core::card_by_uid(&c.cards, u))
            .map(|x| format!(" {:?}{}", x.card_id, if x.upgraded { "+" } else { "" })),
        _ => None,
    };
    format!("{a:?}{}", card.unwrap_or_default())
}

/// Audit one state: the prior, the candidates, the rollouts.
fn audit(state: &State, policy: &dyn Policy, args: &Args) -> Result<(Value, Row), String> {
    let t0 = Instant::now();
    let mut host = state.snap.host.clone();
    let mut rm = state.snap.rm.clone();
    let f = host.reobserve(&mut rm)?;
    let read = policy.read(&[&f.frame])?.remove(0);
    let keys = frame_keys(&f.frame);
    if keys.len() != read.probs.len() || state.played >= keys.len() {
        return Err("the frame's candidates do not fit".into());
    }
    let cands = candidates(
        &first_index(&keys),
        &keys,
        &read.probs,
        state.played,
        args.k,
    );
    let firsts: Vec<usize> = cands.iter().map(|c| c.0).collect();
    let outs = rollouts(state, &firsts, args.worlds, args.max_rollout_steps, policy)?;
    let played = firsts
        .iter()
        .position(|&c| c == state.played)
        .ok_or("the played move is not evaluated")?;
    let wins: Vec<Vec<bool>> = outs
        .iter()
        .map(|o| o.iter().map(|x| x.won).collect())
        .collect();
    let alt = best_alt(&wins, played, |_| true);
    let (diff, t) = alt.map_or((0.0, 0.0), |a| paired(&wins[a], &wins[played]));
    let c = state.snap.rm.combat.as_ref().ok_or("no fight")?;
    let frac = enemy_hp_frac(c);
    let row = Row {
        category: state.category(),
        enemy_hp_frac: frac.unwrap_or(0.0),
        enemy_hp_frac_at_death: state.enemy_hp_frac_at_death.unwrap_or(0.0),
        clamped: state.clamped,
        played_wr: rate(&wins[played]),
        best_alt_wr: alt.map_or(0.0, |a| rate(&wins[a])),
        has_alt: alt.is_some(),
        paired_diff: diff,
        beats_2se: diff > 0.0 && t >= 2.0,
        holdout: holdout(&wins, played),
        capped: outs.iter().flatten().filter(|o| o.capped).count(),
    };
    let candidates: Vec<Value> = cands
        .iter()
        .zip(&outs)
        .map(|(&(i, prior), o)| {
            let n = o.len() as f64;
            let avg = |f: &dyn Fn(&Outcome) -> f64| o.iter().map(f).sum::<f64>() / n;
            json!({
                "action": i,
                "desc": describe(&state.snap.host, &state.snap.rm, i),
                "prior": prior,
                "is_played": i == state.played,
                "wr": avg(&|x| f64::from(u8::from(x.won))),
                "won": o.iter().map(|x| u8::from(x.won)).collect::<Vec<_>>(),
                "end_hp": o.iter().map(|x| x.end_hp).collect::<Vec<_>>(),
                "pots_used": o.iter().map(|x| x.pots_used).collect::<Vec<_>>(),
                "steps": o.iter().map(|x| x.steps).collect::<Vec<_>>(),
                "capped": o.iter().filter(|x| x.capped).count(),
            })
        })
        .collect();
    let v = json!({
        "seed": state.seed,
        "step": state.snap.step,
        "floor": state.snap.floor,
        "act": state.snap.act,
        "room_type": state.room,
        "category": row.category,
        "boss3_first": state.boss3_first(),
        "player_hp": c.player.current_hp,
        "player_max_hp": c.player.max_hp,
        "enemy_hp_frac": frac,
        "enemy_hp_frac_at_death": state.enemy_hp_frac_at_death,
        "n_potions": c.player.potions.len(),
        "death_round": state.death_turn,
        "restored_round": state.snap.turn,
        "clamped": state.clamped,
        "v_pub": read.v_pub,
        "played_action": state.played,
        "best_alt_action": alt.map(|a| firsts[a]),
        "played_wr": row.played_wr,
        "best_alt_wr": alt.map(|_| row.best_alt_wr),
        "paired_diff": alt.map(|_| row.paired_diff),
        // Null when the worlds have no spread (infinite t) or with no alternative.
        "paired_t": alt.map(|_| t).filter(|t| t.is_finite()),
        "beats_2se": row.beats_2se,
        "holdout_alt_wr": row.holdout.map(|h| h.0),
        "holdout_played_wr": row.holdout.map(|h| h.1),
        "candidates": candidates,
        "s": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
    });
    Ok((v, row))
}

/// One record's result.
enum Record {
    Skipped(Skip),
    OutsideFight,
    Mismatch(String),
    /// The audit failed (the model or the engine in a rollout).
    Failed(String),
    Audited(Box<(Value, Row)>),
}

fn process(input: &Result<Tape, Skip>, policy: &dyn Policy, args: &Args) -> Record {
    let tape = match input {
        Ok(t) => t,
        Err(s) => return Record::Skipped(*s),
    };
    // The table build is set per thread.
    let _scope = sts2_e2e::build::Scope::enter(tape.version);
    let state = match replay(tape, policy.block(), args.turns_before) {
        Replayed::Fatal(s) => s,
        Replayed::OutsideFight => return Record::OutsideFight,
        Replayed::Mismatch(why) => {
            return Record::Mismatch(format!(
                "{}:{} seed {}: {why}",
                tape.file, tape.line, tape.seed
            ))
        }
    };
    let got = std::panic::catch_unwind(AssertUnwindSafe(|| audit(&state, policy, args)))
        .unwrap_or_else(|_| Err("engine panicked".into()));
    match got {
        Ok((mut v, row)) => {
            v["tape"] = json!(tape.file);
            v["line"] = json!(tape.line);
            v["game_version"] = json!(tape.version.as_str());
            v["game_mode"] = json!(tape.mode.as_str());
            Record::Audited(Box::new((v, row)))
        }
        Err(e) => Record::Failed(format!(
            "{}:{} seed {}: {e}",
            tape.file, tape.line, tape.seed
        )),
    }
}

/// The counts and rows of the records taken, in input order up to the
/// `max_states`-th audited state.
struct Ledger {
    next: usize,
    pending: BTreeMap<usize, Record>,
    rows: Vec<Row>,
    skipped: BTreeMap<&'static str, usize>,
    outside: usize,
    mismatches: usize,
    failed: usize,
    records: usize,
    max_states: usize,
    out: Option<std::fs::File>,
    verbose: bool,
}

impl Ledger {
    fn new(max_states: usize, out: Option<std::fs::File>, verbose: bool) -> Self {
        Self {
            next: 0,
            pending: BTreeMap::new(),
            rows: Vec::new(),
            skipped: BTreeMap::new(),
            outside: 0,
            mismatches: 0,
            failed: 0,
            records: 0,
            max_states,
            out,
            verbose,
        }
    }

    fn full(&self) -> bool {
        self.rows.len() >= self.max_states
    }

    /// Take record `i`'s result, and every one that now follows in order.
    fn add(&mut self, i: usize, r: Record) {
        self.pending.insert(i, r);
        while let Some(r) = self.pending.remove(&self.next) {
            self.next += 1;
            if self.full() {
                continue;
            }
            self.records += 1;
            match r {
                Record::Skipped(s) => *self.skipped.entry(s.name()).or_default() += 1,
                Record::OutsideFight => self.outside += 1,
                Record::Mismatch(why) => {
                    self.mismatches += 1;
                    eprintln!("endgame_gate0: replay mismatch: {why}");
                }
                Record::Failed(why) => {
                    self.failed += 1;
                    eprintln!("endgame_gate0: audit failed: {why}");
                }
                Record::Audited(b) => {
                    let (v, row) = *b;
                    if let Some(f) = &mut self.out {
                        writeln!(f, "{v}").expect("write");
                        f.flush().expect("flush");
                    }
                    if self.verbose {
                        eprintln!(
                            "{} {} {} floor {} turn {}/{} played {} alt {} ({}s)",
                            self.rows.len(),
                            v["seed"],
                            v["category"],
                            v["floor"],
                            v["restored_round"],
                            v["death_round"],
                            v["played_wr"],
                            v["best_alt_wr"],
                            v["s"]
                        );
                    }
                    self.rows.push(row);
                }
            }
        }
    }
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let fail = |e: String| -> ! {
        eprintln!("endgame_gate0: {e}\n{USAGE}");
        std::process::exit(2)
    };
    let args = parse_from(&v).unwrap_or_else(|e| fail(e));
    // As `run_eval`: one core per process unless told otherwise.
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        std::env::set_var("RAYON_NUM_THREADS", "1");
    }
    sts2_core::event_log::arm_new_combats(true);
    sts2_advisor::serve::install_engine();
    let mut inputs: Vec<Result<Tape, Skip>> = Vec::new();
    let mut other_engine = 0usize;
    for path in &args.tapes {
        let text = read_tape_file(path).unwrap_or_else(|e| fail(e));
        let file = path.display().to_string();
        for (n, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let t = tape_of(line, &file, n + 1, &args);
            if let Ok(t) = &t {
                other_engine += usize::from(t.record.get("engine").is_some_and(|e| {
                    e["core"] != json!(sts2_core::SRC_HASH)
                        || e["content"] != json!(sts2_content::SRC_HASH)
                }));
            }
            inputs.push(t);
        }
    }
    if other_engine > 0 {
        eprintln!(
            "endgame_gate0: {other_engine} losing tapes were recorded on other engine sources \
             (replay mismatches are counted)"
        );
    }
    let models = if args.concurrent > 1 {
        Model::open_shared(&args.infer, args.concurrent)
    } else {
        Model::open(&args.infer, &args.model).map(|m| vec![m])
    }
    .unwrap_or_else(|e| fail(format!("model: {e}")));
    let out = args.out.as_ref().map(|p| {
        std::fs::File::create(p).unwrap_or_else(|e| fail(format!("{}: {e}", p.display())))
    });
    let ledger = Mutex::new(Ledger::new(args.max_states, out, args.verbose));
    let next = AtomicUsize::new(0);
    let t0 = Instant::now();
    std::thread::scope(|s| {
        for model in models {
            let (ledger, next, inputs, args) = (&ledger, &next, &inputs, &args);
            std::thread::Builder::new()
                .name("audit".into())
                .stack_size(16 << 20)
                .spawn_scoped(s, move || loop {
                    if ledger.lock().expect("a worker panicked").full() {
                        break;
                    }
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(input) = inputs.get(i) else {
                        break;
                    };
                    let r = process(input, &model, args);
                    ledger.lock().expect("a worker panicked").add(i, r);
                })
                .expect("a worker thread");
        }
    });
    let l = ledger.into_inner().expect("a worker panicked");
    let mut report = summary(&l.rows);
    report["records_read"] = json!(l.records);
    report["skipped"] = json!(l.skipped);
    report["non_combat_deaths"] = json!(l.outside);
    report["replay_mismatches"] = json!(l.mismatches);
    report["audit_failures"] = json!(l.failed);
    report["other_engine_tapes"] = json!(other_engine);
    report["worlds"] = json!(args.worlds);
    report["k"] = json!(args.k);
    report["turns_before"] = json!(args.turns_before);
    report["max_rollout_steps"] = json!(args.max_rollout_steps);
    report["infer"] = json!(args.infer);
    report["model"] = if args.infer.contains(':') {
        Value::Null
    } else {
        json!(args.model)
    };
    report["s"] = json!((t0.elapsed().as_secs_f64() * 10.0).round() / 10.0);
    println!(
        "{}",
        serde_json::to_string_pretty(&report).expect("a JSON report")
    );
    eprintln!(
        "endgame_gate0: {} states, alt>=0.5 {}, 2SE {}, verdict {}",
        report["states_audited"],
        report["alt_ge_50_rate"],
        report["alt_beats_played_2se_rate"],
        report["verdict"].as_str().unwrap_or("?")
    );
    if let Some(p) = &args.summary_json {
        std::fs::write(p, format!("{report}\n"))
            .unwrap_or_else(|e| fail(format!("{}: {e}", p.display())));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &str) -> Result<Args, String> {
        parse_from(
            &line
                .split_whitespace()
                .map(str::to_string)
                .collect::<Vec<_>>(),
        )
    }

    #[test]
    fn cli_defaults_and_flags() {
        let a = parse("--tapes a.jsonl b.jsonl.gz --tapes -").expect("parses");
        assert_eq!(a.tapes.len(), 3);
        assert_eq!(
            (
                a.turns_before,
                a.k,
                a.worlds,
                a.max_states,
                a.max_rollout_steps
            ),
            (2, 4, 16, 200, 200)
        );
        assert_eq!((a.game_version, a.game_mode), (None, None));
        assert_eq!((a.infer.as_str(), a.concurrent), ("tract", 1));
        let a = parse(
            "--tapes t --dread --game-version v0.114.0 --turns-before 3 --k 3 --worlds 4 \
             --max-states 2 --infer aoti:dir --concurrent 8 --out o --summary-json s -v",
        )
        .expect("parses");
        assert_eq!(a.game_version, Some(GameVersion::V0_114_0));
        assert_eq!(a.game_mode, Some(GameMode::Dread));
        assert_eq!((a.turns_before, a.k, a.worlds, a.max_states), (3, 3, 4, 2));
        assert!(a.verbose && a.concurrent == 8);
        for bad in [
            "",
            "--tapes",
            "--tapes t --k 1",
            "--tapes t --worlds 0",
            "--tapes t --concurrent 2",
            "--tapes t --game-mode blitz",
            "--tapes t --nope 1",
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn records_are_filtered_and_their_build_read() {
        let a = parse("--tapes t").expect("parses");
        let of = |r: Value| tape_of(&r.to_string(), "t", 1, &a);
        let base = json!({"seed": "S", "win": 0, "err": null, "stuck": 0, "mode": "greedy", "actions": [0, 1]});
        let t = of(base.clone()).expect("a losing run");
        assert_eq!(
            (t.version, t.mode),
            (GameVersion::V0_114_0, GameMode::Standard)
        );
        let with = |k: &str, v: Value| {
            let mut r = base.clone();
            r[k] = v;
            of(r)
        };
        assert_eq!(with("win", json!(1)).unwrap_err(), Skip::Won);
        assert_eq!(with("err", json!("x")).unwrap_err(), Skip::Errored);
        assert_eq!(with("stuck", json!(1)).unwrap_err(), Skip::Stuck);
        assert_eq!(with("actions", json!([])).unwrap_err(), Skip::NoActions);
        assert_eq!(with("actions", json!([-1])).unwrap_err(), Skip::NoActions);
        assert_eq!(
            with("game_version", json!("v0.115.0")).unwrap().version,
            GameVersion::V0_115_0
        );
        assert_eq!(
            with("game_mode", json!("dread")).unwrap().mode,
            GameMode::Dread
        );
        let bare = of(json!({"seed": "S", "won": false, "actions": [0]})).expect("a losing run");
        assert_eq!(bare.version, GameVersion::V0_115_0);
        let a = parse("--tapes t --game-version v0.115.0 --dread").expect("parses");
        let t = tape_of(&base.to_string(), "t", 1, &a).expect("overridden");
        assert_eq!(
            (t.version, t.mode),
            (GameVersion::V0_115_0, GameMode::Dread)
        );
    }

    #[test]
    fn turn_selection_and_clamping() {
        assert_eq!(target_turn(7, 2), (5, false));
        assert_eq!(target_turn(3, 2), (1, false));
        assert_eq!(target_turn(2, 2), (1, true));
        assert_eq!(target_turn(1, 2), (1, true));
        assert_eq!(pick_turn(&[1, 2, 3, 4], 2), Some(1));
        // A turn with no decision: the last one before it.
        assert_eq!(pick_turn(&[1, 2, 4], 3), Some(1));
        assert_eq!(pick_turn(&[3, 4], 1), Some(0));
        assert_eq!(pick_turn(&[], 1), None);
    }

    #[test]
    fn candidates_are_distinct_and_keep_the_played_move() {
        // 0 and 2 are equal moves.
        let key_of = ['a', 'b', 'a', 'c', 'd'];
        let keys = [('a', 0), ('b', 1), ('c', 3), ('d', 4)];
        let p = [0.3, 0.25, 0.2, 0.15, 0.1];
        let ids = |played, k| -> Vec<usize> {
            candidates(&keys, &key_of, &p, played, k)
                .iter()
                .map(|c| c.0)
                .collect()
        };
        assert_eq!(ids(1, 3), vec![0, 1, 3]);
        assert_eq!(
            ids(2, 3),
            vec![2, 1, 3],
            "the played copy stands for its group"
        );
        assert_eq!(
            ids(4, 3),
            vec![0, 1, 4],
            "the played move takes the last place"
        );
        assert_eq!(ids(4, 9), vec![0, 1, 3, 4]);
        assert!((candidates(&keys, &key_of, &p, 0, 2)[0].1 - 0.5).abs() < 1e-12);
    }

    #[test]
    fn paired_t_and_best_alternative() {
        let b = |s: &str| s.chars().map(|c| c == '1').collect::<Vec<_>>();
        let (d, t) = paired(&b("1111"), &b("0000"));
        assert!(d == 1.0 && t.is_infinite() && t > 0.0);
        assert_eq!(paired(&b("1010"), &b("1010")), (0.0, 0.0));
        // d = 1,0,0,0: mean 0.25, sd 0.5, se 0.25.
        let (d, t) = paired(&b("1000"), &b("0000"));
        assert!((d - 0.25).abs() < 1e-12 && (t - 1.0).abs() < 1e-12);
        let (d, t) = paired(&b("0000"), &b("1110"));
        assert!(d == -0.75 && t < -2.0);
        let wins = vec![b("0000"), b("1100"), b("1010"), b("1110")];
        assert_eq!(best_alt(&wins, 0, |_| true), Some(3));
        assert_eq!(
            best_alt(&wins, 3, |_| true),
            Some(1),
            "ties to the higher prior"
        );
        assert_eq!(best_alt(&wins[..1], 0, |_| true), None);
        // Even worlds pick 2 (2 of 2, as 3; the earlier), scored on the odd
        // ones: 0. Odd worlds pick 1 (1, as 3), scored on the even ones: 0.5.
        assert_eq!(holdout(&wins, 0), Some((0.25, 0.0)));
    }

    #[test]
    fn summary_and_verdict() {
        let row = |category, frac, played_wr, best_alt_wr: f64, beats_2se| Row {
            category,
            enemy_hp_frac: frac,
            enemy_hp_frac_at_death: frac,
            played_wr,
            best_alt_wr,
            has_alt: true,
            paired_diff: best_alt_wr - played_wr,
            beats_2se,
            ..Row::default()
        };
        let rows = vec![
            row("Elite", 0.1, 0.0, 0.75, true),
            row("Elite", 0.5, 0.75, 0.5, false),
            row("Monster", 0.5, 0.0, 0.25, false),
            row("Boss3_first", 0.9, 0.0, 0.0, false),
        ];
        let s = summary(&rows);
        assert_eq!(s["states_audited"], 4);
        assert_eq!(s["alt_ge_50_rate"], 0.5);
        assert_eq!(s["played_lt_50_states"], 3);
        assert!((s["alt_ge_50_when_played_lt_50"].as_f64().unwrap() - 1.0 / 3.0).abs() < 1e-12);
        assert_eq!(s["alt_ge_50_and_played_lt_50_rate"], 0.25);
        assert_eq!(s["alt_beats_played_2se_rate"], 0.25);
        assert_eq!(s["mean_played_wr"], 0.1875);
        assert_eq!(s["mean_best_alt_wr"], 0.375);
        assert_eq!(s["mean_gain"], 0.1875);
        assert_eq!(s["by_room_type"]["Elite"]["states"], 2);
        assert_eq!(
            s["by_room_type"]["Boss_other"]["alt_ge_50_rate"],
            Value::Null
        );
        assert_eq!(s["by_enemy_hp_frac"]["close_le_0.25"]["states"], 1);
        assert_eq!(s["verdict"], "GO");
        let n = |good: usize, all: usize| {
            let mut v = vec![row("Elite", 0.5, 0.0, 0.5, true); good];
            v.resize(all, row("Elite", 0.5, 0.0, 0.25, false));
            verdict(&v)
        };
        assert_eq!(n(25, 100), "GO");
        assert_eq!(n(24, 100), "GRAY");
        assert_eq!(n(10, 100), "GRAY");
        assert_eq!(n(9, 100), "NO-GO");
        assert_eq!(verdict(&[]), "NO-DATA");
    }

    /// The last candidate in a fight (the end turn), the first elsewhere:
    /// deterministic, and it dies in an early fight.
    struct Pass;

    impl Policy for Pass {
        fn read(&self, frames: &[&Frame]) -> Result<Vec<Read>, String> {
            Ok(frames
                .iter()
                .map(|f| {
                    let n = f.num_cands();
                    Read {
                        probs: vec![1.0 / n as f64; n],
                        greedy: if f.header[11] != 0 { n - 1 } else { 0 },
                        v_pub: 0.0,
                    }
                })
                .collect())
        }
    }

    /// A tape of `seed` played by [`Pass`], as `run_eval --record-actions`
    /// writes it (the fields the replay reads).
    fn record(seed: &str) -> Value {
        let cfg = RunConfig {
            seed: seed.into(),
            ascension: 10,
            stall_turns: 20,
            loop_cut: true,
            route_summary: true,
        };
        let (mut host, mut rm) = Host::new_run(&cfg).expect("a run");
        let mut actions = Vec::new();
        let mut stepped = false;
        let floor = loop {
            let f = host.observe(&mut rm, stepped).expect("observe");
            if f.choices.is_empty() || f.frame.header[HDR_OVER] != 0 {
                break f.frame.header[HDR_FLOOR];
            }
            let n = f.choices.len();
            let a = if n > 1 {
                Pass.read(&[&f.frame]).expect("read")[0].greedy
            } else {
                0
            };
            host.step(&mut rm, a).expect("step");
            actions.push(a);
            stepped = true;
            assert!(actions.len() < 3000, "the run does not end");
        };
        json!({"seed": seed, "mode": "greedy", "win": i32::from(rm.run_state.player_won),
               "stuck": 0, "err": null, "floor": floor, "actions": actions})
    }

    #[test]
    fn a_real_seed_replays_reseeds_and_rolls_out() {
        sts2_core::event_log::arm_new_combats(true);
        sts2_advisor::serve::install_engine();
        let args = parse("--tapes t --worlds 3 --k 3 --max-states 1").expect("parses");
        let _scope = sts2_e2e::build::Scope::enter(GameVersion::V0_114_0);
        let line = record("GATE0SMOKE1").to_string();
        let tape = tape_of(&line, "t", 1, &args).expect("a losing run");
        let Replayed::Fatal(state) = replay(&tape, 0, 2) else {
            panic!("the passing run dies in a fight");
        };
        assert!(state.snap.turn >= 1 && state.snap.turn <= state.death_turn);
        assert_eq!(
            state.snap.turn,
            target_turn(state.death_turn, 2).0,
            "a turn of passing has a decision"
        );
        // The reseed shows the player nothing new: the same frame.
        let mut host = state.snap.host.clone();
        let mut rm = state.snap.rm.clone();
        let before = host.reobserve(&mut rm).expect("frame").frame;
        for seed in [1, 2, 3] {
            let mut h = state.snap.host.clone();
            let mut r = state.snap.rm.clone();
            ad_world::reseed(&mut r, seed);
            let after = h.reobserve(&mut r).expect("frame").frame;
            assert_eq!(before.header, after.header);
            assert_eq!((&before.ti, &before.tf), (&after.ti, &after.tf));
            assert_eq!((&before.ci, &before.cf), (&after.ci, &after.cf));
        }
        let (v, row) = audit(&state, &Pass, &args).expect("audit");
        let cands = v["candidates"].as_array().expect("candidates");
        assert!(!cands.is_empty() && cands.len() <= 3);
        assert!(cands.iter().any(|x| x["is_played"] == true));
        assert!(cands
            .iter()
            .all(|x| x["won"].as_array().map(Vec::len) == Some(3)));
        assert!((0.0..=1.0).contains(&row.played_wr));
        // The same state gives the same numbers.
        let (mut again, _) = audit(&state, &Pass, &args).expect("audit");
        again["s"] = v["s"].clone();
        assert_eq!(again, v);
        // Another run's actions do not replay.
        let mut wrong = tape.clone();
        wrong.seed = "GATE0SMOKE2".into();
        assert!(matches!(replay(&wrong, 0, 2), Replayed::Mismatch(_)));
        // A cut tape does not replay either.
        let mut cut = tape.clone();
        cut.actions.truncate(cut.actions.len() - 1);
        assert!(matches!(replay(&cut, 0, 2), Replayed::Mismatch(_)));
    }
}
