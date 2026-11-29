//! How big a fight turn's deterministic search space is: from each player
//! turn's start on greedy runs, every action sequence is walked until the
//! turn ends or something the player cannot foresee happens.
//!
//! The root is the fight state seen through `blindfold::belief_root`, so a
//! draw from the unknown part of the pile (and every other random roll)
//! consumes an RNG stream: a step whose `rng_fingerprint` moves is a chance
//! point, and the walk stops there. Equal states (`state_hash`) are merged.
//!
//! Per turn: distinct states, edges, the action sequences they stand for,
//! the leaves by kind (end turn, chance after a draw, other chance, fight
//! won/lost), the deepest deterministic segment, and whether the node cap
//! cut the walk. Once with potions, once without.
//!
//! ```text
//! cargo +1.99.1 run --release --example turn_space -- --seeds W1.json \
//!     --start 0 --count 100 --shard 0/1 --infer remote:SOCK --out ts.jsonl
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_alphadefect::ad_search::hdr;
use sts2_alphadefect::model::Model;
use sts2_core::run_manager::Phase;
use sts2_core::{Action, CombatPhase, CombatState, StepResult};

struct Args {
    seeds: PathBuf,
    start: usize,
    count: usize,
    shard: (usize, usize),
    model: PathBuf,
    infer: String,
    out: PathBuf,
    cap: usize,
    stride: usize,
}

fn parse() -> Args {
    let mut a = Args {
        seeds: PathBuf::from("W1.json"),
        start: 0,
        count: 1,
        shard: (0, 1),
        model: PathBuf::from("fool_v36500.onnx"),
        infer: "tract".into(),
        out: PathBuf::from("turn_space.jsonl"),
        cap: 200_000,
        stride: 1,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let x = v.get(i + 1).cloned().unwrap_or_default();
        match v[i].as_str() {
            "--seeds" => a.seeds = x.into(),
            "--start" => a.start = x.parse().expect("start"),
            "--count" => a.count = x.parse().expect("count"),
            "--shard" => {
                let (k, n) = x.split_once('/').expect("K/N");
                a.shard = (k.parse().expect("K"), n.parse().expect("N"));
            }
            "--model" => a.model = x.into(),
            "--infer" => a.infer = x,
            "--out" => a.out = x.into(),
            "--cap" => a.cap = x.parse().expect("cap"),
            "--stride" => a.stride = x.parse().expect("stride"),
            o => panic!("unknown argument {o}"),
        }
        i += 2;
    }
    a
}

#[derive(Default)]
struct Walk {
    /// state hash -> action sequences from it to a leaf
    memo: BTreeMap<u64, f64>,
    /// distinct states that can end the turn
    end_states: BTreeSet<u64>,
    edges: usize,
    leaves: BTreeMap<&'static str, usize>,
    max_depth: usize,
    capped: bool,
    cap: usize,
    potions: bool,
}

fn is_potion(a: &Action) -> bool {
    matches!(
        a,
        Action::DrinkPotion { .. } | Action::UsePotion { .. } | Action::DrinkPotionAtAlly { .. }
    ) || format!("{a:?}").contains("Potion")
}

impl Walk {
    /// The action sequences from `s` (depth `d`) to a leaf; every distinct
    /// state walked once.
    fn walk(&mut self, s: &CombatState, d: usize) -> f64 {
        let key = sts2_core::state_hash(s);
        if let Some(&n) = self.memo.get(&key) {
            return n;
        }
        if self.memo.len() >= self.cap {
            self.capped = true;
            return 0.0;
        }
        self.memo.insert(key, 0.0);
        self.max_depth = self.max_depth.max(d);
        let fp = sts2_mcts::values::rng_fingerprint(s);
        let draw0 = s.player.draw.len();
        let mut total = 0.0;
        for a in sts2_core::legal_actions(s) {
            if !self.potions && is_potion(&a) {
                continue;
            }
            self.edges += 1;
            if a == Action::EndTurn {
                self.end_states.insert(key);
                *self.leaves.entry("end_turn").or_default() += 1;
                total += 1.0;
                continue;
            }
            let mut c = s.clone();
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                sts2_core::apply(&mut c, a.clone())
            }));
            let Ok(r) = r else {
                *self.leaves.entry("panic").or_default() += 1;
                continue;
            };
            let kind = match r {
                StepResult::CombatWon => Some("won"),
                StepResult::CombatLost => Some("lost"),
                StepResult::Advanced | StepResult::PendingChoice => None,
                _ => {
                    *self.leaves.entry("rejected").or_default() += 1;
                    self.edges -= 1;
                    continue;
                }
            };
            let kind = kind.or_else(|| {
                (sts2_mcts::values::rng_fingerprint(&c) != fp).then(|| {
                    if c.player.draw.len() < draw0 {
                        "chance_draw"
                    } else {
                        "chance_other"
                    }
                })
            });
            // The enemy's turn started inside the step (an auto end): a leaf too.
            let kind = kind.or_else(|| {
                (c.phase != CombatPhase::PlayerPlayPhase && c.pending_choice.is_none())
                    .then_some("turn_over")
            });
            if let Some(k) = kind {
                *self.leaves.entry(k).or_default() += 1;
                total += 1.0;
                continue;
            }
            total += self.walk(&c, d + 1);
        }
        self.memo.insert(key, total);
        total
    }
}

fn measure(st: &CombatState, potions: bool, cap: usize, seed: u64) -> Value {
    let mut root = st.clone();
    sts2_core::blindfold::belief_root(&mut root, seed);
    let mut w = Walk {
        cap,
        potions,
        ..Walk::default()
    };
    let t = Instant::now();
    let paths = w.walk(&root, 0);
    json!({
        "states": w.memo.len(), "edges": w.edges, "paths": paths, "end_states": w.end_states.len(),
        "leaves": w.leaves, "max_depth": w.max_depth, "capped": w.capped,
        "ms": (t.elapsed().as_secs_f64() * 1e4).round() / 10.0,
    })
}

#[allow(clippy::too_many_lines)]
fn play(
    seed: &str,
    idx: usize,
    args: &Args,
    model: &Model,
    out: &mut impl std::io::Write,
) -> Value {
    let (mut host, mut rm) = match Host::new_run(&RunConfig {
        seed: seed.to_string(),
        ascension: 10,
        stall_turns: 20,
        loop_cut: true,
        route_summary: true,
    }) {
        Ok(x) => x,
        Err(e) => return json!({"seed": seed, "idx": idx, "err": e}),
    };
    let t0 = Instant::now();
    let mut stepped = false;
    let mut header = [0i32; 64];
    let mut err: Option<String> = None;
    let mut last: Option<(i32, u16)> = None;
    let mut room = String::new();
    let mut in_fight = false;
    let mut turns = 0usize;
    let mut measured = 0usize;
    loop {
        let f = match host.observe(&mut rm, stepped) {
            Ok(f) => f,
            Err(e) => {
                err = Some(format!("observe: {e}"));
                break;
            }
        };
        let n = f.frame.header.len().min(header.len());
        header[..n].copy_from_slice(&f.frame.header[..n]);
        if f.choices.is_empty() || header[hdr::DONE] != 0 {
            break;
        }
        let fighting =
            rm.phase() == Phase::Combat && rm.combat.as_ref().is_some_and(|c| !c.is_over);
        if fighting && !in_fight {
            let c = rm.combat.as_ref().expect("fight");
            room = if c.is_boss {
                "Boss"
            } else if c.is_elite {
                "Elite"
            } else {
                "Monster"
            }
            .into();
        }
        in_fight = fighting;
        if let Some(c) = rm.combat.as_ref().filter(|c| {
            fighting && c.pending_choice.is_none() && c.phase == CombatPhase::PlayerPlayPhase
        }) {
            let key = (header[hdr::FLOOR], c.turn_number());
            if last != Some(key) {
                last = Some(key);
                turns += 1;
                if turns.is_multiple_of(args.stride.max(1)) {
                    measured += 1;
                    let s = u64::from(sts2_alphadefect::ad_search::decision_seed(seed, turns));
                    let with = measure(c, true, args.cap, s);
                    let without = measure(c, false, args.cap, s);
                    let rec = json!({
                        "seed": seed, "idx": idx, "room": room, "act": header[hdr::ACT], "floor": header[hdr::FLOOR],
                        "turn": c.turn_number(), "hand": c.player.hand.len(), "energy": c.player.energy,
                        "draw_pile": c.player.draw.len(), "deck": c.player.draw.len() + c.player.hand.len() + c.player.discard.len() + c.player.exhaust.len(),
                        "potions": c.player.potions.len(), "enemies": c.enemy_uids.len(),
                        "with_potions": with, "no_potions": without,
                    });
                    writeln!(out, "{rec}").expect("write");
                }
            }
        }
        let i = if f.choices.len() > 1 {
            match model.eval(&f.frame) {
                Ok(o) => o.argmax(),
                Err(e) => {
                    err = Some(format!("model: {e}"));
                    break;
                }
            }
        } else {
            0
        };
        if host.step(&mut rm, i).is_err() {
            err = Some("step".into());
            break;
        }
        stepped = true;
    }
    json!({
        "seed": seed, "idx": idx, "run": true, "win": i32::from(header[hdr::VICTORY] != 0),
        "floor": header[hdr::FLOOR], "turns": turns, "measured": measured, "err": err,
        "s": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
    })
}

fn main() {
    let args = parse();
    sts2_advisor::serve::install_engine();
    let raw = std::fs::read_to_string(&args.seeds).expect("seed file");
    let v: Value = serde_json::from_str(&raw).expect("seed json");
    let seeds: Vec<String> = v["seeds"]
        .as_array()
        .expect("seeds")
        .iter()
        .map(|s| s.as_str().expect("seed").to_string())
        .collect();
    let model = Model::open(&args.infer, &args.model).unwrap_or_else(|e| {
        eprintln!("turn_space: model: {e}");
        std::process::exit(2)
    });
    let done: BTreeSet<String> = std::fs::read_to_string(&args.out)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|r| r["run"] == true)
        .filter_map(|r| r["seed"].as_str().map(str::to_string))
        .collect();
    let mut out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.out)
        .expect("out");
    let end = (args.start + args.count).min(seeds.len());
    for (idx, seed) in seeds.iter().enumerate().take(end).skip(args.start) {
        if idx % args.shard.1 != args.shard.0 || done.contains(seed) {
            continue;
        }
        let mut buf: Vec<u8> = Vec::new();
        let rec = play(seed, idx, &args, &model, &mut buf);
        out.write_all(&buf).expect("write");
        writeln!(out, "{rec}").expect("write");
        out.flush().expect("flush");
        eprintln!(
            "{idx} {seed}: measured {} turns in {}s err {}",
            rec["measured"], rec["s"], rec["err"]
        );
    }
}
