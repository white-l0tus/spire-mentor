//! S1 of plan_segment_search.md: does stepping a fight with the engine
//! (`legal_actions` + `apply`, what the segment walk does) match the host?
//!
//! The model plays greedy runs. At fight decisions (every `--stride`-th),
//! `--walks` random lines of up to `--len` moves are walked twice from the
//! real state, on the engine and on a copy of the host and run, side by
//! side. At every step:
//! - every engine action must be a host candidate, and every host candidate
//!   an engine action (`segment::host_index`);
//! - the two fight states after the move must hash equal (`tt_hash_v2`).
//!
//! One JSON line per run with the counts and the first mismatches.

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::PathBuf;

use fool_alphadefect_adapter::obs::Globals;
use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_alphadefect::ad_search::hdr;
use sts2_alphadefect::model::Model;
use sts2_alphadefect::segment::{host_index, run_action};
use sts2_core::run_manager::{Phase as RunPhase, RunManager};
use sts2_core::run_rng_set::splitmix64;
use sts2_core::{Action, CombatState};

struct Args {
    seeds: PathBuf,
    start: usize,
    count: usize,
    shard: (usize, usize),
    model: PathBuf,
    infer: String,
    out: PathBuf,
    stride: usize,
    walks: usize,
    len: usize,
}

fn parse() -> Args {
    let mut a = Args {
        seeds: PathBuf::from("W1.json"),
        start: 0,
        count: 1,
        shard: (0, 1),
        model: PathBuf::from("fool_v36500.onnx"),
        infer: "tract".into(),
        out: PathBuf::from("seg_check.jsonl"),
        stride: 2,
        walks: 4,
        len: 10,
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
            "--stride" => a.stride = x.parse().expect("stride"),
            "--walks" => a.walks = x.parse().expect("walks"),
            "--len" => a.len = x.parse().expect("len"),
            o => panic!("unknown argument {o}"),
        }
        i += 2;
    }
    a
}

#[derive(Default)]
struct Tally {
    checks: usize,
    steps: usize,
    engine_only: BTreeMap<String, usize>,
    host_only: BTreeMap<String, usize>,
    mismatch: usize,
    fight_over: usize,
    errors: usize,
    examples: Vec<Value>,
}

fn kind(a: &impl std::fmt::Debug) -> String {
    let s = format!("{a:?}");
    s.split([' ', '{', '(']).next().unwrap_or("").to_string()
}

/// One random line from the real decision, on the engine and the host side
/// by side.
fn walk(
    c0: &CombatState,
    host: &Host,
    rm: &RunManager,
    seed: u64,
    len: usize,
    t: &mut Tally,
    ctx: &Value,
) {
    let mut st = c0.clone();
    let mut h = host.clone();
    let mut r = rm.clone();
    let mut rng = seed;
    for step in 0..len {
        let engine: Vec<Action> = sts2_core::legal_actions(&st).into_iter().collect();
        // The two candidate sets.
        let mapped: Vec<(Action, usize)> = engine
            .iter()
            .filter_map(|a| host_index(&h, a).map(|i| (a.clone(), i)))
            .collect();
        for a in &engine {
            if host_index(&h, a).is_none() {
                *t.engine_only.entry(kind(a)).or_default() += 1;
                if t.examples.len() < 12 {
                    t.examples
                        .push(json!({"engine_only": format!("{a:?}"), "step": step, "at": ctx}));
                }
            }
        }
        for ra in h.actions() {
            if !engine.iter().any(|a| run_action(a).as_ref() == Some(ra)) {
                *t.host_only.entry(kind(ra)).or_default() += 1;
                if t.examples.len() < 12 {
                    t.examples
                        .push(json!({"host_only": format!("{ra:?}"), "step": step, "at": ctx}));
                }
            }
        }
        if mapped.is_empty() {
            return;
        }
        rng = splitmix64(rng);
        let (a, i) = mapped[(rng % mapped.len() as u64) as usize].clone();
        let r1 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            sts2_core::apply(&mut st, a.clone())
        }));
        if r1.is_err() {
            t.errors += 1;
            return;
        }
        if h.step(&mut r, i).is_err() || h.observe(&mut r, true).is_err() {
            t.errors += 1;
            return;
        }
        t.steps += 1;
        let Some(hc) = r.combat.as_ref().filter(|c| !c.is_over) else {
            t.fight_over += 1;
            return;
        };
        if st.is_over {
            t.fight_over += 1;
            return;
        }
        if sts2_core::tt_hash_v2(&st) != sts2_core::tt_hash_v2(hc) {
            t.mismatch += 1;
            if t.examples.len() < 12 {
                t.examples.push(json!({"mismatch_after": format!("{a:?}"), "step": step, "at": ctx,
                    "engine_hand": st.player.hand.len(), "host_hand": hc.player.hand.len(),
                    "engine_energy": st.player.energy, "host_energy": hc.player.energy,
                    "engine_phase": format!("{:?}", st.phase), "host_phase": format!("{:?}", hc.phase)}));
            }
            return;
        }
        if a == Action::EndTurn {
            return;
        }
    }
}

fn play(seed: &str, idx: usize, args: &Args, model: &Model) -> Value {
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
    let mut t = Tally::default();
    let mut stepped = false;
    let mut n = 0usize;
    let mut steps = 0usize;
    loop {
        let Ok(f) = host.observe(&mut rm, stepped) else {
            break;
        };
        if f.choices.is_empty() || f.frame.header[hdr::DONE] != 0 {
            break;
        }
        let fighting =
            rm.phase() == RunPhase::Combat && rm.combat.as_ref().is_some_and(|c| !c.is_over);
        if fighting && f.frame.header[hdr::IN_COMBAT] != 0 {
            n += 1;
            if n.is_multiple_of(args.stride.max(1)) {
                let c0 = rm.combat.clone().expect("fight");
                let g = Globals::save();
                let ctx =
                    json!({"seed": seed, "steps": steps, "floor": f.frame.header[hdr::FLOOR]});
                for w in 0..args.walks {
                    t.checks += 1;
                    walk(
                        &c0,
                        &host,
                        &rm,
                        splitmix64((idx as u64) << 32 ^ (steps as u64) << 8 ^ w as u64),
                        args.len,
                        &mut t,
                        &ctx,
                    );
                    g.restore();
                }
            }
        }
        let i = if f.choices.len() > 1 {
            match model.eval(&f.frame) {
                Ok(o) => o.argmax(),
                Err(_) => break,
            }
        } else {
            0
        };
        if host.step(&mut rm, i).is_err() {
            break;
        }
        stepped = true;
        steps += 1;
    }
    json!({"seed": seed, "idx": idx, "checks": t.checks, "steps": t.steps, "mismatch": t.mismatch,
           "fight_over": t.fight_over, "errors": t.errors, "engine_only": t.engine_only,
           "host_only": t.host_only, "examples": t.examples})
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
        eprintln!("seg_check: model: {e}");
        std::process::exit(2)
    });
    let mut out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.out)
        .expect("out");
    let end = (args.start + args.count).min(seeds.len());
    for (idx, seed) in seeds.iter().enumerate().take(end).skip(args.start) {
        if idx % args.shard.1 != args.shard.0 {
            continue;
        }
        let rec = play(seed, idx, &args, &model);
        writeln!(out, "{rec}").expect("write");
        out.flush().expect("flush");
        eprintln!(
            "{idx} {seed}: checks {} steps {} mismatch {}",
            rec["checks"], rec["steps"], rec["mismatch"]
        );
    }
}
