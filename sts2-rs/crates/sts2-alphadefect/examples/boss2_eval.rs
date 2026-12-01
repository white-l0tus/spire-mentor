//! The act-3 second boss from V(s) player snapshots
//! ([`sts2_alphadefect::snapshot`]), played by several policies in the same
//! reseeded worlds.
//!
//! Policies (`--policies`, any of `A,B,C`):
//! - `A`: v36500 greedy (the policy the V(s) data was played by);
//! - `B`: greedy + all rules ([`sts2_alphadefect::policy::pick`], the A/B
//!   baseline);
//! - `C`: B with the segment search on the fight net at gated decisions
//!   (`segment::search_net`; a line it changes is followed while its moves
//!   apply, then it searches again).
//!
//! Tasks: one JSON line each, `{"id", "boss", "snap" (the snapshot JSON as a
//! string), "won" (the real run's result), ...}` (`experiments/advisor/
//! fight_nnue/boss2_tasks.py`). One output line per task: per policy the
//! per-world `[won, hp_end, max_hp_end, decisions, searches, changed, steps, search_ms]`, and the model calls per policy.
//!
//! `--boundary legacy|act3-boss2|file:PATH` (default `legacy`) picks the
//! search's leaf utility ([`sts2_alphadefect::boundary_utility`]): `legacy`
//! is the linear end-HP fraction less `--pot-cost` per potion; `act3-boss2`
//! is the final fight's pure `P(win)` (`U = [0, 1, …, 1]`, potions free);
//! `--pessimism-pot` (default 1) scales a table's future-potion charge.
//!
//! `--margin F`는 정책 행동을 바꿀 최소 점수 차이의 기본값을,
//! `--lcb-beta F`는 헤드 간 표준편차에 적용할 감점을 설정한다.
//! `--hp-weight F`는 legacy 평가에서 종료 HP 비중을 정한다(기본 1).
//! 나머지 비중은 전용 승리 헤드에 적용한다. 스위프 조합마다 별도 출력 파일을 사용한다.
//!
//! ```text
//! cargo +1.99.1 run --release --example boss2_eval -- --tasks tasks.jsonl \
//!     --net fight_nnue.bin --policies C --worlds 4 --infer remote:SOCK --out b2.jsonl \
//!     --boundary act3-boss2
//! ```

use std::collections::BTreeSet;
use std::io::{BufRead, Write as _};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use fool_alphadefect_adapter::obs::Globals;
use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_alphadefect::ad_search::{first_index, frame_keys, gated, hdr, Cfg as AdCfg};
use sts2_alphadefect::ad_world::reseed;
use sts2_alphadefect::boundary_utility::{BoundaryArg, BoundaryUtility};
use sts2_alphadefect::fight_nnue::Net;
use sts2_alphadefect::model::Model;
use sts2_alphadefect::policy;
use sts2_alphadefect::segment::{self, Move, NetCfg};
use sts2_core::run_manager::{Phase, RunManager};
use sts2_core::run_rng_set::splitmix64;

struct Args {
    cfg: NetCfg,
    /// The dominance front (`--front legacy|hybrid|exact`).
    front: sts2_alphadefect::front::FrontMode,
    tasks: PathBuf,
    start: usize,
    count: usize,
    shard: (usize, usize),
    model: PathBuf,
    infer: String,
    net: PathBuf,
    out: PathBuf,
    worlds: u32,
    policies: Vec<char>,
    screen: usize,
    pot_cost: f64,
    cap: usize,
    /// The search's leaf utility (`--boundary`).
    boundary: BoundaryArg,
    boundary_table: Option<Arc<BoundaryUtility>>,
    pessimism_pot: f32,
    g1a: bool,
}

fn parse() -> Args {
    let mut a = Args {
        cfg: NetCfg::default(),
        front: sts2_alphadefect::front::FrontMode::default(),
        tasks: PathBuf::from("boss2_tasks.jsonl"),
        start: 0,
        count: usize::MAX,
        shard: (0, 1),
        model: PathBuf::from("fool_v36500.onnx"),
        infer: "tract".into(),
        net: PathBuf::from("fight_nnue.bin"),
        out: PathBuf::from("boss2_eval.jsonl"),
        worlds: 4,
        policies: vec!['C'],
        screen: 4096,
        pot_cost: 0.0,
        cap: 800,
        boundary: BoundaryArg::Legacy,
        boundary_table: None,
        pessimism_pot: 1.0,
        g1a: false,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut margin: Option<f64> = None;
    let mut i = 0;
    while i < v.len() {
        let x = v.get(i + 1).cloned().unwrap_or_default();
        match v[i].as_str() {
            // `--seeds` is what run_ab.sh passes: the task file.
            "--tasks" | "--seeds" => a.tasks = x.into(),
            "--start" => a.start = x.parse().expect("start"),
            "--count" => a.count = x.parse().expect("count"),
            "--shard" => {
                let (k, n) = x.split_once('/').expect("K/N");
                a.shard = (k.parse().expect("K"), n.parse().expect("N"));
            }
            "--model" => a.model = x.into(),
            "--infer" => a.infer = x,
            "--net" => a.net = x.into(),
            "--out" => a.out = x.into(),
            "--worlds" => a.worlds = x.parse().expect("worlds"),
            "--policies" => a.policies = x.split(',').filter_map(|s| s.chars().next()).collect(),
            "--front" => {
                a.front = sts2_alphadefect::front::FrontMode::parse(&x).expect("--front");
            }
            "--ad-top-k" => a.cfg.ad_top_k = x.parse().expect("--ad-top-k"),
            "--margin" => margin = Some(x.parse().expect("--margin")),
            "--lcb-beta" => a.cfg.lcb_beta = x.parse().expect("--lcb-beta"),
            "--hp-weight" => a.cfg.hp_weight = x.parse().expect("--hp-weight"),
            "--screen" => a.screen = x.parse().expect("screen"),
            "--pot-cost" => a.pot_cost = x.parse().expect("pot-cost"),
            "--cap" => a.cap = x.parse().expect("cap"),
            "--g1a" => { a.g1a = true; i += 1; continue; }
            "--boundary" => a.boundary = BoundaryArg::parse(&x).unwrap_or_else(|e| panic!("{e}")),
            "--pessimism-pot" => a.pessimism_pot = x.parse().expect("pessimism-pot"),
            o => panic!("unknown argument {o}"),
        }
        i += 2;
    }
    let preset = if a.g1a { NetCfg::g1a_full() } else { NetCfg::default() };
    a.cfg = NetCfg {
        margin: margin.unwrap_or(preset.margin),
        hp_weight: a.cfg.hp_weight,
        lcb_beta: a.cfg.lcb_beta,
        ad_top_k: a.cfg.ad_top_k,
        ..preset
    };
    assert!(a.cfg.margin.is_finite(), "--margin must be finite");
    assert!(a.cfg.lcb_beta.is_finite() && a.cfg.lcb_beta >= 0.0, "--lcb-beta must be finite and nonnegative");
    assert!((0.0..=1.0).contains(&a.cfg.hp_weight), "--hp-weight must be in [0, 1]");
    a.boundary_table = a.boundary.resolve().unwrap_or_else(|e| {
        eprintln!("boss2_eval: boundary: {e}");
        std::process::exit(2)
    });
    a
}

fn fighting(rm: &RunManager) -> bool {
    rm.phase() == Phase::Combat && rm.combat.as_ref().is_some_and(|c| !c.is_over)
}

/// One fight by `pol` from `(h, r)`: `[won, hp_end, max_hp_end, decisions, searches, changed]`, and whether it failed.
#[allow(clippy::too_many_arguments)]
fn fight(model: &Model, net: &Net, mut h: Host, mut r: RunManager, pol: char, args: &Args, seed: u64) -> (Vec<f64>, bool) {
    let (mut steps, mut settle, mut decisions, mut searches, mut changed) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut err = false;
    let mut stepped = false;
    let mut line: Vec<Move> = Vec::new();
    let mut search_ms = 0f64;
    let cfg = NetCfg {
        screen: args.screen,
        pot_cost: args.pot_cost,
        front: args.front,
        boundary: args.boundary_table.clone(),
        pessimism_pot: args.pessimism_pot,
        ..args.cfg.clone()
    };
    loop {
        let Ok(f) = h.observe(&mut r, stepped) else {
            err = true;
            break;
        };
        if f.choices.is_empty() || f.frame.header[hdr::DONE] != 0 || r.phase() != Phase::Combat {
            break;
        }
        let live = fighting(&r);
        if !live {
            settle += 1;
            if settle > 8 {
                err = true;
                break;
            }
        }
        let act = if pol == 'A' {
            if f.choices.len() > 1 {
                match model.eval(&f.frame) {
                    Ok(o) => o.argmax(),
                    Err(_) => {
                        err = true;
                        break;
                    }
                }
            } else {
                0
            }
        } else {
            let Ok(p) = policy::pick(model, &h, &r, &f) else {
                err = true;
                break;
            };
            let mut act = p.act;
            if pol == 'C' && live && f.choices.len() > 1 {
                decisions += 1;
                let follow = line.first().and_then(|m| segment::host_move(&h, &r, m));
                if let Some(i) = follow {
                    line.remove(0);
                    act = i;
                } else {
                    line.clear();
                    let pending = r.combat.as_ref().is_some_and(|c| c.pending_choice.is_some());
                    if let (Some(o), false) = (p.out.as_ref(), pending) {
                        let probs = o.probs();
                        let keys = frame_keys(&f.frame);
                        if gated(&probs, &AdCfg::default()) && first_index(&keys).len() > 1 {
                            let g = Globals::save();
                            let dec = (splitmix64(seed ^ (steps as u64).wrapping_mul(0x9E37)) as u32) & 0x3FFF_FFFF;
                            let ts = Instant::now();
                            let got = segment::search_net(&h, &r, &probs, model, net, dec, &cfg);
                            search_ms += ts.elapsed().as_secs_f64() * 1e3;
                            g.restore();
                            searches += 1;
                            if let Ok((so, _)) = got {
                                if so.changed {
                                    changed += 1;
                                    act = so.best;
                                    line = so.line.iter().skip(1).cloned().collect();
                                }
                            }
                        }
                    }
                }
            }
            act
        };
        if h.step(&mut r, act).is_err() {
            err = true;
            break;
        }
        stepped = true;
        steps += 1;
        if steps > args.cap {
            err = true;
            break;
        }
    }
    let rs = &r.run_state;
    let died = rs.current_hp <= 0 || (rs.is_over && !rs.player_won);
    (
        vec![
            f64::from(u8::from(!died && !err)),
            f64::from(if died { 0 } else { rs.current_hp }),
            f64::from(rs.max_hp),
            decisions as f64,
            searches as f64,
            changed as f64,
            steps as f64,
            search_ms,
        ],
        err,
    )
}

fn run_task(t: &Value, idx: usize, args: &Args, model: &Model, net: &Net) -> Value {
    let t0 = Instant::now();
    let id = t["id"].as_str().unwrap_or("").to_string();
    let seed = t["seed"].as_str().unwrap_or("BOSS2SNAP").to_string();
    let (host, mut rm) = match Host::new_run(&RunConfig {
        seed,
        ascension: 10,
        stall_turns: 20,
        loop_cut: true,
        route_summary: true,
    }) {
        Ok(x) => x,
        Err(e) => return json!({"id": id, "err": e}),
    };
    let snap: Value = match t["snap"].as_str().map(serde_json::from_str) {
        Some(Ok(v)) => v,
        _ => return json!({"id": id, "err": "snapshot is not JSON"}),
    };
    let boss = t["boss"].as_str().unwrap_or("");
    let un = match sts2_alphadefect::snapshot::boss_fight(&mut rm, &snap, boss, 3, t["floor"].as_i64().unwrap_or(49) as i32) {
        Ok(u) => u,
        Err(e) => return json!({"id": id, "err": e}),
    };
    let hp0 = rm.combat.as_ref().map_or(0, |c| c.player.current_hp);
    let g = Globals::save();
    let mut outs = serde_json::Map::new();
    let mut ms = serde_json::Map::new();
    let mut calls = serde_json::Map::new();
    let mut n_err = 0usize;
    for &pol in &args.policies {
        let tp = Instant::now();
        let c0 = model.calls();
        let mut o = Vec::new();
        for w in 0..args.worlds {
            g.restore();
            let mut r = rm.clone();
            let ws = (splitmix64((idx as u64) << 16 ^ u64::from(w)) as u32) & 0x3FFF_FFFF;
            reseed(&mut r, ws);
            let (x, e) = fight(model, net, host.clone(), r, pol, args, u64::from(ws));
            n_err += usize::from(e);
            o.push(x);
        }
        outs.insert(pol.to_string(), json!(o));
        ms.insert(pol.to_string(), json!(tp.elapsed().as_secs_f64() * 1e3));
        calls.insert(pol.to_string(), json!(model.calls() - c0));
    }
    g.restore();
    json!({"id": id, "boss": boss, "won_real": t["won"], "hp0": hp0, "mhp0": rm.run_state.max_hp,
           "boundary": args.boundary.name(), "pessimism_pot": args.pessimism_pot,
           "out": outs, "ms": ms, "calls": calls, "traj_err": n_err, "unmapped": un.0, "secs": t0.elapsed().as_secs_f64()})
}

fn main() {
    let args = parse();
    sts2_advisor::serve::install_engine();
    let model = Model::open(&args.infer, &args.model).unwrap_or_else(|e| {
        eprintln!("boss2_eval: model: {e}");
        std::process::exit(2)
    });
    let net = Net::load(&args.net).unwrap_or_else(|e| {
        eprintln!("boss2_eval: net: {e}");
        std::process::exit(2)
    });
    let done: BTreeSet<String> = std::fs::read_to_string(&args.out)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter_map(|r| r["id"].as_str().map(str::to_string))
        .collect();
    let mut out = std::fs::OpenOptions::new().create(true).append(true).open(&args.out).expect("out");
    let f = std::fs::File::open(&args.tasks).expect("tasks");
    for (idx, line) in std::io::BufReader::new(f).lines().enumerate() {
        if idx < args.start || idx >= args.start.saturating_add(args.count) || idx % args.shard.1 != args.shard.0 {
            continue;
        }
        let Ok(line) = line else { break };
        let Ok(t) = serde_json::from_str::<Value>(&line) else { continue };
        if t["id"].as_str().is_some_and(|i| done.contains(i)) {
            continue;
        }
        // `n`: the task's index in the full list (its worlds), kept by a subset file.
        let wi = t["n"].as_u64().map_or(idx, |n| n as usize);
        let mut rec = run_task(&t, wi, &args, &model, &net);
        rec["ad_top_k"] = json!(args.cfg.ad_top_k);
        rec["margin"] = json!(args.cfg.margin);
        rec["lcb_beta"] = json!(args.cfg.lcb_beta);
        rec["hp_weight"] = json!(args.cfg.hp_weight);
        writeln!(out, "{rec}").expect("write");
        out.flush().expect("flush");
        eprintln!("{idx} {}: {} err {} {:.0}s", rec["id"], rec["out"], rec["err"], rec["secs"].as_f64().unwrap_or(0.0));
    }
}
