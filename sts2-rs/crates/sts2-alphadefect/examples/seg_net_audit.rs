//! S2 for the segment search on the fight net
//! ([`sts2_alphadefect::segment::search_net`]): at AD-gated boss and elite
//! decisions of baseline runs (v36500 greedy + all rules), the plays of
//! several methods are each played to the fight's settlement in `--worlds`
//! worlds no search used, by the baseline policy.
//!
//! Methods: `policy` (greedy + rules), `greedy` (the model's argmax), per
//! potion cost in `--pot-costs` the search's line (its first move, then the
//! rest of the line while it applies, then the policy) and its first move
//! only (then the policy), and, with `--ad`, AD search's move.
//!
//! One line per decision: the distinct plays, which method picked which, the
//! per-world outcomes `[won, hp_end, mhp_end, potions drunk]` (HP after the settlement, 0
//! when dead) and what the search predicted. `experiments/advisor/
//! fight_nnue/seg_net_audit.py` reads them.
//!
//! `--boundary legacy|act3-boss2` (default `legacy`) picks the searches'
//! leaf utility at the final fight (the act-3 second boss) only
//! ([`sts2_alphadefect::boundary_utility`]): `act3-boss2` values its leaves by
//! pure `P(win)` (`U = [0, 1, …, 1]`, potions free); every other fight keeps
//! the legacy linear end-HP utility. Each search record carries the
//! `boundary` it used; `--pessimism-pot` (default 1) scales a table's
//! future-potion charge.
//!
//! `--margin F`는 정책 행동을 바꿀 최소 점수 차이의 기본값을,
//! `--lcb-beta F`는 헤드 간 표준편차에 적용할 감점을 설정한다.
//! `--hp-weight F`는 legacy 평가에서 종료 HP 비중을 정한다(기본 1).
//! 나머지 비중은 전용 승리 헤드에 적용한다. 스위프 조합마다 별도 출력 파일을 사용한다.
//!
//! ```text
//! cargo +1.99.1 run --release --example seg_net_audit -- --seeds W1.json \
//!     --net fight_nnue.bin --start 100 --count 2 --infer remote:SOCK --out sna.jsonl \
//!     --boundary act3-boss2
//! ```

use std::collections::BTreeSet;
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use fool_alphadefect_adapter::obs::Globals;
use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_alphadefect::ad_search::{decision_seed, first_index, frame_keys, hdr, Cfg as AdCfg, FightCtx};
use sts2_alphadefect::ad_world::{reseed, EngineWorlds};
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
    seeds: PathBuf,
    start: usize,
    count: usize,
    shard: (usize, usize),
    model: PathBuf,
    infer: String,
    net: PathBuf,
    out: PathBuf,
    worlds: usize,
    p_dec: f64,
    ad: bool,
    screen: usize,
    cap: usize,
    /// The searches' potion costs (one `seg` play per value).
    pot_costs: Vec<f64>,
    /// The final fight's leaf utility (`--boundary legacy|act3-boss2`).
    boundary: BoundaryArg,
    boundary_table: Option<Arc<BoundaryUtility>>,
    pessimism_pot: f32,
}

fn parse() -> Args {
    let mut a = Args {
        cfg: NetCfg::default(),
        front: sts2_alphadefect::front::FrontMode::default(),
        seeds: PathBuf::from("W1.json"),
        start: 0,
        count: 1,
        shard: (0, 1),
        model: PathBuf::from("fool_v36500.onnx"),
        infer: "tract".into(),
        net: PathBuf::from("fight_nnue.bin"),
        out: PathBuf::from("seg_net_audit.jsonl"),
        worlds: 32,
        p_dec: 0.1,
        ad: false,
        screen: 4096,
        cap: 600,
        pot_costs: vec![0.1, 0.0],
        boundary: BoundaryArg::Legacy,
        boundary_table: None,
        pessimism_pot: 1.0,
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
            "--net" => a.net = x.into(),
            "--out" => a.out = x.into(),
            "--worlds" => a.worlds = x.parse().expect("worlds"),
            "--p-dec" => a.p_dec = x.parse().expect("p-dec"),
            "--front" => {
                a.front = sts2_alphadefect::front::FrontMode::parse(&x).expect("--front");
            }
            "--ad-top-k" => a.cfg.ad_top_k = x.parse().expect("--ad-top-k"),
            "--margin" => a.cfg.margin = x.parse().expect("--margin"),
            "--lcb-beta" => a.cfg.lcb_beta = x.parse().expect("--lcb-beta"),
            "--hp-weight" => a.cfg.hp_weight = x.parse().expect("--hp-weight"),
            "--screen" => a.screen = x.parse().expect("screen"),
            "--cap" => a.cap = x.parse().expect("cap"),
            "--pot-costs" => a.pot_costs = x.split(',').map(|s| s.parse().expect("pot-costs")).collect(),
            "--boundary" => {
                a.boundary = BoundaryArg::parse(&x).unwrap_or_else(|e| panic!("{e}"));
                // A file table is one fight's: it cannot apply across runs.
                assert!(!matches!(a.boundary, BoundaryArg::File(_)), "--boundary: legacy|act3-boss2 only");
            }
            "--pessimism-pot" => a.pessimism_pot = x.parse().expect("pessimism-pot"),
            "--ad" => {
                a.ad = true;
                i += 1;
                continue;
            }
            o => panic!("unknown argument {o}"),
        }
        i += 2;
    }
    assert!(a.cfg.margin.is_finite(), "--margin must be finite");
    assert!(a.cfg.lcb_beta.is_finite() && a.cfg.lcb_beta >= 0.0, "--lcb-beta must be finite and nonnegative");
    assert!((0.0..=1.0).contains(&a.cfg.hp_weight), "--hp-weight must be in [0, 1]");
    a.boundary_table = a.boundary.resolve().expect("boundary");
    a
}

fn fighting(rm: &RunManager) -> bool {
    rm.phase() == Phase::Combat && rm.combat.as_ref().is_some_and(|c| !c.is_over)
}

/// The fight played to its settlement by the policy: `[won, hp_end, mhp_end, potions drunk]`, and whether it failed.
fn to_end(model: &Model, mut h: Host, mut r: RunManager, cap: usize, pots0: usize) -> (Vec<f64>, bool) {
    let mut err = false;
    let mut pots_last = r.combat.as_ref().map_or(pots0, |c| c.player.potions.len());
    let (mut steps, mut settle) = (0usize, 0usize);
    loop {
        let Ok(f) = h.observe(&mut r, true) else {
            err = true;
            break;
        };
        if f.choices.is_empty() || f.frame.header[hdr::DONE] != 0 || r.phase() != Phase::Combat {
            break;
        }
        if let Some(c) = r.combat.as_ref().filter(|c| !c.is_over) {
            pots_last = c.player.potions.len();
        }
        if !fighting(&r) {
            settle += 1;
            if settle > 8 {
                err = true;
                break;
            }
        }
        let Ok(p) = policy::pick(model, &h, &r, &f) else {
            err = true;
            break;
        };
        if h.step(&mut r, p.act).is_err() {
            err = true;
            break;
        }
        steps += 1;
        if steps > cap {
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
            pots0.saturating_sub(pots_last) as f64,
        ],
        err,
    )
}

/// One play: a first move (host index) and the line to follow after it.
#[derive(Clone, PartialEq)]
struct Play {
    first: usize,
    line: Option<Vec<Move>>,
}

#[allow(clippy::too_many_lines)]
fn play(seed: &str, idx: usize, args: &Args, model: &Model, net: &Net, out: &mut impl std::io::Write) -> Value {
    let t0 = Instant::now();
    let (mut host, mut rm) = match Host::new_run(&RunConfig {
        seed: seed.to_string(),
        ascension: 10,
        stall_turns: 20,
        loop_cut: true,
        route_summary: true,
    }) {
        Ok(x) => x,
        Err(e) => return json!({"run": true, "seed": seed, "idx": idx, "err": e}),
    };
    let mut stepped = false;
    let mut steps = 0usize;
    let mut fights: Vec<(bool, i32)> = Vec::new();
    let mut in_fight = false;
    let (mut seen, mut audited, mut n_err) = (0usize, 0usize, 0usize);
    let mut header = [0i32; 34];
    let mut err = None;
    loop {
        let f = match host.observe(&mut rm, stepped) {
            Ok(f) => f,
            Err(e) => {
                err = Some(format!("observe: {e}"));
                break;
            }
        };
        header.copy_from_slice(&f.frame.header[..34]);
        if f.choices.is_empty() || f.frame.header[hdr::DONE] != 0 {
            break;
        }
        let fight_now = fighting(&rm);
        if fight_now && !in_fight {
            let c = rm.combat.as_ref().expect("fight");
            fights.push((c.is_boss, header[hdr::FLOOR]));
        }
        in_fight = fight_now;
        let p = match policy::pick(model, &host, &rm, &f) {
            Ok(p) => p,
            Err(e) => {
                err = Some(format!("model: {e}"));
                break;
            }
        };
        let c = rm.combat.as_ref();
        let be = c.is_some_and(|c| c.is_boss || c.is_elite);
        if fight_now && be && f.frame.header[hdr::IN_COMBAT] != 0 && c.is_some_and(|c| c.pending_choice.is_none()) {
            if let Some(o) = p.out.as_ref() {
                let probs = o.probs();
                let keys = frame_keys(&f.frame);
                if sts2_alphadefect::ad_search::gated(&probs, &AdCfg::default()) && first_index(&keys).len() > 1 {
                    seen += 1;
                    let key = (idx as u64) << 24 ^ steps as u64;
                    if (splitmix64(key ^ 0x5A) >> 11) as f64 / (1u64 << 53) as f64 <= args.p_dec {
                        let dec = decision_seed(seed, steps);
                        let g = Globals::save();
                        // The searches.
                        let mut segs = Vec::new();
                        // The final fight: the act-3 boss after the first act-3 boss.
                        let n_boss = fights.iter().filter(|x| x.0).count();
                        let final_boss = c.is_some_and(|c| c.is_boss) && rm.run_state.act_index == 3 && n_boss >= 4;
                        let boundary = if final_boss { args.boundary_table.clone() } else { None };
                        let boundary_name = if boundary.is_some() { args.boundary.name() } else { "legacy".into() };
                        for &pc in &args.pot_costs {
                            let ts = Instant::now();
                            let cfg = NetCfg {
                                screen: args.screen,
                                pot_cost: pc,
                                front: args.front,
                                boundary: boundary.clone(),
                                pessimism_pot: args.pessimism_pot,
                                ..args.cfg.clone()
                            };
                            let sr = segment::search_net(&host, &rm, &probs, model, net, dec, &cfg);
                            g.restore();
                            match sr {
                                Ok((so, ns)) => segs.push((pc, so, ns, ts.elapsed().as_secs_f64() * 1e3)),
                                Err(_) => n_err += 1,
                            }
                        }
                        if segs.len() != args.pot_costs.len() {
                            if !host_step(&mut host, &mut rm, p.act, &mut err) {
                                break;
                            }
                            stepped = true;
                            steps += 1;
                            continue;
                        }
                        let ad = if args.ad {
                            let boss3 = fights.iter().filter(|x| x.0).count();
                            let ctx = FightCtx {
                                boss3_first: rm.combat.as_ref().is_some_and(|c| c.is_boss) && rm.run_state.act_index == 3 && boss3 == 3,
                                floor0: fights.last().map_or(0, |x| x.1),
                            };
                            let r = {
                                let mut ws = EngineWorlds::new(&rm, &host);
                                sts2_alphadefect::ad_search::search(&mut ws, model, &f.frame, &probs, dec, ctx, &AdCfg::default())
                            };
                            g.restore();
                            r.ok().map(|o| o.best)
                        } else {
                            None
                        };
                        // The distinct plays.
                        let mut plays: Vec<Play> = Vec::new();
                        let mut put = |pl: Play| -> usize {
                            if let Some(i) = plays.iter().position(|x| *x == pl) {
                                return i;
                            }
                            plays.push(pl);
                            plays.len() - 1
                        };
                        let i_pol = put(Play { first: p.act, line: None });
                        let i_gr = put(Play { first: p.greedy, line: None });
                        let mut seg_rec = Vec::new();
                        for (pc, so, ns, ms) in &segs {
                            let i_seg = put(Play {
                                first: so.best,
                                line: (so.changed && so.line.len() > 1).then(|| so.line.clone()),
                            });
                            let i_seg1 = put(Play { first: so.best, line: None });
                            seg_rec.push(json!({"pot_cost": pc, "boundary": boundary_name, "pick": i_seg, "pick1": i_seg1, "ms": ms, "nodes": so.nodes,
                                "front": so.front, "screened": so.screened, "valued": ns.valued, "capped": so.capped,
                                "changed": so.changed, "line_len": so.line.len(), "best_u": ns.best_u, "greedy_u": ns.greedy_u}));
                        }
                        let i_ad = ad.map(|b| put(Play { first: b, line: None }));
                        // Played on in fresh worlds.
                        let wseed = (splitmix64(key ^ 0xA0D17) as u32) & 0x3FFF_FFFF;
                        let pots0 = rm.combat.as_ref().map_or(0, |c| c.player.potions.len());
                        let tp = Instant::now();
                        let mut outs = Vec::new();
                        for pl in &plays {
                            let mut o = Vec::with_capacity(args.worlds);
                            for w in 0..args.worlds {
                                g.restore();
                                let mut h = host.clone();
                                let mut r = rm.clone();
                                reseed(&mut r, wseed.wrapping_add(w as u32));
                                if h.step(&mut r, pl.first).is_err() {
                                    n_err += 1;
                                    continue;
                                }
                                if let Some(line) = &pl.line {
                                    for m in line.iter().skip(1) {
                                        let Ok(_) = h.observe(&mut r, true) else { break };
                                        if !fighting(&r) {
                                            break;
                                        }
                                        let Some(i) = segment::host_move(&h, &r, m) else { break };
                                        if h.step(&mut r, i).is_err() {
                                            break;
                                        }
                                    }
                                }
                                let (x, e) = to_end(model, h, r, args.cap, pots0);
                                n_err += usize::from(e);
                                o.push(x);
                            }
                            outs.push(o);
                        }
                        g.restore();
                        let cs = rm.combat.as_ref().expect("fight");
                        let rec = json!({
                            "ad_top_k": args.cfg.ad_top_k, "margin": args.cfg.margin, "lcb_beta": args.cfg.lcb_beta, "hp_weight": args.cfg.hp_weight,
                            "seed": seed, "idx": idx, "steps": steps, "boss": cs.is_boss, "act": rm.run_state.act_index,
                            "floor": header[hdr::FLOOR], "turn": cs.turn_number(), "hp": cs.player.current_hp,
                            "mhp": cs.player.max_hp, "nc": f.choices.len(), "nkeys": first_index(&keys).len(),
                            "pick": {"policy": i_pol, "greedy": i_gr, "ad": i_ad}, "segs": seg_rec, "pots": pots0,
                            "prior": plays.iter().map(|x| probs[x.first]).collect::<Vec<_>>(),
                            "out": outs, "play_ms": tp.elapsed().as_secs_f64() * 1e3,
                        });
                        writeln!(out, "{rec}").expect("write");
                        audited += 1;
                    }
                }
            }
        }
        if !host_step(&mut host, &mut rm, p.act, &mut err) {
            break;
        }
        stepped = true;
        steps += 1;
        if steps > 6000 {
            err = Some("step cap".into());
            break;
        }
    }
    json!({"run": true, "seed": seed, "idx": idx, "err": err, "seen": seen, "audited": audited, "traj_err": n_err,
           "won": header[hdr::VICTORY] != 0 && err.is_none(), "floor": header[hdr::FLOOR],
           "secs": t0.elapsed().as_secs_f64()})
}

fn host_step(host: &mut Host, rm: &mut RunManager, i: usize, err: &mut Option<String>) -> bool {
    match host.step(rm, i) {
        Ok(()) => true,
        Err(e) => {
            *err = Some(format!("step: {e}"));
            false
        }
    }
}

fn main() {
    let args = parse();
    sts2_advisor::serve::install_engine();
    let raw = std::fs::read_to_string(&args.seeds).expect("seed file");
    let v: Value = serde_json::from_str(&raw).expect("seed json");
    let seeds: Vec<String> = v["seeds"].as_array().expect("seeds").iter().map(|s| s.as_str().expect("seed").to_string()).collect();
    let model = Model::open(&args.infer, &args.model).unwrap_or_else(|e| {
        eprintln!("seg_net_audit: model: {e}");
        std::process::exit(2)
    });
    let net = Net::load(&args.net).unwrap_or_else(|e| {
        eprintln!("seg_net_audit: net: {e}");
        std::process::exit(2)
    });
    let done: BTreeSet<String> = std::fs::read_to_string(&args.out)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|r| r["run"] == true)
        .filter_map(|r| r["seed"].as_str().map(str::to_string))
        .collect();
    let mut out = std::fs::OpenOptions::new().create(true).append(true).open(&args.out).expect("out");
    let end = (args.start + args.count).min(seeds.len());
    for (idx, seed) in seeds.iter().enumerate().take(end).skip(args.start) {
        if idx % args.shard.1 != args.shard.0 || done.contains(seed) {
            continue;
        }
        // Decision lines are written as they come (a run cut short keeps them); the run line marks it finished.
        let mut rec = play(seed, idx, &args, &model, &net, &mut out);
        rec["ad_top_k"] = json!(args.cfg.ad_top_k);
        rec["margin"] = json!(args.cfg.margin);
        rec["lcb_beta"] = json!(args.cfg.lcb_beta);
        rec["hp_weight"] = json!(args.cfg.hp_weight);
        writeln!(out, "{rec}").expect("write");
        out.flush().expect("flush");
        eprintln!("{idx} {seed}: audited {} of {} traj_err {} {:.0}s", rec["audited"], rec["seen"], rec["traj_err"],
                  rec["secs"].as_f64().unwrap_or(0.0));
    }
}
