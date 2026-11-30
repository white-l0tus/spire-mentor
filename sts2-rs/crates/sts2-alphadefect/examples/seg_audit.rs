//! S2 of plan_segment_search.md (built on value_audit): at AD-gated Boss/Elite decisions
//! of greedy runs, the moves greedy, AD search and segment search pick, each played
//! on to the fight's end in worlds no search used.
//!
//! (From value_audit:) How well the value head ranks a fight decision's moves: the Bellman
//! residual at the decision and how the siblings' values order against
//! deeper returns.
//!
//! The model plays greedy runs. At boss and elite fight decisions with at
//! least two distinct moves (every `--stride`-th), the top `--cands` moves
//! by prior are each taken in `--worlds` worlds (AD search's reseeded
//! copies, the same seeds for every move):
//!
//! - **one step:** the path rewards plus the value of the next decision
//!   frame (`q1`, per world);
//! - **to the fight's end:** the model plays on greedily in that world
//!   until the fight is over (or the run ends), and the return is the path
//!   rewards plus the value there (`qr`, per world).
//!
//! One JSON line per decision: the root's value and policy, and per move
//! its prior and the per-world `q1` and `qr`. `experiments/advisor/
//! value_audit.py` reads them.
//!
//! ```text
//! cargo +1.99.1 run --release --example value_audit -- --seeds W1.json \
//!     --start 0 --count 200 --shard 0/1 --infer remote:SOCK --out va.jsonl
//! ```

use std::collections::BTreeSet;
use std::io::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use fool_alphadefect_adapter::obs::Frame;
use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_alphadefect::ad_search::{
    decision_seed, first_index, frame_keys, hdr, FightCtx, PathAcc, Rewards, Worlds,
};
use sts2_alphadefect::ad_world::EngineWorlds;
use sts2_alphadefect::ad_search::Cfg as AdCfg;
use sts2_alphadefect::model::Model;
use sts2_alphadefect::segment::{self, SegCfg};
use sts2_core::run_manager::Phase;

struct Args {
    seeds: PathBuf,
    start: usize,
    count: usize,
    shard: (usize, usize),
    model: PathBuf,
    infer: String,
    out: PathBuf,
    worlds: u32,
    cands: usize,
    stride: usize,
    cap: usize,
}

fn parse() -> Args {
    let mut a = Args {
        seeds: PathBuf::from("W1.json"),
        start: 0,
        count: 1,
        shard: (0, 1),
        model: PathBuf::from("fool_v36500.onnx"),
        infer: "tract".into(),
        out: PathBuf::from("value_audit.jsonl"),
        worlds: 16,
        cands: 4,
        stride: 4,
        cap: 400,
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
            "--worlds" => a.worlds = x.parse().expect("worlds"),
            "--cands" => a.cands = x.parse().expect("cands"),
            "--stride" => a.stride = x.parse().expect("stride"),
            "--cap" => a.cap = x.parse().expect("cap"),
            o => panic!("unknown argument {o}"),
        }
        i += 2;
    }
    a
}

fn argmax(p: &[f64]) -> usize {
    let mut b = 0;
    for (i, &x) in p.iter().enumerate() {
        if x > p[b] {
            b = i;
        }
    }
    b
}

/// One world of one move, walked to the fight's end.
struct Traj<W> {
    w: W,
    cand: usize,
    world: usize,
    path: PathAcc,
    q1: Option<f64>,
    /// The value at the last in-fight decision reached.
    vlast: Option<f64>,
    steps: usize,
}

/// Per (move, world): `q1`, `qr`, the last in-fight value, HP at the end,
/// and whether the run died.
#[derive(Default)]
struct Grid {
    q1: Vec<Vec<Option<f64>>>,
    qr: Vec<Vec<Option<f64>>>,
    ql: Vec<Vec<Option<f64>>>,
    hp: Vec<Vec<Option<i32>>>,
    died: Vec<Vec<Option<bool>>>,
    errors: usize,
}

fn ended(h: &[i32]) -> bool {
    h[hdr::DONE] != 0 || h[hdr::STUCK] != 0 || h[hdr::NUM_ACTIONS] == 0
}

/// `q1` and `qr` of every (move, world): every world walked in lockstep, the
/// live ones' frames valued in one batch per round.
fn audit(
    ws: &mut EngineWorlds<'_>,
    model: &Model,
    first: &[usize],
    lines: &[Option<Vec<segment::Move>>],
    dec: u32,
    ctx: FightCtx,
    root: &Frame,
    args: &Args,
) -> Result<Grid, String> {
    let rw = Rewards::default();
    let nk = first.len();
    let nw = args.worlds as usize;
    let mut g = Grid {
        q1: vec![vec![None; nw]; nk],
        qr: vec![vec![None; nw]; nk],
        ql: vec![vec![None; nw]; nk],
        hp: vec![vec![None; nw]; nk],
        died: vec![vec![None; nw]; nk],
        errors: 0,
    };
    let mut live: Vec<Traj<_>> = Vec::new();
    for (c, &fi) in first.iter().enumerate() {
        for s in 0..nw {
            let started = ws.start(dec.wrapping_add(s as u32), fi).map(|mut w| {
                // Follow the rest of the planned line (a move the world took
                // on its own, a single candidate, is skipped).
                if let Some(Some(line)) = lines.get(c) {
                    for m in line.iter().skip(1) {
                        let (h, r) = ws.host_rm(&w);
                        if h.actions().is_empty() || r.combat.as_ref().is_none_or(|x| x.is_over) {
                            break;
                        }
                        if let Some(i) = segment::host_move(h, r, m) {
                            if ws.step(&mut w, i).is_err() {
                                break;
                            }
                        }
                    }
                }
                w
            });
            match started {
                Ok(w) => live.push(Traj {
                    w,
                    cand: c,
                    world: s,
                    path: PathAcc::new(root),
                    q1: None,
                    vlast: None,
                    steps: 0,
                }),
                Err(_) => g.errors += 1,
            }
        }
    }
    while !live.is_empty() {
        // Rewards to here; the finished ones out.
        let mut keep = Vec::new();
        for mut t in live.drain(..) {
            let h = ws.frame(&t.w).header;
            t.path.add(&rw, &ctx, &h);
            if ended(&h) {
                let (c, w) = (t.cand, t.world);
                if t.q1.is_none() {
                    g.q1[c][w] = Some(t.path.acc);
                }
                g.qr[c][w] = Some(t.path.acc);
                g.ql[c][w] = Some(t.vlast.unwrap_or(t.path.acc));
                g.hp[c][w] = Some(h[hdr::HP]);
                g.died[c][w] = Some(h[hdr::VICTORY] == 0 || h[hdr::STUCK] != 0);
            } else {
                keep.push(t);
            }
        }
        live = keep;
        if live.is_empty() {
            break;
        }
        let frames: Vec<&Frame> = live.iter().map(|t| ws.frame(&t.w)).collect();
        let got = model.eval_many(&frames)?;
        let mut keep = Vec::new();
        for (mut t, o) in live.drain(..).zip(got) {
            let v = t.path.acc + f64::from(o.value);
            let (c, w) = (t.cand, t.world);
            if t.q1.is_none() {
                t.q1 = Some(v);
                g.q1[c][w] = Some(v);
            }
            let h = ws.frame(&t.w).header;
            if h[hdr::IN_COMBAT] != 0 {
                t.vlast = Some(v);
            }
            if h[hdr::IN_COMBAT] == 0 || t.steps >= args.cap {
                g.qr[c][w] = Some(v);
                g.ql[c][w] = t.vlast;
                g.hp[c][w] = Some(h[hdr::HP]);
                g.died[c][w] = Some(false);
                continue;
            }
            let a = argmax(&o.probs());
            if ws.step(&mut t.w, a).is_err() {
                g.errors += 1;
                continue;
            }
            t.steps += 1;
            keep.push(t);
        }
        live = keep;
    }
    Ok(g)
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
    let mut steps = 0usize;
    // (room, act, floor) of each fight, as run_eval keeps them.
    let mut fights: Vec<(String, i32, i32)> = Vec::new();
    // Per fight on the real run: the value at its decisions (first, last)
    // and at the first decision after it (the real trajectory's drift).
    let mut fv: Vec<Value> = Vec::new();
    let mut cur: Option<(f64, f64, usize)> = None;
    let mut pending_post = 0usize;
    let mut in_fight = false;
    let mut seen = 0usize;
    let mut audited = 0usize;
    let mut header = [0i32; 64];
    let mut err: Option<String> = None;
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
            let room = if c.is_boss {
                "Boss"
            } else if c.is_elite {
                "Elite"
            } else {
                "Monster"
            };
            fights.push((room.into(), header[hdr::ACT], header[hdr::FLOOR]));
        }
        in_fight = fighting;
        let nc = f.choices.len();
        let (greedy, probs, value) = if nc > 1 {
            match model.eval(&f.frame) {
                Ok(o) => (o.argmax(), o.probs(), f64::from(o.value)),
                Err(e) => {
                    err = Some(format!("model: {e}"));
                    break;
                }
            }
        } else {
            (0, vec![1.0], 0.0)
        };
        if nc > 1 {
            if fighting && f.frame.header[hdr::IN_COMBAT] != 0 {
                cur = Some(match cur {
                    None => (value, value, 1),
                    Some((a, _, n)) => (a, value, n + 1),
                });
            } else if pending_post > 0 {
                if let Some(last) = fv.last_mut() {
                    if pending_post == 4 {
                        last["v_post"] = json!(value);
                    }
                    if let Some(a) = last["post"].as_array_mut() {
                        a.push(json!([f.kind, value]));
                    } else {
                        last["post"] = json!([[f.kind, value]]);
                    }
                }
                pending_post -= 1;
            }
        }
        if !fighting {
            if let Some((a, b, n)) = cur.take() {
                let fl = fights.last().cloned().unwrap_or_default();
                fv.push(json!({"room": fl.0, "act": fl.1, "floor": fl.2, "v_first": a, "v_last": b, "n": n, "hp_after": header[hdr::HP]}));
                pending_post = 4;
            }
        }
        let room = fights.last().map(|x| x.0.clone()).unwrap_or_default();
        let boss_elite = room == "Boss" || room == "Elite";
        if fighting
            && boss_elite
            && f.frame.header[hdr::IN_COMBAT] != 0
            && nc > 1
            && sts2_alphadefect::ad_search::gated(&probs, &AdCfg::default())
        {
            let keys = frame_keys(&f.frame);
            let fk = first_index(&keys);
            if fk.len() > 1 {
                seen += 1;
                if seen.is_multiple_of(args.stride.max(1)) {
                    let act3 = fights.iter().filter(|x| x.0 == "Boss" && x.1 == 2).count();
                    let fl = fights.last();
                    let ctx = FightCtx {
                        boss3_first: fl.is_some_and(|x| x.0 == "Boss" && x.1 == 2) && act3 == 1,
                        floor0: fl.map_or(0, |x| x.2),
                    };
                    let dec = decision_seed(seed, steps);
                    let ta = Instant::now();
                    let ad = {
                        let mut ws = EngineWorlds::new(&rm, &host);
                        sts2_alphadefect::ad_search::search(&mut ws, model, &f.frame, &probs, dec, ctx, &AdCfg::default())
                    };
                    let ad_ms = ta.elapsed().as_secs_f64() * 1000.0;
                    let ad = match ad {
                        Ok(o) => o,
                        Err(e) => {
                            err = Some(format!("ad: {e}"));
                            break;
                        }
                    };
                    let seg_cfg = SegCfg::default();
                    let seg = match segment::search(&host, &rm, &f.frame, &probs, model, dec, ctx, &seg_cfg) {
                        Ok(o) => o,
                        Err(e) => {
                            err = Some(format!("seg: {e}"));
                            break;
                        }
                    };
                    let seg_full = if seg.front + 1 > seg_cfg.screen.unwrap_or(usize::MAX) && seg.front <= 600 {
                        let cfg = SegCfg { screen: None, ..SegCfg::default() };
                        match segment::search(&host, &rm, &f.frame, &probs, model, dec, ctx, &cfg) {
                            Ok(o) => Some(o),
                            Err(e) => {
                                err = Some(format!("seg_full: {e}"));
                                break;
                            }
                        }
                    } else {
                        None
                    };
                    // The distinct plays the methods picked, greedy first: AD a
                    // move (then greedy), segment search its whole line.
                    let mut first: Vec<usize> = vec![greedy];
                    let mut lines: Vec<Option<Vec<segment::Move>>> = vec![None];
                    let mut put = |i: usize, l: Option<Vec<segment::Move>>| -> usize {
                        if let Some(p) = first.iter().zip(&lines).position(|(&x, y)| x == i && *y == l) {
                            return p;
                        }
                        first.push(i);
                        lines.push(l);
                        first.len() - 1
                    };
                    let p_ad = put(ad.best, None);
                    let seg_line = |o: &segment::SegOut| (!o.line.is_empty() && o.changed).then(|| o.line.clone());
                    let p_seg = put(seg.best, seg_line(&seg));
                    let p_full = seg_full.as_ref().map(|o| put(o.best, seg_line(o)));
                    let ts = Instant::now();
                    // Valued in worlds the searches did not use.
                    let got = {
                        let mut ws = EngineWorlds::new(&rm, &host);
                        audit(&mut ws, model, &first, &lines, dec.wrapping_add(1_000_003), ctx, &f.frame, args)
                    };
                    match got {
                        Ok(g) => {
                            audited += 1;
                            let c = rm.combat.as_ref().expect("fight");
                            let rec = json!({
                                "seed": seed, "idx": idx, "steps": steps,
                                "room": room, "act": header[hdr::ACT], "floor": header[hdr::FLOOR],
                                "turn": c.turn_number(), "hp": header[hdr::HP], "nc": nc, "nkeys": fk.len(),
                                "v": value, "idx_moves": first,
                                "pick": {"greedy": 0, "ad": p_ad, "seg": p_seg, "seg_full": p_full},
                                "line_len": lines.iter().map(|l| l.as_ref().map_or(0, Vec::len)).collect::<Vec<_>>(),
                                "prior": first.iter().map(|&i| probs[i]).collect::<Vec<_>>(),
                                "ad": {"ms": ad_ms.round(), "evals": ad.evals, "changed": ad.changed},
                                "seg": {"ms": seg.ms.round(), "evals": seg.evals, "nodes": seg.nodes, "leaves": seg.leaves,
                                        "front": seg.front, "screened": seg.screened, "capped": seg.capped, "won_line": seg.won_line,
                                        "changed": seg.changed},
                                "seg_full": seg_full.as_ref().map(|o| json!({"ms": o.ms.round(), "evals": o.evals, "screened": o.screened, "changed": o.changed})),
                                "qr": g.qr, "ql": g.ql, "hp_end": g.hp, "died": g.died, "errors": g.errors,
                                "ms": (ts.elapsed().as_secs_f64() * 1000.0).round(),
                            });
                            writeln!(out, "{rec}").expect("write");
                        }
                        Err(e) => {
                            err = Some(format!("audit: {e}"));
                            break;
                        }
                    }
                }
            }
        }
        if host.step(&mut rm, greedy).is_err() {
            err = Some("step".into());
            break;
        }
        stepped = true;
        steps += 1;
    }
    json!({
        "seed": seed, "idx": idx, "run": true,
        "win": i32::from(header[hdr::VICTORY] != 0), "floor": header[hdr::FLOOR],
        "decisions_seen": seen, "audited": audited, "err": err, "fights": fv,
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
        eprintln!("value_audit: model: {e}");
        std::process::exit(2)
    });
    // Resume: the runs this shard's file already finished.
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
        // Each run's decision lines are written as it goes; its run line
        // marks it finished.
        let mut buf: Vec<u8> = Vec::new();
        let rec = play(seed, idx, &args, &model, &mut buf);
        out.write_all(&buf).expect("write");
        writeln!(out, "{rec}").expect("write");
        out.flush().expect("flush");
        eprintln!(
            "{idx} {}: audited {} of {} in {}s err {}",
            seed, rec["audited"], rec["decisions_seen"], rec["s"], rec["err"]
        );
    }
}
