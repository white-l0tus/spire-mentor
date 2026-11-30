//! The segment search's direct leaf path for the fight net
//! ([`sts2_alphadefect::segment::LeafEval`]): does a leaf observed straight
//! from its engine state read like the host's own frame, how fast is it, and
//! what does [`sts2_alphadefect::segment::search_net`] spend on real
//! decisions.
//!
//! The model plays greedy runs. At fight decisions (every `--stride`-th):
//! - `--walks` random lines of up to `--len` moves from the real state, on
//!   the engine and on host copies side by side (as `seg_check`). At every
//!   step the fight tokens of the direct frame (the engine state in a scratch
//!   run, observed by a host copy) are compared with the host's frame, and
//!   the net's reads of the two;
//! - at the line's end, when the turn can end: the turn ended on both (the
//!   same hidden streams), forced moves played, and the next frames compared.
//!
//! At boss and elite decisions with two moves or more (every
//! `--search-stride`-th), `search_net` runs with `--screen` leaves and
//! records what it spent.
//!
//! ```text
//! cargo +1.99.1 run --release --example seg_net_check -- --seeds W1.json \
//!     --net fight_nnue.bin --start 0 --count 2 --out snc.jsonl
//! ```

use std::io::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use fool_alphadefect_adapter::obs::{Frame, Globals};
use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_alphadefect::ad_search::{first_index, frame_keys, hdr};
use sts2_alphadefect::fight_nnue::{Net, Tok};
use sts2_alphadefect::model::Model;
use sts2_alphadefect::segment::{self, advance, host_index, LeafEval, NetCfg};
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
    net: PathBuf,
    out: PathBuf,
    stride: usize,
    walks: usize,
    len: usize,
    search_stride: usize,
    screen: usize,
}

fn parse() -> Args {
    let mut a = Args {
        seeds: PathBuf::from("W1.json"),
        start: 0,
        count: 1,
        shard: (0, 1),
        model: PathBuf::from("fool_v36500.onnx"),
        infer: "tract".into(),
        net: PathBuf::from("fight_nnue.bin"),
        out: PathBuf::from("seg_net_check.jsonl"),
        stride: 3,
        walks: 4,
        len: 10,
        search_stride: 6,
        screen: 4096,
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
            "--stride" => a.stride = x.parse().expect("stride"),
            "--walks" => a.walks = x.parse().expect("walks"),
            "--len" => a.len = x.parse().expect("len"),
            "--search-stride" => a.search_stride = x.parse().expect("search-stride"),
            "--screen" => a.screen = x.parse().expect("screen"),
            o => panic!("unknown argument {o}"),
        }
        i += 2;
    }
    a
}

#[derive(Default)]
struct Tally {
    compared: usize,
    tok_diff: usize,
    end_compared: usize,
    end_diff: usize,
    max_dwin: f64,
    max_dhp: f64,
    errors: usize,
    direct_us: f64,
    read_us: f64,
    direct_n: usize,
    examples: Vec<Value>,
}

fn sorted_keys(net: &Net, f: &Frame) -> Vec<Tok> {
    let mut t = Vec::new();
    net.tokens(f, &mut t);
    t.sort_by(|a, b| a.key().cmp(&b.key()));
    t
}

fn diff_kinds(a: &[Tok], b: &[Tok]) -> Value {
    let ka: Vec<_> = a.iter().map(Tok::key).collect();
    let kb: Vec<_> = b.iter().map(Tok::key).collect();
    let only_a: Vec<String> = a.iter().filter(|t| !kb.contains(&t.key())).take(4).map(|t| format!("{:?} {:?}", t.i, &t.f[..12])).collect();
    let only_b: Vec<String> = b.iter().filter(|t| !ka.contains(&t.key())).take(4).map(|t| format!("{:?} {:?}", t.i, &t.f[..12])).collect();
    json!({"direct_only": only_a, "host_only": only_b, "n_direct": a.len(), "n_host": b.len()})
}

/// Compare the direct frame of `st` with the host frame `hf`.
fn compare(ev: &mut LeafEval<'_>, st: &CombatState, hf: &Frame, t: &mut Tally, end: bool, ctx: &Value) {
    let t0 = Instant::now();
    let Ok(df) = ev.frame_of(st) else {
        t.errors += 1;
        return;
    };
    t.direct_us += t0.elapsed().as_secs_f64() * 1e6;
    let t1 = Instant::now();
    let od = ev.read(&df.frame);
    t.read_us += t1.elapsed().as_secs_f64() * 1e6;
    t.direct_n += 1;
    let oh = ev.read(hf);
    let (a, b) = (sorted_keys(ev.net, &df.frame), sorted_keys(ev.net, hf));
    let same = a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| x.key() == y.key());
    if end {
        t.end_compared += 1;
    } else {
        t.compared += 1;
    }
    t.max_dwin = t.max_dwin.max(f64::from((od.win() - oh.win()).abs()));
    t.max_dhp = t.max_dhp.max(f64::from((od.hp_frac() - oh.hp_frac()).abs()));
    if !same {
        if end {
            t.end_diff += 1;
        } else {
            t.tok_diff += 1;
        }
        if t.examples.len() < 10 {
            let mut v = diff_kinds(&a, &b);
            v["end"] = json!(end);
            v["at"] = ctx.clone();
            v["dwin"] = json!(od.win() - oh.win());
            t.examples.push(v);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn walk(c0: &CombatState, host: &Host, rm: &RunManager, net: &Net, seed: u64, len: usize, t: &mut Tally, ctx: &Value) {
    let mut ev = LeafEval::new(host, rm, net);
    let mut st = c0.clone();
    let mut h = host.clone();
    let mut r = rm.clone();
    let mut rng = seed;
    for _ in 0..len {
        let mapped: Vec<(Action, usize)> = sts2_core::legal_actions(&st)
            .into_iter()
            .filter(|a| *a != Action::EndTurn)
            .filter_map(|a| host_index(&h, &a).map(|i| (a, i)))
            .collect();
        rng = splitmix64(rng);
        // End the turn with probability 1/4 (or when nothing else is left).
        if mapped.is_empty() || rng % 4 == 0 {
            let Some(ie) = host_index(&h, &Action::EndTurn) else { return };
            let mut s2 = st.clone();
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sts2_core::apply(&mut s2, Action::EndTurn))).is_err() {
                t.errors += 1;
                return;
            }
            advance(&mut s2);
            let g = Globals::save();
            let (mut h2, mut r2) = (h.clone(), r.clone());
            let ok = (|| -> Result<Option<Frame>, String> {
                h2.step(&mut r2, ie)?;
                let mut f = h2.observe(&mut r2, true)?;
                for _ in 0..64 {
                    let live = r2.phase() == RunPhase::Combat && r2.combat.as_ref().is_some_and(|c| !c.is_over);
                    if !live || f.choices.len() != 1 {
                        break;
                    }
                    h2.step(&mut r2, 0)?;
                    f = h2.observe(&mut r2, true)?;
                }
                let live = r2.phase() == RunPhase::Combat && r2.combat.as_ref().is_some_and(|c| !c.is_over);
                Ok(live.then_some(f.frame))
            })();
            g.restore();
            match ok {
                Ok(Some(hf)) if !s2.is_over => compare(&mut ev, &s2, &hf, t, true, ctx),
                Ok(_) => {}
                Err(_) => t.errors += 1,
            }
            return;
        }
        let (a, i) = mapped[(rng >> 8) as usize % mapped.len()].clone();
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sts2_core::apply(&mut st, a))).is_err() {
            t.errors += 1;
            return;
        }
        let g = Globals::save();
        let hf = h.step(&mut r, i).and_then(|()| h.observe(&mut r, true));
        g.restore();
        let Ok(hf) = hf else {
            t.errors += 1;
            return;
        };
        if st.is_over || r.combat.as_ref().is_none_or(|c| c.is_over) {
            return;
        }
        compare(&mut ev, &st, &hf.frame, t, false, ctx);
    }
}

#[allow(clippy::too_many_lines)]
fn play(seed: &str, idx: usize, args: &Args, model: &Model, net: &Net, out: &mut impl std::io::Write) -> Value {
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
    let (mut stepped, mut n, mut nb, mut steps) = (false, 0usize, 0usize, 0usize);
    let mut searches = 0usize;
    loop {
        let Ok(f) = host.observe(&mut rm, stepped) else { break };
        if f.choices.is_empty() || f.frame.header[hdr::DONE] != 0 {
            break;
        }
        let fighting = rm.phase() == RunPhase::Combat && rm.combat.as_ref().is_some_and(|c| !c.is_over);
        let o = if f.choices.len() > 1 { model.eval(&f.frame).ok() } else { None };
        if fighting && f.frame.header[hdr::IN_COMBAT] != 0 {
            n += 1;
            let c0 = rm.combat.clone().expect("fight");
            let ctx = json!({"seed": seed, "steps": steps, "floor": f.frame.header[hdr::FLOOR]});
            if n.is_multiple_of(args.stride.max(1)) {
                let g = Globals::save();
                for w in 0..args.walks {
                    walk(&c0, &host, &rm, net, splitmix64((idx as u64) << 32 ^ (steps as u64) << 8 ^ w as u64), args.len, &mut t, &ctx);
                    g.restore();
                }
            }
            let be = c0.is_boss || c0.is_elite;
            if be && c0.pending_choice.is_none() {
                if let Some(o) = o.as_ref() {
                    let keys = frame_keys(&f.frame);
                    if first_index(&keys).len() > 1 {
                        nb += 1;
                        if nb.is_multiple_of(args.search_stride.max(1)) {
                            let g = Globals::save();
                            let cfg = NetCfg { screen: args.screen, ..NetCfg::default() };
                            let dec = sts2_alphadefect::ad_search::decision_seed(seed, steps);
                            let got = segment::search_net(&host, &rm, &o.probs(), model, net, dec, &cfg);
                            g.restore();
                            let rec = match got {
                                Ok((so, ns)) => json!({"kind": "search", "seed": seed, "steps": steps,
                                    "floor": f.frame.header[hdr::FLOOR], "boss": c0.is_boss,
                                    "nodes": so.nodes, "leaves": so.leaves, "front": so.front, "screened": so.screened,
                                    "valued": ns.valued, "frames": ns.frames, "replays": ns.replays, "settles": ns.settles,
                                    "walk_ms": ns.walk_ms, "screen_ms": ns.screen_ms, "refine_ms": ns.refine_ms, "ms": so.ms,
                                    "capped": so.capped, "changed": so.changed, "best_u": ns.best_u, "greedy_u": ns.greedy_u}),
                                Err(e) => json!({"kind": "search", "seed": seed, "steps": steps, "err": e}),
                            };
                            writeln!(out, "{rec}").expect("write");
                            searches += 1;
                        }
                    }
                }
            }
        }
        let i = o.as_ref().map_or(0, sts2_alphadefect::model::Output::argmax);
        if host.step(&mut rm, i).is_err() {
            break;
        }
        stepped = true;
        steps += 1;
    }
    json!({"run": true, "seed": seed, "idx": idx, "compared": t.compared, "tok_diff": t.tok_diff,
           "end_compared": t.end_compared, "end_diff": t.end_diff, "max_dwin": t.max_dwin, "max_dhp": t.max_dhp,
           "errors": t.errors, "direct_us": t.direct_us / t.direct_n.max(1) as f64,
           "read_us": t.read_us / t.direct_n.max(1) as f64, "searches": searches, "examples": t.examples})
}

fn main() {
    let args = parse();
    sts2_advisor::serve::install_engine();
    let raw = std::fs::read_to_string(&args.seeds).expect("seed file");
    let v: Value = serde_json::from_str(&raw).expect("seed json");
    let seeds: Vec<String> = v["seeds"].as_array().expect("seeds").iter().map(|s| s.as_str().expect("seed").to_string()).collect();
    let model = Model::open(&args.infer, &args.model).unwrap_or_else(|e| {
        eprintln!("seg_net_check: model: {e}");
        std::process::exit(2)
    });
    let net = Net::load(&args.net).unwrap_or_else(|e| {
        eprintln!("seg_net_check: net: {e}");
        std::process::exit(2)
    });
    let mut out = std::fs::OpenOptions::new().create(true).append(true).open(&args.out).expect("out");
    let end = (args.start + args.count).min(seeds.len());
    for (idx, seed) in seeds.iter().enumerate().take(end).skip(args.start) {
        if idx % args.shard.1 != args.shard.0 {
            continue;
        }
        let rec = play(seed, idx, &args, &model, &net, &mut out);
        writeln!(out, "{rec}").expect("write");
        out.flush().expect("flush");
        eprintln!(
            "{idx} {seed}: compared {} diff {} | end {} diff {} | direct {:.0}us read {:.1}us | searches {}",
            rec["compared"], rec["tok_diff"], rec["end_compared"], rec["end_diff"],
            rec["direct_us"].as_f64().unwrap_or(0.0), rec["read_us"].as_f64().unwrap_or(0.0), rec["searches"]
        );
    }
}
