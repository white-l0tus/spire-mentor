//! Evaluation set for the fight-outcome net (`experiments/advisor/
//! plan_fight_nnue.md`, N4): many-world labels, and the moves' order.
//!
//! The policy is the A/B baseline, v36500 greedy + all rules
//! ([`sts2_alphadefect::policy::pick`]), as in `fight_label`. It plays whole
//! runs. At fight decisions with more than one candidate:
//!
//! - **states** (all tiers; the first decision of a fight with probability
//!   `--p-first`, the others with `--p-state`): the fight is played to its
//!   settlement in `--worlds` reseeded worlds. The line holds the per-world
//!   outcomes, the predictions at the state (the fight net, `--net`, and the
//!   AD model's combat head and value) and the AD frame (base64);
//! - **siblings** (boss and elite decisions with at least two distinct moves,
//!   with probability `--p-sib`): the top `--cands` moves by prior (the greedy
//!   and the policy's move always among them) are each taken in the same
//!   `--worlds` worlds and the fight is played to its settlement. The
//!   predictions are read at the frame after the move in the first
//!   `--pred-worlds` worlds (the move may draw cards, so its child frame
//!   depends on the world).
//!
//! An outcome is `[won, hp_end, mhp_end, hp_last, terminal]`: the HP after the
//! settlement (end-of-fight heals in; 0 when dead), max HP then, the HP at the
//! fight's last decision, and whether the move itself ended the fight.
//! `experiments/advisor/fight_nnue/fight_eval.py` reads the lines.
//!
//! ```text
//! cargo +1.99.1 run --release --example fight_eval -- --seeds FL3.json \
//!     --net fight_nnue.bin --start 0 --count 4 --infer remote:SOCK --out fe.jsonl
//! ```

use std::collections::BTreeSet;
use std::io::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use fool_alphadefect_adapter::host::HostFrame;
use fool_alphadefect_adapter::obs::{base64, Globals};
use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_alphadefect::ad_search::{first_index, frame_keys, hdr, merged_prior};
use sts2_alphadefect::ad_world::reseed;
use sts2_alphadefect::fight_nnue::Net;
use sts2_alphadefect::model::Model;
use sts2_alphadefect::policy;
use sts2_content::encounters::EncounterTier;
use sts2_core::run_manager::{Phase, RunManager};
use sts2_core::run_rng_set::splitmix64;

struct Args {
    seeds: PathBuf,
    start: usize,
    count: usize,
    shard: (usize, usize),
    model: PathBuf,
    infer: String,
    net: PathBuf,
    out: PathBuf,
    worlds: usize,
    pred_worlds: usize,
    cands: usize,
    p_first: f64,
    p_state: f64,
    p_sib: f64,
    cap: usize,
}

fn parse() -> Args {
    let mut a = Args {
        seeds: PathBuf::from("FL3.json"),
        start: 0,
        count: 1,
        shard: (0, 1),
        model: PathBuf::from("fool_v36500.onnx"),
        infer: "tract".into(),
        net: PathBuf::from("fight_nnue.bin"),
        out: PathBuf::from("fight_eval.jsonl"),
        worlds: 64,
        pred_worlds: 8,
        cands: 4,
        p_first: 0.5,
        p_state: 0.02,
        p_sib: 0.04,
        cap: 600,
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
            "--pred-worlds" => a.pred_worlds = x.parse().expect("pred-worlds"),
            "--cands" => a.cands = x.parse().expect("cands"),
            "--p-first" => a.p_first = x.parse().expect("p-first"),
            "--p-state" => a.p_state = x.parse().expect("p-state"),
            "--p-sib" => a.p_sib = x.parse().expect("p-sib"),
            "--cap" => a.cap = x.parse().expect("cap"),
            o => panic!("unknown argument {o}"),
        }
        i += 2;
    }
    a
}

fn unit(x: u64) -> f64 {
    (splitmix64(x) >> 11) as f64 / (1u64 << 53) as f64
}

const TIERS: [&str; 5] = ["weak", "normal", "event", "elite", "boss"];

fn fighting(rm: &RunManager) -> bool {
    rm.phase() == Phase::Combat && rm.combat.as_ref().is_some_and(|c| !c.is_over)
}

fn tier_real(rm: &RunManager, enc: Option<&str>) -> usize {
    if rm.run_state.event_combat.is_some() {
        return 2;
    }
    let c = rm.combat.as_ref().expect("fight");
    if c.is_boss {
        4
    } else if c.is_elite {
        3
    } else {
        match enc.and_then(sts2_content::encounters::find).map(|e| e.tier) {
            Some(EncounterTier::Weak) => 0,
            _ => 1,
        }
    }
}

/// Both models' read of a fight frame: `[nnue win, nnue hp frac, nnue hp_last
/// frac, AD win logit, AD HP-loss frac, AD value, hp, max hp]`.
fn predict(model: &Model, net: &Net, f: &HostFrame, rm: &RunManager) -> Result<Vec<f64>, String> {
    let o = net.eval(&f.frame);
    let a = model.eval(&f.frame)?;
    let c = rm.combat.as_ref().expect("fight");
    Ok(vec![
        f64::from(o.win()),
        f64::from(o.hp_frac()),
        f64::from(o.hp_last_frac()),
        f64::from(a.aux[0]),
        f64::from(a.aux[1]),
        f64::from(a.value),
        f64::from(c.player.current_hp),
        f64::from(c.player.max_hp),
    ])
}

struct End {
    out: Vec<f64>,
    pred: Option<Vec<f64>>,
    err: bool,
}

/// Play the fight to its settlement from `(h, r)`; the prediction at the first frame when `want`.
fn to_end(model: &Model, net: &Net, mut h: Host, mut r: RunManager, stepped0: bool, want: bool, cap: usize) -> End {
    let mut stepped = stepped0;
    let mut hp_last = r.combat.as_ref().map_or(r.run_state.current_hp, |c| c.player.current_hp);
    let mut pred = None;
    let mut first = true;
    let mut terminal = false;
    let (mut steps, mut settle) = (0usize, 0usize);
    let mut err = false;
    loop {
        let Ok(f) = h.observe(&mut r, stepped) else {
            err = true;
            break;
        };
        let live = fighting(&r);
        if first {
            first = false;
            if !live {
                terminal = true;
            } else if want {
                match predict(model, net, &f, &r) {
                    Ok(p) => pred = Some(p),
                    Err(_) => {
                        err = true;
                        break;
                    }
                }
            }
        }
        if f.choices.is_empty() || f.frame.header[hdr::DONE] != 0 || r.phase() != Phase::Combat {
            break;
        }
        if live {
            hp_last = r.combat.as_ref().map_or(hp_last, |c| c.player.current_hp);
        } else {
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
        stepped = true;
        steps += 1;
        if steps > cap {
            err = true;
            break;
        }
    }
    let rs = &r.run_state;
    let died = rs.current_hp <= 0 || (rs.is_over && !rs.player_won);
    End {
        out: vec![
            f64::from(u8::from(!died && !err)),
            f64::from(if died { 0 } else { rs.current_hp }),
            f64::from(rs.max_hp),
            f64::from(hp_last),
            f64::from(u8::from(terminal)),
        ],
        pred,
        err,
    }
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
    let mut in_fight = false;
    let (mut fight, mut tier, mut enc, mut first_dec) = (0usize, 0usize, String::new(), false);
    let (mut n_state, mut n_sib, mut n_err) = (0usize, 0usize, 0usize);
    let mut steps = 0usize;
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
            fight += 1;
            let e = sts2_wire::emit::run_manager::combat_encounter_id(&rm);
            tier = tier_real(&rm, e);
            enc = e.unwrap_or("").to_string();
            first_dec = true;
        }
        in_fight = fight_now;
        let p = match policy::pick(model, &host, &rm, &f) {
            Ok(p) => p,
            Err(e) => {
                err = Some(format!("model: {e}"));
                break;
            }
        };
        let nc = f.choices.len();
        if fight_now && nc > 1 {
            let key = (idx as u64) << 24 ^ steps as u64;
            let c = rm.combat.as_ref().expect("fight");
            let base = json!({"idx": idx, "seed": seed, "fight": fight, "tier": TIERS[tier], "enc": enc,
                "act": rm.run_state.act_index, "floor": header[hdr::FLOOR], "steps": steps,
                "turn": c.turn_number(), "hp": c.player.current_hp, "mhp": c.player.max_hp, "nc": nc,
                "select": c.pending_choice.is_some()});
            let wseed = (splitmix64(key ^ 0x5EED) as u32) & 0x3FFF_FFFF;
            let g = Globals::save();
            // States: many-world labels at the state.
            let pst = if first_dec { args.p_first } else { args.p_state };
            if unit(key ^ 0xA) < pst {
                let root = predict(model, net, &f, &rm);
                let mut outs = Vec::with_capacity(args.worlds);
                for w in 0..args.worlds {
                    g.restore();
                    let mut r = rm.clone();
                    reseed(&mut r, wseed.wrapping_add(w as u32));
                    let e = to_end(model, net, host.clone(), r, false, false, args.cap);
                    n_err += usize::from(e.err);
                    outs.push(e.out);
                }
                g.restore();
                let mut v = base.clone();
                v["kind"] = json!("state");
                v["first"] = json!(first_dec);
                v["pred"] = json!(root.ok());
                v["out"] = json!(outs);
                v["frame"] = json!(base64(&f.frame.serialize()));
                writeln!(out, "{v}").expect("write");
                n_state += 1;
            }
            // Siblings: the top moves at boss and elite decisions.
            if tier >= 3 && unit(key ^ 0xB) < args.p_sib {
                if let Some(o) = p.out.as_ref() {
                    let probs = o.probs();
                    let keys = frame_keys(&f.frame);
                    let fk = first_index(&keys);
                    if fk.len() > 1 {
                        let prior = merged_prior(&probs, &keys);
                        let mut order: Vec<usize> = (0..fk.len()).collect();
                        order.sort_by(|&a, &b| prior[&fk[b].0].total_cmp(&prior[&fk[a].0]));
                        order.truncate(args.cands);
                        for must in [p.act, p.greedy] {
                            let gi = fk.iter().position(|x| x.0 == keys[must]).expect("key");
                            if !order.contains(&gi) {
                                order.pop();
                                order.insert(0, gi);
                            }
                        }
                        let mut moves = Vec::new();
                        for &oi in &order {
                            let fi = fk[oi].1;
                            let mut outs = Vec::with_capacity(args.worlds);
                            let mut preds = Vec::new();
                            for w in 0..args.worlds {
                                g.restore();
                                let mut h = host.clone();
                                let mut r = rm.clone();
                                reseed(&mut r, wseed.wrapping_add(w as u32));
                                if h.step(&mut r, fi).is_err() {
                                    n_err += 1;
                                    continue;
                                }
                                let e = to_end(model, net, h, r, true, w < args.pred_worlds, args.cap);
                                n_err += usize::from(e.err);
                                if w < args.pred_worlds {
                                    preds.push(e.pred);
                                }
                                outs.push(e.out);
                            }
                            moves.push(json!({"prior": prior[&fk[oi].0], "greedy": keys[p.greedy] == fk[oi].0,
                                "picked": keys[p.act] == fk[oi].0, "pred": preds, "out": outs}));
                        }
                        g.restore();
                        let mut v = base;
                        v["kind"] = json!("sib");
                        v["nkeys"] = json!(fk.len());
                        v["v"] = json!(o.value);
                        v["moves"] = json!(moves);
                        writeln!(out, "{v}").expect("write");
                        n_sib += 1;
                    }
                }
            }
            first_dec = false;
        }
        if let Err(e) = host.step(&mut rm, p.act) {
            err = Some(format!("step: {e}"));
            break;
        }
        stepped = true;
        steps += 1;
        if steps > 6000 {
            err = Some("step cap".into());
            break;
        }
    }
    json!({"run": true, "seed": seed, "idx": idx, "err": err, "fights": fight, "states": n_state, "sibs": n_sib,
           "traj_err": n_err, "won": header[hdr::VICTORY] != 0 && err.is_none(), "floor": header[hdr::FLOOR],
           "secs": t0.elapsed().as_secs_f64()})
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
        eprintln!("fight_eval: model: {e}");
        std::process::exit(2)
    });
    let net = Net::load(&args.net).unwrap_or_else(|e| {
        eprintln!("fight_eval: net: {e}");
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
        let mut buf: Vec<u8> = Vec::new();
        let rec = play(seed, idx, &args, &model, &net, &mut buf);
        out.write_all(&buf).expect("write");
        writeln!(out, "{rec}").expect("write");
        out.flush().expect("flush");
        eprintln!(
            "{idx} {seed}: states {} sibs {} traj_err {} {:.0}s",
            rec["states"], rec["sibs"], rec["traj_err"], rec["secs"].as_f64().unwrap_or(0.0)
        );
    }
}
