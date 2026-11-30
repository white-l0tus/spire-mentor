//! G1B CRN sibling labels. Each row compares continuations of fixed,
//! observed leaf states in the same sequence of fresh combat worlds.
use std::collections::BTreeSet;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use fool_alphadefect_adapter::obs::{base64, Globals};
use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_alphadefect::ad_search::{decision_seed, first_index, frame_keys, hdr};
use sts2_alphadefect::ad_world::reseed;
use sts2_alphadefect::fight_nnue::Net;
use sts2_alphadefect::model::Model;
use sts2_alphadefect::policy;
use sts2_alphadefect::segment::{self, Leaf, LeafEval, LeafKind, NetCfg};
use sts2_core::run_manager::{Phase, RunAction, RunManager};
use sts2_core::run_rng_set::splitmix64;

struct Args {
    seeds: PathBuf,
    start: usize,
    count: usize,
    out: PathBuf,
    infer: String,
    model: PathBuf,
    net: Option<PathBuf>,
    worlds: usize,
    max_siblings: usize,
    pot_cost: f64,
    front_oversample: f64,
}

fn parse() -> Args {
    let mut a = Args {
        seeds: "W1.json".into(),
        start: 0,
        count: 1,
        out: "sibling_pairs.jsonl".into(),
        infer: "tract".into(),
        model: "fool_v36500.onnx".into(),
        net: None,
        worlds: 16,
        max_siblings: 6,
        pot_cost: 0.1,
        front_oversample: 1.0,
    };
    let mut argv = std::env::args().skip(1);
    while let Some(flag) = argv.next() {
        let v = argv
            .next()
            .unwrap_or_else(|| panic!("missing value for {flag}"));
        match flag.as_str() {
            "--seeds" => a.seeds = v.into(),
            "--start" => a.start = v.parse().expect("start"),
            "--count" => a.count = v.parse().expect("count"),
            "--out" => a.out = v.into(),
            "--model" => a.model = v.into(),
            "--infer" => a.infer = v,
            "--fight-net" => a.net = Some(v.into()),
            "--worlds" => a.worlds = v.parse().expect("worlds"),
            "--max-siblings" => a.max_siblings = v.parse().expect("max-siblings"),
            "--pot-cost" => a.pot_cost = v.parse().expect("pot-cost"),
            "--front-oversample" => a.front_oversample = v.parse().expect("front-oversample"),
            _ => panic!("unknown argument {flag}"),
        }
    }
    assert!(a.worlds > 0 && u32::try_from(a.worlds).is_ok() && a.max_siblings > 0);
    assert!(a.pot_cost.is_finite() && a.pot_cost >= 0.0);
    assert!(a.front_oversample.is_finite() && a.front_oversample > 0.0);
    a
}

fn rollout(
    model: &Model,
    host: &Host,
    rm: &RunManager,
    seed: u32,
    mut pots: u32,
) -> Result<[i64; 4], String> {
    let mut h = host.clone();
    let mut r = rm.clone();
    reseed(&mut r, seed);
    for step in 0..=600 {
        if r.phase() != Phase::Combat || r.run_state.is_over {
            let rs = &r.run_state;
            let won = rs.current_hp > 0 && (!rs.is_over || rs.player_won);
            return Ok([
                i64::from(won),
                if won { i64::from(rs.current_hp) } else { 0 },
                i64::from(rs.max_hp),
                i64::from(pots),
            ]);
        }
        let f = h.observe(&mut r, step > 0)?;
        if r.phase() != Phase::Combat || r.run_state.is_over {
            continue;
        }
        if f.choices.is_empty() {
            return Err("empty unsettled combat".into());
        }
        let p = policy::pick(model, &h, &r, &f)?;
        pots += u32::from(matches!(h.actions()[p.act], RunAction::DrinkPotion { .. }));
        h.step(&mut r, p.act)?;
    }
    Err("combat rollout exceeded 600 steps".into())
}

fn collect(
    host: &Host,
    rm: &RunManager,
    model: &Model,
    net: Option<&Net>,
    probs: &[f64],
    dec: u32,
    a: &Args,
) -> Result<Option<(usize, Vec<Value>)>, String> {
    let cfg = NetCfg {
        screen: usize::MAX,
        ..NetCfg::default()
    };
    let (front, leaves) = segment::segment_front(host, rm, probs, model, dec, &cfg)?;
    if leaves.len() < 2 {
        return Ok(None);
    }
    let special = front.front > 100
        || host
            .actions()
            .iter()
            .any(|x| matches!(x, RunAction::DrinkPotion { .. }));
    let weight = if special { a.front_oversample } else { 1.0 };
    let draw = (splitmix64(u64::from(dec) ^ 0x5a) >> 11) as f64 / (1u64 << 53) as f64;
    if draw >= weight / a.front_oversample.max(1.0) {
        return Ok(None);
    }

    let root = Globals::save();
    let sample_seed = splitmix64(u64::from(dec)) as u32;
    let prior = |l: &Leaf| segment::host_index(host, &l.line[0].action).map(|i| probs[i]);
    let mut ev = net.map(|n| LeafEval::new(host, rm, n));
    let mut scores = Vec::new();
    for (i, leaf) in leaves.iter().enumerate().skip(1) {
        let Some(p) = prior(leaf) else { continue };
        let mut score = 0.0;
        if let Some(ev) = ev.as_mut() {
            root.restore();
            let Ok((_, _, f, pots)) = segment::replay_endpoint(host, rm, &leaf.line, sample_seed)
            else {
                continue;
            };
            ev.pot_cost = a.pot_cost;
            score = ev.leaf_u(&f.frame) - a.pot_cost * f64::from(pots);
        }
        scores.push((i, p, score));
    }
    let mut selected = vec![0];
    if net.is_some() {
        scores.sort_by(|a, b| b.2.total_cmp(&a.2));
        selected.extend(scores.iter().take(3).map(|x| x.0));
    }
    scores.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut extra = 0;
    for (i, _, _) in scores {
        if extra == 2 {
            break;
        }
        if !selected.contains(&i) {
            selected.push(i);
            extra += 1;
        }
    }
    let world0 = splitmix64(u64::from(dec) ^ 0xa0d17) as u32;
    let mut rows = Vec::new();
    for i in selected.into_iter().take(a.max_siblings) {
        root.restore();
        let l = &leaves[i];
        let Ok((h, r, f, pots)) = segment::replay_endpoint(host, rm, &l.line, sample_seed) else {
            if i == 0 {
                return Ok(None);
            }
            continue;
        };
        let globals = Globals::save();
        let mut outcomes = Vec::with_capacity(a.worlds);
        for w in 0..a.worlds {
            globals.restore();
            outcomes.push(rollout(model, &h, &r, world0.wrapping_add(w as u32), pots)?);
        }
        let kind = match l.kind {
            LeafKind::Won => "won",
            LeafKind::End => "end",
            LeafKind::Chance => "chance",
        };
        rows.push(json!({"frame":base64(&f.frame.serialize()),"kind":kind,"prior":prior(l).ok_or("missing root move")?,
                          "pots_seg":pots,"out":outcomes}));
    }
    Ok((rows.len() >= a.max_siblings.min(2)).then_some((front.front, rows)))
}

fn play(
    idx: usize,
    seed: &str,
    a: &Args,
    model: &Model,
    net: Option<&Net>,
    out: &mut File,
) -> Result<(), String> {
    let (mut h, mut r) = Host::new_run(&RunConfig {
        seed: seed.into(),
        ascension: 10,
        stall_turns: 20,
        loop_cut: true,
        route_summary: true,
    })?;
    let mut fight = 0;
    let mut fighting = false;
    for step in 0..=6000 {
        let f = h.observe(&mut r, step > 0)?;
        if f.choices.is_empty() || f.frame.header[hdr::DONE] != 0 {
            let row = json!({"run":true,"idx":idx,"win":f.frame.header[hdr::VICTORY]!=0,"floor":f.frame.header[hdr::FLOOR]});
            return writeln!(out, "{row}").map_err(|e| e.to_string());
        }
        let p = policy::pick(model, &h, &r, &f)?;
        let combat = r
            .combat
            .as_ref()
            .filter(|c| r.phase() == Phase::Combat && !c.is_over);
        if combat.is_some() && !fighting {
            fight += 1
        }
        fighting = combat.is_some();
        if let Some(c) = combat.filter(|c| (c.is_boss || c.is_elite) && policy::fight_turn(&f, &r))
        {
            if let Some(o) = &p.out {
                let probs = o.probs();
                if probs[p.greedy] < 0.9 && first_index(&frame_keys(&f.frame)).len() >= 2 {
                    let g = Globals::save();
                    let result = collect(&h, &r, model, net, &probs, decision_seed(seed, step), a);
                    g.restore();
                    if let Some((front, leaves)) = result? {
                        let row = json!({"idx":idx,"fight":fight,"boss":c.is_boss,"turn":c.turn_number(),"front":front,"pot_cost":a.pot_cost,"leaves":leaves});
                        writeln!(out, "{row}").map_err(|e| e.to_string())?;
                    }
                }
            }
        }
        h.step(&mut r, p.act)?;
    }
    Err("run exceeded 6000 steps".into())
}

// A finished run is the commit boundary. Recover an interrupted final run
// (including a torn last line) before appending its deterministic replay.
fn resume(path: &Path) -> Result<(File, BTreeSet<usize>), Box<dyn std::error::Error>> {
    let file = OpenOptions::new()
        .create(true)
        .read(true)
        .append(true)
        .open(path)?;
    let mut reader = BufReader::new(&file);
    let mut done = BTreeSet::new();
    let (mut offset, mut committed) = (0u64, 0u64);
    let mut buf = Vec::new();
    loop {
        buf.clear();
        let n = reader.read_until(b'\n', &mut buf)?;
        if n == 0 {
            break;
        }
        offset += n as u64;
        let terminated = buf.ends_with(b"\n");
        let row: Value = match serde_json::from_slice(&buf) {
            Ok(row) => row,
            Err(e) if !terminated && e.is_eof() => break,
            Err(e) => return Err(e.into()),
        };
        if row["run"] == true {
            done.insert(usize::try_from(
                row["idx"].as_u64().ok_or("missing summary idx")?,
            )?);
            committed = offset;
            if !terminated {
                (&file).write_all(b"\n")?;
                break;
            }
        }
    }
    if offset != committed {
        file.set_len(committed)?;
    }
    Ok((file, done))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = parse();
    sts2_advisor::serve::install_engine();
    let data: Value = serde_json::from_reader(File::open(&a.seeds)?)?;
    let seeds = data["seeds"].as_array().ok_or("expected seeds array")?;
    let model = if let Some(path) = a.infer.strip_prefix("tract:") {
        Model::load(Path::new(path))?
    } else {
        Model::open(&a.infer, &a.model)?
    };
    let net = a.net.as_deref().map(Net::load).transpose()?;
    let (mut out, done) = resume(&a.out)?;
    for (idx, seed) in seeds.iter().enumerate().skip(a.start).take(a.count) {
        if !done.contains(&idx) {
            play(
                idx,
                seed.as_str().ok_or("expected seed string")?,
                &a,
                &model,
                net.as_ref(),
                &mut out,
            )
            .map_err(|e| format!("seed index {idx}: {e}"))?;
            out.flush()?;
            eprintln!("finished {idx}");
        }
    }
    Ok(())
}
