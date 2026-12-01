//! 전투 결정에서 공통 난수 월드로 형제 행동의 수익을 수집한다.

use std::io::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use fool_alphadefect_adapter::obs::{Frame, TOK_FEATS, TOK_INTS, TOK_PRIV};
use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_alphadefect::ad_search::{
    decision_seed, first_index, frame_keys, hdr, merged_prior, FightCtx, PathAcc, Rewards, Worlds,
};
use sts2_alphadefect::ad_world::EngineWorlds;
use sts2_alphadefect::model::Model;
use sts2_core::run_manager::Phase;

struct Args {
    rooms: Vec<String>,
    rules: bool,
    rayon: usize,
    limit: usize,
    w1: PathBuf,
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
        seeds: PathBuf::new(),
        rooms: vec!["boss".into(), "elite".into()],
        rules: false,
        rayon: 1,
        limit: usize::MAX,
        w1: PathBuf::new(),
        start: 0,
        count: 1,
        shard: (0, 1),
        model: PathBuf::from("fool_v36500.onnx"),
        infer: "tract".into(),
        out: PathBuf::from("ad_pairs"),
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
            "--rooms" => a.rooms = x.to_lowercase().split(',').map(str::to_owned).collect(),
            "--rules" => {
                a.rules = match x.as_str() {
                    "all" => true,
                    "none" => false,
                    _ => panic!("rules all/none"),
                }
            }
            "--rayon" => a.rayon = x.parse().unwrap(),
            "--server" => a.infer = format!("remote:{x}"),
            "--w1" => a.w1 = x.into(),
            "--max-decisions" => a.limit = x.parse().unwrap(),
            "--out-dir" => a.out = x.into(),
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

use fool_alphadefect_adapter::{decision::Choice, run::RunChoice};
use std::collections::{HashMap, HashSet};

fn bytes(frame: &Frame) -> Vec<u8> {
    let mut data = frame.serialize();
    let tokens = frame.num_tokens();
    let offset = 4 * (frame.header.len() + (TOK_INTS + TOK_FEATS) * tokens);
    data[offset..offset + 4 * TOK_PRIV * tokens].fill(0);
    data
}

#[derive(Default)]
struct Frames {
    data: Vec<u8>,
    ids: HashMap<Vec<u8>, usize>,
    count: usize,
}
impl Frames {
    fn put(&mut self, raw: Vec<u8>) -> usize {
        if let Some(&id) = self.ids.get(&raw) {
            return id;
        }
        let id = self.count;
        self.count += 1;
        self.data.extend((raw.len() as u32).to_le_bytes());
        self.data.extend(&raw);
        self.ids.insert(raw, id);
        id
    }
}
/// One world of one move, walked to the fight's end.
struct Traj<W> {
    w: W,
    last: Option<(Vec<u8>, f64)>,
    sample: Option<(Vec<u8>, usize, f64)>,
    rng: u64,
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
    child: Vec<Vec<Option<usize>>>,
    orig: Vec<Vec<Option<f64>>>,
    interior: Vec<Value>,
    cliffs: Vec<Value>,
    errors: usize,
}

fn ended(h: &[i32]) -> bool {
    h[hdr::DONE] != 0 || h[hdr::STUCK] != 0 || h[hdr::NUM_ACTIONS] == 0
}

/// `q1` and `qr` of every (move, world): every world walked in lockstep, the
/// live ones' frames valued in one batch per round.
fn audit(
    dump: &mut Frames,
    ws: &mut EngineWorlds<'_>,
    model: &Model,
    first: &[usize],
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
        child: vec![vec![None; nw]; nk],
        orig: vec![vec![None; nw]; nk],
        ..Default::default()
    };
    let mut live: Vec<Traj<_>> = Vec::new();
    for (c, &fi) in first.iter().enumerate() {
        for s in 0..nw {
            match ws.start(dec.wrapping_add(s as u32), fi) {
                Ok(w) => live.push(Traj {
                    w,
                    last: None,
                    sample: None,
                    rng: (dec as u64) + s as u64,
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
            if h[hdr::STUCK] != 0 {
                return Err("stuck world".into());
            }
            if ended(&h) {
                if let Some((raw, depth, r)) = t.sample.take() {
                    g.interior.push(json!([
                        dump.put(raw),
                        depth,
                        t.path.acc - r,
                        t.cand,
                        t.world
                    ]));
                }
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
                g.child[c][w] = Some(dump.put(bytes(ws.frame(&t.w))));
                g.orig[c][w] = Some(o.value.into());
                t.q1 = Some(v);
                g.q1[c][w] = Some(v);
            }
            let h = ws.frame(&t.w).header;
            if h[hdr::IN_COMBAT] != 0 {
                let raw = bytes(ws.frame(&t.w));
                t.rng = t.rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                if t.steps > 0 && (t.rng >> 32) % (t.steps as u64) == 0 {
                    t.sample = Some((raw.clone(), t.steps, t.path.acc));
                }
                t.last = Some((raw, t.path.acc));
                t.vlast = Some(v);
            }
            if t.steps >= args.cap && h[hdr::IN_COMBAT] != 0 {
                return Err("unfinished rollout at cap".into());
            }
            if h[hdr::IN_COMBAT] == 0 {
                if matches!(h[hdr::DECISION], 0 | 1 | 12) {
                    return Err("bootstrap frame did not select macro head".into());
                }
                if let Some((raw, r)) = t.last.take() {
                    g.cliffs.push(json!([dump.put(raw), v - r]));
                } else {
                    g.cliffs.push(json!([dump.put(bytes(root)), v]));
                }
                if let Some((raw, depth, r)) = t.sample.take() {
                    g.interior.push(json!([dump.put(raw), depth, v - r, c, w]));
                }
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
    dump: &mut Frames,
    out: &mut impl std::io::Write,
) -> Value {
    // The adapter counts wins across runs in this process. Isolate each training seed.
    fool_alphadefect_adapter::obs::COMBATS_WON.store(0, std::sync::atomic::Ordering::Relaxed);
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
        let room = fights.last().map(|x| x.0.as_str()).unwrap_or("");
        let boss_elite = args
            .rooms
            .iter()
            .any(|x| x == "all" || x.eq_ignore_ascii_case(room));
        if fighting
            && nc > 1
            && (room == "Monster" || probs[greedy] > 0.9)
            && (steps % 17 == 0
                || !stepped
                || rm.combat.as_ref().is_some_and(|c| c.turn_number() == 1) && steps % 3 == 0)
        {
            writeln!(
                out,
                "{}",
                json!({"seed":seed,"anchor":dump.put(bytes(&f.frame)),"v":value})
            )
            .unwrap();
        }
        if fighting && boss_elite && f.frame.header[hdr::IN_COMBAT] != 0 && nc > 1 {
            let keys = frame_keys(&f.frame);
            let fk = first_index(&keys);
            if fk.len() > 1 {
                seen += 1;
                if seen.is_multiple_of(args.stride.max(1)) {
                    let prior = merged_prior(&probs, &keys);
                    let mut order: Vec<usize> = (0..fk.len()).collect();
                    order.sort_by(|&a, &b| prior[&fk[b].0].total_cmp(&prior[&fk[a].0]));
                    order.truncate(args.cands);
                    let gk = &keys[greedy];
                    if !order.iter().any(|&i| fk[i].0 == *gk) {
                        let gi = fk.iter().position(|x| x.0 == *gk).expect("greedy key");
                        order.pop();
                        order.insert(0, gi);
                    }
                    let first: Vec<usize> = order.iter().map(|&i| fk[i].1).collect();
                    let act3 = fights.iter().filter(|x| x.0 == "Boss" && x.1 == 2).count();
                    let fl = fights.last();
                    let ctx = FightCtx {
                        boss3_first: fl.is_some_and(|x| x.0 == "Boss" && x.1 == 2) && act3 == 1,
                        floor0: fl.map_or(0, |x| x.2),
                    };
                    let dec = decision_seed(seed, steps);
                    let ts = Instant::now();
                    let got = {
                        let mut ws = EngineWorlds::new(&rm, &host);
                        ws.stop_at_macro();
                        audit(dump, &mut ws, model, &first, dec, ctx, &f.frame, args)
                    };
                    match got {
                        Ok(g) => {
                            if g.errors != 0 {
                                err = Some(format!("{} rollout errors", g.errors));
                                break;
                            }
                            audited += 1;
                            let c = rm.combat.as_ref().expect("fight");
                            let kind = if c.pending_choice.is_some() {
                                "select"
                            } else {
                                "turn"
                            };
                            let mut pairs = vec![];
                            for i in 0..first.len() {
                                for j in i + 1..first.len() {
                                    let diff: Vec<f64> = g.qr[i]
                                        .iter()
                                        .zip(&g.qr[j])
                                        .filter_map(|(a, b)| Some((*a)? - (*b)?))
                                        .collect();
                                    if diff.len() != args.worlds as usize {
                                        continue;
                                    }
                                    let n = diff.len() as f64;
                                    let delta = diff.iter().sum::<f64>() / n;
                                    let se =
                                        (diff.iter().map(|d| (d - delta).powi(2)).sum::<f64>()
                                            / (n * (n - 1.)))
                                            .sqrt();
                                    pairs.push(json!({"a":i,"b":j,"delta":delta,"se":se,"contested":delta.abs()<=0.05}));
                                }
                            }
                            let groups: Vec<Vec<Value>> = g
                                .child
                                .iter()
                                .map(|worlds| {
                                    let mut by_frame =
                                        std::collections::BTreeMap::<usize, Vec<usize>>::new();
                                    for (w, id) in worlds.iter().enumerate() {
                                        if let Some(id) = id {
                                            by_frame.entry(*id).or_default().push(w);
                                        }
                                    }
                                    by_frame
                                        .into_iter()
                                        .map(|(frame, ws)| json!({"frame":frame,"worlds":ws}))
                                        .collect()
                                })
                                .collect();
                            let rec = json!({
                                "seed": seed, "idx": idx, "steps": steps,
                                "room": room, "act": header[hdr::ACT], "floor": header[hdr::FLOOR],
                                "turn": c.turn_number(), "kind": kind,
                                "hp": header[hdr::HP], "nc": nc, "nkeys": fk.len(),
                                "v": value, "root": dump.put(bytes(&f.frame)),
                                "child": g.child, "groups":groups, "v_orig": g.orig, "interior": g.interior,
                                "cliffs": g.cliffs, "pairs": pairs,
                                "y_mw": g.qr.iter().map(|row| row.iter().flatten().sum::<f64>() / args.worlds as f64).collect::<Vec<_>>(),
                                "greedy": first.iter().position(|&i| keys[i] == *gk),
                                "prior": order.iter().map(|&i| prior[&fk[i].0]).collect::<Vec<_>>(),
                                "enemy_ids":c.enemy_uids.iter().filter_map(|u|sts2_core::creature_by_id(&c.creatures,u.0)).map(|e|e.monster_id.0).collect::<Vec<_>>(),
                                "idx_moves": first, "keys": first.iter().map(|&i|format!("{:?}",keys[i])).collect::<Vec<_>>(), "crn_seed":dec,
                                "q1": g.q1, "qr": g.qr, "ql": g.ql, "hp_end": g.hp, "died": g.died,
                                "errors": g.errors,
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
        if audited >= args.limit {
            break;
        }
        let mut action = greedy;
        if args.rules
            && fighting
            && nc > 1
            && f.choices
                .iter()
                .all(|c| matches!(c, RunChoice::Combat(Choice::Core(_))))
            && rm
                .combat
                .as_ref()
                .is_some_and(|c| c.pending_choice.is_none())
        {
            let cfg = sts2_alphadefect::rules::Cfg {
                lethal: true,
                reorder: true,
                swap: true,
                next_lethal: true,
                draw_first: true,
                budget_ms: 300.,
                ..Default::default()
            };
            let mut fired = false;
            if let Some((pick, r)) =
                sts2_alphadefect::backend::rules_pick(model, &host, &rm, greedy, &cfg)
            {
                fired = r.lethal.is_some_and(|v| v.fired)
                    || r.reorder.is_some_and(|v| v.fired)
                    || r.next_lethal.is_some_and(|v| v.fired);
                action = pick.unwrap_or(greedy);
            }
            if action == greedy && !fired {
                let cfg = sts2_alphadefect::rules35::Cfg {
                    veto: true,
                    overblock: true,
                    ..Default::default()
                };
                action = sts2_alphadefect::rules35::pick(model, &host, &rm, &probs, greedy, &cfg)
                    .0
                    .unwrap_or(greedy);
            }
        }
        if host.step(&mut rm, action).is_err() {
            err = Some("step".into());
            break;
        }
        stepped = true;
        steps += 1;
    }
    json!({
        "seed": seed, "idx": idx, "run": true,
        "win": i32::from(header[hdr::VICTORY] != 0), "floor": header[hdr::FLOOR],
        "limited":audited>=args.limit, "decisions_seen": seen, "audited": audited, "err": err,
        "s": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
    })
}

fn main() {
    let args = parse();
    sts2_advisor::serve::install_engine();
    fn read(path: &std::path::Path) -> Vec<String> {
        let v: Value = serde_json::from_slice(&std::fs::read(path).expect("seed list")).unwrap();
        serde_json::from_value(v.get("seeds").unwrap_or(&v).clone()).expect("seed array")
    }
    assert!(
        args.rooms
            .iter()
            .all(|room| matches!(room.as_str(), "all" | "boss" | "elite" | "monster"))
            && args.worlds >= 2
            && args.stride > 0
            && args.cands >= 2
            && args.shard.0 < args.shard.1
            && args.rayon > 0
    );
    let excluded: HashSet<_> = if args.w1.as_os_str().is_empty() {
        HashSet::new()
    } else {
        read(&args.w1).into_iter().collect()
    };
    // Always enforce the canonical benchmark even when an additional exclusion file is supplied.
    let canonical: Value = serde_json::from_str(include_str!(
        "../../../../../AlphaDefect-Public/tools/remote/seed_pool_w1.json"
    ))
    .unwrap();
    let benchmark: HashSet<_> = canonical["seeds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| sts2_core::GameVersion::V0_114_0.run_seed_hash(v.as_str().unwrap()))
        .collect();
    let seeds = read(&args.seeds);
    assert!(
        seeds
            .iter()
            .map(|s| sts2_core::GameVersion::V0_114_0.run_seed_hash(s))
            .collect::<HashSet<_>>()
            .len()
            == seeds.len(),
        "duplicate seeds"
    );
    assert!(
        seeds.iter().all(|s| !excluded.contains(s)
            && !benchmark.contains(&sts2_core::GameVersion::V0_114_0.run_seed_hash(s))),
        "W1 seed overlap"
    );
    std::fs::create_dir_all(&args.out).unwrap();
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.rayon)
        .build_global()
        .unwrap();
    // EngineWorlds saves/restores process-global observation state. Parallelize runs with --shard processes.
    let model = Model::open(&args.infer, &args.model).expect("model");
    for (idx, seed) in seeds
        .iter()
        .enumerate()
        .skip(args.start)
        .take(args.count)
        .filter(|(i, _)| i % args.shard.1 == args.shard.0)
    {
        let dst = args.out.join(format!("ad_pairs_{idx:08}"));
        let tmp = args
            .out
            .join(format!(".ad_pairs_{idx:08}_{}", std::process::id()));
        std::fs::create_dir(&tmp).expect("temporary shard");

        let mut frames = Frames::default();
        let mut out = std::fs::File::create(tmp.join("pairs.jsonl")).unwrap();
        let rec = play(seed, idx, &args, &model, &mut frames, &mut out);
        assert!(rec["err"].is_null(), "{rec}");
        writeln!(out, "{rec}").unwrap();
        let mut child = std::process::Command::new("zstd")
            .args(["-q", "-3", "-o"])
            .arg(tmp.join("pairs.bin.zst"))
            .stdin(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(&frames.data).unwrap();
        assert!(child.wait().unwrap().success());
        std::fs::rename(tmp, dst).expect("publish unique run shard");
        eprintln!("{rec}");
    }
}
