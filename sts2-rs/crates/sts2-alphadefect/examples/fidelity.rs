//! The AlphaDefect brain against the AlphaDefect host it imitates.
//!
//! Plays Fool A10 runs (v0.114.0) with the adapter's [`Host`] and the model
//! (the reference: what AlphaDefect sees in its own runs, as in lockstep),
//! and at the decisions the mod asks about builds the state the mod would
//! send from the reference run (run envelope, map, RNG cursors, the screen's
//! options), runs it through the brain ([`AlphaDefect`]: graft, host, model,
//! the screen handlers), and compares the brain's policy with the
//! reference's over the same candidates: argmax agreement and the total
//! variation distance, by surface.
//!
//! The fight's board is not synthesized: the brain gets the reference's
//! fight state, cloned (`--fight exact`) or sent through the engine wire
//! (`--fight wire`). Everything the rebuild loses beyond that is measured.
//!
//! ```text
//! cargo +1.99.1 run --release --example fidelity -- --start 2560 --count 8
//! ```

use std::collections::BTreeMap;
use std::path::PathBuf;

use fool_alphadefect_adapter::obs::Globals;
use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_advisor::display_names::Names;
use sts2_advisor::instinct::{combat_form, Pick};
use sts2_advisor::instinct_advisor::{Context, ExternalBrain};
use sts2_alphadefect::backend::{AlphaDefect, FrameCopy};
use sts2_alphadefect::model::{Model, Output};
use sts2_core::run_manager::{Phase, RunAction, RunManager};
use sts2_core::GameVersion;

struct Args {
    prefix: String,
    start: usize,
    count: usize,
    fight: String,
    lookahead: bool,
    model: PathBuf,
    /// Print the first few disagreements per surface.
    show: usize,
    max_steps: usize,
    /// Write the first few requests per surface here (JSONL, the mod's
    /// `advice_request` shape) for an end-to-end replay.
    dump: Option<PathBuf>,
    /// Attach the `alphadefect` block the mod would send (the reference's
    /// own values).
    block: bool,
}

fn parse_args() -> Args {
    let mut a = Args {
        prefix: "LS".into(),
        start: 2560,
        count: 4,
        fight: "exact".into(),
        lookahead: false,
        model: PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../sts2-pycli/data/alphadefect/fool_v32260.onnx"
        )),
        show: 3,
        max_steps: 3000,
        dump: None,
        block: false,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let next = v.get(i + 1).cloned().unwrap_or_default();
        match v[i].as_str() {
            "--prefix" => a.prefix = next,
            "--start" => a.start = next.parse().expect("--start"),
            "--count" => a.count = next.parse().expect("--count"),
            "--fight" => a.fight = next,
            "--model" => a.model = PathBuf::from(next),
            "--show" => a.show = next.parse().expect("--show"),
            "--max-steps" => a.max_steps = next.parse().expect("--max-steps"),
            "--dump" => a.dump = Some(PathBuf::from(next)),
            "--block" => {
                a.block = true;
                i += 1;
                continue;
            }
            "--lookahead" => {
                a.lookahead = true;
                i += 1;
                continue;
            }
            other => panic!("unknown flag {other}"),
        }
        i += 2;
    }
    a
}

/// A candidate's identity across the two runs: its run action as the
/// handlers read it.
fn action_key(a: &RunAction, combat: bool) -> Value {
    let v = sts2_wire::emit::run_action_to_value(a);
    if combat {
        combat_form(&v)
    } else {
        v
    }
}

fn card_obj(c: &sts2_core::cards::Card, index: Option<usize>) -> Value {
    let mut o = json!({
        "id": c.card_id.to_python_name(),
        "upgrade_level": i64::from(u8::from(c.upgraded)) + i64::from(c.extra_upgrades),
    });
    if let Some((id, n)) = sts2_wire::emit::run_manager::card_enchantment(&c.enchantments) {
        o["enchantment"] = json!(id);
        o["enchantment_amount"] = json!(n);
    }
    if let Some(i) = index {
        o["index"] = json!(i);
    }
    o
}

const RNG_STREAMS: [&str; 16] = [
    "up_front",
    "shuffle",
    "unknown_map_point",
    "combat_card_generation",
    "combat_potion_generation",
    "combat_card_selection",
    "combat_energy_costs",
    "combat_targets",
    "monster_ai",
    "niche",
    "combat_orbs",
    "treasure_room",
    "rewards",
    "shops",
    "transformations",
    "non_combat_generation",
];

/// The envelope the mod sends with every run-level request.
fn envelope(rm: &RunManager, seed: &str) -> Value {
    let rs = &rm.run_state;
    let deck: Vec<Value> = sts2_wire::emit::run_manager::effective_master_deck_indices(rm)
        .into_iter()
        .map(|i| card_obj(&rs.master_deck[i], None))
        .collect();
    let relics: Vec<Value> = rs
        .relics
        .iter()
        .map(|r| {
            let id = r.to_python_name();
            let mut o = json!({"id": id});
            if let Some(&c) = rs.relic_counters.get(r) {
                if let Some(shown) = sts2_e2e::snapshot::display_counter(id, i64::from(c)) {
                    o["counter"] = json!(shown);
                }
            }
            o
        })
        .collect();
    let slots = rs.max_potion_slots.max(0) as usize;
    let potions: Vec<Value> = (0..slots)
        .map(|i| {
            let held = rs.potions.iter().enumerate().find(|(j, _)| {
                rs.potion_slot_indices
                    .get(*j)
                    .map_or(*j, |&s| usize::from(s))
                    == i
            });
            match held {
                Some((_, k)) => json!({"slot": i, "id": k.python_name()}),
                None => json!({"slot": i, "empty": true}),
            }
        })
        .collect();
    let mut rng = rs.rng.clone();
    let mut counters = serde_json::Map::new();
    for name in RNG_STREAMS {
        if let Some(s) = rng.stream_mut(name) {
            counters.insert(name.into(), json!(s.counter()));
        }
    }
    let mut map = sts2_wire::emit::run_manager::full_map(rm);
    if map.is_object() {
        let cur = rs.current_room.as_ref().and_then(|r| r.map_coord);
        map["current"] = cur.map_or(Value::Null, |c| json!({"col": c.col, "row": c.row}));
        map["visited"] = Value::Array(
            rs.visited_map_coords
                .iter()
                .map(|c| json!({"col": c.col, "row": c.row}))
                .collect(),
        );
    }
    let mut env = json!({
        "seed": seed,
        "act": rs.act_index,
        "floor": rs.total_floor + i32::from(rs.act_index),
        "game_version": "v0.114.0",
        "player_count": 1,
        "run_state": {
            "character": "FOOL",
            "ascension": rs.ascension_level,
            "hp": rs.current_hp,
            "max_hp": rs.max_hp,
            "gold": rs.gold,
            "potions": potions,
            "potion_slot_count": slots,
            "relics": relics,
            "master_deck": deck,
        },
        "rng": {"run_seed": rs.rng.seed, "counters": counters},
        "map": map,
    });
    if let Some(r) = rs.current_room {
        env["current_room"] = json!(format!("{:?}", r.room_type));
    }
    env
}

/// The mod's request for the reference's decision, when the check covers it:
/// `(advice_for, message)`.
fn request(rm: &RunManager, kind: &str, seed: &str) -> Option<(&'static str, Value)> {
    let mut msg = envelope(rm, seed);
    match kind {
        "CardReward" => {
            if rm.card_reward_bundles().is_some() {
                return None;
            }
            let ids = rm.card_reward_options();
            let up = rm.card_reward_upgraded_flags();
            let ench = sts2_wire::emit::run_manager::card_reward_option_enchantments(rm);
            let cards: Vec<Value> = ids
                .iter()
                .enumerate()
                .map(|(i, cid)| {
                    let mut o = json!({
                        "id": cid.to_python_name(),
                        "upgrade_level": i64::from(up.get(i).copied().unwrap_or(false)),
                        "index": i,
                    });
                    if let Some(Some((e, n))) = ench.get(i) {
                        o["enchantment"] = json!(e);
                        o["enchantment_amount"] = json!(n);
                    }
                    o
                })
                .collect();
            if cards.is_empty() {
                return None;
            }
            msg["cards"] = Value::Array(cards);
            msg["can_skip"] = json!(true);
            Some(("card_reward", msg))
        }
        "RestSite" => {
            let options: Vec<Value> = rm
                .run_state
                .rest_site_options()
                .iter()
                .filter(|o| o.enabled())
                .enumerate()
                .map(|(i, o)| {
                    json!({"index": i, "id": o.option_id(), "action": "rest_option",
                           "label": o.option_id(), "enabled": true})
                })
                .collect();
            msg["options"] = Value::Array(options);
            Some(("rest_site", msg))
        }
        "Map" => {
            let cur = rm.run_state.current_room.as_ref().and_then(|r| r.map_coord);
            let map = rm.run_state.current_act_map.as_ref()?;
            let next: Vec<Value> = rm
                .get_available_actions()
                .iter()
                .filter_map(|a| match a {
                    RunAction::Move { col } => Some((*col, cur.map_or(1, |c| c.row + 1))),
                    _ => None,
                })
                .enumerate()
                .map(|(i, (col, row))| {
                    let ty = map
                        .get_point(sts2_core::map::MapCoord::new(col, row))
                        .map_or("Unknown", |p| {
                            sts2_wire::emit::names::map_point_type_ui_str(p.point_type)
                        });
                    json!({"index": i, "type": ty, "col": col, "row": row})
                })
                .collect();
            if next.is_empty() {
                return None;
            }
            msg["nodes"] = Value::Array(next);
            Some(("map_select", msg))
        }
        _ => None,
    }
}

#[derive(Default)]
struct Tally {
    n: usize,
    agree: usize,
    tv: f64,
    unmatched_mass: f64,
    unavailable: usize,
    errors: BTreeMap<String, usize>,
    shown: usize,
    same_frame: usize,
    diff_keys: BTreeMap<String, usize>,
    diff_ex: BTreeMap<String, String>,
    /// Keys seen on frames whose argmax disagrees.
    diff_bad: BTreeMap<String, usize>,
    bad: usize,
}

/// Compare the brain's pick with the reference's policy over the
/// reference's candidates: `(argmax agrees, total variation, mass of the
/// reference's candidates the brain does not have)`.
fn compare(ref_keys: &[Value], ref_probs: &[f64], pick: &Pick) -> (bool, f64, f64) {
    let bk: Vec<Value> = pick
        .decision
        .get("classes")
        .and_then(Value::as_array)
        .map(|c| c.iter().map(|cl| cl["actions"][0].clone()).collect())
        .unwrap_or_default();
    let mut tv = 0.0;
    let mut missing = 0.0;
    let mut used = vec![false; bk.len()];
    for (k, &p) in ref_keys.iter().zip(ref_probs) {
        match bk.iter().enumerate().position(|(j, b)| !used[j] && b == k) {
            Some(j) => {
                used[j] = true;
                tv += (p - pick.probs[j]).abs();
            }
            None => {
                tv += p;
                missing += p;
            }
        }
    }
    for (j, u) in used.iter().enumerate() {
        if !u {
            tv += pick.probs[j];
        }
    }
    let ref_best = ref_probs
        .iter()
        .enumerate()
        .fold(0, |b, (i, &p)| if p > ref_probs[b] { i } else { b });
    let agree = bk.get(pick.best).is_some_and(|b| *b == ref_keys[ref_best]);
    (agree, tv / 2.0, missing)
}

/// What differs between the reference's frame and the brain's: header
/// cells, token (kind, id, zone) multiset, features of matched tokens.
fn frame_diff(a: &FrameCopy, b: &FrameCopy) -> Vec<String> {
    use fool_alphadefect_adapter::obs::{vocab, TOK_FEATS, TOK_INTS};
    let mut out = Vec::new();
    for (i, (x, y)) in a.header.iter().zip(&b.header).enumerate() {
        if x != y && i != 12 && i != 13 {
            out.push(format!("h{i}:{x}->{y}"));
        }
    }
    let toks = |f: &FrameCopy| -> Vec<(i32, i32, i32, i32)> {
        f.ti.as_chunks::<TOK_INTS>()
            .0
            .iter()
            .map(|t| (t[0], t[1], t[2], t[4]))
            .collect()
    };
    let (ta, tb) = (toks(a), toks(b));
    let name = |t: &(i32, i32, i32, i32)| format!("k{}:{}:z{}", t.0, vocab::key(t.1), t.2);
    let mut used = vec![false; tb.len()];
    for (i, t) in ta.iter().enumerate() {
        match (0..tb.len()).find(|&j| !used[j] && tb[j] == *t) {
            Some(j) => {
                used[j] = true;
                let fa = &a.tf[i * TOK_FEATS..(i + 1) * TOK_FEATS];
                let fb = &b.tf[j * TOK_FEATS..(j + 1) * TOK_FEATS];
                for c in 0..TOK_FEATS {
                    if (fa[c] - fb[c]).abs() > 1e-6 {
                        out.push(format!("{}[{c}]:{}->{}", name(t), fa[c], fb[c]));
                    }
                }
            }
            None => out.push(format!("-{}", name(t))),
        }
    }
    for (j, t) in tb.iter().enumerate() {
        if !used[j] {
            out.push(format!("+{}", name(t)));
        }
    }
    if a.ci != b.ci {
        out.push("cand_ints".into());
    } else if a.cf.iter().zip(&b.cf).any(|(x, y)| (x - y).abs() > 1e-6) {
        out.push("cand_feats".into());
    }
    out
}

fn main() {
    let args = parse_args();
    let _scope = sts2_e2e::build::Scope::enter(GameVersion::V0_114_0);
    sts2_core::event_log::arm_new_combats(true);
    let model = Model::load(&args.model).expect("model");
    let brain = AlphaDefect::new(args.model.clone()).with_lookahead(args.lookahead);
    let names = Names::default();
    let mut tallies: BTreeMap<String, Tally> = BTreeMap::new();
    let mut ms: Vec<f64> = Vec::new();
    let mut dumped: BTreeMap<String, usize> = BTreeMap::new();
    let mut dump = args
        .dump
        .as_ref()
        .map(|p| std::fs::File::create(p).expect("dump file"));
    let mut request_id = 0;
    for s in args.start..args.start + args.count {
        let seed = format!("{}{s:05}", args.prefix);
        let (mut host, mut rm) = Host::new_run(&RunConfig {
            seed: seed.clone(),
            ascension: 10,
            stall_turns: 20,
            loop_cut: true,
            route_summary: false,
        })
        .expect("new run");
        brain.reset("new seed");
        let mut g_ref = Globals::save();
        let mut g_bk = Globals::save();
        let mut stepped = false;
        let mut steps = 0;
        let outcome = loop {
            g_ref.restore();
            let f = match host.observe(&mut rm, stepped) {
                Ok(f) => f,
                Err(e) => break format!("observe failed: {e}"),
            };
            g_ref = Globals::save();
            if f.choices.is_empty()
                || rm.phase() == Phase::RunOver
                || host.ending() != Default::default()
            {
                break format!(
                    "over (floor {}, won {})",
                    rm.run_state.total_floor, rm.run_state.player_won
                );
            }
            let out: Output = model.eval(&f.frame).expect("model");
            let ref_frame = FrameCopy::of(&f.frame);
            if std::env::var("FID_VALUES").is_ok() {
                eprintln!(
                    "VAL {seed} {steps} {} {} {:.4} {:.4} {}",
                    f.kind,
                    rm.run_state.total_floor,
                    out.value,
                    out.p_fight(),
                    f.choices.len()
                );
            }
            let probs = out.probs();
            let combat = f.kind == "Combat";
            // The fight's turns (no in-fight choice) and the screens covered.
            let fight_turn = combat
                && rm
                    .combat
                    .as_ref()
                    .is_some_and(|c| c.pending_choice.is_none())
                && f.choices.iter().all(|c| {
                    matches!(
                        c,
                        fool_alphadefect_adapter::run::RunChoice::Combat(
                            fool_alphadefect_adapter::decision::Choice::Core(_)
                        )
                    )
                });
            let fight_msg = |rm: &RunManager| {
                let mut msg = envelope(rm, &seed);
                msg.as_object_mut().expect("object").remove("map");
                if let Some(c) = rm.combat.as_ref() {
                    msg["room_type"] = json!(if c.is_boss {
                        "Boss"
                    } else if c.is_elite {
                        "Elite"
                    } else {
                        "Monster"
                    });
                }
                if let Some(e) = sts2_wire::emit::run_manager::combat_encounter_id(rm) {
                    msg["encounter_id"] = json!(e);
                }
                msg
            };
            let req = if fight_turn {
                Some(("combat_action", fight_msg(&rm)))
            } else {
                request(&rm, &f.kind, &seed)
            };
            // The mod asks on every screen: the brain sees each decision's room.
            if req.is_none() {
                if combat {
                    brain.note_request(&fight_msg(&rm), "combat_action");
                } else {
                    brain.note_request(&envelope(&rm, &seed), "other");
                }
            }
            let req = req.map(|(surface, mut msg)| {
                if args.block {
                    msg["alphadefect"] =
                        sts2_alphadefect::overrides::from_reference(&f.frame, &rm, combat);
                }
                (surface, msg)
            });
            if let (Some((surface, msg)), true) = (req, host.actions().len() == probs.len()) {
                let keys: Vec<Value> = host
                    .actions()
                    .iter()
                    .map(|a| action_key(a, combat))
                    .collect();
                if let Some(file) = dump.as_mut() {
                    let n = dumped.entry(surface.to_string()).or_default();
                    if *n < 2 && probs.len() > 1 {
                        use std::io::Write as _;
                        *n += 1;
                        request_id += 1;
                        let mut m = msg.clone();
                        m["type"] = json!("advice_request");
                        m["advice_for"] = json!(surface);
                        m["brain"] = json!("instinct");
                        m["request_id"] = json!(format!("fid{request_id}"));
                        m["state_id"] = json!(request_id);
                        m["reference"] =
                            json!({"best": keys[out.argmax()], "p": probs[out.argmax()]});
                        writeln!(file, "{m}").expect("dump");
                    }
                }
                g_bk.restore();
                brain.clear_last();
                let t0 = std::time::Instant::now();
                let mut log = Vec::new();
                let got: Result<Option<(Pick, FrameCopy)>, String> = if surface == "combat_action" {
                    let c = rm.combat.as_ref().expect("fight").clone();
                    let fight = if args.fight == "wire" {
                        sts2_wire::emit::combat_state_to_value(&c)
                            .map_err(|e| e.to_string())
                            .and_then(|w| {
                                sts2_advisor::combat_mirror::build_state(&w)
                                    .map(|m| m.state)
                                    .map_err(|e| e.to_string())
                            })
                    } else {
                        Ok(c)
                    };
                    fight.and_then(|fight| {
                        brain
                            .read_fight_state(&msg, fight, &mut log)
                            .map(|(p, r)| Some((p, r.frame)))
                            .map_err(|e| e.to_string())
                    })
                } else {
                    let ctx = Context {
                        names: &names,
                        cfg: None,
                        mirror: None,
                        session: None,
                        sims: None,
                    };
                    brain
                        .advise(&msg, surface, ctx, &mut log)
                        .map(|_| brain.last().map(|(p, r)| (p, r.frame)))
                        .map_err(|e| e.to_string())
                };
                ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                g_bk = Globals::save();
                let t = tallies.entry(surface.to_string()).or_default();
                match got {
                    Ok(Some((pick, bframe))) => {
                        let diffs = frame_diff(&ref_frame, &bframe);
                        if diffs.is_empty() {
                            t.same_frame += 1;
                        }
                        for d in &diffs {
                            // The feature, without the values.
                            let k = d
                                .split(':')
                                .take(if d.starts_with('h') { 1 } else { 3 })
                                .collect::<Vec<_>>()
                                .join(":");
                            let k = k.split("->").next().unwrap_or("").to_string();
                            *t.diff_keys.entry(k.clone()).or_default() += 1;
                            t.diff_ex.entry(k).or_insert_with(|| d.clone());
                        }
                        let (agree, tv, miss) = compare(&keys, &probs, &pick);
                        if !agree {
                            t.bad += 1;
                            let mut seen = std::collections::BTreeSet::new();
                            for d in &diffs {
                                let k = d
                                    .split(':')
                                    .take(if d.starts_with('h') { 1 } else { 3 })
                                    .collect::<Vec<_>>()
                                    .join(":");
                                let k = k.split("->").next().unwrap_or("").to_string();
                                if seen.insert(k.clone()) {
                                    *t.diff_bad.entry(k).or_default() += 1;
                                }
                            }
                        }
                        t.n += 1;
                        t.agree += usize::from(agree);
                        t.tv += tv;
                        t.unmatched_mass += miss;
                        if !agree && t.shown < args.show {
                            t.shown += 1;
                            let best = out.argmax();
                            println!(
                                "  {seed} step {steps} {surface}: ref {} ({:.2}) vs brain {} ({:.2}); tv {tv:.3}",
                                keys[best], probs[best], pick.decision["classes"][pick.best]["actions"][0], pick.probs[pick.best]
                            );
                            println!(
                                "    frame diff: {}",
                                diffs.iter().take(12).cloned().collect::<Vec<_>>().join(" ")
                            );
                        }
                    }
                    Ok(None) => {
                        *t.errors
                            .entry("answered without the model (one option)".into())
                            .or_default() += 1
                    }
                    Err(e) => {
                        t.unavailable += 1;
                        let e: String = e.chars().take(80).collect();
                        *t.errors.entry(e).or_default() += 1;
                    }
                }
            }
            g_ref.restore();
            let a = out.argmax();
            if let Err(e) = host.step(&mut rm, a) {
                break format!("step failed: {e}");
            }
            g_ref = Globals::save();
            stepped = true;
            steps += 1;
            if steps >= args.max_steps {
                break "step cap".into();
            }
        };
        println!("{seed}: {steps} steps, {outcome}");
    }
    println!("\nsurface            n   agree    mean TV  unmatched  unavailable");
    let (mut n, mut ag, mut tv) = (0, 0, 0.0);
    for (s, t) in &tallies {
        let d = t.n.max(1) as f64;
        println!(
            "{s:<16} {:>5}  {:>6.1}%  {:>8.4}  {:>9.4}  {:>5}",
            t.n,
            100.0 * t.agree as f64 / d,
            t.tv / d,
            t.unmatched_mass / d,
            t.unavailable
        );
        println!(
            "    identical frames: {:.1}%",
            100.0 * t.same_frame as f64 / d
        );
        for (e, k) in &t.errors {
            println!("    {k} x {e}");
        }
        let mut keys: Vec<_> = t.diff_keys.iter().collect();
        keys.sort_by(|a, b| b.1.cmp(a.1));
        let top: usize = std::env::var("FID_TOP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10);
        for (k, c) in keys.iter().take(top) {
            println!(
                "    diff {:>5.1}% (in {:>5.1}% of disagreements) {k}   e.g. {}",
                100.0 * **c as f64 / d,
                100.0 * t.diff_bad.get(*k).copied().unwrap_or(0) as f64 / t.bad.max(1) as f64,
                t.diff_ex.get(*k).map_or("", String::as_str)
            );
        }
        n += t.n;
        ag += t.agree;
        tv += t.tv;
    }
    println!(
        "all              {n:>5}  {:>6.1}%  {:>8.4}",
        100.0 * ag as f64 / n.max(1) as f64,
        tv / n.max(1) as f64
    );
    ms.sort_by(f64::total_cmp);
    if !ms.is_empty() {
        println!(
            "brain ms/request: median {:.1}, p90 {:.1}, max {:.1}",
            ms[ms.len() / 2],
            ms[ms.len() * 9 / 10],
            ms[ms.len() - 1]
        );
    }
}
