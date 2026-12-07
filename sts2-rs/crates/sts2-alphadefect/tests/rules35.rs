//! Rules 3 (veto) and 5 (overblock) and the symmetric plan continuation on
//! fights rebuilt from a live game's raw requests (the exact model inputs:
//! tests/fixtures/rules35_cases.jsonl, run BGBZ2MRDZT7Q, 2026-11-28;
//! dominance_cases.jsonl for the earlier run's wasted Energy Potion). The
//! model tests skip without the model file.

use std::path::PathBuf;

use fool_alphadefect_adapter::Host;
use serde_json::{json, Value};
use sts2_advisor::instinct_advisor::{Context, ExternalBrain};
use sts2_alphadefect::backend::AlphaDefect;
use sts2_alphadefect::model::Model;
use sts2_alphadefect::replay::Taken;
use sts2_core::run_manager::{RunAction, RunManager};
use sts2_core::CombatState;

fn cases(file: &str) -> Vec<Value> {
    let text = match file {
        "dominance" => include_str!("fixtures/dominance_cases.jsonl"),
        _ => include_str!("fixtures/rules35_cases.jsonl"),
    };
    text.lines()
        .map(|l| serde_json::from_str(l).expect("a case"))
        .collect()
}

fn board(file: &str, prefix: &str) -> Value {
    cases(file)
        .into_iter()
        .find(|c| c["case"].as_str().unwrap().starts_with(prefix))
        .expect("the case")["board"]
        .clone()
}

/// v32260 on purpose, not the advisor's [`MODEL_RELPATH`](sts2_alphadefect::backend::MODEL_RELPATH):
/// the cases hold that model's picks and values (v36500 answers some boards
/// differently).
fn model_path() -> Option<PathBuf> {
    let p = PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../sts2-pycli/data/alphadefect/fool_v32260.onnx"
    ));
    p.is_file().then_some(p)
}

fn engine() {
    sts2_advisor::serve::install_engine();
    // The rules on the model's own line: no AD search after them.
    std::env::set_var("STS2_AD_SEARCH", "off");
    sts2_core::event_log::arm_new_combats(true);
}

/// The run's past as the live advisor saw it before `board` (the rooms
/// and the act map its earlier requests showed: `RunTrack::note_request`),
/// so the model reads the board as it did live. A board of another run
/// gets none.
fn note_history(brain: &AlphaDefect, board: &Value) {
    let Some(h) = cases("rules35")
        .into_iter()
        .find(|c| c["case"].as_str().unwrap().starts_with("history"))
    else {
        return;
    };
    let floor = board["floor"].as_i64().unwrap_or(0);
    for n in h["notes"].as_array().unwrap() {
        if n["seed"] == board["seed"] && n["floor"].as_i64().unwrap_or(0) < floor {
            brain.note_request(n, n["advice_for"].as_str().unwrap());
        }
    }
}

/// The advisor's whole answer to `board`, every rule's budget out of
/// reach (these tests ask what is proven, not how fast).
fn advise(board: &Value) -> Option<Value> {
    let path = model_path()?;
    engine();
    // Every rule, as the live advisor ran them before reorder + swap became
    // its default (`backend::live_rules_cfg`).
    std::env::set_var("STS2_RULES", "all");
    std::env::set_var("STS2_RULES_BUDGET_MS", "60000");
    std::env::set_var("STS2_RULES35_BUDGET_MS", "60000");
    let brain = AlphaDefect::new(path);
    note_history(&brain, board);
    let names = sts2_advisor::display_names::Names::default();
    let ctx = Context {
        names: &names,
        cfg: None,
        mirror: None,
        session: None,
        sims: None,
    };
    let mut log = Vec::new();
    let a = brain
        .advise(board, "combat_action", ctx, &mut log)
        .expect("advice");
    eprintln!("{}", serde_json::to_string(&a["plan"]).unwrap());
    Some(a)
}

/// The rebuilt run at `board`, its host, the model and its read.
struct Read {
    rm: RunManager,
    host: Host,
    model: std::sync::Arc<Model>,
    probs: Vec<f64>,
    best: usize,
}

fn read(board: &Value) -> Option<Read> {
    let path = model_path()?;
    engine();
    let _scope = sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0);
    let brain = AlphaDefect::new(path);
    note_history(&brain, board);
    let cfg = sts2_advisor::search::RecommendConfig::default();
    let (f, _, _) =
        sts2_advisor::instinct_combat::combat_fight_remapped(board, &cfg, None).expect("fight");
    let mut log = Vec::new();
    let (pick, _) = brain.read_fight_state(board, f, &mut log).expect("a read");
    let (rm, host) = brain.last_fight().expect("the fight");
    let model = brain.model(&mut log).expect("the model");
    Some(Read {
        rm,
        host,
        model,
        probs: pick.probs,
        best: pick.best,
    })
}

fn card_name(st: &CombatState, t: Taken) -> String {
    match t {
        Taken::Play { uid, target } => format!(
            "{}{}",
            sts2_core::card_by_uid(&st.cards, uid).map_or("?", |c| c.card_id.to_python_name()),
            target.map_or(String::new(), |t| format!("@{t}"))
        ),
        Taken::Potion { belt, .. } => format!("POTION{belt}"),
        other => format!("{other:?}"),
    }
}

fn name_of(r: &Read, c: usize) -> String {
    let a = r.host.actions()[c];
    if a == RunAction::EndTurn {
        return "END_TURN".into();
    }
    let st = r.rm.combat.as_ref().unwrap();
    sts2_alphadefect::rule_veto::move_at(&r.host, &r.rm, c)
        .map_or(format!("{a:?}"), |t| card_name(st, t))
}

#[test]
fn the_boards_read_as_they_did_live() {
    for c in cases("rules35") {
        let Some(live) = c.get("live") else {
            continue;
        };
        let Some(a) = advise(&c["board"]) else {
            return;
        };
        let got: Vec<(String, f64)> = a["options"]
            .as_array()
            .unwrap()
            .iter()
            .map(|o| {
                (
                    o["label"].as_str().unwrap().to_string(),
                    o["prob"].as_f64().unwrap_or(0.0),
                )
            })
            .collect();
        let want: Vec<(String, f64)> = live["probs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|o| {
                (
                    o[0].as_str().unwrap().to_string(),
                    o[1].as_f64().unwrap_or(0.0),
                )
            })
            .collect();
        assert_eq!(got.len(), want.len(), "{}", c["case"]);
        for ((gl, gp), (wl, wp)) in got.iter().zip(&want) {
            assert_eq!(gl, wl, "{}", c["case"]);
            assert!((gp - wp).abs() < 2e-3, "{}: {gl} {gp} vs {wp}", c["case"]);
        }
    }
}

// ─────────────────────────── A: the plan past a random pick ───────────────────────────

/// The model's greedy moves on the host from the read's position until it
/// ends the turn (or the fight ends), as combat-form actions.
fn greedy_line(r: &Read) -> Vec<Value> {
    let mut h = r.host.clone();
    let mut sim = r.rm.clone();
    let mut out = Vec::new();
    let mut choice = r.best;
    for _ in 0..12 {
        let a = h.actions()[choice];
        out.push(sts2_advisor::instinct::combat_form(
            &sts2_wire::emit::run_action_to_value(&a),
        ));
        if a == RunAction::EndTurn {
            break;
        }
        h.step(&mut sim, choice).expect("a step");
        if sim.combat.as_ref().is_none_or(|c| c.is_over) {
            break;
        }
        let f = h.observe(&mut sim, true).expect("a frame");
        if f.kind != "Combat" {
            break;
        }
        choice = r.model.eval(&f.frame).expect("eval").argmax();
    }
    out
}

fn labels(plan: &Value) -> Vec<String> {
    plan.as_array()
        .unwrap()
        .iter()
        .map(|s| s["label"].as_str().unwrap_or("").to_string())
        .collect()
}

#[test]
fn the_plan_goes_on_past_punch_of_joy() {
    for prefix in ["a223", "a224", "a239", "a265"] {
        let b = board("rules35", prefix);
        let Some(a) = advise(&b) else {
            eprintln!("skipped: no model file");
            return;
        };
        let plan = labels(&a["plan"]);
        let at = plan
            .iter()
            .position(|l| l.starts_with("강렬한 기쁨"))
            .unwrap_or_else(|| panic!("{prefix}: {plan:?}"));
        assert!(
            at + 1 < plan.len(),
            "{prefix}: the plan stops at Punch of Joy: {plan:?}"
        );
        // The plan is the engine's greedy line, step for step.
        let r = read(&b).unwrap();
        let greedy = greedy_line(&r);
        let st = r.rm.combat.as_ref().unwrap();
        let (wire, state) = sts2_alphadefect::backend::engine_board(st);
        let first = sts2_advisor::turn_plan::PlanWalk::new(&wire, &state)
            .to_step(&greedy[0])
            .unwrap();
        let (_, trace) = sts2_alphadefect::backend::plan_line(
            &r.model, &r.host, &r.rm, &state, &wire, r.best, &first,
        )
        .expect("a plan");
        eprintln!("{prefix}: plan {plan:?}\n  trace {trace:?}\n  greedy {greedy:?}");
        assert!(trace.len() > at + 1, "{prefix}: {trace:?}");
        assert_eq!(trace[..], greedy[..trace.len()], "{prefix}");
        // A Joy (a card the punch made) is named, never indexed.
        for s in a["plan"].as_array().unwrap() {
            if s.get("card_name").is_some() {
                assert!(s.get("card_index").is_none(), "{prefix}: {s}");
            }
        }
    }
}

#[test]
fn a_kill_with_punch_of_joy_still_ends_the_plan() {
    let Some(a) = advise(&board("rules35", "a205")) else {
        return;
    };
    let plan = labels(&a["plan"]);
    assert!(plan.last().unwrap().starts_with("강렬한 기쁨"), "{plan:?}");
}

/// `b` with its second Sadness made another card: not generated in combat.
fn unlike_sadness(mut b: Value) -> Value {
    let hand = b["hand"].as_array_mut().unwrap();
    let s = hand
        .iter_mut()
        .filter(|c| c["id"] == "SADNESS")
        .nth(1)
        .expect("two Sadness");
    s["combat_vars"] = json!({});
    b
}

#[test]
fn two_unlike_sadness_stop_the_plan() {
    let b = unlike_sadness(board("rules35", "a224"));
    let Some(a) = advise(&b) else {
        return;
    };
    let plan = labels(&a["plan"]);
    if let Some(at) = plan.iter().position(|l| l.starts_with("강렬한 기쁨")) {
        assert_eq!(at + 1, plan.len(), "{plan:?}");
    }
}

#[test]
fn the_carry_is_proven_for_like_sadness_only() {
    for (b, like) in [
        (board("rules35", "a224"), true),
        (unlike_sadness(board("rules35", "a224")), false),
    ] {
        engine();
        let _scope = sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0);
        let cfg = sts2_advisor::search::RecommendConfig::default();
        let (st, _, _) =
            sts2_advisor::instinct_combat::combat_fight_remapped(&b, &cfg, None).expect("fight");
        let punch = st
            .player
            .hand
            .iter()
            .copied()
            .find(|&u| {
                sts2_core::card_by_uid(&st.cards, u)
                    .is_some_and(|c| c.card_id == sts2_core::cards::CardId::PunchOfJoy)
            })
            .unwrap();
        let t = Taken::Play {
            uid: punch,
            target: Some(0),
        };
        let mut after = st.clone();
        sts2_alphadefect::replay::exec(&mut after, t).unwrap();
        let c = sts2_alphadefect::symmetry::carry(&st, t, &after);
        eprintln!("like {like}: {c:?}");
        assert_eq!(c.is_some(), like);
        if let Some(c) = c {
            // Defend and Strike carried; the Joy and the Sadness left named.
            assert_eq!(c.carried.iter().filter(|x| x.is_some()).count(), 2, "{c:?}");
            assert_eq!(c.carried.len(), 4);
        }
    }
}

/// The rules' knobs with a budget no test machine reaches: these tests
/// ask what is proven, not how fast (the live budgets cut a slow check
/// "not proven: budget").
fn veto_cfg() -> sts2_alphadefect::rule_veto::Cfg {
    sts2_alphadefect::rule_veto::Cfg {
        budget_ms: 60_000.0,
        ..Default::default()
    }
}

fn over_cfg() -> sts2_alphadefect::rule_overblock::Cfg {
    sts2_alphadefect::rule_overblock::Cfg {
        budget_ms: 60_000.0,
        ..Default::default()
    }
}

// ─────────────────────────────── B: veto ───────────────────────────────

#[test]
fn the_wasted_energy_potion_is_vetoed() {
    // The earlier run's 7F elite R2: the Energy Potion drunk with nothing
    // to spend the energy on.
    // That run's raw requests are gone, so its past is not replayed and the
    // model's read differs: the live pick (the potion) is put on top.
    let Some(mut r) = read(&board("dominance", "06:30:06")) else {
        return;
    };
    let potion = (0..r.probs.len())
        .find(|&c| name_of(&r, c).starts_with("POTION"))
        .expect("the potion");
    r.probs[potion] = 2.0;
    let v = sts2_alphadefect::rule_veto::check(&r.model, &r.host, &r.rm, &r.probs, &veto_cfg());
    eprintln!("{v:?}");
    assert_eq!(v.vetoed, vec![potion], "{v:?}");
    let p = v.pick.expect("a fallback");
    assert_ne!(p, potion);
    assert!(
        v.margin.as_deref().unwrap().contains("EnergyPotion kept"),
        "{v:?}"
    );
}

#[test]
fn a_useful_move_is_not_vetoed() {
    for prefix in ["a218", "a12", "a223"] {
        let Some(r) = read(&board("rules35", prefix)) else {
            return;
        };
        let v = sts2_alphadefect::rule_veto::check(&r.model, &r.host, &r.rm, &r.probs, &veto_cfg());
        eprintln!("{prefix} {}: {v:?}", name_of(&r, r.best));
        assert!(v.vetoed.is_empty() && v.pick.is_none(), "{prefix}: {v:?}");
    }
}

// ─────────────────────────────── C: overblock ───────────────────────────────

fn overblock(prefix: &str) -> Option<(Read, sts2_alphadefect::rule_overblock::OverOut)> {
    overblock_on(prefix, &board("rules35", prefix))
}

fn overblock_on(
    prefix: &str,
    b: &Value,
) -> Option<(Read, sts2_alphadefect::rule_overblock::OverOut)> {
    let r = read(b)?;
    let o = sts2_alphadefect::rule_overblock::check(
        &r.model,
        &r.host,
        &r.rm,
        &r.probs,
        r.best,
        &over_cfg(),
    );
    eprintln!("{prefix}: model {} -> {o:#?}", name_of(&r, r.best));
    for t in &o.tried {
        eprintln!("  {} {:?}", name_of(&r, t.cand), t.verdict);
    }
    Some((r, o))
}

#[test]
fn overblock_on_the_sleeping_matriarch_takes_wah_touch() {
    // 17F R3: Cho Ready+ (9 block, 4 Aim) at 11 block against a sleeping
    // Matriarch; Wah Touch in its place makes the line deal 12 more. Once
    // checkpoint 1 stopped comparing the turn's melodies (every melody
    // reader is an in-turn hook), the Matriarch's wake-up latch was left
    // unguarded and B no longer copies a card A's continuation plays later
    // (`b_extra`), Wah Touch is proven dominant.
    let Some((r, o)) = overblock("a218") else {
        return;
    };
    assert!(o.gated, "{o:?}");
    let p = o.pick.unwrap_or_else(|| panic!("{o:?}"));
    assert!(
        name_of(&r, p).starts_with("WAH_TOUCH"),
        "{}",
        name_of(&r, p)
    );
    assert!(
        o.margin.as_deref().unwrap().contains("enemy #1 HP"),
        "{o:?}"
    );
}

#[test]
fn the_advice_on_the_sleeping_matriarch_is_wah_touch() {
    // The same board end to end: no lethal, and the model's line
    // reordered proves nothing better. Rule 2's card swap (Wah Touch in for
    // Cho Ready+) now finds what rule 5 found before it (rule 5 with the
    // swaps off); either way Wah Touch is crowned in Cho Ready+'s place.
    let Some(a) = advise(&board("rules35", "a218")) else {
        return;
    };
    eprintln!("{}", a["dominance"]);
    assert_eq!(a["dominance"]["rule"], "reorder", "{}", a["dominance"]);
    assert_eq!(a["dominance"]["swap"]["out"], "초 준비+");
    assert_eq!(a["dominance"]["swap"]["in"], "와 터치");
    let best = a["best"]["label"].as_str().unwrap();
    assert!(best.starts_with("와 터치"), "{best}");
    std::env::set_var("STS2_RULES_SWAP", "off");
    let Some(a) = advise(&board("rules35", "a218")) else {
        return;
    };
    std::env::remove_var("STS2_RULES_SWAP");
    assert_eq!(a["dominance"]["rule"], "overblock", "{}", a["dominance"]);
    let best = a["best"]["label"].as_str().unwrap();
    assert!(best.starts_with("와 터치"), "{best}");
    assert_eq!(a["dominance"]["replaced"], "초 준비+");
}

/// `prefix`'s board with every enemy at `hp` (no kill this turn).
fn sturdier(prefix: &str, hp: i64) -> Value {
    let mut b = board("rules35", prefix);
    for e in b["enemies"].as_array_mut().unwrap() {
        e["hp"] = json!(hp);
        e["max_hp"] = json!(hp.max(e["max_hp"].as_i64().unwrap_or(0)));
    }
    b
}

#[test]
fn overblock_replaces_defend_when_the_attack_does_not_kill() {
    // The 2F R5 and 3F R3 boards with the enemy at 60 HP (no kill to
    // compare), Defend put in the model's place: the attack in its place is
    // proven dominant on its own.
    for prefix in ["a29", "a48"] {
        let Some(r) = read(&sturdier(prefix, 60)) else {
            return;
        };
        let defend = (0..r.probs.len())
            .find(|&c| name_of(&r, c).starts_with("DEFEND"))
            .expect("Defend");
        let o = sts2_alphadefect::rule_overblock::check(
            &r.model,
            &r.host,
            &r.rm,
            &r.probs,
            defend,
            &over_cfg(),
        );
        for t in &o.tried {
            eprintln!("{prefix}  {} {:?}", name_of(&r, t.cand), t.verdict);
        }
        let p = o.pick.unwrap_or_else(|| panic!("{prefix}: {o:?}"));
        assert!(!name_of(&r, p).starts_with("DEFEND"), "{prefix}");
        assert!(
            o.margin.as_deref().unwrap().contains("enemy #1 HP"),
            "{o:?}"
        );
    }
}

#[test]
fn overblock_replaces_defend_on_the_non_attacking_turns() {
    // 2F R5 (Toadpole's Spiken) and 3F R3 (Seapunk's Bubble Burp): an
    // attack in Defend's place kills (2F: Foolish Shot; 3F: a third Strike,
    // a copy the model's continuation does not play), and the fight-ending
    // comparator proves it (the fight won, nothing that outlives it
    // worse). Rule 5 on its own takes it.
    for prefix in ["a29", "a48"] {
        let Some((r, o)) = overblock(prefix) else {
            return;
        };
        assert!(o.gated, "{prefix}: {o:?}");
        let p = o.pick.unwrap_or_else(|| panic!("{prefix}: {o:?}"));
        let st = r.rm.combat.as_ref().unwrap();
        let Some(Taken::Play { uid, .. }) = sts2_alphadefect::rule_veto::move_at(&r.host, &r.rm, p)
        else {
            panic!("{prefix}: not a play")
        };
        assert_eq!(
            sts2_core::card_by_uid(&st.cards, uid).unwrap().card_type,
            sts2_core::cards::CardType::Attack,
            "{prefix}"
        );
        assert!(
            o.margin.as_deref().unwrap().contains("fight won"),
            "{prefix}: {o:?}"
        );
    }
}

#[test]
fn the_advice_on_the_non_attacking_turns_ends_the_fight() {
    // The same boards end to end: rule 1 (lethal) runs first and finds the
    // kill the model's line misses (2F: Defend, Strike, Foolish Shot, the
    // model's Defend kept first; 3F: three Strikes), so it is the rule that
    // fires and rule 5 skips (`advice.dominance` is set). Either way the
    // plan now ends the fight this turn.
    for (prefix, kill) in [("a29", "얼빠진 사격"), ("a48", "타격")] {
        let Some(a) = advise(&board("rules35", prefix)) else {
            return;
        };
        eprintln!("{prefix}: {}", a["dominance"]);
        assert_eq!(
            a["dominance"]["rule"], "lethal",
            "{prefix}: {}",
            a["dominance"]
        );
        let plan = labels(&a["plan"]);
        assert!(plan.last().unwrap().starts_with(kill), "{prefix}: {plan:?}");
        assert!(
            a["note"].as_str().unwrap().contains("lethal"),
            "{prefix}: {}",
            a["note"]
        );
    }
}

#[test]
fn overblock_keeps_defend_against_the_thorned_toadpole() {
    // 2F R3: Toadpole attacks 4x3 with Thorns up; the block is needed.
    let Some((_, o)) = overblock("a12") else {
        return;
    };
    assert!(o.pick.is_none(), "{o:?}");
}
