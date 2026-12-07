//! Rule 2's card swaps ([`sts2_alphadefect::rules`], `Cfg::swap`) on fights
//! rebuilt from a live game's raw requests (tests/fixtures/swap_cases.jsonl:
//! run BGBZ2MRDZT7Q, 2026-11-28, floor 17, the Lagavulin Matriarch; the
//! run's earlier requests come from rules35_cases.jsonl's history). The
//! advisor's model v36500, and v32260 where the live game's line is
//! asked (the run was played with it). The model tests skip without the
//! model file.

use std::path::PathBuf;

use serde_json::{json, Value};
use sts2_advisor::instinct_advisor::{Context, ExternalBrain};
use sts2_alphadefect::backend::AlphaDefect;
use sts2_alphadefect::dominance::Ctx;
use sts2_alphadefect::draw_first::Line;
use sts2_alphadefect::replay::Taken;
use sts2_alphadefect::rules::{self, Cfg, ReorderRec};
use sts2_core::CombatState;

fn cases() -> Vec<Value> {
    include_str!("fixtures/swap_cases.jsonl")
        .lines()
        .map(|l| serde_json::from_str(l).expect("a case"))
        .collect()
}

fn board(prefix: &str) -> Value {
    cases()
        .into_iter()
        .find(|c| c["case"].as_str().unwrap().starts_with(prefix))
        .expect("the case")["board"]
        .clone()
}

fn model_path(version: &str) -> Option<PathBuf> {
    let p = PathBuf::from(format!(
        "{}/../../../sts2-pycli/data/alphadefect/fool_{version}.onnx",
        env!("CARGO_MANIFEST_DIR")
    ));
    p.is_file().then_some(p)
}

/// A brain of model `version` that saw the run's earlier floors
/// (`note_request`), as the live one had.
fn brain_of(version: &str, board: &Value) -> Option<AlphaDefect> {
    let path = model_path(version)?;
    sts2_advisor::serve::install_engine();
    // The rules on the model's own line: no AD search after them.
    std::env::set_var("STS2_AD_SEARCH", "off");
    sts2_core::event_log::arm_new_combats(true);
    // Every rule, as the live advisor ran them before reorder + swap became
    // its default (`backend::live_rules_cfg`).
    std::env::set_var("STS2_RULES", "all");
    std::env::set_var("STS2_RULES_BUDGET_MS", "60000");
    std::env::set_var("STS2_RULES35_BUDGET_MS", "60000");
    std::env::set_var("STS2_NOOP_SELECT_BUDGET_MS", "60000");
    let b = AlphaDefect::new(path);
    let h: Value = include_str!("fixtures/rules35_cases.jsonl")
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).expect("a case"))
        .find(|c| c["case"].as_str().unwrap().starts_with("history"))
        .expect("history");
    let floor = board["floor"].as_i64().unwrap_or(0);
    for n in h["notes"].as_array().unwrap() {
        if n["seed"] == board["seed"] && n["floor"].as_i64().unwrap_or(0) < floor {
            b.note_request(n, n["advice_for"].as_str().unwrap());
        }
    }
    Some(b)
}

fn brain(board: &Value) -> Option<AlphaDefect> {
    brain_of("v36500", board)
}

fn advise(version: &str, board: &Value) -> Option<Value> {
    let b = brain_of(version, board)?;
    let names = sts2_advisor::display_names::Names::default();
    let ctx = Context {
        names: &names,
        cfg: None,
        mirror: None,
        session: None,
        sims: None,
    };
    let a = b
        .advise(board, "combat_action", ctx, &mut Vec::new())
        .expect("advice");
    eprintln!(
        "{} | {} | {} | {}",
        a["best"]["label"],
        a["note"],
        serde_json::to_string(&a["plan"]).unwrap(),
        a["rules"]["reorder"]
    );
    Some(a)
}

fn labels(a: &Value) -> Vec<String> {
    a["plan"]
        .as_array()
        .map(|p| {
            p.iter()
                .map(|s| s["label"].as_str().unwrap_or("").to_string())
                .collect()
        })
        .unwrap_or_default()
}

/// `moves` (`[card, target]`) on `st`: each card the first hand card of its
/// id not taken yet.
fn moves(st: &CombatState, moves: &Value) -> Vec<Taken> {
    let mut taken: Vec<Taken> = Vec::new();
    for m in moves.as_array().unwrap() {
        let want = sts2_content::names::card_id_from_str(m[0].as_str().unwrap()).unwrap();
        let target = m[1].as_u64().map(|t| u8::try_from(t).unwrap());
        let uid = st
            .player
            .hand
            .iter()
            .copied()
            .find(|&u| {
                sts2_core::card_by_uid(&st.cards, u).is_some_and(|c| c.card_id == want)
                    && !taken
                        .iter()
                        .any(|t| matches!(t, Taken::Play { uid, .. } if *uid == u))
            })
            .unwrap_or_else(|| panic!("{m} in hand"));
        taken.push(Taken::Play { uid, target });
    }
    taken
}

fn card_of(st: &CombatState, uid: sts2_core::CardUid) -> String {
    sts2_core::card_by_uid(&st.cards, uid)
        .map(|c| c.card_id.to_python_name().to_string())
        .unwrap_or_default()
}

fn cards_of(st: &CombatState, line: &[Taken]) -> Vec<String> {
    line.iter()
        .map(|t| match t {
            Taken::Play { uid, .. } => card_of(st, *uid),
            other => format!("{other:?}"),
        })
        .collect()
}

/// Rule 2 alone on `line` (the whole turn: it ends the turn), the fight
/// rebuilt from `board`, the model behind it; `swap` on or off. `None`
/// without the model.
fn reorder_on(board: &Value, line: &Value, swap: bool) -> Option<(ReorderRec, CombatState)> {
    let brain = brain(board)?;
    let _scope = sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0);
    let cfg = sts2_advisor::search::RecommendConfig::default();
    let (f, _, _) =
        sts2_advisor::instinct_combat::combat_fight_remapped(board, &cfg, None).expect("fight");
    let mut log = Vec::new();
    brain.read_fight_state(board, f, &mut log).expect("a read");
    let (rm, host) = brain.last_fight().expect("the fight");
    let model = brain.model(&mut log).expect("the model");
    let ctx = Ctx::with_model(&model, &host, &rm);
    let st = ctx.start.clone();
    let a = moves(&st, line);
    let l = Line::from_moves(&st, &a).expect("the line replays");
    let exact = l.units.iter().all(|u| u.drew == 0);
    let rcfg = Cfg {
        budget_ms: 60_000.0,
        swap,
        ..Cfg::default()
    };
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    let re = rules::reorder(&ctx, &l.units, &[], exact, &rcfg, deadline);
    eprintln!("reorder {re:?}");
    if let Some(l) = &re.line {
        eprintln!("  line {:?}", cards_of(&st, l));
    }
    Some((re, st))
}

/// The audit's case C7 (17F R9, 2 energy, 13 block): the live model
/// (v32260) plays Wah Cho, Foolish Shot, Strike and leaves Wah Touch. Wah
/// Touch in for the Strike, played before Foolish Shot so its Vulnerable
/// takes it, deals more for the same block and energy; Wah Cho after the
/// Shot keeps Impaled's hit counter where the model's line leaves it.
#[test]
fn wah_touch_in_for_strike_on_the_matriarch() {
    let Some(a) = advise("v32260", &board("a252 ")) else {
        eprintln!("skipped: no model file");
        return;
    };
    let plan = labels(&a);
    assert_eq!(a["dominance"]["rule"], "reorder", "{a}");
    assert_eq!(
        a["dominance"]["swap"],
        json!({"out": "타격", "in": "와 터치"}),
        "{a}"
    );
    assert!(a["note"]
        .as_str()
        .unwrap()
        .contains("card swapped (proven no worse)"));
    assert!(plan[0].starts_with("와 터치"), "{plan:?}");
    assert!(plan.iter().all(|l| !l.starts_with("타격")), "{plan:?}");
    assert!(
        plan.iter()
            .position(|l| l.starts_with("얼빠진 사격"))
            .unwrap()
            > 0,
        "{plan:?}"
    );
    assert_eq!(a["best"]["label"], plan[0].as_str());
}

/// The same board through rule 2 alone: with swaps off nothing fires (the
/// model's three cards in any order deal the same); with them on, Wah
/// Touch goes in for the Strike, first.
#[test]
fn the_matriarch_swap_is_rule_2s() {
    let line = json!([["WAH_CHO", 0], ["FOOLISH_SHOT", 0], ["STRIKE_FOOL", 0]]);
    let Some((off, _)) = reorder_on(&board("a252 "), &line, false) else {
        eprintln!("skipped: no model file");
        return;
    };
    assert!(!off.fired, "{off:?}");
    let (on, st) = reorder_on(&board("a252 "), &line, true).unwrap();
    assert!(on.fired, "{on:?}");
    let s = on.swap.expect("a swap");
    assert_eq!(card_of(&st, s.out), "STRIKE_FOOL");
    assert_eq!(card_of(&st, s.inn), "WAH_TOUCH");
    let cards = cards_of(&st, on.line.as_ref().unwrap());
    assert_eq!(cards[0], "WAH_TOUCH", "{cards:?}");
}

/// A Wah Touch with Retain (the Steady enchantment) is not swapped in: it
/// would stay in hand in A and the Strike would not, the piles differ.
#[test]
fn a_retained_card_is_not_swapped_in() {
    let mut b = board("a252 ");
    for c in b["hand"].as_array_mut().unwrap() {
        if c["id"] == "WAH_TOUCH" {
            c["enchantment"] = json!("STEADY");
            c["retain"] = json!(true);
        }
    }
    let line = json!([["WAH_CHO", 0], ["FOOLISH_SHOT", 0], ["STRIKE_FOOL", 0]]);
    let Some((re, st)) = reorder_on(&b, &line, true) else {
        eprintln!("skipped: no model file");
        return;
    };
    let wt = st
        .player
        .hand
        .iter()
        .copied()
        .find(|&u| card_of(&st, u) == "WAH_TOUCH")
        .unwrap();
    assert!(
        sts2_core::card_effects::card_retain_inst(sts2_core::card_by_uid(&st.cards, wt).unwrap()),
        "the rebuild keeps the enchantment"
    );
    assert!(re.swap.is_none(), "{re:?}");
    assert_eq!(re.swap_candidates, 0, "{re:?}");
}

/// 17F R7 (the Matriarch's Soul Siphon, no attack, 5 energy), its 8 block
/// taken off (a Strike into it would change nothing): a line of two
/// Defends and Cho Ready+ leaves Strike and Punch of Joy. Strike in for a
/// Defend is the same energy and more damage, and the block is wasted: it
/// fires.
fn soul_siphon() -> Value {
    let mut b = board("a239 ");
    b["enemies"][0]["block"] = json!(0);
    b
}

#[test]
fn strike_in_for_a_wasted_defend() {
    let line = json!([
        ["DEFEND_FOOL", null],
        ["DEFEND_FOOL", null],
        ["CHO_READY", null]
    ]);
    let Some((re, st)) = reorder_on(&soul_siphon(), &line, true) else {
        eprintln!("skipped: no model file");
        return;
    };
    assert!(re.fired, "{re:?}");
    let s = re.swap.expect("a swap");
    assert_eq!(card_of(&st, s.out), "DEFEND_FOOL");
    assert_eq!(card_of(&st, s.inn), "STRIKE_FOOL");
}

/// The same with Pen Nib held: an Attack for a Skill moves its run-long
/// counter, so no swap is proven.
#[test]
fn no_swap_when_pen_nib_counts_it() {
    let mut b = soul_siphon();
    b["run_state"]["relics"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "PEN_NIB", "name": "PEN_NIB", "counter": 3, "vars": null}));
    let line = json!([
        ["DEFEND_FOOL", null],
        ["DEFEND_FOOL", null],
        ["CHO_READY", null]
    ]);
    let Some((re, _)) = reorder_on(&b, &line, true) else {
        eprintln!("skipped: no model file");
        return;
    };
    assert!(re.swap_candidates > 0, "{re:?}");
    assert!(re.swap.is_none(), "{re:?}");
}

/// 17F R9 at 3 energy and 10 block, the Matriarch attacking 9×2: a line of
/// Defend, Wah Cho, Foolish Shot leaves Strike and Wah Touch. Either in for
/// the Defend deals more but takes more of the hits: not dominant.
#[test]
fn no_swap_that_costs_block_the_enemy_turn_takes() {
    let line = json!([["DEFEND_FOOL", null], ["WAH_CHO", 0], ["FOOLISH_SHOT", 0]]);
    let Some((re, _)) = reorder_on(&board("a251 "), &line, true) else {
        eprintln!("skipped: no model file");
        return;
    };
    assert!(re.swap_candidates > 0, "{re:?}");
    assert!(re.swap.is_none(), "{re:?}");
}

/// v36500 on the same board plays Wah Touch itself, after the Shot
/// (Foolish Shot, Wah Cho, Wah Touch). Wah Touch first would put
/// Vulnerable under the Shot, but every order with the Shot ahead of fewer
/// hits leaves Impaled's hit counter (`Powers/ImpaledPower.cs`
/// `HitCounter`: an arrow back every 3 hits) elsewhere: not dominant, and
/// no swap helps (Strike is no better than Wah Touch).
#[test]
fn v36500_plays_wah_touch_itself() {
    let Some(a) = advise("v36500", &board("a252 ")) else {
        eprintln!("skipped: no model file");
        return;
    };
    let plan = labels(&a);
    assert!(plan.iter().any(|l| l.starts_with("와 터치")), "{plan:?}");
    assert!(a["dominance"]["swap"].is_null(), "{a}");
    let line = json!([["FOOLISH_SHOT", 0], ["WAH_CHO", 0], ["WAH_TOUCH", 0]]);
    let (re, _) = reorder_on(&board("a252 "), &line, true).unwrap();
    assert!(!re.fired, "{re:?}");
}
