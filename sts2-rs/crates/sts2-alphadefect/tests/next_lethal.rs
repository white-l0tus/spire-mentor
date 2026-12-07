//! The next-turn lethal rule ([`sts2_alphadefect::rule_next_lethal`]) on
//! fights rebuilt from a live game's raw requests
//! (tests/fixtures/next_lethal_cases.jsonl: run 18L1N6SQYNUB, 2026-11-28,
//! floor 2, the Shrinker Beetle, with the run's floor-1 requests as its
//! history). The advisor's model v36500; the tests skip without the model
//! file.
//!
//! Round 2: the beetle has 18 HP and attacks for 8; the hand is three
//! Strikes and two Defends at 3 energy; the draw pile holds Foolish Shot
//! and a Strike, both drawn next turn (5 cards), and the beetle's next move
//! is a 14-damage attack. The live game played Strike, Defend, Strike (HP
//! 61 to 58). Strike, Defend, Defend takes no damage, and Foolish Shot
//! alone kills the 14-HP beetle next turn before it acts.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use sts2_advisor::instinct_advisor::{Context, ExternalBrain};
use sts2_alphadefect::backend::AlphaDefect;
use sts2_alphadefect::dominance::Ctx;
use sts2_alphadefect::draw_first::Line;
use sts2_alphadefect::replay::Taken;
use sts2_alphadefect::rule_next_lethal::{self, NextLethalRec};
use sts2_alphadefect::rules::Cfg;
use sts2_core::CombatState;

fn cases() -> Vec<Value> {
    include_str!("fixtures/next_lethal_cases.jsonl")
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

fn model_path() -> Option<PathBuf> {
    let p = PathBuf::from(format!(
        "{}/../../../sts2-pycli/data/alphadefect/fool_v36500.onnx",
        env!("CARGO_MANIFEST_DIR")
    ));
    p.is_file().then_some(p)
}

/// A brain that saw the run's earlier floors (`note_request`).
fn brain(board: &Value) -> Option<AlphaDefect> {
    let path = model_path()?;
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
    let h = cases()
        .into_iter()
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

fn advise(board: &Value) -> Option<Value> {
    let b = brain(board)?;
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
        a["rules"]
    );
    Some(a)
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

/// The rule alone on `line` (the whole turn: it ends the turn), the fight
/// rebuilt from `board`, the model behind it. `None` without the model.
fn rule_on(board: &Value, line: &Value) -> Option<(NextLethalRec, CombatState)> {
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
        ..Cfg::default()
    };
    let deadline = Instant::now() + Duration::from_secs(60);
    let re = rule_next_lethal::next_lethal(&ctx, &l.units, &[], exact, &rcfg, deadline);
    eprintln!("next_lethal {re:?}");
    if let Some(l) = &re.line {
        eprintln!("  line {:?}", cards_of(&st, l));
    }
    Some((re, st))
}

fn live_line() -> Value {
    json!([
        ["STRIKE_FOOL", 0],
        ["DEFEND_FOOL", null],
        ["STRIKE_FOOL", 0]
    ])
}

/// A copy of the board's first `id` card in `pile` as a card `new_id` of
/// `kind`.
fn card_like(b: &Value, new_id: &str, kind: &str) -> Value {
    let mut c = b["discard_pile"]["cards"][0].clone();
    c["id"] = json!(new_id);
    c["type"] = json!(kind);
    c
}

fn set_pile(b: &mut Value, pile: &str, cards: Vec<Value>) {
    let n = cards.len();
    b[pile]["cards"] = json!(cards);
    b[pile]["count"] = json!(n);
    b[format!("{pile}_count")] = json!(n);
}

/// The live line: the Strike out, the Defend in; the next turn's sure Foolish
/// Shot kills the beetle before its 14-damage attack.
#[test]
fn shrinker_beetle_blocks_instead() {
    let Some((re, st)) = rule_on(&board("a11 "), &live_line()) else {
        eprintln!("skipped: no model file");
        return;
    };
    assert!(re.fired, "{re:?}");
    let s = re.swap.expect("a swap");
    assert_eq!(card_of(&st, s.out), "STRIKE_FOOL");
    assert_eq!(card_of(&st, s.inn), "DEFEND_FOOL");
    let mut cards = cards_of(&st, re.line.as_ref().unwrap());
    cards.sort();
    assert_eq!(cards, ["DEFEND_FOOL", "DEFEND_FOOL", "STRIKE_FOOL"]);
    let m = re.margin.as_deref().unwrap();
    assert!(
        m.contains("player HP") && m.contains("next-turn kill"),
        "{m}"
    );
}

/// After the first Strike (a12, the beetle at 14): Defend, Strike becomes
/// Defend, Defend.
#[test]
fn shrinker_beetle_after_the_first_strike() {
    let line = json!([["DEFEND_FOOL", null], ["STRIKE_FOOL", 0]]);
    let Some((re, st)) = rule_on(&board("a12 "), &line) else {
        eprintln!("skipped: no model file");
        return;
    };
    assert!(re.fired, "{re:?}");
    let cards = cards_of(&st, re.line.as_ref().unwrap());
    assert_eq!(cards, ["DEFEND_FOOL", "DEFEND_FOOL"]);
}

/// The whole advisor on a11: v36500's plan is the live line (Strike,
/// Defend, Strike, with the rule off); the rule turns a Strike into the
/// spare Defend, with its note.
#[test]
fn the_advice_on_the_shrinker_beetle() {
    let Some(a) = advise(&board("a11 ")) else {
        eprintln!("skipped: no model file");
        return;
    };
    let plan: Vec<&str> = a["plan"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["label"].as_str().unwrap_or(""))
        .collect();
    let strikes = plan.iter().filter(|l| l.starts_with("타격")).count();
    let defends = plan.iter().filter(|l| l.starts_with("수비")).count();
    assert_eq!((strikes, defends), (1, 2), "{plan:?} {a}");
    assert_eq!(plan.last(), Some(&"End turn"), "{plan:?}");
    assert_eq!(a["dominance"]["rule"], "next_turn_lethal", "{a}");
    assert!(a["note"]
        .as_str()
        .unwrap()
        .contains("next-turn kill either way: block instead (proven no worse)"));
    assert_eq!(a["dominance"]["swap"], json!({"out": "타격", "in": "수비"}));
    assert_eq!(a["best"]["label"], plan[0]);
}

/// Foolish Shot out of the draw pile (a Defend there instead): the sure
/// cards (Strike, Defend) cannot kill the beetle.
#[test]
fn no_fire_when_the_sure_hand_cannot_kill() {
    let mut b = board("a11 ");
    let defend = card_like(&b, "DEFEND_FOOL", "Skill");
    let strike = b["draw_pile"]["cards"][1].clone();
    set_pile(&mut b, "draw_pile", vec![defend, strike]);
    let Some((re, _)) = rule_on(&b, &live_line()) else {
        eprintln!("skipped: no model file");
        return;
    };
    assert!(!re.fired, "{re:?}");
    assert!(re.enemy_hp > 0, "{re:?}");
    let stop = re.stop.as_deref().unwrap();
    assert!(stop.contains("guaranteed cards"), "{stop}");
}

/// A Void in the discard pile the next turn reshuffles: it may be drawn
/// (`Cards/Void.cs`: energy lost on draw).
#[test]
fn no_fire_when_a_harmful_card_may_be_drawn() {
    let mut b = board("a11 ");
    let mut disc: Vec<Value> = b["discard_pile"]["cards"].as_array().unwrap().clone();
    disc.push(card_like(&b, "VOID", "Status"));
    set_pile(&mut b, "discard_pile", disc);
    let Some((re, _)) = rule_on(&b, &live_line()) else {
        eprintln!("skipped: no model file");
        return;
    };
    assert!(!re.fired, "{re:?}");
    let stop = re.stop.as_deref().unwrap();
    assert!(stop.contains("harmful (VOID)"), "{stop}");
}

/// No Foolish Shot, a Fire Potion on the belt: the next turn kills only by
/// drinking it.
#[test]
fn no_fire_when_the_kill_needs_a_potion() {
    let mut b = board("a11 ");
    let defend = card_like(&b, "DEFEND_FOOL", "Skill");
    let strike = b["draw_pile"]["cards"][1].clone();
    set_pile(&mut b, "draw_pile", vec![defend, strike]);
    b["potions"][0] = json!({"can_use": true, "empty": false, "id": "FIRE_POTION",
        "requires_target": true, "slot": 0, "target_type": "AnyEnemy", "usage": "CombatOnly"});
    let Some((re, _)) = rule_on(&b, &live_line()) else {
        eprintln!("skipped: no model file");
        return;
    };
    assert!(!re.fired, "{re:?}");
    let stop = re.stop.as_deref().unwrap();
    assert!(stop.contains("needs a potion"), "{stop}");
}

/// Pen Nib held: A's extra Strike and B's Foolish Shot move its run-long
/// counter.
#[test]
fn no_fire_when_a_run_long_counter_differs() {
    let mut b = board("a11 ");
    b["run_state"]["relics"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "PEN_NIB", "name": "PEN_NIB", "counter": 3, "vars": null}));
    let Some((re, _)) = rule_on(&b, &live_line()) else {
        eprintln!("skipped: no model file");
        return;
    };
    assert!(!re.fired, "{re:?}");
    let stop = re.stop.as_deref().unwrap();
    assert!(stop.contains("counter"), "{stop}");
}

/// The beetle with Rampart (`Powers/RampartPower.cs` acts at the player's
/// turn start).
#[test]
fn no_fire_when_the_enemy_reacts_at_the_turn_start() {
    let mut b = board("a11 ");
    b["enemies"][0]["powers"] = json!([{"amount": 5, "display_amount": 5,
        "id": "RAMPART_POWER", "name": "RAMPART", "vars": null}]);
    let Some((re, _)) = rule_on(&b, &live_line()) else {
        eprintln!("skipped: no model file");
        return;
    };
    assert!(!re.fired, "{re:?}");
    let stop = re.stop.as_deref().unwrap();
    assert!(stop.contains("reacts at the player's turn start"), "{stop}");
}
