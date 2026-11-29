//! The draw-first rule's replication check (`draw_first::check`) on fights
//! rebuilt from a live game's boards (tests/fixtures/draw_first_cases.jsonl:
//! the mod's boards of a Fool A10 run, 2026-11-28, with the model's line on
//! each), and on the same boards edited to hit the rule's edge cases. No
//! model: the check is engine stepping only.

use serde_json::{json, Value};
use sts2_alphadefect::draw_first::{check, Line, Taken};
use sts2_core::cards::CardId;
use sts2_core::CombatState;

fn cases() -> Vec<Value> {
    include_str!("fixtures/draw_first_cases.jsonl")
        .lines()
        .map(|l| serde_json::from_str(l).expect("a case"))
        .collect()
}

fn case(prefix: &str) -> Value {
    cases()
        .into_iter()
        .find(|c| c["case"].as_str().unwrap().starts_with(prefix))
        .expect("the case")
}

/// The fight the advisor rebuilds from `board` (as `AlphaDefect::combat`).
fn fight(board: &Value) -> CombatState {
    let _scope = sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0);
    sts2_advisor::serve::install_engine();
    // The rules on the model's own line: no AD search after them.
    std::env::set_var("STS2_AD_SEARCH", "off");
    let cfg = sts2_advisor::search::RecommendConfig::default();
    let (mut f, _, _) =
        sts2_advisor::instinct_combat::combat_fight_remapped(board, &cfg, None).expect("fight");
    sts2_alphadefect::backend::restore_pets(&mut f, board);
    sts2_alphadefect::turn_history::seed(&mut f, board);
    f
}

fn id(name: &str) -> CardId {
    sts2_content::names::card_id_from_str(name).expect("a card id")
}

/// The first hand card of `name` not taken yet, played at `target`.
fn play(st: &CombatState, name: &str, target: Option<u8>, taken: &[Taken]) -> Taken {
    let want = id(name);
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
        .unwrap_or_else(|| panic!("{name} in hand"));
    Taken::Play { uid, target }
}

fn line_of(st: &CombatState, moves: &Value) -> Line {
    let mut taken = Vec::new();
    for m in moves.as_array().unwrap() {
        let target = m[1].as_u64().map(|t| u8::try_from(t).unwrap());
        let t = play(st, m[0].as_str().unwrap(), target, &taken);
        taken.push(t);
    }
    Line::from_moves(st, &taken).expect("the model's line replays")
}

#[test]
fn the_live_cases_reorder_as_the_rule_says() {
    for c in cases() {
        let st = fight(&c["board"]);
        let line = line_of(&st, &c["moves"]);
        let v = check(&st, &line).unwrap_or_else(|| panic!("{}: no draw unit", c["case"]));
        assert_eq!(
            v.moved_by as u64,
            c["moved_by"].as_u64().unwrap(),
            "{}: {v:?}",
            c["case"]
        );
        // A reorder holds for every card the draw can bring, and it is fast.
        if v.moved_by > 0 {
            assert!(v.stop.is_none() && v.outcomes > 0, "{v:?}");
        }
        assert!(v.ms < 50.0, "{}: {v:?}", c["case"]);
    }
}

#[test]
fn stretch_on_a_block_card_fails_replication() {
    // Cho Limbs gains block: Deep Stretch first puts its Stretch on it.
    let c = case("06:33:24");
    let st = fight(&c["board"]);
    let v = check(&st, &line_of(&st, &c["moves"])).unwrap();
    assert_eq!(v.moved_by, 0);
    assert!(
        v.stop.as_deref().unwrap().starts_with("different end"),
        "{v:?}"
    );
}

#[test]
fn a_draw_that_needs_the_line_before_it_fails_replication() {
    // Ki Hop draws only off an impaled target, and Divine Shot impales it:
    // first, it draws nothing, and the hand differs.
    let c = case("07:22:30");
    let st = fight(&c["board"]);
    let line = line_of(&st, &c["moves"]);
    assert!(line.units[2].drew > 0, "Ki Hop draws after Divine Shot");
    let v = check(&st, &line).unwrap();
    assert_eq!(v.moved_by, 0);
    assert_eq!(v.stop.as_deref(), Some("different end: hand"), "{v:?}");
}

/// `board` with its hand, draw pile, discard pile and energy replaced.
fn edited(c: &Value, hand: &[&str], draw: &[&str], discard: &[&str], energy: i64) -> Value {
    let mut b = c["board"].clone();
    let template = b["hand"][0].clone();
    let card = |name: &str, pile: &str| {
        let mut x = template.clone();
        let o = x.as_object_mut().unwrap();
        o.retain(|k, _| ["id", "pile", "upgrade_level"].contains(&k.as_str()));
        // `NAME+`: upgraded.
        let up = name.ends_with('+');
        o.insert("id".into(), json!(name.trim_end_matches('+')));
        o.insert("pile".into(), json!(pile));
        o.insert("upgrade_level".into(), json!(i32::from(up)));
        x
    };
    b["hand"] = hand.iter().map(|n| card(n, "Hand")).collect();
    let pile = |names: &[&str], p: &str| {
        let cards: Vec<Value> = names.iter().map(|n| card(n, p)).collect();
        json!({"type": p, "count": cards.len(), "cards": cards})
    };
    b["draw_pile"] = pile(draw, "Draw");
    b["discard_pile"] = pile(discard, "Discard");
    b["player"]["energy"] = json!(energy);
    b
}

#[test]
fn a_plain_swap_holds_for_every_drawn_card() {
    // Strike then Deep Stretch, five kinds in the pile: one outcome each.
    let c = case("06:32:39");
    let b = edited(
        &c,
        &["STRIKE_FOOL", "DEEP_STRETCH"],
        &[
            "STRIKE_FOOL",
            "DEFEND_FOOL",
            "WAH_TOUCH",
            "CHO_LIMBS",
            "KI_HOP",
            "STRIKE_FOOL",
        ],
        &[],
        3,
    );
    let st = fight(&b);
    let line = line_of(&st, &json!([["STRIKE_FOOL", 3], ["DEEP_STRETCH", null]]));
    let v = check(&st, &line).unwrap();
    assert_eq!((v.moved_by, v.stop.as_deref()), (1, None), "{v:?}");
    // Ordered draws by identity: 5 kinds, two Strikes (a pair of one kind
    // only for Strike).
    let expect = match line.units[1].drew {
        1 => 5,
        2 => 5 * 5 - 4,
        n => panic!("Deep Stretch drew {n}"),
    };
    assert_eq!(v.outcomes, expect, "{v:?}");
}

#[test]
fn an_on_draw_energy_loss_makes_the_rest_unplayable() {
    // Void drains an energy when drawn: Deep Stretch first leaves too little
    // for Strike.
    let c = case("06:32:39");
    let b = edited(
        &c,
        &["STRIKE_FOOL", "DEEP_STRETCH"],
        &["VOID", "VOID", "VOID"],
        &[],
        2,
    );
    let st = fight(&b);
    let line = line_of(&st, &json!([["STRIKE_FOOL", 3], ["DEEP_STRETCH", null]]));
    let v = check(&st, &line).unwrap();
    assert_eq!(v.moved_by, 0, "{v:?}");
    assert!(
        v.stop.as_deref().unwrap().starts_with("not executable"),
        "{v:?}"
    );
}

#[test]
fn the_hand_cap_fails_replication() {
    // Ten cards in hand and Battle Trance (draw 3): played after Strike it
    // keeps two (8 + 2 = 10), played first only one (9 + 1).
    let c = case("06:32:39");
    let mut hand = vec!["STRIKE_FOOL"; 9];
    hand.push("BATTLE_TRANCE");
    let b = edited(&c, &hand, &["DEFEND_FOOL"; 6], &[], 3);
    let st = fight(&b);
    let line = line_of(&st, &json!([["STRIKE_FOOL", 3], ["BATTLE_TRANCE", null]]));
    assert_eq!(line.units[1].drew, 2);
    let v = check(&st, &line).unwrap();
    assert_eq!(v.moved_by, 0, "{v:?}");
    assert!(
        v.stop.as_deref().unwrap().starts_with("different end"),
        "{v:?}"
    );
}

#[test]
fn a_reshuffling_draw_is_not_proven() {
    let c = case("06:32:39");
    let b = edited(
        &c,
        &["STRIKE_FOOL", "DEEP_STRETCH"],
        &[],
        &["DEFEND_FOOL", "WAH_TOUCH"],
        3,
    );
    let st = fight(&b);
    let line = line_of(&st, &json!([["STRIKE_FOOL", 3], ["DEEP_STRETCH", null]]));
    assert!(line.units[1].drew > 0);
    let v = check(&st, &line).unwrap();
    assert_eq!(v.moved_by, 0, "{v:?}");
    assert_eq!(v.stop.as_deref(), Some("the draw would reshuffle"), "{v:?}");
}

#[test]
fn no_draw_unit_no_check() {
    let c = case("06:32:39");
    let st = fight(&c["board"]);
    // Deep Stretch first already, or no draw at all.
    assert!(check(&st, &line_of(&st, &json!([["DEEP_STRETCH", null]]))).is_none());
    assert!(check(
        &st,
        &line_of(&st, &json!([["STRIKE_FOOL", 3], ["DEFEND_FOOL", null]]))
    )
    .is_none());
}
