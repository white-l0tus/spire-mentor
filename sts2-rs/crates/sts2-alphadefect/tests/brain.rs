//! The brain's contract: what it plays, and the model on a host frame.
//! The model tests skip without the model file.

use std::path::PathBuf;

use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::json;
use sts2_advisor::instinct_advisor::{ExternalBrain, InstinctAdvisor};
use sts2_alphadefect::backend::AlphaDefect;
use sts2_alphadefect::model::Model;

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

#[test]
fn it_plays_the_fool_on_v0_114_only() {
    let b = AlphaDefect::new(PathBuf::from("/nonexistent.onnx"));
    let fool = json!({"run_state": {"character": "FOOL"}, "game_version": "v0.114.0"});
    assert!(b.plays(&fool));
    assert!(!b.plays(&json!({"run_state": {"character": "FOOL"}, "game_version": "v0.113.0"})));
    assert!(!b.plays(&json!({"run_state": {"character": "IRONCLAD"}, "game_version": "v0.114.0"})));
    // No model: no capability row, and Instinct says why.
    assert!(b.capabilities(&mut Vec::new()).is_empty());
    let adv = InstinctAdvisor::new(PathBuf::from("/nonexistent.e2ew"))
        .with_external(std::sync::Arc::new(b));
    let caps = adv.capabilities(&mut Vec::new());
    assert_eq!(caps, json!([]));
}

#[test]
fn the_model_reads_a_host_frame() {
    let Some(path) = model_path() else {
        eprintln!("skipped: no model file");
        return;
    };
    let _scope = sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0);
    let model = Model::load(&path).expect("model loads");
    let (mut host, mut rm) = Host::new_run(&RunConfig {
        seed: "LS02560".into(),
        ascension: 10,
        ..RunConfig::default()
    })
    .expect("run");
    let f = host.observe(&mut rm, false).expect("frame");
    let out = model.eval(&f.frame).expect("eval");
    assert_eq!(out.logits.len(), f.choices.len());
    assert_eq!(out.fh.len(), f.choices.len());
    let p: f64 = out.probs().iter().sum();
    assert!((p - 1.0).abs() < 1e-6, "{p}");
    assert!(
        out.value.is_finite() && out.value > -1.0 && out.value < 10.0,
        "{}",
        out.value
    );
    // The brain advertises its build once the model loads.
    let b = AlphaDefect::new(path);
    assert_eq!(
        b.capabilities(&mut Vec::new()),
        vec![json!({"character": "Fool", "game_version": "v0.114.0"})]
    );
}

#[test]
fn the_mods_block_parses() {
    use sts2_alphadefect::overrides::Block;
    assert!(Block::of(&json!({"seed": "X"})).is_none());
    let b = Block::of(&json!({"alphadefect": {
        "v": 1,
        "combat_stats": {"0": {"1": 3, "7": 12.0, "99": 1}, "4": {"5": 1}},
        "header": {"24": 1, "25": 1},
        "run": {"potion_odds": 0.3, "card_shop_removals_used": 2,
                "unknown_odds": {"monster": 0.2, "shop": 0.06}},
    }}))
    .expect("block");
    let mut cs = b.combat_stats.clone();
    cs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(
        cs,
        vec![(0, 1, 3.0), (0, 7, 12.0), (4, 5, 1.0)],
        "an out-of-range feature is dropped"
    );
    assert_eq!(b.header, vec![(24, 1), (25, 1)]);
    assert_eq!(b.potion_odds, Some(0.3));
    assert_eq!(b.removals_used, Some(2));
    assert_eq!(b.unknown_odds.len(), 2);
}

/// Pael's Legion's pet comes back from the board's `pets` (the wire's fight
/// has no such creature), once, alive as the board shows it.
#[test]
fn the_legion_pet_comes_back_from_the_board() {
    use sts2_core::MonsterKind;
    let mut fight = sts2_core::CombatState::default();
    let state = json!({"pets": [{"id": "PAELS_LEGION", "is_alive": true, "hp": 9999,
                                  "max_hp": 9999, "block": 6}]});
    sts2_alphadefect::backend::restore_pets(&mut fight, &state);
    sts2_alphadefect::backend::restore_pets(&mut fight, &state);
    let pets: Vec<_> = fight
        .creatures
        .iter()
        .filter(|c| c.species == Some(MonsterKind::PaelsLegion))
        .collect();
    assert_eq!(pets.len(), 1, "once");
    assert_eq!((pets[0].current_hp, pets[0].block), (9999, 6));
    assert!(fight.enemy_uids.is_empty(), "an ally, not an enemy");
    let mut other = sts2_core::CombatState::default();
    sts2_alphadefect::backend::restore_pets(&mut other, &json!({"pets": [{"id": "OSTY"}]}));
    assert!(other.creatures.is_empty(), "only the Legion");
}

/// The reward set behind an open card reward rides the block, and lands on
/// the rebuilt run's screen at the set's positions.
#[test]
fn the_reward_set_behind_a_card_reward_lands_on_the_rebuild() {
    use sts2_alphadefect::overrides::Block;
    let _scope = sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0);
    let b = Block::of(&json!({"alphadefect": {"v": 1, "rewards": {
        "card_slots": [1, 3],
        "pending": [
            {"slot": 0, "kind": "potion", "id": "FIRE_POTION"},
            {"slot": 3, "kind": "card", "cards": [{"id": "KI_WHIP", "upgrade_level": 1}]},
            {"slot": 4, "kind": "relic", "id": "ANCHOR", "is_wax": true},
            {"slot": 5, "kind": "mystery"},
        ],
    }}}))
    .expect("block");
    let (slots, pending) = b.rewards.clone().expect("rewards");
    assert_eq!(slots, [1, 3]);
    assert_eq!(pending.len(), 4);
    let (mut host, mut rm) = Host::new_run(&RunConfig {
        seed: "LS02560".into(),
        ascension: 10,
        ..RunConfig::default()
    })
    .expect("run");
    // Not on a card pick: the screen is left alone.
    b.apply_run(&mut rm, host.obs_state_mut());
    assert!(rm.reward_screen().is_none());
    rm.debug_open_card_offer(&[], true, false, None);
    b.apply_run(&mut rm, host.obs_state_mut());
    let screen = rm.reward_screen().expect("the set's rewards");
    let idx: Vec<usize> = screen.iter().map(|e| e.index).collect();
    assert_eq!(idx, [0, 3, 4], "an unknown kind is dropped");
    match &screen[1].reward {
        sts2_core::runstate::ScreenReward::Card(cr) => assert_eq!(cr.upgraded, [true]),
        other => panic!("{other:?}"),
    }
    assert_eq!(host.obs_state().card_reward_indices(), [1, 3]);
}

/// This turn's melodies ride the block onto the rebuilt fight (live log,
/// floor 33: Ki Hop and Wah Cho played, so Coda and Cho Limbs cost 0 and
/// stay playable at 0 energy; the rebuild priced them at 6 and 2).
#[test]
fn the_turns_melodies_price_coda_and_cho_limbs() {
    let _scope = sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0);
    // As the mod shows them: the game's discounted cost over the base.
    let card = |id: &str, base: i64, ty: &str| {
        json!({"id": id, "name": id, "cost": 0, "effective_cost": 0, "base_cost": base, "type": ty,
               "upgrade_level": 0, "pile": "Hand", "target_type": "AnyEnemy"})
    };
    let board = json!({
        "type": "combat_action", "game_version": "v0.114.0",
        "player": {"hp": 50, "max_hp": 80, "block": 0, "energy": 0, "max_energy": 3, "powers": [],
                   "cards_played_this_turn": [2, 0, 0, 0, 0]},
        "hand": [card("CODA", 6, "Attack"), card("CHO_LIMBS", 2, "Skill")],
        "draw_pile": {"cards": []}, "discard_pile": {"cards": []}, "exhaust_pile": {"cards": []},
        "enemies": [{"id": "NIBBIT", "name": "Nibbit", "hp": 40, "max_hp": 43, "block": 0,
                     "is_alive": true, "powers": [], "next_move_id": "BUTT_MOVE",
                     "intents": [{"intent_type": "Attack", "damage": 12, "hits": 1}]}],
        "potions": [], "round": 3, "act": 3, "floor": 33, "room_type": "Monster",
        "run_state": {"character": "FOOL", "ascension": 10, "hp": 50, "max_hp": 80, "gold": 0,
                      "relics": [], "potions": [], "master_deck": []},
        "alphadefect": {"v": 1, "combat_stats": {
            "0": {"1": 2}, "4": {"7": 1, "8": 1, "9": 1, "10": 3, "11": 2}}},
    });
    let (wire, _) =
        sts2_advisor::board::combat_wire(&board, Some("Fool"), 10, 0, 0).expect("the board's wire");
    let mut fight = sts2_advisor::combat_mirror::build_state(&wire)
        .expect("the fight")
        .state;
    let plays = |f: &sts2_core::CombatState| {
        sts2_core::legal_actions(f)
            .iter()
            .filter(|a| matches!(a, sts2_core::Action::PlayCard { .. }))
            .count()
    };
    assert_eq!(
        plays(&fight),
        0,
        "the rebuild alone prices both at their base cost"
    );
    sts2_alphadefect::turn_history::seed(&mut fight, &board);
    assert_eq!(sts2_core::fool::melodies_this_turn(&fight), 3);
    assert!(plays(&fight) >= 2, "Coda (at its target) and Cho Limbs");
}

/// The brain's whole answer to a recorded out-of-fight screen.
fn advise_screen(path: PathBuf, state: &serde_json::Value, advice_for: &str) -> serde_json::Value {
    use sts2_advisor::instinct_advisor::Context;
    sts2_advisor::serve::install_engine();
    // The rules on the model's own line: no AD search after them.
    std::env::set_var("STS2_AD_SEARCH", "off");
    let brain = AlphaDefect::new(path).with_lookahead(false);
    let names = sts2_advisor::display_names::Names::default();
    let ctx = Context {
        names: &names,
        cfg: None,
        mirror: None,
        session: None,
        sims: None,
    };
    brain
        .advise(state, advice_for, ctx, &mut Vec::new())
        .unwrap_or_else(|e| panic!("the model declined: {e:?}"))
}

/// The answer's choose rows: (screen index, probability).
fn choose_rows(advice: &serde_json::Value) -> Vec<(i64, f64)> {
    advice["options"]
        .as_array()
        .expect("options")
        .iter()
        .filter(|o| o["action"] == "choose")
        .map(|o| (o["index"].as_i64().unwrap(), o["prob"].as_f64().unwrap()))
        .collect()
}

/// Brain Leech's Share Knowledge grid (live request a25, 2026-11-28): five
/// generated cards, pick one, no skip. The rebuild opens the screen's own
/// cards as the engine's choose-a-card offer, which the AlphaDefect host
/// shows as a CardSelect (as the reference host's `FromSimpleGridForRewards`
/// select): the brain read that as another screen and gave no advice.
#[test]
fn brain_leechs_share_knowledge_grid_is_answered() {
    let Some(path) = model_path() else {
        eprintln!("skipped: no model file");
        return;
    };
    let state: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/brain_leech_select.json")).expect("fixture");
    assert_eq!(state["request_id"], "a25");
    let advice = advise_screen(path, &state, "card_select");
    assert_eq!(advice["brain"], "instinct", "{advice}");
    let rows = choose_rows(&advice);
    let mut idx: Vec<i64> = rows.iter().map(|r| r.0).collect();
    idx.sort_unstable();
    assert_eq!(idx, [0, 1, 2, 3, 4], "one row per offered card, no skip");
    let p: f64 = rows.iter().map(|r| r.1).sum();
    assert!((p - 1.0).abs() < 1e-3, "{p}");
    assert_eq!(advice["best"]["action"], "choose");
}

/// Hefty Tablet's and Lead Paperweight's offer out of a fight (C#
/// `FromChooseACardScreen`, canSkip): a `card_reward` with
/// `surface: "choose_a_card"` and no fight. The same choose screen in the
/// rebuild, with its skip.
#[test]
fn a_relics_choose_a_card_offer_is_answered() {
    let Some(path) = model_path() else {
        eprintln!("skipped: no model file");
        return;
    };
    let mut state: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/brain_leech_select.json")).expect("fixture");
    let obj = state.as_object_mut().unwrap();
    for k in [
        "prompt_key",
        "source",
        "screen",
        "min_count",
        "max_count",
        "min_select",
        "max_select",
        "selected_count",
        "cancelable",
    ] {
        obj.remove(k);
    }
    obj.insert("advice_for".into(), json!("card_reward"));
    obj.insert("type".into(), json!("card_reward"));
    obj.insert("surface".into(), json!("choose_a_card"));
    obj.insert("can_skip".into(), json!(true));
    obj.insert("combat".into(), serde_json::Value::Null);
    let cards = obj["cards"].as_array_mut().unwrap();
    cards.truncate(3);
    let advice = advise_screen(path, &state, "card_reward");
    assert_eq!(advice["brain"], "instinct", "{advice}");
    let rows = choose_rows(&advice);
    assert_eq!(rows.len(), 3, "{advice}");
    let skip = advice["options"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|o| o["action"] == "skip")
        .count();
    assert_eq!(skip, 1, "the screen's skip: {advice}");
}
