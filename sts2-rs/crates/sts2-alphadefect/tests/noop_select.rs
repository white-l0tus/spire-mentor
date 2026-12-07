//! Fewest actions ([`sts2_alphadefect::rule_noop_select`] and rule 3's
//! tie-break, [`sts2_alphadefect::rule_veto`]): on fights rebuilt from a
//! live game's raw requests (tests/fixtures/noop_cases.jsonl, run
//! 18L1N6SQYNUB, 2026-11-28, AlphaDefect v36500). The model tests skip
//! without the model file.

use std::path::PathBuf;

use serde_json::{json, Value};
use sts2_advisor::instinct_advisor::{Context, ExternalBrain};
use sts2_alphadefect::backend::AlphaDefect;
use sts2_alphadefect::dominance::{Ctx, ModelCtx};
use sts2_alphadefect::replay::Taken;
use sts2_alphadefect::rule_noop_select::{check, Cfg};
use sts2_core::cards::CardId;
use sts2_core::run_manager::RunAction;

fn cases() -> Vec<Value> {
    include_str!("fixtures/noop_cases.jsonl")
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

/// The live advisor's model (the cases hold its picks).
fn model_path() -> Option<PathBuf> {
    let p = PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../sts2-pycli/data/alphadefect/fool_v36500.onnx"
    ));
    p.is_file().then_some(p)
}

/// A brain that saw the run's earlier floors, as the live one had.
fn brain(floor: i64) -> Option<AlphaDefect> {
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
    for n in h["notes"].as_array().unwrap() {
        if n["floor"].as_i64().unwrap_or(0) < floor {
            b.note_request(n, n["advice_for"].as_str().unwrap());
        }
    }
    Some(b)
}

fn advise(b: &AlphaDefect, state: &Value, advice_for: &str) -> Value {
    let names = sts2_advisor::display_names::Names::default();
    let ctx = Context {
        names: &names,
        cfg: None,
        mirror: None,
        session: None,
        sims: None,
    };
    let a = b
        .advise(state, advice_for, ctx, &mut Vec::new())
        .unwrap_or_else(|e| panic!("the model declined: {e:?}"));
    eprintln!(
        "{} | {} | {}",
        a["best"]["label"],
        a["note"],
        serde_json::to_string(&a["plan"]).unwrap()
    );
    a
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

/// The fight's combat board and its select, answered in turn.
fn fight_then_select(fight: &str, select: &str) -> Option<(Value, Value)> {
    let f = board(fight);
    let b = brain(f["floor"].as_i64().unwrap())?;
    let a = advise(&b, &f, "combat_action");
    let s = advise(&b, &board(select), "card_select");
    Some((a, s))
}

/// The user's case: Neow's Fury at 1 energy returns Wah Hammer and Foolish
/// Shot, neither playable before the turn ends. Select none, in the plan's
/// `choose` step and on the select itself.
#[test]
fn neows_fury_returning_unplayable_cards_selects_none() {
    let Some((fight, select)) = fight_then_select("a83 ", "a84 ") else {
        eprintln!("skipped: no model file");
        return;
    };
    let plan = fight["plan"].as_array().unwrap();
    let choose = plan.last().unwrap();
    assert_eq!(choose["action"], "choose", "{plan:?}");
    assert_eq!(choose["cards"], json!([]), "{plan:?}");
    assert_eq!(choose["label"], "select none");
    assert_eq!(fight["dominance"]["rule"], "noop_select");
    assert_eq!(select["best"]["action"], "skip", "{select}");
    assert_eq!(select["dominance"]["rule"], "noop_select");
    assert_eq!(select["dominance"]["kept"], json!([]));
    assert!(select["note"]
        .as_str()
        .unwrap()
        .ends_with("select none (picking changes nothing)"));
    let skip = select["options"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["action"] == "skip")
        .expect("the skip row");
    assert_eq!(skip["is_best"], true);
}

/// Neow's Fury returns a Strike the turn plays: the pick stands.
#[test]
fn a_returned_card_the_turn_plays_is_kept() {
    let Some((_, select)) = fight_then_select("a7 ", "a8 ") else {
        eprintln!("skipped: no model file");
        return;
    };
    assert_eq!(select["best"]["action"], "choose", "{select}");
    assert_eq!(select["best"]["label"], "타격");
    assert!(select["dominance"].is_null(), "{select}");
    let rec = &select["rules"]["noop_select"];
    assert!(rec["keep"].is_null(), "{rec}");
    assert_eq!(rec["tried"].as_array().unwrap().len(), 1, "{rec}");
}

/// Two picks, one played (Foolish Shot) and one not (Whistling Arrows):
/// only the one played is picked.
#[test]
fn of_two_picks_only_the_one_that_matters_is_kept() {
    let Some((fight, select)) = fight_then_select("a38 ", "a39 ") else {
        eprintln!("skipped: no model file");
        return;
    };
    assert_eq!(
        fight["dominance"]["kept"],
        json!(["얼빠진 사격"]),
        "{fight}"
    );
    assert_eq!(labels(&fight).last().unwrap(), "Choose 얼빠진 사격");
    assert_eq!(
        select["dominance"]["kept"],
        json!(["얼빠진 사격"]),
        "{select}"
    );
    assert_eq!(select["dominance"]["dropped"], json!(["휘파람 화살"]));
    assert_eq!(select["best"]["label"], "얼빠진 사격");
}

/// The floor 8 fight before Neow's Fury, rebuilt: the check on a start
/// whose returned Wah Hammer is changed by `edit`. The picks kept.
fn wah_hammer_variant(edit: impl Fn(&mut sts2_core::cards::Card)) -> Option<Option<Vec<CardId>>> {
    let f = board("a83 ");
    let b = brain(8)?;
    let _scope = sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0);
    let cfg = sts2_advisor::search::RecommendConfig::default();
    let (fight, _, _) =
        sts2_advisor::instinct_combat::combat_fight_remapped(&f, &cfg, None).expect("fight");
    let mut log = Vec::new();
    let (pick, _) = b.read_fight_state(&f, fight, &mut log).expect("a read");
    let (rm, host) = b.last_fight().expect("the fight");
    let model = b.model(&mut log).expect("the model");
    let mut start = rm.combat.clone().unwrap();
    let a = host.actions()[pick.best];
    let RunAction::PlayCard { hand_idx, target } = a else {
        panic!("the model plays {a:?}");
    };
    let nf = start.player.hand[hand_idx];
    assert_eq!(
        sts2_core::card_by_uid(&start.cards, nf).unwrap().card_id,
        CardId::NeowsFury
    );
    let in_discard = |st: &sts2_core::CombatState, id: CardId| {
        st.player
            .discard
            .iter()
            .copied()
            .find(|&u| sts2_core::card_by_uid(&st.cards, u).unwrap().card_id == id)
            .unwrap()
    };
    let wah = in_discard(&start, CardId::WahHammer);
    let shot = in_discard(&start, CardId::FoolishShot);
    edit(sts2_core::card_by_uid_mut(&mut start.cards, wah).unwrap());
    let opener = Taken::Play {
        uid: nf,
        target: target.map(|t| u8::try_from(t).unwrap()),
    };
    let ctx = Ctx {
        start: &start,
        model: Some(ModelCtx {
            model: &model,
            host: &host,
            rm: &rm,
        }),
    };
    let unit = [opener, Taken::Pick(Some(wah)), Taken::Pick(Some(shot))];
    let out = check(&ctx, &[], &unit, &Cfg::default());
    eprintln!("{out:?}");
    Some(out.keep.map(|k| {
        k.iter()
            .map(|&u| sts2_core::card_by_uid(&start.cards, u).unwrap().card_id)
            .collect()
    }))
}

/// The same board as the user's case, Wah Hammer as it is: none kept.
#[test]
fn the_check_drops_both_unplayable_picks() {
    let Some(keep) = wah_hammer_variant(|_| {}) else {
        eprintln!("skipped: no model file");
        return;
    };
    assert_eq!(keep, Some(vec![]));
}

/// A returned Retain card stays in hand for the next turn: it is kept (the
/// other pick still changes nothing).
#[test]
fn a_returned_retain_card_is_kept() {
    let Some(keep) = wah_hammer_variant(|c| {
        c.keyword_override = Some(sts2_core::cards::KeywordOverride::RETAIN);
    }) else {
        eprintln!("skipped: no model file");
        return;
    };
    assert_eq!(keep, Some(vec![CardId::WahHammer]));
}

/// A returned Ethereal card exhausts at the end of the turn. The comparator
/// folds an Ethereal card's discard against its exhaust (equal), so the
/// rule takes no tie for it: it is kept unless leaving it is strictly
/// better.
#[test]
fn a_returned_ethereal_card_takes_strict_dominance() {
    let Some(keep) = wah_hammer_variant(|c| {
        c.set_combat_var(sts2_core::cards::VarKey::EtherealThisCombat, 1);
    }) else {
        eprintln!("skipped: no model file");
        return;
    };
    assert_eq!(keep, Some(vec![CardId::WahHammer]));
}

/// The user's second case: Uproot, the last card at 0 energy, on a Mawler
/// with no arrow in it. Playing it changes nothing: End turn.
#[test]
fn uproot_on_an_enemy_with_no_arrow_ends_the_turn() {
    let f = board("a105 ");
    let Some(b) = brain(9) else {
        eprintln!("skipped: no model file");
        return;
    };
    let a = advise(&b, &f, "combat_action");
    assert_eq!(a["best"]["action"], "end_turn", "{a}");
    assert_eq!(a["dominance"]["rule"], "veto");
    assert_eq!(a["dominance"]["equal"], json!([true]));
    assert!(a["note"]
        .as_str()
        .unwrap()
        .ends_with("skip: 뽑아내기 → 장수아귀 (no effect)"));
}

/// The plan that ends with that Uproot is shown without it.
#[test]
fn the_plan_drops_a_step_that_changes_nothing() {
    let f = board("a102 ");
    let Some(b) = brain(9) else {
        eprintln!("skipped: no model file");
        return;
    };
    let a = advise(&b, &f, "combat_action");
    assert_eq!(a["best"]["label"], "수비", "{a}");
    assert_eq!(
        labels(&a),
        ["수비", "와 망치 → 장수아귀", "타격 → 장수아귀", "End turn"]
    );
    assert_eq!(a["dominance"]["rule"], "fewest_steps");
    assert_eq!(a["dominance"]["dropped"], json!(["뽑아내기 → 장수아귀"]));
}

/// Uproot on the Mawler with an arrow stuck in it retrieves the arrow and
/// applies Vulnerable: kept.
#[test]
fn uproot_on_an_impaled_enemy_is_kept() {
    let mut f = board("a105 ");
    f["alphadefect"]["arrows"] = json!({
        "slots": [{"destroy_after_impaled": false, "status": "Away"}],
        "impaled": [{"enemy": 0, "arrows": [0], "hit_counter": 3}],
    });
    let Some(b) = brain(9) else {
        eprintln!("skipped: no model file");
        return;
    };
    let a = advise(&b, &f, "combat_action");
    assert_eq!(a["best"]["label"], "뽑아내기 → 장수아귀", "{a}");
    assert!(a["dominance"].is_null(), "{a}");
}

/// The a105 board with `relic` held (its counter at `counter`).
fn uproot_with(relic: &str, counter: i64) -> Option<Value> {
    let mut f = board("a105 ");
    f["run_state"]["relics"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": relic, "counter": counter, "is_melted": false,
                     "is_wax": false, "stack_count": 1}));
    let b = brain(9)?;
    Some(advise(&b, &f, "combat_action"))
}

/// A Skill played moves Letter Opener's counter (skills this turn) and
/// Tuning Fork's (skills, kept for the run): not equal, the play stands.
#[test]
fn uproot_is_kept_when_a_relic_counts_it() {
    for (relic, n) in [("LETTER_OPENER", 1), ("TUNING_FORK", 3)] {
        let Some(a) = uproot_with(relic, n) else {
            eprintln!("skipped: no model file");
            return;
        };
        assert_eq!(a["best"]["label"], "뽑아내기 → 장수아귀", "{relic}: {a}");
        let veto = &a["rules"]["veto"];
        eprintln!("{relic}: {veto}");
        assert!(veto["pick"].is_null(), "{relic}: {veto}");
        assert_eq!(
            veto["checked"][0]["screen"]["not_dominant"], "differs: relics",
            "{relic}: {veto}"
        );
    }
}

/// Pen Nib counts Attacks; Uproot is a Skill: its counter does not move,
/// and Uproot still changes nothing.
#[test]
fn uproot_is_skipped_when_the_relic_does_not_count_it() {
    let Some(a) = uproot_with("PEN_NIB", 3) else {
        eprintln!("skipped: no model file");
        return;
    };
    assert_eq!(a["best"]["action"], "end_turn", "{a}");
}
