//! Rules 1 (lethal) and 2 (reorder / retarget) on the brain's whole
//! advice, from live requests (tests/fixtures/rules_cases.jsonl: the raw
//! requests of the 2026-11-28 Fool A10 run BGBZ2MRDZT7Q, alphadefect block
//! and all; the earlier run C43CVSEGQHJA's boards rebuilt from its log,
//! without arrows). The model tests skip without the model file.

use std::path::PathBuf;

use serde_json::{json, Value};
use sts2_advisor::display_names::Names;
use sts2_advisor::instinct_advisor::{Context, ExternalBrain};
use sts2_advisor::search::RecommendConfig;
use sts2_alphadefect::backend::AlphaDefect;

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

fn cases() -> Vec<Value> {
    include_str!("fixtures/rules_cases.jsonl")
        .lines()
        .map(|l| serde_json::from_str(l).expect("a case"))
        .collect()
}

/// The brain's advice on `request`, the rules' budget `budget_ms`.
fn advise(path: &std::path::Path, request: &Value, budget_ms: f64) -> Value {
    // Every rule, as the live advisor ran them before reorder + swap became
    // its default (`backend::live_rules_cfg`).
    std::env::set_var("STS2_RULES", "all");
    std::env::set_var("STS2_RULES_BUDGET_MS", budget_ms.to_string());
    let _scope = sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0);
    sts2_advisor::serve::install_engine();
    // The rules on the model's own line: no AD search after them.
    std::env::set_var("STS2_AD_SEARCH", "off");
    sts2_core::event_log::arm_new_combats(true);
    let brain = AlphaDefect::new(path.to_path_buf());
    let names = Names::default();
    let cfg = RecommendConfig::default();
    let ctx = Context {
        names: &names,
        cfg: Some(&cfg),
        mirror: None,
        session: None,
        sims: None,
    };
    let mut log = Vec::new();
    brain
        .advise(request, "combat_action", ctx, &mut log)
        .expect("advice")
}

/// The rule that changed the move (the fewest-actions pass on the plan,
/// `fewest_steps`, leaves `best` as it is: none for these cases).
fn rule_of(a: &Value) -> &str {
    match a["dominance"]["rule"].as_str() {
        None | Some("fewest_steps") => "none",
        Some(r) => r,
    }
}

fn show(name: &str, a: &Value) {
    let plan: Vec<&str> = a["plan"]
        .as_array()
        .map(|p| p.iter().filter_map(|s| s["label"].as_str()).collect())
        .unwrap_or_default();
    eprintln!(
        "{name}\n  rule {} best {} plan {plan:?}\n  rules {}\n  timing {}\n  note {}",
        rule_of(a),
        a["best"]["label"],
        a["rules"],
        a["timing_ms"],
        a["note"]
    );
}

/// The cases as the rules answer them with time to spare (the live
/// budget's timings are the next test's).
#[test]
fn the_live_cases_fire_as_expected() {
    let Some(path) = model_path() else {
        eprintln!("skipped: no model file");
        return;
    };
    let mut wrong = Vec::new();
    for c in cases() {
        let name = c["case"].as_str().unwrap();
        let a = advise(&path, &c["request"], 20_000.0);
        show(name, &a);
        let want = c["expect"].as_str().unwrap();
        let got = rule_of(&a);
        if want != "any" && want != got {
            wrong.push(format!("{name}: {got}, expected {want}"));
        }
        if got != "none" {
            // The crown is on the plan's first step; the probabilities are
            // the model's.
            let first = &a["plan"][0];
            assert_eq!(a["best"]["label"], first["label"], "{name}");
            let best: Vec<&Value> = a["options"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|o| o["is_best"] == json!(true))
                .collect();
            assert_eq!(best.len(), 1, "{name}");
        }
        if got == "lethal" {
            assert!(
                a["note"]
                    .as_str()
                    .unwrap()
                    .contains("lethal: ends the fight this turn"),
                "{name}"
            );
        }
        if got == "reorder" {
            let note = if a["dominance"]["swap"].is_null() {
                "order improved (proven no worse)"
            } else {
                "card swapped (proven no worse)"
            };
            assert!(a["note"].as_str().unwrap().contains(note), "{name}");
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The live budget: what fires inside 300 ms, and how long the rules take.
#[test]
fn the_live_budget_holds() {
    let Some(path) = model_path() else {
        eprintln!("skipped: no model file");
        return;
    };
    let mut ms = Vec::new();
    for c in cases() {
        let name = c["case"].as_str().unwrap();
        let a = advise(&path, &c["request"], 300.0);
        let t = a["timing_ms"]["rules"].as_f64().unwrap_or(0.0);
        eprintln!(
            "LIVE {name}: rule {} rules {t:.1} ms {}",
            rule_of(&a),
            a["rules"]
        );
        ms.push(t);
    }
    ms.sort_by(f64::total_cmp);
    let p = |q: f64| ms[((ms.len() - 1) as f64 * q).round() as usize];
    eprintln!(
        "rules: median {:.1} ms, p90 {:.1} ms, max {:.1} ms over {}",
        p(0.5),
        p(0.9),
        p(1.0),
        ms.len()
    );
    // The budget, and one check's overrun past it.
    assert!(p(1.0) < 600.0, "{ms:?}");
}

// ───────────────────── the live plans, rule by rule ─────────────────────

use sts2_alphadefect::dominance::Ctx;
use sts2_alphadefect::draw_first::Line;
use sts2_alphadefect::replay::Taken;
use sts2_alphadefect::rules::{self, Cfg};
use sts2_core::CombatState;

fn case(prefix: &str) -> Value {
    cases()
        .into_iter()
        .find(|c| c["case"].as_str().unwrap().starts_with(prefix))
        .unwrap_or_else(|| panic!("{prefix}"))["request"]
        .clone()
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

fn card_of(st: &CombatState, t: &Taken) -> String {
    match t {
        Taken::Play { uid, .. } => sts2_core::card_by_uid(&st.cards, *uid)
            .map(|c| c.card_id.to_python_name().to_string())
            .unwrap_or_default(),
        other => format!("{other:?}"),
    }
}

/// The rules' engine half on the plan line the live advisor showed
/// (`line`, the model's moves; `ended`: the plan reached its end of turn),
/// the fight rebuilt from the request, the model behind it. `tail`: moves
/// the live model played next (rule 2's tail). `None` without the model.
fn on_live_line(
    prefix: &str,
    line: &Value,
    ended: bool,
    tail: &Value,
) -> Option<(rules::LethalRec, rules::ReorderRec, CombatState)> {
    let path = model_path()?;
    let request = case(prefix);
    let _scope = sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0);
    sts2_advisor::serve::install_engine();
    // The rules on the model's own line: no AD search after them.
    std::env::set_var("STS2_AD_SEARCH", "off");
    sts2_core::event_log::arm_new_combats(true);
    let brain = AlphaDefect::new(path);
    let cfg = RecommendConfig::default();
    let (f, _, _) =
        sts2_advisor::instinct_combat::combat_fight_remapped(&request, &cfg, None).expect("fight");
    let mut log = Vec::new();
    brain
        .read_fight_state(&request, f, &mut log)
        .expect("a read");
    let (rm, host) = brain.last_fight().expect("the fight");
    let model = brain.model(&mut log).expect("the model");
    let ctx = Ctx::with_model(&model, &host, &rm);
    let st = ctx.start.clone();
    let a = moves(&st, line);
    let t = moves(&st, tail);
    let l = Line::from_moves(&st, &a).expect("the live line replays");
    let quiet = l.units.iter().all(|u| u.drew == 0);
    let exact = ended && quiet;
    let rcfg = Cfg {
        budget_ms: 20_000.0,
        ..Cfg::default()
    };
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    let le = rules::lethal(&ctx, &a, exact, &rcfg, deadline);
    let re = rules::reorder(&ctx, &l.units, &t, exact, &rcfg, deadline);
    eprintln!("{prefix}\n  lethal {le:?}\n  reorder {re:?}");
    Some((le, re, st))
}

#[test]
fn the_live_plans_lethal() {
    // (case, the live plan, it ended the turn)
    for (prefix, line, ended) in [
        // 8F R3: the live plan Defend+, Foolish Shot, Explosive Arrows: the
        // Punch Construct lives at 2 HP; Explosive Arrows first kills it.
        (
            "cur a127",
            json!([
                ["DEFEND_FOOL", null],
                ["FOOLISH_SHOT", 0],
                ["EXPLOSIVE_ARROWS", null]
            ]),
            true,
        ),
        // 4F R4 (earlier run): Strike, Defend, Defend; three attacks kill.
        (
            "old a38",
            json!([
                ["STRIKE_FOOL", 0],
                ["DEFEND_FOOL", null],
                ["DEFEND_FOOL", null]
            ]),
            true,
        ),
    ] {
        let Some((le, _, st)) = on_live_line(prefix, &line, ended, &json!([])) else {
            eprintln!("skipped: no model file");
            return;
        };
        assert!(le.fired, "{prefix}: {le:?}");
        let l = le.line.unwrap();
        let cards: Vec<String> = l.iter().map(|t| card_of(&st, t)).collect();
        eprintln!("{prefix}: {cards:?}");
        if prefix == "cur a127" {
            let ea = cards
                .iter()
                .position(|c| c == "EXPLOSIVE_ARROWS_CARD")
                .unwrap();
            let fs = cards.iter().position(|c| c == "FOOLISH_SHOT").unwrap();
            assert!(ea < fs, "{cards:?}");
        }
    }
}

#[test]
fn the_live_plans_reorder() {
    // (case, the live plan, it ended the turn, the moves the model played
    // next, the card the new order must play before `after`)
    for (prefix, line, ended, tail, first, after) in [
        // 17F R11: Strike, Wah Touch, Strike: Wah Touch first.
        (
            "cur a261",
            json!([["STRIKE_FOOL", 0], ["WAH_TOUCH", 0], ["STRIKE_FOOL", 0]]),
            true,
            json!([]),
            "WAH_TOUCH",
            "STRIKE_FOOL",
        ),
        // 17F R6: Defend+, Wah Cho, Ki Whip, Wah Touch: Wah Touch before Ki Whip.
        (
            "cur a234",
            json!([
                ["DEFEND_FOOL", null],
                ["WAH_CHO", 0],
                ["KI_WHIP", 0],
                ["WAH_TOUCH", 0]
            ]),
            true,
            json!([]),
            "WAH_TOUCH",
            "KI_WHIP",
        ),
    ] {
        let Some((_, re, st)) = on_live_line(prefix, &line, ended, &tail) else {
            eprintln!("skipped: no model file");
            return;
        };
        assert!(re.fired, "{prefix}: {re:?}");
        let cards: Vec<String> = re.line.unwrap().iter().map(|t| card_of(&st, t)).collect();
        let (i, j) = (
            cards.iter().position(|c| c == first).unwrap(),
            cards.iter().position(|c| c == after).unwrap(),
        );
        assert!(i < j, "{prefix}: {cards:?}");
    }
}

#[test]
fn the_live_plans_that_must_stay() {
    for (prefix, line, ended) in [
        // Cho Limbs before Deep Stretch: Stretch would go on Cho Limbs.
        (
            "old a152",
            json!([["CHO_LIMBS", null], ["DEEP_STRETCH", null]]),
            false,
        ),
        // Divine Shot before Ki Hop: Ki Hop draws off the impale.
        (
            "old a343",
            json!([["CHO_KI", null], ["DIVINE_SHOT", 0], ["KI_HOP", 0]]),
            false,
        ),
        // 2F R3: Defend, Defend; a reorder of two Defends changes nothing.
        (
            "cur a12 ",
            json!([["DEFEND_FOOL", null], ["DEFEND_FOOL", null]]),
            true,
        ),
    ] {
        let Some((_, re, _)) = on_live_line(prefix, &line, ended, &json!([])) else {
            eprintln!("skipped: no model file");
            return;
        };
        assert!(!re.fired, "{prefix}: {re:?}");
    }
}

/// 22F R3 (earlier run): the plan is Ki Hop alone (it draws two); the live
/// model played Wah Touch next, and Wah Touch first kills Myte #2 (the
/// foundation's `vulnerable_first_dominates`, the continuation given).
/// With the model's own continuation in every draw it is not proven: in
/// some draws the model plays another card than Wah Touch after Ki Hop,
/// and B, a Wah Touch poorer in energy, cannot copy it.
#[test]
fn ki_hop_then_wah_touch_is_not_proven_with_the_models_continuation() {
    let Some((_, re, _)) = on_live_line(
        "old a292",
        &json!([["KI_HOP", 1]]),
        false,
        &json!([["WAH_TOUCH", 1]]),
    ) else {
        eprintln!("skipped: no model file");
        return;
    };
    assert!(!re.fired, "{re:?}");
    assert_eq!((re.tail, re.checked), (1, 1), "{re:?}");
    assert!(
        re.stop
            .as_deref()
            .is_some_and(|s| s.starts_with("B cannot copy")),
        "{re:?}"
    );
}

/// Rule 1 in an elite fight with Sword of Stone held (the Act-1 sim's run 1,
/// floor 15 round 4 skipped every kill on "a relic's run-long counter
/// differs: SwordOfStone"): the 15F R4 board, its Seapunk made an elite's,
/// still plans the kill.
#[test]
fn lethal_fires_in_an_elite_fight_with_the_sword_of_stone() {
    let Some(path) = model_path() else {
        eprintln!("skipped: no model file");
        return;
    };
    let mut request = case("cur a194");
    assert!(request["run_state"]["relics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r["id"] == json!("SWORD_OF_STONE")));
    request["room_type"] = json!("Elite");
    request["current_room"] = json!("Elite");
    let a = advise(&path, &request, 20_000.0);
    show("a194 as an elite", &a);
    assert_eq!(rule_of(&a), "lethal", "{}", a["rules"]);
    assert!(a["note"]
        .as_str()
        .unwrap()
        .contains("lethal: ends the fight this turn"));
}
