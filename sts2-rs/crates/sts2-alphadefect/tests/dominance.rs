//! The dominance check (`dominance::dominates`) on fights rebuilt from a
//! live game's boards (tests/fixtures/dominance_cases.jsonl and
//! draw_first_cases.jsonl: the boards of a Fool A10 run, 2026-11-28), and
//! on the same boards edited for the comparator's edge cases. The model
//! tests skip without the model file.

use std::path::PathBuf;

use serde_json::{json, Value};
use sts2_alphadefect::dominance::{
    dominates, BContinuation, Check, Continuation, Ctx, Opts, Verdict,
};
use sts2_alphadefect::replay::Taken;
use sts2_core::cards::CardId;
use sts2_core::CombatState;

fn cases(file: &str) -> Vec<Value> {
    let text = match file {
        "dominance" => include_str!("fixtures/dominance_cases.jsonl"),
        _ => include_str!("fixtures/draw_first_cases.jsonl"),
    };
    text.lines()
        .map(|l| serde_json::from_str(l).expect("a case"))
        .collect()
}

fn case(file: &str, prefix: &str) -> Value {
    cases(file)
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

/// The line `moves` (`[card, target]`, or `["POTION", belt]`) on `st`:
/// each card the first hand card of its id not taken yet.
fn line(st: &CombatState, moves: &Value) -> Vec<Taken> {
    let mut taken: Vec<Taken> = Vec::new();
    for m in moves.as_array().unwrap() {
        let name = m[0].as_str().unwrap();
        let arg = m[1].as_u64().map(|t| u8::try_from(t).unwrap());
        if name == "POTION" {
            taken.push(Taken::Potion {
                belt: arg.unwrap(),
                target: None,
            });
            continue;
        }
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
        taken.push(Taken::Play { uid, target: arg });
    }
    taken
}

/// End the turn right after each line.
fn now() -> Opts {
    Opts {
        a_continuation: Continuation::Moves(Vec::new()),
        b_continuation: BContinuation::CopyA,
        ..Opts::default()
    }
}

fn run(board: &Value, a: &Value, b: &Value, opts: &Opts) -> Check {
    let _scope = sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0);
    let st = fight(board);
    let (la, lb) = (line(&st, a), line(&st, b));
    let ctx = Ctx {
        start: &st,
        model: None,
    };
    let c = dominates(&ctx, &la, &lb, opts);
    eprintln!("{:?} {:?}", c.verdict, c.stats);
    c
}

fn dom(c: &Case) -> Check {
    run(&c.board, &c.a, &c.b, &now())
}

struct Case {
    board: Value,
    a: Value,
    b: Value,
}

fn live(prefix: &str) -> Case {
    let c = case("dominance", prefix);
    Case {
        board: c["board"].clone(),
        a: c["a"].clone(),
        b: c["b"].clone(),
    }
}

fn not_proven(v: &Verdict) -> &str {
    match v {
        Verdict::NotProven { reason } => reason,
        other => panic!("not proven expected: {other:?}"),
    }
}

fn not_dominant(v: &Verdict) -> &str {
    match v {
        Verdict::NotDominant { reason } => reason,
        other => panic!("not dominant expected: {other:?}"),
    }
}

#[test]
fn vulnerable_first_dominates() {
    // 22F R3: Wah Touch (Vulnerable) before Ki Hop kills Myte #2 (16 HP),
    // which then never bites; Ki Hop still draws (#2 impaled either way).
    let c = dom(&live("07:20:56"));
    let Verdict::Dominant { margin } = &c.verdict else {
        panic!("{:?}", c.verdict);
    };
    // Thorns kills A's 3-HP Myte when it bites: dead in both, B unbitten.
    assert!(margin.contains("player HP"), "{margin}");
    // Ki Hop's two-card draw: every ordered pair of the pile's identities.
    assert!(c.stats.draw_outcomes > 1, "{:?}", c.stats);
    // The game's own continuation (Deep Stretch, Vitriol at #1, Strength
    // Potion), copied by B, with Deep Stretch's draw enumerated too.
    let l = live("07:20:56");
    let st = fight(&l.board);
    let cont = line(
        &st,
        &json!([["DEEP_STRETCH", null], ["VITRIOL", 0], ["POTION", 0]]),
    );
    let opts = Opts {
        a_continuation: Continuation::Moves(cont),
        ..Opts::default()
    };
    let c = run(&l.board, &l.a, &l.b, &opts);
    assert!(c.verdict.is_dominant(), "{:?}", c.verdict);
    assert!(c.stats.draw_outcomes > 13, "{:?}", c.stats);
}

#[test]
fn the_corpse_slug_aim_line_dominates() {
    // Foolish Shot first spends Aim on a 21-HP slug it kills alone (15 + 6):
    // both Strikes go to #2. The model's Strike first wastes 6 of the Shot.
    // Both kill #1, so Ravenous stuns #2 and gives it Strength in both.
    let c = dom(&live("06:08:12"));
    let Verdict::Dominant { margin } = &c.verdict else {
        panic!("{:?}", c.verdict);
    };
    assert!(margin.contains("enemy #2 HP"), "{margin}");
    assert!(!c.stats.sampled || c.stats.outcomes > 0);
}

#[test]
fn the_same_line_is_not_dominant() {
    let c = live("06:08:12");
    let v = run(&c.board, &c.a, &c.a, &now()).verdict;
    assert!(not_dominant(&v).starts_with("equal"), "{v:?}");
}

#[test]
fn the_wasted_energy_potion_is_dominated_by_keeping_it() {
    // 7F elite R2: the plan drinks the Energy Potion and ends with the two
    // energy unspent (Hardened Shell caps the damage at 20 either way).
    let c = dom(&live("06:30:06"));
    let Verdict::Dominant { margin } = &c.verdict else {
        panic!("{:?}", c.verdict);
    };
    assert!(margin.contains("potion EnergyPotion kept"), "{margin}");
    // Asked to count unspent energy, B (two less) is not dominant.
    let mut opts = now();
    opts.energy_always = true;
    let l = live("06:30:06");
    let v = run(&l.board, &l.a, &l.b, &opts).verdict;
    assert!(not_dominant(&v).starts_with("energy"), "{v:?}");
}

#[test]
fn stretch_on_cho_limbs_is_not_dominant() {
    // Deep Stretch first puts its Stretch on Cho Limbs' block: more block,
    // but the Stretch power is spent.
    let c = case("draw_first", "06:33:24");
    let v = run(
        &c["board"],
        &c["moves"],
        &json!([["DEEP_STRETCH", null], ["CHO_LIMBS", null]]),
        &now(),
    )
    .verdict;
    not_dominant(&v);
}

#[test]
fn ki_hop_before_divine_shot_is_not_dominant() {
    // Ki Hop draws only off an impaled target, and Divine Shot impales it.
    let c = case("draw_first", "07:22:30");
    let v = run(
        &c["board"],
        &c["moves"],
        &json!([["CHO_KI", null], ["KI_HOP", 0], ["DIVINE_SHOT", 0]]),
        &now(),
    )
    .verdict;
    assert!(!v.is_dominant(), "{v:?}");
}

/// `board` with its hand, draw pile, discard pile and energy replaced.
fn edited(board: &Value, hand: &[&str], draw: &[&str], discard: &[&str], energy: i64) -> Value {
    let mut b = board.clone();
    let template = b["hand"][0].clone();
    let card = |name: &str, pile: &str| {
        let mut x = template.clone();
        let o = x.as_object_mut().unwrap();
        o.retain(|k, _| ["id", "pile", "upgrade_level"].contains(&k.as_str()));
        o.insert("id".into(), json!(name));
        o.insert("pile".into(), json!(pile));
        o.insert("upgrade_level".into(), json!(0));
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
fn a_reshuffling_draw_is_not_proven() {
    let c = case("draw_first", "06:32:39");
    let b = edited(
        &c["board"],
        &["STRIKE_FOOL", "DEEP_STRETCH"],
        &[],
        &["DEFEND_FOOL", "WAH_TOUCH"],
        3,
    );
    let v = run(
        &b,
        &json!([["STRIKE_FOOL", 3], ["DEEP_STRETCH", null]]),
        &json!([["DEEP_STRETCH", null], ["STRIKE_FOOL", 3]]),
        &now(),
    )
    .verdict;
    assert!(not_proven(&v).contains("reshuffle"), "{v:?}");
}

/// The Corpse Slug board with Kusarigama and the slugs at 60 HP (no kill):
/// the third Attack hits a random slug for 6.
fn kusarigama() -> Case {
    let c = live("06:08:12");
    let mut b = edited(
        &c.board,
        &["WAH_TOUCH", "STRIKE_FOOL", "STRIKE_FOOL"],
        &["DEFEND_FOOL", "DEFEND_FOOL", "DEFEND_FOOL"],
        &[],
        3,
    );
    b["run_state"]["relics"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "KUSARIGAMA", "name": "사슬낫", "vars": null}));
    for e in b["enemies"].as_array_mut().unwrap() {
        e["hp"] = json!(60);
        e["max_hp"] = json!(60);
    }
    Case {
        board: b,
        a: json!([["STRIKE_FOOL", 0], ["STRIKE_FOOL", 0], ["WAH_TOUCH", 0]]),
        b: json!([["WAH_TOUCH", 0], ["STRIKE_FOOL", 0], ["STRIKE_FOOL", 0]]),
    }
}

#[test]
fn a_random_target_relic_enumerates_its_paired_targets() {
    let c = dom(&kusarigama());
    // Kusarigama's 6 lands on either slug, the same one in both lines.
    assert!(c.stats.rng_classes >= 2, "{:?}", c.stats);
    assert!(!c.stats.sampled, "{:?}", c.stats);
    let Verdict::Dominant { margin } = &c.verdict else {
        panic!("{:?}", c.verdict);
    };
    assert!(margin.contains("enemy #1 HP"), "{margin}");
}

#[test]
fn the_threshold_guard_stops_an_on_hit_enemy() {
    // The Corpse Slug case with Curl Up on slug #2: B hits it harder.
    let mut c = live("06:08:12");
    c.board["enemies"][1]["powers"]
        .as_array_mut()
        .unwrap()
        .push(json!({"amount": 8, "id": "CURL_UP_POWER", "name": "몸 말기"}));
    let v = dom(&c).verdict;
    assert!(not_proven(&v).contains("reacts to hits"), "{v:?}");
}

// ───────────────────────────── with the model ─────────────────────────────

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

/// The check with A's continuation from the model, on the run the brain
/// rebuilds from `board`.
fn with_model(board: &Value, a: &Value, b: &Value) -> Option<Check> {
    let path = model_path()?;
    let _scope = sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0);
    sts2_advisor::serve::install_engine();
    // The rules on the model's own line: no AD search after them.
    std::env::set_var("STS2_AD_SEARCH", "off");
    sts2_core::event_log::arm_new_combats(true);
    let brain = sts2_alphadefect::backend::AlphaDefect::new(path);
    let cfg = sts2_advisor::search::RecommendConfig::default();
    let (f, _, _) =
        sts2_advisor::instinct_combat::combat_fight_remapped(board, &cfg, None).expect("fight");
    let mut log = Vec::new();
    brain.read_fight_state(board, f, &mut log).expect("a read");
    let (rm, host) = brain.last_fight().expect("the fight");
    let model = brain.model(&mut log).expect("the model");
    let ctx = Ctx::with_model(&model, &host, &rm);
    let st = ctx.start.clone();
    let c = dominates(&ctx, &line(&st, a), &line(&st, b), &Opts::default());
    eprintln!("model: {:?} {:?}", c.verdict, c.stats);
    Some(c)
}

#[test]
fn the_live_cases_hold_with_the_models_continuation() {
    let mut ms = Vec::new();
    for prefix in ["07:20:56", "06:08:12", "06:30:06"] {
        let c = live(prefix);
        let Some(got) = with_model(&c.board, &c.a, &c.b) else {
            eprintln!("skipped: no model file");
            return;
        };
        match &got.verdict {
            Verdict::Dominant { .. } => {}
            // 22F: in one of Ki Hop's draws the model aims Vitriol at the
            // 3-HP Myte B has killed. B aims it where the model aims it on
            // B's fight (Myte #1), and B's Myte #1 then holds Vitriol's
            // Weak where A's does not: the lines differ, not dominance.
            Verdict::NotDominant { reason } if prefix == "07:20:56" => {
                assert!(reason.starts_with("differs"), "{reason}");
            }
            v => panic!("{prefix}: {v:?}"),
        }
        assert!(got.stats.model_calls > 0, "{prefix}: {:?}", got.stats);
        ms.push(got.stats.ms);
        // The same line on both sides is equal, model continuation and all.
        let same = with_model(&c.board, &c.a, &c.a).unwrap();
        assert!(
            not_dominant(&same.verdict).starts_with("equal"),
            "{prefix}: {:?}",
            same.verdict
        );
        ms.push(same.stats.ms);
    }
    ms.sort_by(f64::total_cmp);
    eprintln!(
        "with the model: median {:.1} ms, p90 {:.1} ms over {}",
        ms[ms.len() / 2],
        ms[(ms.len() * 9).div_ceil(10) - 1],
        ms.len()
    );
}

#[test]
fn timing_without_the_model() {
    let mut ms = Vec::new();
    for _ in 0..3 {
        for c in [
            live("07:20:56"),
            live("06:08:12"),
            live("06:30:06"),
            kusarigama(),
        ] {
            ms.push(dom(&c).stats.ms);
        }
    }
    ms.sort_by(f64::total_cmp);
    let (median, p90) = (ms[ms.len() / 2], ms[(ms.len() * 9).div_ceil(10) - 1]);
    eprintln!(
        "engine only: median {median:.1} ms, p90 {p90:.1} ms over {}",
        ms.len()
    );
    assert!(p90 < 2000.0, "{ms:?}");
}

// ──────────────────────── the three spec exceptions ────────────────────────

/// A raw request of tests/fixtures/rules_cases.jsonl.
fn request(prefix: &str) -> Value {
    include_str!("fixtures/rules_cases.jsonl")
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).expect("a case"))
        .find(|c| c["case"].as_str().unwrap().starts_with(prefix))
        .expect("the case")["request"]
        .clone()
}

fn without_relic(board: &Value, id: &str) -> Value {
    let mut b = board.clone();
    b["run_state"]["relics"]
        .as_array_mut()
        .unwrap()
        .retain(|r| r["id"] != json!(id));
    b
}

fn with_relic(board: &Value, id: &str) -> Value {
    let mut b = board.clone();
    b["run_state"]["relics"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": id, "name": id, "vars": null}));
    b
}

/// The belt slot of the board's Potion-Shaped Rock.
fn rock_slot(board: &Value) -> u8 {
    let p = board["potions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == json!("POTION_SHAPED_ROCK"))
        .expect("the rock");
    u8::try_from(p["slot"].as_u64().unwrap()).unwrap()
}

fn check_on(board: &Value, a: &[Taken], b: &[Taken]) -> Verdict {
    let _scope = sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0);
    let st = fight(board);
    let ctx = Ctx {
        start: &st,
        model: None,
    };
    let c = dominates(&ctx, a, b, &now());
    eprintln!("{:?} {:?}", c.verdict, c.stats);
    c.verdict
}

#[test]
fn the_rock_is_free_only_with_the_toad() {
    // 15F R4 with the Seapunk at 40 HP: the rock (15) does not kill.
    let mut board = request("cur a194");
    board["enemies"][0]["hp"] = json!(40);
    let rock = Taken::Potion {
        belt: rock_slot(&board),
        target: Some(0),
    };
    let v = check_on(&board, &[], &[rock]);
    let Verdict::Dominant { margin } = &v else {
        panic!("{v:?}");
    };
    assert!(margin.contains("enemy #1 HP"), "{margin}");
    // Without Petrified Toad the rock is a potion like any other.
    let v = check_on(&without_relic(&board, "PETRIFIED_TOAD"), &[], &[rock]);
    assert!(not_dominant(&v).contains("PotionShapedRock"), "{v:?}");
    // Kept against thrown, with the Toad: no "potion kept".
    let v = check_on(&board, &[rock], &[]);
    assert!(not_dominant(&v).starts_with("enemy"), "{v:?}");
}

#[test]
fn a_line_that_ends_the_fight_is_compared_on_what_outlives_it() {
    let board = request("cur a194");
    let rock = Taken::Potion {
        belt: rock_slot(&board),
        target: Some(0),
    };
    // The rock kills the 11-HP Seapunk: against ending the turn (the
    // Seapunk kicks) the fight won, and the HP kept.
    let v = check_on(&board, &[], &[rock]);
    let Verdict::Dominant { margin } = &v else {
        panic!("{v:?}");
    };
    assert!(
        margin.contains("fight won") && margin.contains("player HP"),
        "{margin}"
    );
    // The line that does not end it is not dominant over the one that does.
    let v = check_on(&board, &[rock], &[]);
    assert!(not_dominant(&v).starts_with("A ends the fight"), "{v:?}");
    // Both end it the same: equal.
    let v = check_on(&board, &[rock], &[rock]);
    assert!(not_dominant(&v).starts_with("equal"), "{v:?}");
    // Without the Toad the kill drinks a potion A keeps: not dominant.
    let v = check_on(&without_relic(&board, "PETRIFIED_TOAD"), &[], &[rock]);
    assert!(not_dominant(&v).contains("lacks A's potion"), "{v:?}");
    // 15F R6: a Strike kills the 2-HP Seapunk; the rock does too. Both end
    // the fight with the same HP, potions (the rock left out) and relics:
    // what is combat-scoped (arrows, energy, piles, the Seapunk) is not
    // compared.
    let board = request("cur a200");
    let st = fight(&board);
    let strike = line(&st, &json!([["STRIKE_FOOL", 0]]));
    let rock = Taken::Potion {
        belt: rock_slot(&board),
        target: Some(0),
    };
    let v = check_on(&board, &strike, &[rock]);
    assert!(not_dominant(&v).starts_with("equal"), "{v:?}");
    // A run-long relic counter: Pen Nib counts the Strike (an attack), not
    // the rock.
    let nib = with_relic(&board, "PEN_NIB");
    let v = check_on(&nib, &strike, &[rock]);
    assert!(not_dominant(&v).contains("relic"), "{v:?}");
}

/// Sword of Stone counts the elites won (`Models.Relics/SwordOfStone.cs`
/// `AfterCombatVictory`): the line that kills the elite is one elite
/// further than the one still fighting, and that is no worse (Act-1 sim,
/// run 1, floor 15 round 4: lethal was skipped on "a relic's run-long
/// counter differs: SwordOfStone"). The board holds the Sword already.
#[test]
fn an_elite_kill_with_the_sword_of_stone_is_compared_on_the_rest() {
    let mut board = request("cur a194");
    assert!(board["run_state"]["relics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r["id"] == json!("SWORD_OF_STONE")));
    board["room_type"] = json!("Elite");
    board["current_room"] = json!("Elite");
    {
        let _scope = sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0);
        assert!(fight(&board).is_elite, "an elite fight");
    }
    let rock = Taken::Potion {
        belt: rock_slot(&board),
        target: Some(0),
    };
    let v = check_on(&board, &[], &[rock]);
    let Verdict::Dominant { margin } = &v else {
        panic!("{v:?}");
    };
    assert!(margin.contains("fight won"), "{margin}");
    // The rest of what outlives the fight still counts: without the Toad
    // the kill drinks a potion A keeps.
    let v = check_on(&without_relic(&board, "PETRIFIED_TOAD"), &[], &[rock]);
    assert!(not_dominant(&v).contains("lacks A's potion"), "{v:?}");
    // Both end it: the Sword moves the same, equal.
    let v = check_on(&board, &[rock], &[rock]);
    assert!(not_dominant(&v).starts_with("equal"), "{v:?}");
    // Another run-long counter is still compared as equal: Pen Nib counts
    // the Strike, not the rock.
    let mut board = request("cur a200");
    board["room_type"] = json!("Elite");
    board["current_room"] = json!("Elite");
    let st = fight(&board);
    let strike = line(&st, &json!([["STRIKE_FOOL", 0]]));
    let rock = Taken::Potion {
        belt: rock_slot(&board),
        target: Some(0),
    };
    let v = check_on(&board, &strike, &[rock]);
    assert!(not_dominant(&v).starts_with("equal"), "{v:?}");
    let v = check_on(&with_relic(&board, "PEN_NIB"), &strike, &[rock]);
    assert!(not_dominant(&v).contains("PenNib"), "{v:?}");
}

#[test]
fn an_ethereal_card_played_or_exhausted_is_no_pile_difference() {
    use sts2_core::cards::VarKey;
    // 15F R6 (the Seapunk blows bubbles: no attack): a Defend made Ethereal,
    // played in B (to the discard pile), left to exhaust at A's end of turn.
    // The player's Stretch taken off (the Defend's block would spend it).
    let mut board = request("cur a200");
    board["player"]["powers"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["id"] != json!("STRETCH_POWER"));
    let run = |board: &Value, ethereal: bool| {
        let _scope = sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0);
        let mut b_board = board.clone();
        b_board["hand"].as_array_mut().unwrap().push(
            json!({"id": "DEFEND_FOOL", "name": "수비", "type": "Skill", "cost": 1,
                         "base_cost": 1, "effective_cost": 1, "upgrade_level": 0,
                         "target_type": "Self", "pile": "Hand"}),
        );
        let mut st = fight(&b_board);
        let b = line(&st, &json!([["DEFEND_FOOL", null]]));
        let Taken::Play { uid, .. } = b[0] else {
            unreachable!()
        };
        if ethereal {
            sts2_core::card_by_uid_mut(&mut st.cards, uid)
                .unwrap()
                .set_combat_var(VarKey::EtherealThisCombat, 1);
        }
        let ctx = Ctx {
            start: &st,
            model: None,
        };
        let c = dominates(&ctx, &[], &b, &now());
        eprintln!("{:?} {:?}", c.verdict, c.stats);
        c.verdict
    };
    // Its block is gone at the next turn's start: the lines are equal, not
    // different.
    let v = run(&board, true);
    assert!(not_dominant(&v).starts_with("equal"), "{v:?}");
    // Not Ethereal, the card is discarded either way, but the played one
    // keeps its play's record (`energy_spent`): an extra play is rule 4's
    // question, not this exception's.
    let v = run(&board, false);
    assert!(!v.is_dominant(), "{v:?}");
    // Joss Paper counts the exhaust: its counter still differs.
    let v = run(&with_relic(&board, "JOSS_PAPER"), true);
    assert!(not_dominant(&v).starts_with("differs"), "{v:?}");
}
