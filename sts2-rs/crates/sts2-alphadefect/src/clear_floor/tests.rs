use std::collections::BTreeSet;

use serde_json::json;
use sts2_content::run_callbacks::{
    generate_boss_relic_pool, ironclad_content_callbacks,
    new_run_manager_for_character_with_ascension,
};
use sts2_core::run_manager::{ActionResult, Phase, RunAction, RunManager};
use sts2_core::{CharacterId, GameVersion, RelicId};
use sts2_wire::emit::run_manager::full_map;

use super::*;

/// Act 1's boss offers Golden Compass alone, which the run takes into Act 2.
fn compass_after_act_1(rs: &mut RunState) -> Vec<RelicId> {
    if rs.act_index == 1 {
        vec![RelicId::GoldenCompass]
    } else {
        generate_boss_relic_pool(rs)
    }
}

fn run(ascension: u8, compass: bool) -> RunManager {
    sts2_advisor::serve::install_engine();
    let rm = new_run_manager_for_character_with_ascension(7, CharacterId::Silent, ascension);
    if !compass {
        return rm;
    }
    let mut callbacks = ironclad_content_callbacks();
    callbacks.generate_boss_relic_pool = Some(compass_after_act_1);
    rm.with_content_callbacks(callbacks)
}

/// The fields of a request from where `rm` stands, with or without the map.
fn board(rm: &RunManager, players: u8, map: bool) -> Value {
    let rs = &rm.run_state;
    let relics: Vec<Value> = rs
        .relics
        .iter()
        .map(|r| json!({"id": r.to_python_name()}))
        .collect();
    let mut b = json!({
        "act": rs.act_index, "floor": rs.game_floor(), "player_count": players,
        "run_state": {"ascension": rs.ascension_level, "game_mode": rs.game_mode.as_str(), "relics": relics},
    });
    if map {
        b["map"] = full_map(rm);
    }
    b
}

/// One position of a walked run.
struct Seen {
    floor: i32,
    act: u8,
    compass: bool,
    map_length: i32,
    second_boss_ahead: bool,
    run: f64,
    with_map: f64,
    without_map: f64,
}

fn seen(rm: &RunManager, players: u8) -> Seen {
    let rs = &rm.run_state;
    Seen {
        floor: rs.game_floor(),
        act: rs.act_index,
        compass: rs.relics.contains(&RelicId::GoldenCompass),
        map_length: rs.current_act_map.as_ref().map_or(0, |m| m.map_length),
        second_boss_ahead: rs.awaiting_second_boss(),
        run: clear_floor_of(rs),
        with_map: clear_floor_of_board(&board(rm, players, true)),
        without_map: clear_floor_of_board(&board(rm, players, false)),
    }
}

/// Play `rm` to the end through its own actions, winning every fight at once.
fn walk(rm: &mut RunManager, players: u8) -> Vec<Seen> {
    rm.debug_set_player(Some(9999), Some(9999), Some(9999));
    let mut trail = vec![seen(rm, players)];
    let mut last = None;
    for _ in 0..5_000 {
        if rm.phase() == Phase::RunOver {
            return trail;
        }
        let result = if rm.phase() == Phase::Combat {
            last = None;
            rm.resolve_combat_fast(0.0, true)
        } else {
            let actions: Vec<RunAction> = rm
                .get_available_actions()
                .into_iter()
                .filter(|a| {
                    !matches!(
                        a,
                        RunAction::UsePotionOutOfCombat { .. } | RunAction::DiscardPotion { .. }
                    )
                })
                .collect();
            let first = actions[0];
            // An option that left the screen as it was: take the last one.
            let action = if actions.contains(&RunAction::LeaveShop) {
                RunAction::LeaveShop
            } else if last == Some(first) && rm.phase() != Phase::MapChoice {
                *actions.last().expect("an action")
            } else {
                first
            };
            last = Some(action);
            rm.take_action(action)
        };
        assert!(
            matches!(result, ActionResult::Advanced | ActionResult::RunOver),
            "{result:?} in {:?} on floor {}",
            rm.phase(),
            rm.run_state.game_floor()
        );
        trail.push(seen(rm, players));
    }
    panic!("the run did not end: floor {}", rm.run_state.game_floor());
}

/// Every position of a won run reads `expected` of it, the floor the run did
/// end on by the last one, and no floor is skipped.
fn check(rm: &RunManager, trail: &[Seen], victory: i32, expected: impl Fn(&Seen) -> f64) {
    assert!(
        rm.run_state.player_won,
        "floor {}",
        rm.run_state.game_floor()
    );
    assert_eq!(rm.run_state.game_floor(), victory);
    let floors: BTreeSet<i32> = trail.iter().map(|s| s.floor).collect();
    assert_eq!(floors, (1..=victory).collect());
    for s in trail {
        let want = expected(s);
        let at = format!("floor {} act {} compass {}", s.floor, s.act, s.compass);
        assert_eq!(s.run, want, "RunState, {at}");
        assert_eq!(s.with_map, want, "board with its map, {at}");
        assert_eq!(s.without_map, want, "board without a map, {at}");
    }
}

#[test]
fn a10_wins_on_floor_49_from_every_floor() {
    let mut rm = run(10, false);
    let trail = walk(&mut rm, 1);
    check(&rm, &trail, 49, |_| 49.0);
    // Both bosses of Act 3 were walked.
    assert!(trail.iter().any(|s| s.floor == 48 && s.second_boss_ahead));
    let lengths: BTreeSet<(u8, i32)> = trail.iter().map(|s| (s.act, s.map_length)).collect();
    assert_eq!(lengths, [(1, 16), (2, 15), (3, 14)].into());
}

#[test]
fn a_dread_run_wins_on_floor_49() {
    let mut rm = run(10, false)
        .with_game_version(GameVersion::V0_115_0)
        .with_game_mode(GameMode::Dread);
    let trail = walk(&mut rm, 1);
    check(&rm, &trail, 49, |_| 49.0);
}

#[test]
fn a0_wins_on_floor_48() {
    let mut rm = run(0, false);
    let trail = walk(&mut rm, 1);
    check(&rm, &trail, 48, |_| 48.0);
}

#[test]
fn golden_compass_in_act_2_wins_on_floor_51() {
    for interactive in [false, true] {
        let mut rm = run(10, true);
        rm.set_interactive_ancient_entry(interactive);
        let trail = walk(&mut rm, 1);
        check(&rm, &trail, 51, |s| if s.compass { 51.0 } else { 49.0 });
        assert!(trail.iter().any(|s| !s.compass && s.act == 1));
        // Act 2 is the golden path, and Act 3 runs two floors late.
        assert!(trail
            .iter()
            .any(|s| s.compass && s.act == 2 && s.map_length == 17));
        assert!(trail
            .iter()
            .all(|s| !(s.compass && s.act == 2) || s.map_length == 17));
        assert!(trail.iter().any(|s| s.floor == 50 && s.second_boss_ahead));
    }
}

#[test]
fn coop_a10_wins_on_floor_46() {
    let mut rm = run(10, false);
    rm.debug_use_coop_maps().expect("co-op maps");
    let trail = walk(&mut rm, 2);
    check(&rm, &trail, 46, |_| 46.0);
}

#[test]
fn blitz_wins_on_floor_24() {
    let mut rm = run(5, false)
        .with_game_version(GameVersion::V0_115_0)
        .with_game_mode(GameMode::Blitz);
    let trail = walk(&mut rm, 1);
    check(&rm, &trail, 24, |_| 24.0);
}

#[test]
fn golden_compass_picked_in_act_3_lengthens_act_3() {
    let mut rm = run(10, false);
    rm.debug_park_at_act_entrance(3, 31).expect("act 3");
    rm.run_state.relics.push(RelicId::GoldenCompass);
    rm.run_state.last_obtained_relic = Some(RelicId::GoldenCompass);
    rm.run_state
        .relic_counters
        .insert(RelicId::GoldenCompass, 3);
    rm.run_state.generate_map();
    // Three rooms more than the 13 it replaces.
    let got = seen(&rm, 1);
    assert_eq!(got.map_length, 17);
    assert_eq!((got.run, got.with_map), (52.0, 52.0));
}

#[test]
fn a_boards_missing_fields_read_as_a_standard_a10_run() {
    for empty in [json!({}), json!({"run_state": null}), json!(null)] {
        assert_eq!(clear_floor_of_board(&empty), 49.0, "{empty}");
    }
    assert_eq!(clear_floor_of_board(&json!({"run_state": {}})), 49.0);
    // No act and no map: the relic alone still says Act 2 is the golden path.
    for relics in [
        json!([{"id": "RELIC.GOLDEN_COMPASS"}]),
        json!(["GOLDEN_COMPASS"]),
    ] {
        let b = json!({"run_state": {"ascension": "10", "relics": relics}});
        assert_eq!(clear_floor_of_board(&b), 51.0, "{b}");
    }
    // An Act 3 screen whose map forks: the path was Act 2's.
    let forked = json!({"act": 3, "run_state": {"relics": [{"id": "GOLDEN_COMPASS"}]},
        "map": {"boss": {"col": 3, "row": 14}, "nodes": [
            {"col": 1, "row": 1}, {"col": 3, "row": 1}, {"col": 5, "row": 1}]}});
    assert_eq!(clear_floor_of_board(&forked), 51.0);
    // The mod's `nodes`: an Act 3 golden path.
    let nodes: Vec<Value> = (1..=16).map(|r| json!({"col": 3, "row": r})).collect();
    let third = json!({"act": 3, "run_state": {"relics": [{"id": "GOLDEN_COMPASS"}]},
        "map": {"boss": {"col": 3, "row": 17}, "nodes": nodes}});
    assert_eq!(clear_floor_of_board(&third), 52.0);
}

#[test]
fn the_instinct_estimate_counts_a_win_as_the_runs_own_clear_floor() {
    use crate::live::contract::KIND_COMBAT;
    use crate::live::instinct::estimate;
    use crate::model::{Output, SURV_BINS, SURV_MILESTONES};

    // All the mass on the clear bin.
    let mut surv = vec![-60.0f32; SURV_MILESTONES + SURV_BINS];
    surv[SURV_MILESTONES + SURV_BINS - 1] = 0.0;
    let out = Output {
        logits: vec![0.0],
        value: 0.0,
        aux: [0.0; 2],
        fh: vec![],
        surv: Some(surv),
    };
    let floor = |b: Option<&Value>| estimate(&out, KIND_COMBAT, true, b)["expected_floor"].clone();
    let with = |relics: Value| json!({"act": 2, "run_state": {"ascension": 10, "relics": relics}});
    assert_eq!(floor(None), json!(49.0));
    assert_eq!(floor(Some(&with(json!([])))), json!(49.0));
    assert_eq!(
        floor(Some(&with(json!([{"id": "GOLDEN_COMPASS"}])))),
        json!(51.0)
    );
    assert_eq!(
        floor(Some(&json!({"run_state": {"ascension": 9}}))),
        json!(48.0)
    );
}
