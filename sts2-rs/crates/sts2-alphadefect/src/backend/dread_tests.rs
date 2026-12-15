//! A live Dread fight (`run_state.game_mode` and `dominion`, as the mod
//! sends them) through the rebuild the advisor searches: the AD worlds are
//! Dread ones, and a board without the mode stays standard.

use super::*;
use crate::ad_search::{self, Cfg, Eval, FightCtx, Reduce, WorldKey, Worlds};
use crate::ad_world::EngineWorlds;
use fool_alphadefect_adapter::obs::Frame;
use sts2_advisor::instinct_combat::{combat_fight_remapped, enter_live_combat, room_kind};
use sts2_core::cards::CardId;
use sts2_core::run_manager::RunAction;
use sts2_core::{Dominion, GameMode};

/// The first dominance case's `combat_action` request in a `room`, against
/// one `enemy` about to make `next_move`, with the mode fields as `mode`
/// gives them (`None` leaves them out, as a mod that sends none does).
fn board(mode: Option<&str>, dominion: Option<&str>, room: &str, enemy: &str, next_move: &str) -> Value {
    let case: Value = serde_json::from_str(
        include_str!("../../tests/fixtures/dominance_cases.jsonl")
            .lines()
            .next()
            .expect("a case"),
    )
    .expect("json");
    let mut board = case["board"].clone();
    board["room_type"] = json!(room);
    board["act"] = json!(3);
    board["floor"] = json!(40);
    let run = board["run_state"].as_object_mut().expect("run_state");
    run.remove("game_mode");
    run.remove("dominion");
    if let Some(mode) = mode {
        run.insert("game_mode".into(), json!(mode));
        run.insert("dominion".into(), json!(dominion));
    }
    board["enemies"] = json!([{
        "id": enemy, "name": enemy, "hp": 400, "max_hp": 400, "block": 0,
        "is_alive": true, "powers": [], "combat_id": 1, "next_move_id": next_move,
        "intents": [{"intent_type": "StatusCard", "damage": null, "hits": null},
                    {"intent_type": "Buff", "damage": null, "hits": null}]
    }]);
    board
}

/// The run, host and root frame the search starts from, built as
/// [`AlphaDefect::combat_with`] builds them.
fn live_root(board: &Value) -> (RunManager, Host, Frame) {
    sts2_advisor::serve::install_engine();
    let (mut rm, _) = graft::graft_run(board, "v0.114.0").expect("a graft");
    configure(&mut rm);
    let (mut fight, _, _) =
        combat_fight_remapped(board, &RecommendConfig::default(), None).expect("a fight");
    restore_pets(&mut fight, board);
    crate::turn_history::seed(&mut fight, board);
    enter_live_combat(&mut rm, fight, board, room_kind(board));
    let mut host = RunTrack::default().host;
    let f = host.observe(&mut rm, false).expect("a frame");
    assert_eq!(f.kind, "Combat");
    (rm, host, f.frame)
}

/// What a world is: the run's mode, and the fight's mode and dominion.
type Modes = (GameMode, GameMode, Option<Dominion>);

fn modes(rm: &RunManager) -> Modes {
    let c = rm.combat.as_ref().expect("a fight");
    (rm.run_state.game_mode, c.game_mode, c.dominion)
}

/// The engine's worlds, noting the modes of every one the search walks.
struct Watched<'a> {
    inner: EngineWorlds<'a>,
    seen: Vec<Modes>,
}

impl Watched<'_> {
    fn note(&mut self, w: &<Self as Worlds>::W) {
        let m = modes(self.inner.host_rm(w).1);
        self.seen.push(m);
    }
}

impl<'a> Worlds for Watched<'a> {
    type W = <EngineWorlds<'a> as Worlds>::W;
    fn start(&mut self, seed: u32, first: usize) -> Result<Self::W, String> {
        let w = self.inner.start(seed, first)?;
        self.note(&w);
        Ok(w)
    }
    fn step(&mut self, w: &mut Self::W, i: usize) -> Result<(), String> {
        self.inner.step(w, i)?;
        self.note(w);
        Ok(())
    }
    fn frame<'w>(&self, w: &'w Self::W) -> &'w Frame {
        self.inner.frame(w)
    }
    fn tkey(&self, w: &Self::W, seed: u32) -> Option<WorldKey> {
        self.inner.tkey(w, seed)
    }
    fn steps(&self, w: &Self::W) -> usize {
        self.inner.steps(w)
    }
    fn reduce(&self, w: Option<&Self::W>) -> Option<Reduce> {
        self.inner.reduce(w)
    }
}

/// A model with no opinion: a uniform policy and a flat value.
struct Flat;

impl Eval for Flat {
    fn eval(&self, frames: &[&Frame]) -> Result<Vec<(Vec<f64>, f64)>, String> {
        Ok(frames
            .iter()
            .map(|f| {
                let n = f.num_cands();
                (vec![1.0 / n.max(1) as f64; n], 0.0)
            })
            .collect())
    }
}

/// The AD search on `board`: the modes of every world it walked.
fn searched(board: &Value) -> Vec<Modes> {
    let (rm, host, root) = live_root(board);
    let n = root.num_cands();
    let mut ws = Watched { inner: EngineWorlds::new(&rm, &host), seen: Vec::new() };
    let cfg = Cfg { sims: 32, ..Cfg::default() };
    let probs = vec![1.0 / n as f64; n];
    let out = ad_search::search(&mut ws, &Flat, &root, &probs, 7, FightCtx::default(), &cfg)
        .expect("a search");
    assert!(out.sims > 0, "the search ran");
    assert_eq!(out.errors, 0, "no world failed");
    let mut seen = ws.seen;
    seen.push(modes(&rm));
    seen
}

#[test]
fn a_dread_board_is_searched_in_dread_worlds() {
    let _tables = sts2_e2e::build::Scope::enter(GameVersion::V0_114_0);
    // An elite under a dominion, and the act's boss, where the game has none.
    for (dominion, room) in [(Some("AEONGLASS_DOMINION"), "Elite"), (None, "Boss")] {
        let b = board(Some("dread"), dominion, room, "AEONGLASS", "INCREASING_INTENSITY_MOVE");
        let want = (GameMode::Dread, GameMode::Dread, dominion.and_then(Dominion::from_entry));
        let seen = searched(&b);
        assert!(seen.len() > 1, "{room}: worlds were walked");
        assert!(seen.iter().all(|m| *m == want), "{room}: {seen:?}");
    }
}

#[test]
fn a_board_without_dread_is_searched_in_standard_worlds() {
    let _tables = sts2_e2e::build::Scope::enter(GameVersion::V0_114_0);
    for mode in [None, Some("standard"), Some("daily")] {
        let b = board(mode, None, "Boss", "AEONGLASS", "INCREASING_INTENSITY_MOVE");
        let want = (GameMode::Standard, GameMode::Standard, None);
        let seen = searched(&b);
        assert!(seen.iter().all(|m| *m == want), "{mode:?}: {seen:?}");
    }
}

/// End the turn in a search world: `(Withers made, the enemy's Strength)`.
fn after_enemy_turn(board: &Value) -> (usize, i64) {
    let (rm, host, _) = live_root(board);
    let withers = |rm: &RunManager| {
        let c = rm.combat.as_ref().expect("a fight");
        c.cards.iter().filter(|c| c.card_id == CardId::Wither).count()
    };
    let before = withers(&rm);
    let end = host
        .actions()
        .iter()
        .position(|a| *a == RunAction::EndTurn)
        .expect("End Turn");
    let mut ws = EngineWorlds::new(&rm, &host);
    let w = ws.start(7, end).expect("a world");
    let after = ws.host_rm(&w).1;
    let wire = sts2_wire::emit::combat_state_to_value(after.combat.as_ref().expect("a fight"))
        .expect("a wire");
    let strength = wire["encounter"][0]["powers"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|p| p["name"] == "STRENGTH")
        .and_then(|p| p["amount"].as_i64())
        .unwrap_or(0);
    (withers(after) - before, strength)
}

/// The boss moves a Dread run changes, played out in a search world:
/// Increasing Intensity makes one more Wither (`Aeonglass.cs:58`), Burning
/// Growl gives 6 Strength where it gave 3 (`TestSubject.cs:113`).
#[test]
fn dread_boss_moves_are_played_in_the_search_worlds() {
    let _tables = sts2_e2e::build::Scope::enter(GameVersion::V0_114_0);
    let run = |mode, enemy, next_move| after_enemy_turn(&board(mode, None, "Boss", enemy, next_move));
    let aeon = |mode| run(mode, "AEONGLASS", "INCREASING_INTENSITY_MOVE").0;
    assert_eq!((aeon(None), aeon(Some("dread"))), (2, 3), "Withers");
    let growl = |mode| run(mode, "TEST_SUBJECT", "BURNING_GROWL_MOVE").1;
    assert_eq!((growl(None), growl(Some("dread"))), (3, 6), "Strength");
}

/// The killing blow on act 3's first boss walks a search world straight
/// into the next boss fight, which the run builds from `RunState`: it is a
/// Dread fight too, not a standard one under a Dread board.
#[test]
fn the_second_boss_a_search_world_reaches_is_a_dread_fight() {
    let _tables = sts2_e2e::build::Scope::enter(GameVersion::V0_114_0);
    for (mode, want) in [(Some("dread"), GameMode::Dread), (None, GameMode::Standard)] {
        let mut b = board(mode, None, "Boss", "AEONGLASS", "INCREASING_INTENSITY_MOVE");
        b["floor"] = json!(48);
        b["enemies"][0]["hp"] = json!(1);
        let (rm, host, _) = live_root(&b);
        let attack = host
            .actions()
            .iter()
            .enumerate()
            .filter(|(_, a)| matches!(a, RunAction::PlayCard { target: Some(0), .. }))
            .find_map(|(i, _)| {
                let mut ws = EngineWorlds::new(&rm, &host);
                let w = ws.start(7, i).ok()?;
                let c = ws.host_rm(&w).1.combat.as_ref()?;
                // A fight with an enemy above the 1 HP this one had left.
                let next = !c.is_over
                    && c.enemy_uids.iter().any(|u| {
                        sts2_core::creature_by_id(&c.creatures, u.0).is_some_and(|e| e.current_hp > 1)
                    });
                next.then(|| modes(ws.host_rm(&w).1))
            });
        assert_eq!(attack, Some((want, want, None)), "{mode:?}");
    }
}

/// Between fights the frame of a Dread run carries the act's dominion, as
/// training's frames do (`tac_fill` reads it off the run's mode and bosses):
/// a run rebuilt standard would read as a Dread model's boss-only `dom_id` 0.
#[test]
fn a_dread_screen_between_fights_encodes_the_acts_dominion() {
    use fool_alphadefect_adapter::obs::tac;
    let _tables = sts2_e2e::build::Scope::enter(GameVersion::V0_115_0);
    sts2_advisor::serve::install_engine();
    let screen: Value = include_str!("../../tests/fixtures/silent_v0115_requests.jsonl")
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).expect("a request"))
        .find(|r| r["advice_for"] == json!("map_select"))
        .expect("a map request");
    for mode in [Some("dread"), Some("standard"), None] {
        let mut state = screen.clone();
        if let Some(mode) = mode {
            state["run_state"]["game_mode"] = json!(mode);
        }
        let (mut rm, _) = graft::graft_run(&state, "v0.115.0").expect("a graft");
        configure(&mut rm);
        let boss = rm.run_state.generated_rooms[0].boss_id;
        // The tactical block's two versions, which agree on a frame whose
        // boss is known.
        for ver in [1, 2] {
            let mut host = RunTrack::default().host;
            host.obs_state_mut().set_tactical(ver);
            let f = host.observe(&mut rm.clone(), false).expect("a frame");
            assert_ne!(f.kind, "Combat");
            let dread = mode == Some("dread");
            let dominion = dread.then(|| Dominion::for_boss(boss)).flatten();
            assert_eq!(dominion.is_some(), dread, "{boss}");
            assert_eq!(
                f.frame.xg[tac::g::DOM_ID],
                tac::dom_id(dominion, dread, ver),
                "{mode:?} v{ver}"
            );
        }
    }
}
