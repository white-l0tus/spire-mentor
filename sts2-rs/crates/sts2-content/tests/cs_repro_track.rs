//! The C# reproduction track (phase 3 progress §13.6): fixtures whose answer
//! was measured on the C# v0.114.0 engine (`Sts2Headless` over `sts2.dll`,
//! AlphaDefect host), then asserted here under both drives.
//!
//! Every fixture is a Stratagem reshuffle that suspends a draw somewhere
//! inside other awaited code. C# runs everything awaited behind the pick
//! exactly once, innermost first; each test pins the order or the card the
//! C# run showed (record: `experiments/parity/cs_repro_track_20261207.md`).
//!
//! - F1 Escape Plan: its draw took a Dazed, whose Iteration draw reshuffled
//!   into the pick. `CardPileCmd.Draw` returns the Dazed; no block.
//! - F2 Thinking Ahead: its draw took a Pommel Strike that Hellraiser
//!   auto-played, and the Pommel Strike's draw reshuffled. The Pommel Strike
//!   finishes (its draw, its move to discard) before the put-back select.
//! - F3 Pillage: its draw took a Dazed whose Iteration draw reshuffled. The
//!   loop reads the Dazed and stops.
//! - §8.4: a Lightning passive kill at the end of turn; Gremlin Horn's draw
//!   reshuffles into the pick while the Dazed is still in hand, so the Dazed
//!   drawn after the pick is exhausted too.

use smallvec::SmallVec;
use std::num::NonZeroU32;

use sts2_content::cards::dispatch as content_dispatch;
use sts2_content::cards::v0111::card_pod_for;
use sts2_content::monster_dispatch::{build_ai, MonsterSpawnArgs, SpawnPosition};
use sts2_core::cards::CardId;
use sts2_core::exec::fuzz::set_drive;
use sts2_core::potions::CharacterId;
use sts2_core::{
    Action, CardUid, ChoiceKind, CombatPhase, CombatState, Creature, CreatureUid, ExecDrive,
    GameVersion, HostProfile, IntentHistory, MonsterId, MonsterKind, Power, PowerKind, PowerUid,
    StepResult,
};

const V114: GameVersion = GameVersion::V0_114_0;

/// The Silent at v0.114.0 against one 900-HP Nibbit, 30 energy, in the play
/// phase.
fn silent() -> CombatState {
    content_dispatch::ensure_installed();
    sts2_content::relics::dispatch::ensure_installed();
    let mut state = CombatState {
        game_version: V114,
        ..CombatState::default()
    };
    let id = NonZeroU32::new(1).expect("nz");
    state.creatures.push(Creature {
        id,
        current_hp: 900,
        max_hp: 900,
        block: 0,
        powers: SmallVec::new(),
        species: Some(MonsterKind::Nibbit),
        intent: None,
        intent_history: IntentHistory::default(),
        monster_id: MonsterId("Nibbit"),
        ai: None,
    });
    state.enemy_uids.push(CreatureUid(id));
    state.player.current_hp = 80;
    state.player.max_hp = 80;
    state.player.energy = 30;
    state.player.max_energy = 3;
    state.player.character = Some(CharacterId::Silent);
    let _ = state.init_player_creature();
    state.phase = CombatPhase::PlayerPlayPhase;
    state
}

fn new_card(state: &mut CombatState, id: CardId) -> CardUid {
    let raw = u32::try_from(state.cards.len() + 1).expect("u32");
    let uid = CardUid::new(raw).expect("nz");
    let mut card = card_pod_for(id, false, state.game_version).expect("spec");
    card.uid = uid;
    state.cards.push(card);
    uid
}

/// Hand, draw pile (top first) and discard pile, in that creation order.
fn piles(state: &mut CombatState, hand: &[CardId], draw: &[CardId], discard: &[CardId]) {
    for &id in hand {
        let uid = new_card(state, id);
        state.player.hand.push(uid);
    }
    for &id in draw {
        let uid = new_card(state, id);
        state.player.draw.push(uid);
    }
    for &id in discard {
        let uid = new_card(state, id);
        state.player.discard.push(uid);
    }
}

fn add_player_power(state: &mut CombatState, raw: u32, kind: PowerKind, amount: i32) {
    let pid = NonZeroU32::new(raw).expect("nz");
    state.powers.push(Power::new(pid, kind, amount));
    state.player.powers.push(PowerUid(pid));
}

/// The C# run's `RunRngSet.MockRng` seeds: `Shuffle` = `seed`,
/// `CombatCardSelection` = `seed + 1`, `CombatTargets` = `seed + 2`.
fn seed_rng(state: &mut CombatState, seed: u64) {
    use sts2_core::dotnet_rng::Rng;
    state.run_rng.shuffle = Rng::from_seed(seed);
    state.run_rng.combat_card_selection = Rng::from_seed(seed + 1);
    state.run_rng.combat_targets = Rng::from_seed(seed + 2);
}

fn ids(state: &CombatState, uids: &[CardUid]) -> Vec<CardId> {
    uids.iter()
        .map(|u| state.cards[u.0.get() as usize - 1].card_id)
        .collect()
}

fn sorted(mut v: Vec<CardId>) -> Vec<CardId> {
    v.sort_by_key(|c| c.to_python_name());
    v
}

/// `act` on a clone of `state` under each drive; the two results agree and
/// the stacks are idle. Returns the frame drive's.
fn both(state: &CombatState, act: impl Fn(&mut CombatState)) -> CombatState {
    let mut framed = state.clone();
    set_drive(&mut framed, ExecDrive::Frames);
    let mut inline = state.clone();
    set_drive(&mut inline, ExecDrive::Inline);
    act(&mut framed);
    act(&mut inline);
    assert!(framed.exec.is_idle() && inline.exec.is_idle());
    set_drive(&mut inline, ExecDrive::Frames);
    assert!(framed == inline, "the two drives diverged");
    framed
}

/// Answer the open select with the option holding `want`.
fn pick(state: &CombatState, want: CardId) -> CombatState {
    let pc = state.pending_choice.as_ref().expect("a select");
    let i = pc
        .options
        .iter()
        .position(|o| o.card_id == want)
        .unwrap_or_else(|| panic!("{want:?} offered"));
    let selection: SmallVec<[u8; 4]> = smallvec::smallvec![u8::try_from(i).expect("u8")];
    both(state, |s| {
        let _ = sts2_core::apply(
            s,
            Action::ResolveChoice {
                selection: selection.clone(),
            },
        );
    })
}

fn play(state: &CombatState, hand_index: u8, target: Option<u8>) -> CombatState {
    both(state, |s| {
        let _ = sts2_core::apply(s, Action::PlayCard { hand_index, target });
    })
}

fn option_ids(state: &CombatState) -> Vec<CardId> {
    let pc = state.pending_choice.as_ref().expect("a select");
    sorted(pc.options.iter().map(|o| o.card_id).collect())
}

/// F1. C#: `play ESCAPE_PLAN, draw DAZED, draw DEFEND_SILENT, played
/// ESCAPE_PLAN`, no block entry (the Strike was picked).
#[test]
fn escape_plan_tests_its_own_card_behind_a_listener_draw() {
    let mut s = silent();
    piles(
        &mut s,
        &[CardId::EscapePlan],
        &[CardId::Dazed],
        &[CardId::StrikeSilent, CardId::DefendSilent],
    );
    add_player_power(&mut s, 50, PowerKind::Stratagem, 1);
    add_player_power(&mut s, 51, PowerKind::Iteration, 1);
    seed_rng(&mut s, 11);
    let s = play(&s, 0, None);
    assert_eq!(
        s.pending_choice.as_ref().map(|p| p.kind),
        Some(ChoiceKind::AddFromDrawToHand)
    );
    let s = pick(&s, CardId::StrikeSilent);
    assert!(s.pending_choice.is_none());
    assert_eq!(
        sorted(ids(&s, &s.player.hand)),
        sorted(vec![CardId::Dazed, CardId::StrikeSilent, CardId::DefendSilent])
    );
    assert_eq!(s.player.block, 0, "C# grants no block: the draw returned the Dazed");
}

/// F3. C#: `draw STRIKE_SILENT, draw DAZED, draw FLICK_FLACK, played PILLAGE`
/// (Prepared picked); the Untouchable stays on the draw pile.
#[test]
fn pillage_stops_on_its_own_card_behind_a_listener_draw() {
    let mut s = silent();
    piles(
        &mut s,
        &[CardId::Pillage],
        &[CardId::StrikeSilent, CardId::Dazed],
        &[CardId::Untouchable, CardId::Prepared, CardId::FlickFlack],
    );
    add_player_power(&mut s, 50, PowerKind::Stratagem, 1);
    add_player_power(&mut s, 51, PowerKind::Iteration, 1);
    seed_rng(&mut s, 12);
    let s = play(&s, 0, Some(0));
    let s = pick(&s, CardId::Prepared);
    assert!(s.pending_choice.is_none());
    assert_eq!(
        sorted(ids(&s, &s.player.hand)),
        sorted(vec![
            CardId::StrikeSilent,
            CardId::Dazed,
            CardId::Prepared,
            CardId::FlickFlack
        ])
    );
    assert_eq!(ids(&s, &s.player.draw), vec![CardId::Untouchable]);
}

/// F2. C#: `play THINKING_AHEAD, draw DEFEND_SILENT, draw POMMEL_STRIKE, play
/// POMMEL_STRIKE, (pick) draw ESCAPE_PLAN, played POMMEL_STRIKE`, then the
/// put-back select over Strike, Defend, Neutralize and Escape Plan.
#[test]
fn a_hellraiser_play_inside_a_draw_finishes_before_the_drawing_cards_tail() {
    let mut s = silent();
    piles(
        &mut s,
        &[CardId::ThinkingAhead, CardId::StrikeSilent],
        &[CardId::DefendSilent, CardId::PommelStrike],
        &[CardId::Neutralize, CardId::EscapePlan],
    );
    add_player_power(&mut s, 50, PowerKind::Stratagem, 1);
    add_player_power(&mut s, 51, PowerKind::Hellraiser, 1);
    seed_rng(&mut s, 13);
    let s = play(&s, 0, None);
    assert_eq!(option_ids(&s), sorted(vec![CardId::Neutralize, CardId::EscapePlan]));
    let s = pick(&s, CardId::Neutralize);
    let pc = s.pending_choice.as_ref().expect("Thinking Ahead's put-back");
    assert_eq!(pc.kind, ChoiceKind::PutBack);
    assert_eq!(
        option_ids(&s),
        sorted(vec![
            CardId::StrikeSilent,
            CardId::DefendSilent,
            CardId::Neutralize,
            CardId::EscapePlan
        ])
    );
    assert_eq!(ids(&s, &s.player.discard), vec![CardId::PommelStrike]);
    let s = pick(&s, CardId::Neutralize);
    assert!(s.pending_choice.is_none());
    assert_eq!(ids(&s, &s.player.draw), vec![CardId::Neutralize]);
}

/// The Defect against two real Nibbits (3 HP each) with Gremlin Horn, one
/// Lightning orb, Stratagem, a Dazed in hand and two cards in the discard
/// pile, at the AlphaDefect host's in-place selects.
fn defect_turn_end() -> CombatState {
    content_dispatch::ensure_installed();
    sts2_content::relics::dispatch::ensure_installed();
    let mut creatures = Vec::new();
    let mut enemy_uids = SmallVec::new();
    for i in 0..2u32 {
        let id = NonZeroU32::new(i + 1).expect("nz");
        creatures.push(Creature {
            id,
            current_hp: 3,
            max_hp: 900,
            block: 0,
            powers: SmallVec::new(),
            species: Some(MonsterKind::Nibbit),
            intent: None,
            intent_history: IntentHistory::default(),
            monster_id: MonsterId(MonsterKind::Nibbit.python_name()),
            ai: Some(build_ai(
                MonsterKind::Nibbit,
                MonsterSpawnArgs::Nibbit {
                    is_alone: false,
                    is_front: i == 0,
                },
                SpawnPosition::default(),
            )),
        });
        enemy_uids.push(CreatureUid(id));
    }
    let mut state = CombatState {
        game_version: V114,
        rng: sts2_core::dotnet_rng::Rng::new(7),
        run_rng: sts2_core::run_rng_set::RunRngSet::new_for(V114, 7),
        creatures,
        player: sts2_core::PlayerCombatState {
            max_energy: 3,
            current_hp: 80,
            max_hp: 80,
            character: Some(CharacterId::Defect),
            ..sts2_core::PlayerCombatState::default()
        },
        enemy_uids,
        ..CombatState::default()
    };
    state.host = HostProfile::ALPHADEFECT_HOST;
    let _ = sts2_core::combat_loop::start_combat(&mut state);
    if state.phase != CombatPhase::PlayerPlayPhase {
        let _ = sts2_core::combat_loop::start_player_turn(&mut state);
    }
    state.player.hand.clear();
    state.player.draw.clear();
    state.player.discard.clear();
    piles(
        &mut state,
        &[CardId::Dazed],
        &[],
        &[CardId::Dazed, CardId::StrikeDefect],
    );
    add_player_power(&mut state, 150, PowerKind::Stratagem, 1);
    state.relics.push(sts2_core::Relic {
        id: NonZeroU32::new(u32::try_from(state.relics.len() + 1).expect("u32")).expect("nz"),
        kind: sts2_core::RelicKind::GremlinHorn,
        counter: 0,
        is_wax: false,
        is_melted: false,
    });
    sts2_core::orbs::channel_orb(&mut state, sts2_core::orbs::Orb::Lightning);
    state.player.energy = 0;
    seed_rng(&mut state, 404);
    state
}

/// §8.4. C# opens Stratagem's grid inside `DoTurnEnd`'s orb passive: the
/// Dazed is still in hand, the felled Nibbit still on the board, energy 1
/// (Gremlin Horn). After the pick (the Strike) the horn draws the other
/// Dazed, and the turn end exhausts both.
#[test]
fn a_turn_end_kill_opens_gremlin_horns_grid_in_place() {
    sts2_core::parity_counters::reset();
    let s = defect_turn_end();
    let s = both(&s, |s| {
        let r = sts2_core::apply(s, Action::EndTurn);
        assert_eq!(r, StepResult::PendingChoice);
    });
    assert_eq!(
        s.pending_choice.as_ref().map(|p| p.kind),
        Some(ChoiceKind::AddFromDrawToHand)
    );
    assert_eq!(ids(&s, &s.player.hand), vec![CardId::Dazed], "the Dazed is still in hand");
    assert!(s.player.exhaust.is_empty());
    assert_eq!(s.player.energy, 1);
    assert_eq!(
        s.creatures
            .iter()
            .filter(|c| s.enemy_uids.iter().any(|u| u.0 == c.id) && c.current_hp == 0)
            .count(),
        1,
        "one Nibbit felled, still on the board"
    );
    assert_eq!(option_ids(&s), sorted(vec![CardId::Dazed, CardId::StrikeDefect]));
    let s = pick(&s, CardId::StrikeDefect);
    assert!(s.pending_choice.is_none());
    assert_eq!(s.phase, CombatPhase::PlayerPlayPhase, "the next turn started");
    assert_eq!(ids(&s, &s.player.exhaust), vec![CardId::Dazed, CardId::Dazed]);
    assert_eq!(ids(&s, &s.player.hand), vec![CardId::StrikeDefect]);
    let counts = sts2_core::parity_counters::snapshot();
    let uncaptured = counts
        .iter()
        .find(|(n, _)| *n == "ia3_uncaptured_action_select")
        .map_or(0, |(_, v)| *v);
    assert_eq!(uncaptured, 0, "the turn end's kill is captured");
}
