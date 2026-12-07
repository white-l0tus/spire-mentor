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

use smallvec::SmallVec;
use std::num::NonZeroU32;

use sts2_content::cards::dispatch as content_dispatch;
use sts2_content::cards::v0111::card_pod_for;
use sts2_core::cards::CardId;
use sts2_core::exec::fuzz::set_drive;
use sts2_core::potions::CharacterId;
use sts2_core::{
    Action, CardUid, ChoiceKind, CombatPhase, CombatState, Creature, CreatureUid, ExecDrive,
    GameVersion, IntentHistory, MonsterId, MonsterKind, Power, PowerKind, PowerUid,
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
