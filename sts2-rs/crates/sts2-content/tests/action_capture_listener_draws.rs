//! Audit A-1 / A-2 (`experiments/parity/fable_parity_pattern_audit_20261206.md`):
//! a blocking listener draw inside one player action reshuffles into
//! Stratagem's grid. AlphaDefect's host opens that grid where the listener
//! awaits it, in the middle of the action, so the engine captures the state
//! there and replays the action with the answer given inline.
//!
//! - A-1: Gremlin Horn's `AfterDeath` draw (`GremlinHorn.cs`) after a kill by
//!   a potion, or by the rest of a card resumed by a select's answer.
//! - A-2: Centennial Puzzle's `AfterDamageReceived` draws
//!   (`CentennialPuzzle.cs`) on a hit the player takes in the middle of a
//!   card's own effects.
#![allow(dead_code)]

use smallvec::SmallVec;
use std::num::NonZeroU32;

use sts2_content::cards::dispatch as content_dispatch;
use sts2_content::cards::v0111::card_pod_for;
use sts2_core::cards::CardId;
use sts2_core::potions::{CharacterId, PotionKind};
use sts2_core::{
    Action, CapturedAction, ChoiceKind, CombatPhase, CombatState, Creature, CreatureUid,
    GameVersion, IntentHistory, MonsterId, MonsterKind, Power, PowerKind, PowerUid, RelicKind,
    StepResult,
};

const V114: GameVersion = GameVersion::V0_114_0;

fn add_enemy(state: &mut CombatState, raw: u32, hp: i32) -> CreatureUid {
    let id = NonZeroU32::new(raw).expect("nz");
    state.creatures.push(Creature {
        id,
        current_hp: hp,
        max_hp: hp,
        block: 0,
        powers: SmallVec::new(),
        species: Some(MonsterKind::Nibbit),
        intent: None,
        intent_history: IntentHistory::default(),
        monster_id: MonsterId("Nibbit"),
        ai: None,
    });
    state.enemy_uids.push(CreatureUid(id));
    CreatureUid(id)
}

/// The Fool at v0.114.0 with Stratagem, 10 energy, an empty draw pile and
/// three cards in the discard pile, so any draw reshuffles into the grid.
fn fool_with_stratagem(relic: RelicKind, enemy_hps: &[i32]) -> CombatState {
    content_dispatch::ensure_installed();
    sts2_content::relics::dispatch::ensure_installed();
    sts2_content::potions::dispatch::ensure_installed();
    let mut s = CombatState { game_version: V114, ..CombatState::default() };
    for (i, &hp) in enemy_hps.iter().enumerate() {
        let _ = add_enemy(&mut s, u32::try_from(i + 1).unwrap(), hp);
    }
    s.player.current_hp = 80;
    s.player.max_hp = 80;
    s.player.energy = 10;
    s.player.max_energy = 3;
    s.player.character = Some(CharacterId::Fool);
    let _ = s.init_player_creature();
    let _ = sts2_core::fool::fool_mut(&mut s);
    s.phase = CombatPhase::PlayerPlayPhase;
    let pid = NonZeroU32::new(95).unwrap();
    s.powers.push(Power::new(pid, PowerKind::Stratagem, 1));
    s.player.powers.push(PowerUid(pid));
    s.relics.push(sts2_core::Relic {
        id: NonZeroU32::new(u32::try_from(s.relics.len() + 1).unwrap()).unwrap(),
        kind: relic,
        counter: 0,
        is_wax: false,
        is_melted: false,
    });
    for id in [CardId::StrikeFool, CardId::DefendFool, CardId::Jest] {
        let uid = new_card(&mut s, id);
        s.player.discard.push(uid);
    }
    s
}

fn new_card(state: &mut CombatState, id: CardId) -> sts2_core::CardUid {
    let raw = u32::try_from(state.cards.len() + 1).expect("u32");
    let uid = sts2_core::CardUid::new(raw).expect("nz");
    let mut card = card_pod_for(id, false, state.game_version).expect("spec");
    card.uid = uid;
    state.cards.push(card);
    uid
}

fn push_hand(state: &mut CombatState, id: CardId) -> u8 {
    let uid = new_card(state, id);
    state.player.hand.push(uid);
    u8::try_from(state.player.hand.len() - 1).expect("u8")
}

fn hp_of(state: &CombatState, uid: CreatureUid) -> i32 {
    state.creatures.iter().find(|c| c.id == uid.0).map_or(0, |c| c.current_hp)
}

fn stratagem_open(state: &CombatState) -> bool {
    state.pending_choice.as_ref().is_some_and(|pc| pc.kind == ChoiceKind::AddFromDrawToHand)
}

/// Answer Stratagem's grid with the Jest and check the action finished.
fn answer_with_jest(state: &mut CombatState) {
    let pc = state.pending_choice.as_ref().expect("Stratagem's grid");
    let jest = pc.options.iter().position(|o| o.card_id == CardId::Jest).expect("Jest offered");
    let r = sts2_core::apply(
        state,
        Action::ResolveChoice { selection: smallvec::smallvec![u8::try_from(jest).unwrap()] },
    );
    assert_ne!(r, StepResult::IllegalPlay);
    assert!(state.enemy_side_replay.is_none(), "the replay is spent");
    assert!(state.combat_log.card_death_capture.is_none());
    assert!(state
        .player
        .hand
        .iter()
        .any(|&u| state.cards[u.get() as usize - 1].card_id == CardId::Jest));
}

/// A-1: a Fire Potion kill. Gremlin Horn's draw reshuffles into Stratagem's
/// grid while the felled Nibbit is still on the board (C# `Kill` awaits
/// `Hook.AfterDeath` before `RemoveAllPowersAfterDeath`); the potion path took
/// no capture, so the grid was parked until the Nibbit was gone.
#[test]
fn potion_kill_gremlin_horn_grid_opens_with_the_dying_enemy() {
    let mut s = fool_with_stratagem(RelicKind::GremlinHorn, &[5, 100]);
    let victim = s.enemy_uids[0];
    assert!(s.player.add_potion_first_free_slot(PotionKind::FirePotion));
    let r = sts2_core::apply(&mut s, Action::DrinkPotion { potion_slot: 0, target: Some(0) });
    assert_eq!(r, StepResult::PendingChoice);
    assert!(stratagem_open(&s));
    let replay = s.enemy_side_replay.as_ref().expect("captured inside the potion");
    assert!(matches!(replay.play, Some(CapturedAction::DrinkPotion { potion_slot: 0, .. })));
    assert_eq!(replay.dying, Some(victim), "the felled Nibbit stays on the board");
    assert_eq!(hp_of(&s, victim), 0);
    assert!(!s.player.potions.contains(&PotionKind::FirePotion), "the potion was drunk once");
    answer_with_jest(&mut s);
    assert!(!s.player.potions.contains(&PotionKind::FirePotion), "the replay drinks the same potion");
    assert!(s.pending_choice.is_none());
}

/// A-1: the kill comes from the rest of a card resumed by an answer. Cho Firm
/// under the Lost Lute auto-plays Begone, whose select parks the Lute walk;
/// Serpent Form (after the Lute) waits too and, once Begone's select is
/// answered, its hits fell a Nibbit. That answer is one action, so Gremlin
/// Horn's grid opens inside it.
#[test]
fn resumed_lost_lute_walk_kill_gremlin_horn_grid_is_captured() {
    let mut s = fool_with_stratagem(RelicKind::GremlinHorn, &[1, 1]);
    let p = s.player.creature_uid.unwrap();
    for (kind, amount) in [(PowerKind::LostLute, 1), (PowerKind::SerpentForm, 4)] {
        sts2_core::card_effects::apply_power_to_creature(&mut s, p, kind, amount);
    }
    let begone = new_card(&mut s, CardId::Begone);
    s.player.draw.push(begone);
    for id in [CardId::StrikeFool, CardId::DefendFool] {
        let _ = push_hand(&mut s, id);
    }
    let i = push_hand(&mut s, CardId::ChoFirm);
    let _ = sts2_core::apply(&mut s, Action::PlayCard { hand_index: i, target: None });
    let pc = s.pending_choice.as_ref().expect("Begone's select");
    assert_ne!(pc.kind, ChoiceKind::AddFromDrawToHand);
    assert!(s.enemy_uids.iter().all(|&u| hp_of(&s, u) == 1), "Serpent Form waits");
    let r = sts2_core::apply(&mut s, Action::ResolveChoice { selection: smallvec::smallvec![0] });
    assert_eq!(r, StepResult::PendingChoice);
    assert!(stratagem_open(&s), "Gremlin Horn's grid");
    let replay = s.enemy_side_replay.as_ref().expect("captured inside the answer");
    assert!(matches!(replay.play, Some(CapturedAction::ResolveChoice { atomic: false, .. })));
    let dying = replay.dying.expect("a felled Nibbit");
    assert_eq!(hp_of(&s, dying), 0);
    assert!(s.enemy_uids.contains(&dying), "still on the board at the grid");
    answer_with_jest(&mut s);
}

/// A-1 through the atomic resolver (`resolve_choice_atomic_apply`, the
/// replay drivers' entry): same capture, same answer.
#[test]
fn atomic_answer_resume_kill_is_captured_too() {
    let mut s = fool_with_stratagem(RelicKind::GremlinHorn, &[1, 1]);
    let p = s.player.creature_uid.unwrap();
    for (kind, amount) in [(PowerKind::LostLute, 1), (PowerKind::SerpentForm, 4)] {
        sts2_core::card_effects::apply_power_to_creature(&mut s, p, kind, amount);
    }
    let begone = new_card(&mut s, CardId::Begone);
    s.player.draw.push(begone);
    for id in [CardId::StrikeFool, CardId::DefendFool] {
        let _ = push_hand(&mut s, id);
    }
    let i = push_hand(&mut s, CardId::ChoFirm);
    let _ = sts2_core::apply(&mut s, Action::PlayCard { hand_index: i, target: None });
    assert!(s.pending_choice.is_some());
    let r = sts2_core::resolve_choice_atomic_apply(&mut s, &[0]);
    assert_eq!(r, StepResult::PendingChoice);
    assert!(stratagem_open(&s));
    let replay = s.enemy_side_replay.as_ref().expect("captured");
    assert!(matches!(replay.play, Some(CapturedAction::ResolveChoice { atomic: true, .. })));
    let jest = s.pending_choice.as_ref().unwrap().options.iter().position(|o| o.card_id == CardId::Jest).unwrap();
    let _ = sts2_core::resolve_choice_atomic_apply(&mut s, &[u8::try_from(jest).unwrap()]);
    assert!(s.enemy_side_replay.is_none());
    assert!(s.pending_choice.is_none());
}

/// A-2: Twin Strike into a Thorns enemy. Thorns hits back in
/// `BeforeDamageReceived` (`ThornsPower.cs`), before the first hit lands; that
/// is the player's first HP loss of the combat, and Centennial Puzzle's draws
/// reshuffle into Stratagem's grid right there. Rust ran both hits (and the
/// second Thorns) first, then opened the grid.
#[test]
fn centennial_puzzle_grid_opens_inside_a_cards_hits() {
    let mut s = fool_with_stratagem(RelicKind::CentennialPuzzle, &[100]);
    let enemy = s.enemy_uids[0];
    let pid = NonZeroU32::new(77).unwrap();
    s.powers.push(Power::new(pid, PowerKind::Thorns, 3));
    s.creatures.iter_mut().find(|c| c.id == enemy.0).unwrap().powers.push(PowerUid(pid));
    let i = push_hand(&mut s, CardId::TwinStrike);
    let r = sts2_core::apply(&mut s, Action::PlayCard { hand_index: i, target: Some(0) });
    assert_eq!(r, StepResult::PendingChoice);
    assert!(stratagem_open(&s));
    let replay = s.enemy_side_replay.as_ref().expect("captured inside the play");
    assert!(matches!(replay.play, Some(CapturedAction::PlayCard { .. })));
    assert_eq!(hp_of(&s, enemy), 100, "no hit landed when the grid opened");
    assert_eq!(s.player.current_hp, 77, "one Thorns");
    answer_with_jest(&mut s);
    assert_eq!(hp_of(&s, enemy), 90, "both hits land after the answer");
    assert_eq!(s.player.current_hp, 74);
    assert!(s.pending_choice.is_none());
    // The other two draws come after the pick, as C# awaits each `Draw`.
    assert_eq!(s.player.hand.len(), 3);
}

/// A-2 does not fire once Centennial Puzzle has drawn this combat: no
/// snapshot, the grid (none) and the play run as before.
#[test]
fn spent_centennial_puzzle_takes_no_capture() {
    let mut s = fool_with_stratagem(RelicKind::CentennialPuzzle, &[100]);
    s.relics.iter_mut().for_each(|r| r.counter = 1);
    let i = push_hand(&mut s, CardId::StrikeFool);
    let r = sts2_core::apply(&mut s, Action::PlayCard { hand_index: i, target: Some(0) });
    assert_eq!(r, StepResult::Advanced);
    assert!(s.enemy_side_replay.is_none());
    assert!(s.combat_log.card_death_capture.is_none());
}
