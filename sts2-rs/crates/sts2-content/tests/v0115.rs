//! Game build v0.115.0: every card, power, relic and core change against
//! v0.114.0, pinned on both builds where the old behaviour still holds.
//! Values from the decompiled `v0.115.0` / `v0.114.0` sources
//! (`Models.Cards`, `Models.Powers`, `Commands/MelodyCmd.cs`,
//! `Commands/CreatureCmd.cs`). Same harness as `v0114_fool.rs`.

use smallvec::SmallVec;
use std::num::NonZeroU32;

use sts2_content::cards::dispatch as content_dispatch;
use sts2_content::cards::v0111::card_pod_for;
use sts2_core::cards::{CardId, CardTag, CardType, TargetType, VarKey};
use sts2_core::fool;
use sts2_core::hooks::{CreatureRef, TurnSideCtx, ValueProps};
use sts2_core::potions::CharacterId;
use sts2_core::{
    CardUid, CombatPhase, CombatState, Creature, CreatureUid, GameVersion, IntentHistory,
    MonsterId, MonsterKind, PowerKind, PowerUid, RelicKind, Side,
};

const V114: GameVersion = GameVersion::V0_114_0;
const V115: GameVersion = GameVersion::V0_115_0;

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

/// The Fool with one arrow, 20 energy, against `enemies` Nibbits of 200 HP.
fn fresh_vs(version: GameVersion, enemies: u32) -> CombatState {
    content_dispatch::ensure_installed();
    sts2_content::relics::dispatch::ensure_installed();
    let mut state = CombatState {
        game_version: version,
        ..CombatState::default()
    };
    for raw in 1..=enemies {
        let _ = add_enemy(&mut state, raw, 200);
    }
    state.player.current_hp = 80;
    state.player.max_hp = 80;
    state.player.energy = 20;
    state.player.max_energy = 3;
    state.player.character = Some(CharacterId::Fool);
    let _ = state.init_player_creature();
    state.phase = CombatPhase::PlayerPlayPhase;
    state
}

fn fresh(version: GameVersion) -> CombatState {
    fresh_vs(version, 1)
}

fn new_card(state: &mut CombatState, id: CardId, upgraded: bool) -> CardUid {
    let raw = u32::try_from(state.cards.len() + 1).expect("u32");
    let uid = CardUid::new(raw).expect("nz");
    let mut card = card_pod_for(id, upgraded, state.game_version).expect("spec");
    card.uid = uid;
    state.cards.push(card);
    uid
}

fn push_hand(state: &mut CombatState, id: CardId, upgraded: bool) -> u8 {
    let uid = new_card(state, id, upgraded);
    state.player.hand.push(uid);
    u8::try_from(state.player.hand.len() - 1).expect("u8")
}

fn push_draw(state: &mut CombatState, id: CardId, n: usize) {
    for _ in 0..n {
        let uid = new_card(state, id, false);
        state.player.draw.push(uid);
    }
}

fn play(state: &mut CombatState, id: CardId, upgraded: bool, target: Option<u8>) -> CardUid {
    let i = push_hand(state, id, upgraded);
    let uid = state.player.hand[usize::from(i)];
    let r = sts2_core::combat_loop::play_card(state, i, target);
    assert_ne!(r, sts2_core::StepResult::IllegalPlay, "{id:?}");
    uid
}

fn power(state: &mut CombatState, kind: PowerKind, amount: i32) -> PowerUid {
    fool::apply_to_player(state, kind, amount);
    *state
        .player_power_uids()
        .iter()
        .rfind(|u| state.powers.get_by_id(u.0).is_some_and(|p| p.kind == kind))
        .expect("applied")
}

fn enemy_power(state: &mut CombatState, slot: usize, kind: PowerKind, amount: i32) {
    let e = state.enemy_uids[slot];
    sts2_core::card_effects::apply_power_to_creature(state, e, kind, amount);
}

fn enemy_power_amount(state: &CombatState, slot: usize, kind: PowerKind) -> i32 {
    let e = state.enemy_uids[slot];
    let c = state.creatures.iter().find(|c| c.id == e.0).expect("enemy");
    c.powers
        .iter()
        .filter_map(|u| state.powers.get_by_id(u.0))
        .filter(|p| p.kind == kind)
        .map(|p| p.amount)
        .sum()
}

fn hp(state: &CombatState, slot: usize) -> i32 {
    let e = state.enemy_uids[slot];
    state
        .creatures
        .iter()
        .find(|c| c.id == e.0)
        .expect("enemy")
        .current_hp
}

fn set_hp(state: &mut CombatState, slot: usize, hp: i32) {
    let e = state.enemy_uids[slot];
    state
        .creatures
        .iter_mut()
        .find(|c| c.id == e.0)
        .expect("enemy")
        .current_hp = hp;
}

fn add_relic(state: &mut CombatState, kind: RelicKind) {
    let id = NonZeroU32::new(500 + u32::try_from(state.relics.len()).expect("u32")).expect("nz");
    state.relics.push(sts2_core::Relic {
        id,
        kind,
        counter: 0,
        is_wax: false,
        is_melted: false,
    });
}

fn count_in(state: &CombatState, pile: &[CardUid], id: CardId) -> usize {
    pile.iter()
        .filter(|u| state.cards[u.get() as usize - 1].card_id == id)
        .count()
}

fn end_player_turn(state: &mut CombatState) {
    sts2_core::hooks::dispatch_after_turn_end(state, &TurnSideCtx { side: Side::Player });
    sts2_core::hooks::dispatch_after_turn_end(state, &TurnSideCtx { side: Side::Enemy });
}

// ───────────────────────────── card values ─────────────────────────────

/// `(id, cost, damage, block)` of the plain card and of the upgraded one, for
/// every card whose constructor or `DynamicVar` numbers v0.115.0 changed.
#[test]
fn card_numbers_match_the_v0115_constructors() {
    content_dispatch::ensure_installed();
    type Row = (CardId, (i8, i32, i32), (i8, i32, i32));
    let rows: [Row; 22] = [
        (CardId::ArrowStab, (2, 14, 0), (2, 17, 0)),
        (CardId::BlossomShot, (2, 14, 0), (2, 18, 0)),
        (CardId::ChoChorus, (2, 0, 10), (2, 0, 14)),
        (CardId::Coda, (6, 45, 0), (6, 60, 0)),
        (CardId::EpicRetrieval, (2, 16, 0), (2, 21, 0)),
        (CardId::Growth, (1, 0, 9), (1, 0, 12)),
        (CardId::HarmonicShield, (1, 0, 5), (1, 0, 7)),
        (CardId::HobblingShot, (1, 12, 0), (1, 14, 0)),
        (CardId::LockedIn, (0, 0, 0), (0, 0, 0)),
        (CardId::Nail, (2, 25, 0), (2, 30, 0)),
        (CardId::SimpletonCard, (1, 0, 0), (1, 0, 0)),
        (CardId::SteadyCadence, (0, 0, 0), (0, 0, 0)),
        (CardId::Timber, (3, 22, 0), (3, 27, 0)),
        (CardId::TrickShot, (1, 13, 0), (1, 15, 0)),
        (CardId::TuneCard, (2, 0, 0), (2, 0, 0)),
        (CardId::TwinShot, (1, 8, 0), (1, 11, 0)),
        (CardId::ViolentChordCard, (0, 0, 0), (0, 0, 0)),
        (CardId::YahCard, (1, 0, 0), (0, 0, 0)),
        (CardId::BlightStrike, (1, 9, 0), (1, 11, 0)),
        (CardId::DeathMarch, (0, 4, 0), (0, 6, 0)),
        (CardId::Fear, (1, 0, 0), (1, 0, 0)),
        (CardId::Sow, (2, 12, 0), (2, 16, 0)),
    ];
    for (id, base, up) in rows {
        for (upgraded, want) in [(false, base), (true, up)] {
            let c = card_pod_for(id, upgraded, V115).expect("spec");
            assert_eq!(
                (c.cost.base(), c.base_damage, c.base_block),
                want,
                "{id:?} up={upgraded}"
            );
        }
    }
}

#[test]
fn card_types_targets_and_keywords_changed() {
    use sts2_core::card_effects::{card_ethereal_inst, card_exhausts_inst};
    content_dispatch::ensure_installed();
    let pod = |id, up, v| card_pod_for(id, up, v).expect("spec");
    let cadence = pod(CardId::SteadyCadence, false, V115);
    assert_eq!(
        (cadence.card_type, cadence.target_type),
        (CardType::Skill, TargetType::Self_)
    );
    assert_eq!(
        pod(CardId::SteadyCadence, false, V114).card_type,
        CardType::Attack
    );
    // SteadyCadence and LockedIn exhaust until upgraded; Optimism never does.
    for (id, plain, up) in [
        (CardId::SteadyCadence, true, false),
        (CardId::LockedIn, true, false),
        (CardId::Optimism, false, false),
    ] {
        assert_eq!(card_exhausts_inst(&pod(id, false, V115)), plain, "{id:?}");
        assert_eq!(card_exhausts_inst(&pod(id, true, V115)), up, "{id:?}+");
    }
    assert!(card_exhausts_inst(&pod(CardId::Optimism, false, V114)));
    assert!(!card_exhausts_inst(&pod(CardId::LockedIn, false, V114)));
    let fear = pod(CardId::Fear, false, V115);
    assert_eq!(fear.card_type, CardType::Skill);
    assert!(card_ethereal_inst(&fear));
    assert_eq!(pod(CardId::Fear, false, V114).card_type, CardType::Attack);
}

// ───────────────────────────── Fool cards ─────────────────────────────

/// The self-applied power amounts that changed, on both builds.
#[test]
fn power_card_amounts() {
    for (id, kind, v114, v115) in [
        (CardId::LullabyCard, PowerKind::Lullaby, (12, 16), (16, 20)),
        (CardId::TuneCard, PowerKind::Tune, (1, 2), (8, 11)),
        (CardId::YahCard, PowerKind::Yah, (1, 2), (1, 1)),
        (CardId::ShowOffCard, PowerKind::ShowOff, (2, 3), (3, 4)),
        // Only their costs changed.
        (
            CardId::ViolentChordCard,
            PowerKind::ViolentChord,
            (7, 9),
            (7, 9),
        ),
        (CardId::SimpletonCard, PowerKind::Simpleton, (1, 2), (1, 2)),
    ] {
        for (v, (base, up)) in [(V114, v114), (V115, v115)] {
            for (upgraded, want) in [(false, base), (true, up)] {
                let mut s = fresh(v);
                play(&mut s, id, upgraded, None);
                assert_eq!(
                    fool::player_power_amount(&s, kind),
                    want,
                    "{v:?} {id:?} up={upgraded}"
                );
            }
        }
    }
}

/// Each gain is its own `GainBlock`, so Stretch (taken for the whole card
/// play) and Dexterity add to every one of the `1 + MelodyCount`.
#[test]
fn harmonic_shield_gains_block_once_more_per_melody() {
    for (up, per) in [(false, 5), (true, 7)] {
        let mut s = fresh(V115);
        play(&mut s, CardId::HarmonicShield, up, None);
        assert_eq!(s.player.block, per, "no melody: one gain");

        let mut s = fresh(V115);
        play(&mut s, CardId::WahCho, false, Some(0));
        let before = s.player.block;
        play(&mut s, CardId::HarmonicShield, up, None);
        assert_eq!(s.player.block - before, 3 * per, "two melodies: three");

        let mut s = fresh(V115);
        play(&mut s, CardId::WahCho, false, Some(0));
        let before = s.player.block;
        power(&mut s, PowerKind::Stretch, 4);
        power(&mut s, PowerKind::Dexterity, 1);
        play(&mut s, CardId::HarmonicShield, up, None);
        assert_eq!(s.player.block - before, 3 * (per + 5), "up={up}");
        assert_eq!(fool::player_power_amount(&s, PowerKind::Stretch), 0);
    }
    // v0.114.0: one gain of 4 + 4 x melodies, so Stretch counts once.
    let mut s = fresh(V114);
    play(&mut s, CardId::WahCho, false, Some(0));
    let before = s.player.block;
    power(&mut s, PowerKind::Stretch, 4);
    play(&mut s, CardId::HarmonicShield, false, None);
    assert_eq!(s.player.block - before, 12 + 4);
}

#[test]
fn steady_cadence_draws_per_melody_then_loses_them() {
    let mut s = fresh(V115);
    push_draw(&mut s, CardId::StrikeFool, 6);
    play(&mut s, CardId::WahChoKi, false, Some(0));
    assert_eq!(fool::melodies_this_turn(&s), 3);
    s.player.hand.clear(); // WahChoKi's own draw
    let hp0 = hp(&s, 0);
    let uid = play(&mut s, CardId::SteadyCadence, false, None);
    assert_eq!(s.player.hand.len(), 3);
    assert_eq!(hp(&s, 0), hp0, "no attack");
    assert!(s.player.exhaust.contains(&uid));
    assert_eq!(fool::melodies_this_turn(&s), 0);
    for tag in CardTag::MELODY {
        assert!(!fool::played_this_turn(&s, tag), "{tag:?} is lost");
    }
    // Without a melody it draws nothing; the upgrade does not exhaust.
    let uid = play(&mut s, CardId::SteadyCadence, true, None);
    assert_eq!(s.player.hand.len(), 3);
    assert!(s.player.discard.contains(&uid));
}

/// What "this turn" reads after a loss: payoff cards count the notes held.
#[test]
fn payoff_cards_count_only_the_melodies_held() {
    let mut s = fresh(V115);
    play(&mut s, CardId::WahChoKi, false, Some(0));
    let i = push_hand(&mut s, CardId::Coda, false);
    let coda = s.player.hand[usize::from(i)];
    assert_eq!(sts2_core::hooks::effective_card_cost(&s, coda), 0);
    fool::lose_all_melodies(&mut s);
    assert_eq!(sts2_core::hooks::effective_card_cost(&s, coda), 6);
    s.player.hand.clear();

    play(&mut s, CardId::KiWhip, false, Some(0));
    assert_eq!(fool::melodies_this_turn(&s), 1);
    let before = s.player.block;
    play(&mut s, CardId::HarmonicShield, false, None);
    assert_eq!(s.player.block - before, 10);
}

/// `MelodyCmd.IsFirstPlayOfMelody` starts over with the melodies: the
/// first-note powers pay again in the same turn, and the second note of a run
/// still pays nothing.
#[test]
fn first_note_powers_pay_again_after_a_loss() {
    let run = |kinds: &[(PowerKind, i32)]| {
        let mut s = fresh(V115);
        push_draw(&mut s, CardId::DefendFool, 20);
        for &(k, n) in kinds {
            power(&mut s, k, n);
        }
        // Song Path: the card itself gives no block to subtract below.
        let mut marks = Vec::new();
        for step in 0..4 {
            if step == 2 {
                fool::lose_all_melodies(&mut s);
            }
            let (b, d, a) = (
                s.player.block,
                s.player.draw.len(),
                fool::player_power_amount(&s, PowerKind::Aim),
            );
            play(&mut s, CardId::WahChoKi, false, Some(0));
            marks.push((
                s.player.block - b,
                d - s.player.draw.len(),
                fool::player_power_amount(&s, PowerKind::Aim) - a,
            ));
        }
        marks
    };
    let plain = run(&[]);
    let diff = |m: &[(i32, usize, i32)]| -> Vec<(i32, usize, i32)> {
        m.iter()
            .zip(&plain)
            .map(|(x, p)| (x.0 - p.0, x.1 - p.1, x.2 - p.2))
            .collect()
    };
    // SongPath (Cho): block on plays 0 and 2.
    let m = run(&[(PowerKind::SongPath, 4)]);
    assert_eq!(diff(&m), [(4, 0, 0), (0, 0, 0), (4, 0, 0), (0, 0, 0)]);
    // Tune (Ki): Aim.
    let m = run(&[(PowerKind::Tune, 8)]);
    assert_eq!(diff(&m), [(0, 0, 8), (0, 0, 0), (0, 0, 8), (0, 0, 0)]);
    // Motif: one card per new note, three at once here.
    let m = run(&[(PowerKind::Motif, 1)]);
    assert_eq!(diff(&m), [(0, 3, 0), (0, 0, 0), (0, 3, 0), (0, 0, 0)]);
    // Lullaby: once per completion of all three.
    let m = run(&[(PowerKind::Lullaby, 16)]);
    assert_eq!(diff(&m), [(16, 0, 0), (0, 0, 0), (16, 0, 0), (0, 0, 0)]);
}

/// `LostLutePower`: a free copy per new note; a second run's notes are new.
#[test]
fn lost_lute_plays_again_after_a_loss() {
    let mut s = fresh(V115);
    push_draw(&mut s, CardId::DefendFool, 6);
    power(&mut s, PowerKind::LostLute, 1);
    play(&mut s, CardId::KiWhip, false, Some(0));
    assert_eq!(s.player.draw.len(), 5);
    play(&mut s, CardId::KiWhip, false, Some(0));
    assert_eq!(s.player.draw.len(), 5);
    fool::lose_all_melodies(&mut s);
    play(&mut s, CardId::KiWhip, false, Some(0));
    assert_eq!(s.player.draw.len(), 4);
}

#[test]
fn conductors_baton_fires_once_per_completion() {
    let counter = |s: &CombatState| {
        s.relics
            .iter()
            .find(|r| r.kind == RelicKind::ConductorsBaton)
            .expect("baton")
            .counter
    };
    let mut s = fresh(V115);
    add_relic(&mut s, RelicKind::ConductorsBaton);
    play(&mut s, CardId::WahCho, false, Some(0));
    assert_eq!(counter(&s), 0);
    play(&mut s, CardId::KiWhip, false, Some(0));
    assert_eq!(counter(&s), 0b1);
    assert_eq!(fool::player_power_amount(&s, PowerKind::ConductorsBaton), 1);
    fool::lose_all_melodies(&mut s);
    play(&mut s, CardId::WahCho, false, Some(0));
    assert_eq!(counter(&s), 0b1, "the second run is not complete");
    play(&mut s, CardId::KiWhip, false, Some(0));
    assert_eq!(counter(&s), 0b11);
    let _ = sts2_core::relic_effects::dispatch_before_side_turn_start(&mut s, Side::Player);
    assert_eq!(counter(&s), 0);
}

/// SteadyCadence's own play order: its draw sees the melodies, the loss comes
/// after, and the next three notes complete a second time.
#[test]
fn steady_cadence_lets_lullaby_pay_twice() {
    let mut s = fresh(V115);
    power(&mut s, PowerKind::Lullaby, 16);
    let mut gained = Vec::new();
    for id in [CardId::WahChoKi, CardId::SteadyCadence, CardId::WahChoKi] {
        let b = s.player.block;
        play(&mut s, id, false, (id == CardId::WahChoKi).then_some(0));
        gained.push(s.player.block - b);
    }
    assert_eq!(gained[1], 0);
    assert_eq!(gained[0], gained[2]);
    assert!(gained[0] >= 16);
}

#[test]
fn violent_chord_hits_one_random_enemy() {
    for (v, hits) in [(V114, 3), (V115, 1)] {
        let mut seen = std::collections::BTreeSet::new();
        for seed in 0..24 {
            let mut s = fresh_vs(v, 3);
            s.run_rng = sts2_core::run_rng_set::RunRngSet::new(seed);
            power(&mut s, PowerKind::ViolentChord, 7);
            // Wah Touch itself hits enemy 0; compare with a run without it.
            let mut base = fresh_vs(v, 3);
            let targets = s.run_rng.combat_targets.counter();
            play(&mut s, CardId::WahTouch, false, Some(0));
            play(&mut base, CardId::WahTouch, false, Some(0));
            let hit: Vec<usize> = (0..3).filter(|&i| hp(&base, i) - hp(&s, i) == 7).collect();
            assert_eq!(hit.len(), hits, "{v:?}");
            assert_eq!(
                s.run_rng.combat_targets.counter() - targets,
                u32::from(v == V115),
                "{v:?}: one CombatTargets draw"
            );
            seen.insert(hit);
            // The second Wah of the turn pays nothing.
            let (a, b) = (hp(&s, 1), hp(&s, 2));
            play(&mut s, CardId::WahTouch, false, Some(0));
            assert_eq!((hp(&s, 1), hp(&s, 2)), (a, b));
        }
        assert_eq!(seen.len(), if v == V115 { 3 } else { 1 });
    }
}

#[test]
fn tune_gives_aim_instead_of_an_upgrade() {
    let mut s = fresh(V115);
    power(&mut s, PowerKind::Tune, 8);
    let i = push_hand(&mut s, CardId::StrikeFool, false);
    let strike = s.player.hand[usize::from(i)];
    play(&mut s, CardId::KiWhip, false, Some(0));
    assert_eq!(fool::player_power_amount(&s, PowerKind::Aim), 8);
    assert!(!s.cards[strike.get() as usize - 1].upgraded);
}

/// `YahPower`: every dislodged arrow pays, not the turn's first alone.
#[test]
fn yah_pays_for_every_arrow() {
    for (v, paid) in [(V114, 1), (V115, 2)] {
        let mut s = fresh(v);
        s.round = 1; // v0.114.0 keeps the turn it last paid
        power(&mut s, PowerKind::Yah, 1);
        // Two slots; the bare state holds none.
        fool::gain_arrow_slot(&mut s);
        fool::gain_arrow_slot(&mut s);
        let e = s.enemy_uids[0];
        play(&mut s, CardId::QuickShot, false, Some(0));
        play(&mut s, CardId::QuickShot, false, Some(0));
        assert_eq!(fool::arrows_in(&s, e), 2, "{v:?}");
        let energy = s.player.energy;
        fool::dislodge_arrow(&mut s, e);
        fool::dislodge_arrow(&mut s, e);
        assert_eq!(s.player.energy - energy, paid, "{v:?}");
    }
}

#[test]
fn optimism_draws_cards_per_sadness() {
    for (v, up, drawn) in [(V114, true, 2), (V115, false, 2), (V115, true, 4)] {
        let mut s = fresh(v);
        push_draw(&mut s, CardId::StrikeFool, 6);
        let _ = push_hand(&mut s, CardId::Sadness, false);
        let _ = push_hand(&mut s, CardId::Sadness, false);
        let uid = play(&mut s, CardId::Optimism, up, None);
        assert_eq!(s.player.hand.len(), drawn, "{v:?} up={up}");
        assert_eq!(
            s.player.discard.contains(&uid),
            v == V115 || up,
            "{v:?} up={up}"
        );
    }
}

#[test]
fn anguish_upgrade_adds_two_per_sadness() {
    for (v, up, per) in [
        (V114, false, 6),
        (V114, true, 7),
        (V115, false, 6),
        (V115, true, 8),
    ] {
        let mut s = fresh(v);
        play(&mut s, CardId::BrightenUp, false, None);
        let sadness = count_in(&s, &s.player.hand.clone(), CardId::Sadness);
        assert_eq!(sadness, 2);
        let before = hp(&s, 0);
        play(&mut s, CardId::Anguish, up, Some(0));
        assert_eq!(before - hp(&s, 0), 3 * per, "{v:?} up={up}");
    }
}

#[test]
fn changed_attacks_deal_their_new_damage() {
    for (id, base, up) in [
        (CardId::ArrowStab, 14, 17),
        (CardId::BlossomShot, 14, 18),
        (CardId::HobblingShot, 12, 14),
        (CardId::TrickShot, 13, 15),
        (CardId::TwinShot, 16, 22),
        (CardId::EpicRetrieval, 16, 21),
        (CardId::Timber, 22, 27),
    ] {
        for (upgraded, want) in [(false, base), (true, up)] {
            let mut s = fresh(V115);
            play(&mut s, id, upgraded, Some(0));
            assert_eq!(200 - hp(&s, 0), want, "{id:?} up={upgraded}");
        }
    }
    // Nail needs an arrow in the target.
    for (upgraded, want) in [(false, 25), (true, 30)] {
        let mut s = fresh(V115);
        play(&mut s, CardId::QuickShot, false, Some(0));
        let before = hp(&s, 0);
        play(&mut s, CardId::Nail, upgraded, Some(0));
        assert_eq!(before - hp(&s, 0), want, "Nail up={upgraded}");
    }
    let mut s = fresh(V115);
    play(&mut s, CardId::WahChoKi, false, Some(0));
    let (before, energy) = (hp(&s, 0), s.player.energy);
    play(&mut s, CardId::Coda, false, Some(0));
    assert_eq!(before - hp(&s, 0), 45);
    assert_eq!(s.player.energy, energy, "6 - 2 x 3 melodies");
}

#[test]
fn cho_chorus_and_growth_block() {
    for (id, base, up) in [(CardId::ChoChorus, 10, 14), (CardId::Growth, 9, 12)] {
        for (upgraded, want) in [(false, base), (true, up)] {
            let mut s = fresh(V115);
            play(&mut s, id, upgraded, None);
            assert_eq!(s.player.block, want, "{id:?} up={upgraded}");
        }
    }
}

/// `LockedIn.cs`: free, and only the plain card exhausts.
#[test]
fn locked_in_is_free_and_exhausts_until_upgraded() {
    for up in [false, true] {
        let mut s = fresh(V115);
        push_draw(&mut s, CardId::QuickShot, 1);
        let energy = s.player.energy;
        let uid = play(&mut s, CardId::LockedIn, up, None);
        assert_eq!(s.player.energy, energy);
        assert_eq!(count_in(&s, &s.player.hand.clone(), CardId::QuickShot), 1);
        assert_eq!(s.player.exhaust.contains(&uid), !up);
    }
}

// ───────────────────────────── Fool powers ─────────────────────────────

/// `DislikeYouPower`: a Shot aimed at its owner takes the bonus and spends the
/// power; attacks that are not Shots leave it, and so does the turn's end.
#[test]
fn dislike_you_waits_for_a_shot() {
    let mut s = fresh(V115);
    enemy_power(&mut s, 0, PowerKind::DislikeYou, 50);
    play(&mut s, CardId::StrikeFool, false, Some(0));
    end_player_turn(&mut s);
    assert_eq!(enemy_power_amount(&s, 0, PowerKind::DislikeYou), 50);
    let before = hp(&s, 0);
    // Twin Shot is one command: both hits of 8 take the 50%.
    play(&mut s, CardId::TwinShot, false, Some(0));
    assert_eq!(before - hp(&s, 0), 24);
    assert_eq!(enemy_power_amount(&s, 0, PowerKind::DislikeYou), 0);

    let mut s = fresh(V114);
    enemy_power(&mut s, 0, PowerKind::DislikeYou, 50);
    play(&mut s, CardId::TwinShot, false, Some(0));
    assert_eq!(enemy_power_amount(&s, 0, PowerKind::DislikeYou), 50);
    end_player_turn(&mut s);
    assert_eq!(enemy_power_amount(&s, 0, PowerKind::DislikeYou), 0);
}

/// A Shot at someone else leaves it on.
#[test]
fn dislike_you_ignores_a_shot_at_another_enemy() {
    let mut s = fresh_vs(V115, 2);
    enemy_power(&mut s, 0, PowerKind::DislikeYou, 50);
    play(&mut s, CardId::QuickShot, false, Some(1));
    assert_eq!(enemy_power_amount(&s, 0, PowerKind::DislikeYou), 50);
}

/// The two Shots that run their own attack command: BlossomShot spends the
/// power as a single-target command, RainShot removes it by hand.
#[test]
fn blossom_shot_and_rain_shot_spend_dislike_you() {
    for id in [CardId::BlossomShot, CardId::RainShot] {
        let mut plain = fresh_vs(V115, 2);
        play(&mut plain, id, false, Some(0));
        let mut s = fresh_vs(V115, 2);
        enemy_power(&mut s, 0, PowerKind::DislikeYou, 50);
        enemy_power(&mut s, 1, PowerKind::DislikeYou, 50);
        play(&mut s, id, false, Some(0));
        assert_eq!(
            200 - hp(&s, 0),
            (200 - hp(&plain, 0)) * 3 / 2,
            "{id:?}: bonus on the target"
        );
        assert_eq!(
            enemy_power_amount(&s, 0, PowerKind::DislikeYou),
            0,
            "{id:?}"
        );
        assert_eq!(
            enemy_power_amount(&s, 1, PowerKind::DislikeYou),
            50,
            "{id:?}"
        );
    }
    let mut s = fresh(V114);
    enemy_power(&mut s, 0, PowerKind::DislikeYou, 50);
    play(&mut s, CardId::RainShot, false, Some(0));
    assert_eq!(enemy_power_amount(&s, 0, PowerKind::DislikeYou), 50);
}

#[test]
fn ki_verse_and_show_off_outlast_the_turn() {
    for (v, left) in [(V114, 0), (V115, 1)] {
        for kind in [PowerKind::KiVerse, PowerKind::ShowOff] {
            let mut s = fresh(v);
            power(&mut s, kind, 1);
            end_player_turn(&mut s);
            assert_eq!(fool::player_power_amount(&s, kind), left, "{v:?} {kind:?}");
        }
    }
}

/// Show Off played, then `f`; returns (the card's IncreasedAim, powers left).
fn show_off_then(s: &mut CombatState, f: impl Fn(&mut CombatState)) -> (i32, i32) {
    let card = play(s, CardId::ShowOffCard, false, None);
    f(s);
    (
        s.cards[card.get() as usize - 1].combat_var(VarKey::Generic),
        fool::player_power_amount(s, PowerKind::ShowOff),
    )
}

/// `ShowOffPower`: the next Shot settles it, by a kill (+3 Aim on the card)
/// or without one. Any other card, even one that kills, leaves it waiting.
#[test]
fn show_off_is_settled_by_the_next_shot() {
    // A Shot that kills.
    let mut s = fresh_vs(V115, 2);
    set_hp(&mut s, 0, 5);
    let r = show_off_then(&mut s, |s| {
        play(s, CardId::QuickShot, false, Some(0));
    });
    assert_eq!(r, (3, 0));

    // A Shot that does not.
    let mut s = fresh_vs(V115, 2);
    let r = show_off_then(&mut s, |s| {
        play(s, CardId::QuickShot, false, Some(0));
    });
    assert_eq!(r, (0, 0));

    // A Strike that kills: no Shot, no gain, the power stays.
    let mut s = fresh_vs(V115, 2);
    set_hp(&mut s, 0, 1);
    let r = show_off_then(&mut s, |s| {
        play(s, CardId::StrikeFool, false, Some(0));
    });
    assert_eq!(r, (0, 3));
    // On v0.114.0 any kill of the turn paid.
    let mut s = fresh_vs(V114, 2);
    set_hp(&mut s, 0, 1);
    let r = show_off_then(&mut s, |s| {
        play(s, CardId::StrikeFool, false, Some(0));
    });
    assert_eq!(r, (2, 0));
}

/// `ShowOffPower.CountsAsKill`: a Minion counts now, an Illusion never does.
#[test]
fn show_off_counts_minions_but_not_illusions() {
    for (kind, want) in [(PowerKind::Minion, 3), (PowerKind::Illusion, 0)] {
        let mut s = fresh_vs(V115, 2);
        enemy_power(&mut s, 0, kind, 1);
        set_hp(&mut s, 0, 5);
        let r = show_off_then(&mut s, |s| {
            play(s, CardId::QuickShot, false, Some(0));
        });
        assert_eq!(r, (want, 0), "{kind:?}");
    }
}

/// Two Show Offs wait together, and one Shot settles both.
#[test]
fn one_shot_settles_every_show_off() {
    let mut s = fresh_vs(V115, 2);
    set_hp(&mut s, 0, 5);
    let a = play(&mut s, CardId::ShowOffCard, false, None);
    let b = play(&mut s, CardId::ShowOffCard, true, None);
    play(&mut s, CardId::QuickShot, false, Some(0));
    let aim = |u: CardUid| s.cards[u.get() as usize - 1].combat_var(VarKey::Generic);
    assert_eq!((aim(a), aim(b)), (3, 4));
    assert_eq!(fool::player_power_amount(&s, PowerKind::ShowOff), 0);
}

/// `CompostPower.AfterDeath` no longer asks whose side died.
#[test]
fn compost_pays_for_a_pets_death_too() {
    for (v, paid) in [(V114, 0), (V115, 2)] {
        let mut s = fresh(v);
        power(&mut s, PowerKind::Compost, 2);
        s.summon_osty(5).expect("osty");
        let energy = s.player.energy;
        sts2_core::combat_loop::apply_damage_to_player(
            &mut s,
            CreatureRef::Enemy(CreatureUid::new(1).expect("nz")),
            9,
            ValueProps::MOVE,
            None,
        );
        assert_eq!(s.player.energy - energy, paid, "{v:?}");
    }
    let mut s = fresh_vs(V115, 2);
    power(&mut s, PowerKind::Compost, 2);
    set_hp(&mut s, 0, 1);
    let energy = s.player.energy;
    play(&mut s, CardId::StrikeFool, false, Some(0));
    assert_eq!(s.player.energy, energy - 1 + 2, "an enemy's still does");
}

// ─────────────────────────── Necrobinder cards ───────────────────────────

#[test]
fn fear_only_applies_vulnerable() {
    for (v, up, lost, vuln) in [(V114, false, 7, 1), (V115, false, 0, 2), (V115, true, 0, 3)] {
        let mut s = fresh(v);
        play(&mut s, CardId::Fear, up, Some(0));
        assert_eq!(200 - hp(&s, 0), lost, "{v:?} up={up}");
        assert_eq!(
            enemy_power_amount(&s, 0, PowerKind::Vulnerable),
            vuln,
            "{v:?} up={up}"
        );
    }
}

#[test]
fn necrobinder_attack_numbers() {
    for (up, march, blight, sow) in [(false, 4 + 2 * 4, 9, 12), (true, 6 + 2 * 6, 11, 16)] {
        let mut s = fresh(V115);
        push_draw(&mut s, CardId::StrikeFool, 2);
        assert_eq!(sts2_core::cards::draw_via_state(&mut s, 2), 2);
        play(&mut s, CardId::DeathMarch, up, Some(0));
        assert_eq!(200 - hp(&s, 0), march, "DeathMarch up={up}");

        let mut s = fresh(V115);
        play(&mut s, CardId::BlightStrike, up, Some(0));
        assert_eq!(200 - hp(&s, 0), blight, "BlightStrike up={up}");

        let mut s = fresh_vs(V115, 2);
        play(&mut s, CardId::Sow, up, None);
        assert_eq!(
            (200 - hp(&s, 0), 200 - hp(&s, 1)),
            (sow, sow),
            "Sow up={up}"
        );
    }
}

#[test]
fn sculpting_strike_plus_picks_two_cards() {
    use sts2_core::card_effects::card_ethereal_inst;
    let ethereal = |s: &CombatState, id: CardId| {
        s.cards
            .iter()
            .filter(|c| c.card_id == id && card_ethereal_inst(c))
            .count()
    };
    let hand = [CardId::StrikeFool, CardId::DefendFool, CardId::QuickShot];
    for (v, up, picks) in [(V114, true, 1), (V115, false, 1), (V115, true, 2)] {
        let mut s = fresh(v);
        for id in hand {
            let _ = push_hand(&mut s, id, false);
        }
        play(&mut s, CardId::SculptingStrike, up, Some(0));
        let pc = s.pending_choice.as_ref().expect("the Ethereal pick");
        assert_eq!((pc.min_select, pc.max_select), (picks, picks), "{v:?}");
        let sel: &[u8] = if picks == 2 { &[0, 2] } else { &[2] };
        let _ = sts2_core::resolve_choice_atomic_apply(&mut s, sel);
        assert_eq!(ethereal(&s, CardId::StrikeFool), usize::from(picks == 2));
        assert_eq!(ethereal(&s, CardId::DefendFool), 0);
        assert_eq!(ethereal(&s, CardId::QuickShot), 1);
    }
    // No more candidates than picks: both taken unasked.
    let mut s = fresh(V115);
    for id in &hand[..2] {
        let _ = push_hand(&mut s, *id, false);
    }
    play(&mut s, CardId::SculptingStrike, true, Some(0));
    assert!(s.pending_choice.is_none());
    assert_eq!(ethereal(&s, CardId::StrikeFool), 1);
    assert_eq!(ethereal(&s, CardId::DefendFool), 1);
}

// ─────────────────────────── enemies and core ───────────────────────────

/// `CreatureCmd.Damage` computes the hit again after `BeforeDamageReceived`:
/// the Block Twine gives when Thorns kills the attacker soaks it, as it did
/// before v0.114.0 (6 - 5 = 1 HP lost there).
#[test]
fn block_gained_from_thorns_soaks_the_hit_again() {
    for (v, lost) in [(V114, 1), (V115, 0)] {
        let mut s = fresh(v);
        let foe = s.enemy_uids[0];
        play(&mut s, CardId::FoolishShot, false, Some(0));
        set_hp(&mut s, 0, 3);
        power(&mut s, PowerKind::Thorns, 3);
        add_relic(&mut s, RelicKind::Twine);
        s.player.block = 5;
        s.sync_creature_block_from_player();
        let before = s.player.current_hp;
        let _ = sts2_core::combat_loop::apply_damage_to_player(
            &mut s,
            CreatureRef::Enemy(foe),
            6,
            ValueProps::MOVE,
            None,
        );
        assert_eq!(hp(&s, 0), 0, "{v:?}");
        assert_eq!(before - s.player.current_hp, lost, "{v:?}");
    }
}

/// A Thorns reflection that leaves the attacker at 0 HP is a death: nothing
/// stands at 0 HP, and the hit still lands.
#[test]
fn thorns_kill_leaves_no_zero_hp_attacker_alive() {
    let mut s = fresh_vs(V115, 2);
    let foe = s.enemy_uids[0];
    set_hp(&mut s, 0, 3);
    power(&mut s, PowerKind::Thorns, 3);
    let before = s.player.current_hp;
    let _ = sts2_core::combat_loop::apply_damage_to_player(
        &mut s,
        CreatureRef::Enemy(foe),
        6,
        ValueProps::MOVE,
        None,
    );
    assert_eq!(hp(&s, 0), 0);
    assert_eq!(before - s.player.current_hp, 6);
}

/// `TaintedPower` now leaves just before its owner's turn starts, so it still
/// works through the enemy turn's end.
#[test]
fn tainted_leaves_before_the_owners_turn_start() {
    for (v, after_enemy_turn) in [(V114, 0), (V115, 3)] {
        let mut s = fresh(v);
        power(&mut s, PowerKind::Tainted, 3);
        end_player_turn(&mut s);
        assert_eq!(
            fool::player_power_amount(&s, PowerKind::Tainted),
            after_enemy_turn,
            "{v:?}"
        );
        sts2_core::hooks::dispatch_before_side_turn_start(
            &mut s,
            &TurnSideCtx { side: Side::Enemy },
        );
        assert_eq!(
            fool::player_power_amount(&s, PowerKind::Tainted),
            after_enemy_turn
        );
        sts2_core::hooks::dispatch_before_side_turn_start(
            &mut s,
            &TurnSideCtx { side: Side::Player },
        );
        assert_eq!(fool::player_power_amount(&s, PowerKind::Tainted), 0);
    }
}

/// v0.114.0 hashes and the wire carry none of the new state until something
/// puts it there.
#[test]
fn a_turn_without_a_loss_keeps_the_older_state() {
    let mut s = fresh(V114);
    power(&mut s, PowerKind::Lullaby, 12);
    play(&mut s, CardId::WahChoKi, false, Some(0));
    play(&mut s, CardId::QuickShot, false, Some(0));
    let f = fool::fool(&s).expect("fool");
    assert!(f.melody.lost.is_empty());
    assert_eq!(f.lullaby_paid, 0);
    assert!(f.show_off.is_empty());
}
