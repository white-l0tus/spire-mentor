//! Fool melody cards (`MelodyCmd`, core lane's `sts2_core::fool`). Values
//! from the v0.113.0 decomp `Models.Cards/<Name>.cs`. Coda's and ChoLimbs'
//! cost reductions live in the core cost pipeline (`hooks::card_self_cost`).
use sts2_core::card_cx::CardCx;
use smallvec::SmallVec;
use sts2_core::card_effects::{self, deal_damage_player_to_enemy, EffectResult};
use sts2_core::cards::{CardTag, PileKind};
use sts2_core::fool;
use sts2_core::{CardUid, CombatState, CreatureUid, DrawThen, PowerKind};

use super::helpers::{apply_to_player, current_block, current_damage, damage_all_enemies, var};

fn target(t: Option<CreatureUid>, card: &str) -> CreatureUid {
    t.unwrap_or_else(|| panic!("{card}: AnyEnemy-targeted"))
}

/// `Coda.cs`: one attack (40, +15).
pub(crate) fn play_coda(state: &mut CardCx<'_>, t: Option<CreatureUid>) -> EffectResult {
    let t = target(t, "Coda");
    let _ = state.damage(t, state.base_damage());
    EffectResult::Resolved
}

/// `ChoLimbs.cs`: `GainBlock` (5, +2) twice.
pub(crate) fn play_cho_limbs(state: &mut CardCx<'_>, _t: Option<CreatureUid>) -> EffectResult {
    for _ in 0..2 {
        let b = current_block(state);
        let _ = card_effects::gain_block_player(state, b);
    }
    EffectResult::Resolved
}

/// `HarmonicShield.cs`: `GainBlock(0 + 5 (+2) x MelodiesThisTurn)`, Move.
pub(crate) fn play_harmonic_shield(
    state: &mut CardCx<'_>,
    _t: Option<CreatureUid>,
) -> EffectResult {
    // v0.115.0 `HarmonicShield.cs`: `1 + MelodyCount` (read once) separate
    // `GainBlock(Block)`, so every gain takes Stretch, Dexterity and the
    // block listeners of its own.
    if state.game_version >= sts2_core::GameVersion::V0_115_0 {
        for _ in 0..1 + fool::melodies_this_turn(state) {
            let b = current_block(state);
            let _ = card_effects::gain_block_player(state, b);
        }
        return EffectResult::Resolved;
    }
    // v0.114.0 `HarmonicShield.cs`: `CalculationBase(4) + 4 x` (both +2).
    let b = if state.game_version >= sts2_core::GameVersion::V0_114_0 {
        let per = var(state, 4, 6);
        per + per * fool::melodies_this_turn(state)
    } else {
        var(state, 5, 7) * fool::melodies_this_turn(state)
    };
    let _ = card_effects::gain_block_player(state, b);
    EffectResult::Resolved
}

/// `RhythmStrike.cs`: `1 + MelodiesThisTurn` hits of 4 (+1).
pub(crate) fn play_rhythm_strike(state: &mut CardCx<'_>, t: Option<CreatureUid>) -> EffectResult {
    let t = target(t, "RhythmStrike");
    let hits = sts2_core::card_effects::resolving_card_attack_hits(
        state,
        1 + fool::melodies_this_turn(state),
    );
    for _ in 0..hits {
        if !state
            .creatures
            .iter()
            .any(|c| c.id == t.0 && c.current_hp > 0)
        {
            break;
        }
        let _ = state.damage(t, state.base_damage());
    }
    EffectResult::Resolved
}

/// `SteadyCadence.cs`: attack (10, +3), then `Draw(MelodiesThisTurn)`.
///
/// v0.115.0: no attack; `Draw(MelodyCount)`, then `MelodyCmd.LoseAll`
/// ([`DrawThen::FoolLoseMelodies`] when the draw suspends). It loses them
/// with nothing to draw too.
pub(crate) fn play_steady_cadence(state: &mut CardCx<'_>, t: Option<CreatureUid>) -> EffectResult {
    if state.game_version >= sts2_core::GameVersion::V0_115_0 {
        let n = fool::melodies_this_turn(state);
        let was_suspended = state.pending_draw_resume.is_some();
        if n > 0 {
            let _ = sts2_core::cards::draw_via_state(state, n);
        }
        crate::cards::draw_then::after_draw(state, was_suspended, DrawThen::FoolLoseMelodies);
        return EffectResult::Resolved;
    }
    let t = target(t, "SteadyCadence");
    let _ = state.damage(t, state.base_damage());
    let n = fool::melodies_this_turn(state);
    if n > 0 {
        let was_suspended = state.pending_draw_resume.is_some();
        let _ = sts2_core::cards::draw_via_state(state, n);
        crate::cards::draw_then::after_draw(state, was_suspended, DrawThen::None);
    }
    EffectResult::Resolved
}

/// `KiRest.cs`: `EnergyNextTurn` 5 (+1); `RetainHand` 1 once Wah or Cho was
/// played this turn.
pub(crate) fn play_ki_rest(state: &mut CardCx<'_>, _t: Option<CreatureUid>) -> EffectResult {
    // v0.114.0 `KiRest.cs`: `EnergyVar(4)` (+1).
    let e = if state.game_version >= sts2_core::GameVersion::V0_114_0 {
        var(state, 4, 5)
    } else {
        var(state, 5, 6)
    };
    apply_to_player(state, PowerKind::EnergyNextTurn, e);
    if fool::played_this_turn(state, CardTag::Wah) || fool::played_this_turn(state, CardTag::Cho) {
        apply_to_player(state, PowerKind::RetainHand, 1);
    }
    EffectResult::Resolved
}

/// `WahBlast.cs`: all enemies, (14, +4) x 2 hits once Cho or Ki was played
/// this turn, else 1.
pub(crate) fn play_wah_blast(state: &mut CardCx<'_>, _t: Option<CreatureUid>) -> EffectResult {
    let twice =
        fool::played_this_turn(state, CardTag::Cho) || fool::played_this_turn(state, CardTag::Ki);
    let hits =
        sts2_core::card_effects::resolving_card_attack_hits(state, if twice { 2 } else { 1 });
    // `DamageCmd.Attack(Damage.BaseValue).WithHitCount(n)` reads the damage
    // once: a mid-attack upgrade (Dampen lifting when its caster dies to an
    // earlier hit) does not change the later hits.
    let damage = current_damage(state);
    for _ in 0..hits {
        if sts2_core::combat_loop::combat_is_ending(state) {
            break;
        }
        damage_all_enemies(state, damage);
    }
    EffectResult::Resolved
}

/// `WahSymphony.cs`: all enemies, `6 + 4 (+2) x` the player's cards (every
/// combat pile) carrying Wah, Cho or Ki.
pub(crate) fn play_wah_symphony(state: &mut CardCx<'_>, _t: Option<CreatureUid>) -> EffectResult {
    let p = &state.player;
    let notes = p
        .hand
        .iter()
        .chain(p.draw.iter())
        .chain(p.discard.iter())
        .chain(p.exhaust.iter())
        .chain(p.play.iter())
        .filter(|u| {
            let tags = state.cards[u.0.get() as usize - 1].tags;
            // v0.114.0 `WahSymphony.cs`: only Cho or Ki cards count.
            if state.game_version >= sts2_core::GameVersion::V0_114_0 {
                tags.contains(CardTag::Cho) || tags.contains(CardTag::Ki)
            } else {
                tags.has_melody()
            }
        })
        .count();
    let n = i32::try_from(notes).unwrap_or(i32::MAX);
    let dmg = 6 + var(state, 4, 6).saturating_mul(n);
    damage_all_enemies(state, dmg);
    EffectResult::Resolved
}

/// `ChoChorus.cs`: `GainBlock` (12, +3), then `CardCmd.AutoPlay` each hand
/// card carrying Wah or Ki (captured before the first play), in hand order,
/// suspending on a surfaced select as BeatDown does.
pub(crate) fn play_cho_chorus(state: &mut CardCx<'_>, _t: Option<CreatureUid>) -> EffectResult {
    let b = current_block(state);
    let _ = card_effects::gain_block_player(state, b);
    let list: SmallVec<[CardUid; 8]> = state
        .player
        .hand
        .iter()
        .copied()
        .filter(|u| {
            let tags = state.cards[u.0.get() as usize - 1].tags;
            tags.contains(CardTag::Wah) || tags.contains(CardTag::Ki)
        })
        .collect();
    autoplay_list(state, &list);
    EffectResult::Resolved
}

/// `CardCmd.AutoPlay(item, null)` over a fixed list, parking the rest of the
/// list on a surfaced select (resumed by [`autoplay_list_resume`]).
pub(crate) fn autoplay_list(state: &mut CombatState, cards: &[CardUid]) {
    for (i, &uid) in cards.iter().enumerate() {
        sts2_core::combat_loop::auto_play_specific_card_from_discard(state, uid, false);
        if let Some(resume) = state.pending_autoplay_resume.as_mut() {
            resume.continuation = Some(sts2_core::AutoPlayLoopCont {
                resume_fn: autoplay_list_resume,
                iters: 0,
                uids: cards[i + 1..].iter().copied().collect(),
                force_exhaust: false,
                then: None,
            });
            return;
        }
    }
}

fn autoplay_list_resume(state: &mut CombatState, cont: &sts2_core::AutoPlayLoopCont) {
    autoplay_list(state, &cont.uids);
}

/// `ChoKi.cs`: read Stretch, `GainBlock` (8, +3), then Stretch again by the
/// amount read (doubling it) when it was positive.
pub(crate) fn play_cho_ki(state: &mut CardCx<'_>, _t: Option<CreatureUid>) -> EffectResult {
    let stretch = state.player_power_amount(PowerKind::Stretch);
    let b = current_block(state);
    let _ = card_effects::gain_block_player(state, b);
    apply_to_player(state, PowerKind::Stretch, stretch);
    EffectResult::Resolved
}

/// `KiChant.cs`: with an empty draw pile `ShuffleIfNecessary`; with fewer
/// than 3 (+1) cards and a non-empty discard, `Shuffle` and put the cards
/// that were in the draw pile back on top in their order. Then
/// `FromCombatPile(Draw, 1, top 3 (+1))` to hand, and `CardCmd.Discard` the
/// other top cards still in the draw pile.
///
/// A Stratagem pick opened by the shuffle holds the offer until it resolves
/// ([`sts2_core::PostChoiceEffect::KiChantPick`]).
pub(crate) fn play_ki_chant(state: &mut CardCx<'_>, _t: Option<CreatureUid>) -> EffectResult {
    let count = usize::try_from(var(state, 3, 4)).unwrap_or(0);
    let had_choice = state.pending_choice.is_some();
    if state.player.draw.is_empty() {
        if !state.player.discard.is_empty() {
            state.shuffle_draw_pile();
        }
    } else if state.player.draw.len() < count && !state.player.discard.is_empty() {
        let already: SmallVec<[CardUid; 4]> = state.player.draw.iter().copied().collect();
        state.shuffle_draw_pile();
        for (i, &uid) in already.iter().enumerate() {
            if let Some(pos) = state.player.draw.iter().position(|&u| u == uid) {
                state.player.draw.remove(pos);
                state.player.draw.insert(i, uid);
            }
        }
        // Not pinned: C# re-adds them with `CardPileCmd.Add(lazy Where().Reverse(),
        // Top)`, which the reference host's known-top tracker
        // (`Observation.DrawTop`, materialized collections only) does not
        // record, so they observe as unknown draw cards (lockstep LS02513).
    }
    // The shuffle opened a Stratagem pick: C# awaits it inside
    // `CardPileCmd.Shuffle`, then goes on. The kept cards are already back
    // on top (one the pick takes simply leaves the pile, as `c.Pile ==
    // drawPile` filters it in C#), so only the offer waits for the pick.
    if !had_choice {
        if let Some(pc) = state.pending_choice.as_mut() {
            if pc.post_effect.is_none() {
                pc.post_effect = Some(sts2_core::PostChoiceEffect::KiChantPick(
                    u8::try_from(count).unwrap_or(u8::MAX),
                ));
            }
            return EffectResult::Resolved;
        }
    }
    sts2_core::fool::ki_chant_pick(state, count);
    EffectResult::Resolved
}
