//! The Fool cards' `{Calculated*}` values (C# `CalculatedVar.Calculate` =
//! `CalculationBase + CalculationExtra x multiplier`), for the card-face
//! preview table [`crate::cards::preview::preview_of`]. Raw values: the
//! damage / block hooks are folded in by the table's `ValueKind`. Values from
//! `v0.113.0` / `v0.114.0` `Models.Cards/<Name>.cs`.
use sts2_core::cards::{Card, CardTag};
use sts2_core::{CombatState, CreatureUid, GameVersion};

fn v0114(state: &CombatState) -> bool {
    state.game_version >= GameVersion::V0_114_0
}

fn pick(card: &Card, base: i32, up: i32) -> i32 {
    if card.upgraded {
        up
    } else {
        base
    }
}

/// `RhythmStrike.cs` / `MelodicShot.cs`: `CalculatedHits` = 1 + 1 x
/// `MelodyCmd.MelodiesThisTurn`.
pub(crate) fn preview_one_plus_melodies(
    state: &CombatState,
    _c: &Card,
    _t: Option<CreatureUid>,
) -> i32 {
    1 + sts2_core::fool::melodies_this_turn(state)
}

/// `SteadyCadence.cs`: `CalculatedCards` = 0 + 1 x `MelodiesThisTurn`.
pub(crate) fn preview_steady_cadence(
    state: &CombatState,
    _c: &Card,
    _t: Option<CreatureUid>,
) -> i32 {
    sts2_core::fool::melodies_this_turn(state)
}

/// `HarmonicShield.cs`: `CalculatedBlock` = base + extra x `MelodiesThisTurn`
/// (v0.113.0: 0 + 5 (+2) x; v0.114.0: 4 + 4 x, both +2). v0.115.0:
/// `CalculatedBlockGains` = 1 + 1 x `MelodyCount`, how many times the card
/// gains its plain Block.
pub(crate) fn preview_harmonic_shield(
    state: &CombatState,
    c: &Card,
    _t: Option<CreatureUid>,
) -> i32 {
    let m = sts2_core::fool::melodies_this_turn(state);
    if state.game_version >= GameVersion::V0_115_0 {
        1 + m
    } else if v0114(state) {
        let per = pick(c, 4, 6);
        per + per * m
    } else {
        pick(c, 5, 7) * m
    }
}

/// `TheTower.cs`: `CalculatedDamage` = 0 + `ExtraDamage` x `RunState.TotalFloor`
/// (v0.113.0: 2 (+1); v0.114.0: 1 (+1)).
pub(crate) fn preview_the_tower(state: &CombatState, c: &Card, _t: Option<CreatureUid>) -> i32 {
    let per = if v0114(state) {
        pick(c, 1, 2)
    } else {
        pick(c, 2, 3)
    };
    per.saturating_mul(i32::from(state.total_floor))
}

/// `WahSymphony.cs`: `CalculatedDamage` = 6 + 4 (+2) x the player's combat cards
/// carrying Wah, Cho or Ki (v0.114.0: Cho or Ki).
pub(crate) fn preview_wah_symphony(state: &CombatState, c: &Card, _t: Option<CreatureUid>) -> i32 {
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
            if v0114(state) {
                tags.contains(CardTag::Cho) || tags.contains(CardTag::Ki)
            } else {
                tags.has_melody()
            }
        })
        .count();
    6 + pick(c, 4, 6).saturating_mul(i32::try_from(notes).unwrap_or(i32::MAX))
}

/// `Anguish.cs`: `CalculatedDamage` = 6 (+1) + 6 (+1) x the Sadness generated
/// this combat (both +2 from v0.115.0).
pub(crate) fn preview_anguish(state: &CombatState, c: &Card, _t: Option<CreatureUid>) -> i32 {
    let per = pick(c, 6, super::misc::anguish_upgraded(state));
    per.saturating_add(per.saturating_mul(super::misc::sadness_generated_this_combat(state)))
}
