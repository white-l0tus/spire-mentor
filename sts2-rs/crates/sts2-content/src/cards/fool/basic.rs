//! Fool cards that only use pre-v0.113 mechanics: damage, block, draw,
//! energy, existing powers, and the Sadness / Joy cards. Values from the
//! v0.113.0 decomp `Models.Cards/<Name>.cs`; damage / block upgrades flow
//! through the spec's upgrade delta, secondary vars through [`var`].
use sts2_core::card_effects::{self, deal_damage_player_to_enemy, EffectResult};
use sts2_core::cards::CardId;
use sts2_core::{CombatState, CreatureUid, DrawThen, PowerKind};

use super::helpers::{
    apply_to_enemy, apply_to_player, current_block, current_damage, damage_all_enemies,
    generate_into_hand, var,
};
use crate::cards::draw_then::after_draw;

fn target(t: Option<CreatureUid>, card: &str) -> CreatureUid {
    t.unwrap_or_else(|| panic!("{card}: AnyEnemy-targeted"))
}

/// `CardPileCmd.Draw(n)` followed by `tail` (parked if the draw suspends).
fn draw_then(state: &mut CombatState, n: i32, tail: DrawThen) {
    let was_suspended = state.pending_draw_resume.is_some();
    let _ = sts2_core::cards::draw_via_state(state, n);
    after_draw(state, was_suspended, tail);
}

/// `StrikeFool.cs` / `Justice.cs`: one `DamageCmd.Attack` on the target
/// (6 / 30 damage).
pub(crate) fn play_single_attack(state: &mut CombatState, t: Option<CreatureUid>) -> EffectResult {
    let t = target(t, "single attack");
    let _ = deal_damage_player_to_enemy(state, t, current_damage(state));
    EffectResult::Resolved
}

/// `DefendFool.cs` / `Temperance.cs`: `GainBlock(Block)` (5 / 30).
pub(crate) fn play_block(state: &mut CombatState, _t: Option<CreatureUid>) -> EffectResult {
    card_effects::gain_block_player(state, current_block(state));
    EffectResult::Resolved
}

/// `TheChariot.cs` (25, all opponents) / `WahSweep.cs` (8).
pub(crate) fn play_all_attack(state: &mut CombatState, _t: Option<CreatureUid>) -> EffectResult {
    damage_all_enemies(state, current_damage(state));
    EffectResult::Resolved
}

/// `TheEmperor.cs`: `GainEnergy(Energy)`, 7 (+2).
pub(crate) fn play_the_emperor(state: &mut CombatState, _t: Option<CreatureUid>) -> EffectResult {
    // v0.114.0 `TheEmperor.cs`: `EnergyVar(3)` (+1).
    let e = if state.game_version >= sts2_core::GameVersion::V0_114_0 {
        var(state, 3, 4)
    } else {
        var(state, 7, 9)
    };
    state.gain_energy(e);
    EffectResult::Resolved
}

/// `TheEmpress.cs`: Weak then Vulnerable, `Power` 3 (+1), on the target.
pub(crate) fn play_the_empress(state: &mut CombatState, t: Option<CreatureUid>) -> EffectResult {
    let t = target(t, "TheEmpress");
    let n = var(state, 3, 4);
    apply_to_enemy(state, t, PowerKind::Weak, n);
    apply_to_enemy(state, t, PowerKind::Vulnerable, n);
    EffectResult::Resolved
}

/// `Strength.cs`: `Apply<StrengthPower>(Owner, 4 (+1))`.
pub(crate) fn play_strength(state: &mut CombatState, _t: Option<CreatureUid>) -> EffectResult {
    let n = var(state, 4, 5);
    apply_to_player(state, PowerKind::Strength, n);
    EffectResult::Resolved
}

/// `Death.cs`: `Apply<DoomPower>(target, 75 (+24))`.
pub(crate) fn play_death(state: &mut CombatState, t: Option<CreatureUid>) -> EffectResult {
    let t = target(t, "Death");
    // v0.114.0 `Death.cs`: DoomPower 66 (+15).
    let n = if state.game_version >= sts2_core::GameVersion::V0_114_0 {
        var(state, 66, 81)
    } else {
        var(state, 75, 99)
    };
    apply_to_enemy(state, t, PowerKind::Doom, n);
    EffectResult::Resolved
}

/// `Joy.cs`: `GainEnergy(1 (+1))` then `Draw(1)`.
pub(crate) fn play_joy(state: &mut CombatState, _t: Option<CreatureUid>) -> EffectResult {
    let e = var(state, 1, 2);
    state.gain_energy(e);
    draw_then(state, 1, DrawThen::None);
    EffectResult::Resolved
}

/// `TheHighPriestess.cs`: `Draw(4 (+1))`.
pub(crate) fn play_the_high_priestess(
    state: &mut CombatState,
    _t: Option<CreatureUid>,
) -> EffectResult {
    let n = var(state, 4, 5);
    draw_then(state, n, DrawThen::None);
    EffectResult::Resolved
}

/// `TheStar.cs`: `EnergyNextTurn` 3 (+1), then `DrawCardsNextTurn` 3 (+1).
pub(crate) fn play_the_star(state: &mut CombatState, _t: Option<CreatureUid>) -> EffectResult {
    let n = var(state, 3, 4);
    apply_to_player(state, PowerKind::EnergyNextTurn, n);
    apply_to_player(state, PowerKind::DrawCardsNextTurn, n);
    EffectResult::Resolved
}

/// `WahTouch.cs`: attack (6, +2) then Vulnerable 1 (+1) on the target.
pub(crate) fn play_wah_touch(state: &mut CombatState, t: Option<CreatureUid>) -> EffectResult {
    let t = target(t, "WahTouch");
    let _ = deal_damage_player_to_enemy(state, t, current_damage(state));
    let n = var(state, 1, 2);
    apply_to_enemy(state, t, PowerKind::Vulnerable, n);
    EffectResult::Resolved
}

/// `WahCho.cs`: `GainBlock` (3, +2) then the attack (3, +2).
pub(crate) fn play_wah_cho(state: &mut CombatState, t: Option<CreatureUid>) -> EffectResult {
    let t = target(t, "WahCho");
    card_effects::gain_block_player(state, current_block(state));
    let _ = deal_damage_player_to_enemy(state, t, current_damage(state));
    EffectResult::Resolved
}

/// `WahChoKi.cs`: `GainBlock` (9, +3), the attack (9, +3), `Draw(1 (+1))`.
/// v0.114.0 swaps the first two: the attack (8, +2), then `GainBlock` (8, +2)
/// (`WahChoKi.cs:45-48`). The block reads the card after the attack, so a
/// kill that ends Dampen (Magi Knight) grants the re-upgraded block
/// (lockstep LS02700 step 518: C# 11, Rust 9).
pub(crate) fn play_wah_cho_ki(state: &mut CombatState, t: Option<CreatureUid>) -> EffectResult {
    let t = target(t, "WahChoKi");
    if state.game_version >= sts2_core::GameVersion::V0_114_0 {
        let _ = deal_damage_player_to_enemy(state, t, current_damage(state));
        card_effects::gain_block_player(state, current_block(state));
    } else {
        card_effects::gain_block_player(state, current_block(state));
        let _ = deal_damage_player_to_enemy(state, t, current_damage(state));
    }
    let n = var(state, 1, 2);
    draw_then(state, n, DrawThen::None);
    EffectResult::Resolved
}

/// `KiWhip.cs`: attack (5, +1), then `EnergyNextTurn` 2 (+1).
pub(crate) fn play_ki_whip(state: &mut CombatState, t: Option<CreatureUid>) -> EffectResult {
    let t = target(t, "KiWhip");
    let _ = deal_damage_player_to_enemy(state, t, current_damage(state));
    let n = var(state, 2, 3);
    apply_to_player(state, PowerKind::EnergyNextTurn, n);
    EffectResult::Resolved
}

/// `WahKi.cs`: a 2-hit attack (2, +2), then `EnergyNextTurn` 1 and
/// `DrawCardsNextTurn` 1 (neither upgrades).
pub(crate) fn play_wah_ki(state: &mut CombatState, t: Option<CreatureUid>) -> EffectResult {
    let t = target(t, "WahKi");
    let dmg = current_damage(state);
    for _ in 0..card_effects::resolving_card_attack_hits(state, 2) {
        let _ = deal_damage_player_to_enemy(state, t, dmg);
    }
    // v0.114.0 `WahKi.cs`: then `CardSelectCmd.FromCombatPile(Discard, 1)`,
    // the pick to the top of the draw pile (the old Recall tail).
    if state.game_version >= sts2_core::GameVersion::V0_114_0 {
        super::arrows::discard_pick_to_draw_top(state);
        return EffectResult::Resolved;
    }
    apply_to_player(state, PowerKind::EnergyNextTurn, 1);
    apply_to_player(state, PowerKind::DrawCardsNextTurn, 1);
    EffectResult::Resolved
}

/// `Timber.cs`: attack (20, +5); if that hit killed the target, a second
/// attack on all opponents with `OnKillDamage` (30, +5).
pub(crate) fn play_timber(state: &mut CombatState, t: Option<CreatureUid>) -> EffectResult {
    let t = target(t, "Timber");
    let killed = card_effects::deal_damage_player_to_enemy_full(state, t, current_damage(state))
        .was_target_killed;
    if killed {
        // v0.113.0 `Timber.cs`: the on-kill hit is a second `AttackCommand`, so
        // the first one's `AfterAttack` spends Vigor / Gigantification first.
        // v0.114.0 runs both hits inside one `AttackContext` (one
        // BeforeAttack / AfterAttack), which the whole-play latch already is.
        if state.game_version < sts2_core::GameVersion::V0_114_0 {
            if let Some(me) = card_effects::resolving_card_uid(state) {
                sts2_core::hooks::end_player_attack_command(state, me);
            }
        }
        let n = var(state, 30, 35);
        damage_all_enemies(state, n);
    }
    EffectResult::Resolved
}

/// `SorrowfulStrike.cs`: attack (13, +4), then 2 Sadness to hand.
pub(crate) fn play_sorrowful_strike(
    state: &mut CombatState,
    t: Option<CreatureUid>,
) -> EffectResult {
    let t = target(t, "SorrowfulStrike");
    let _ = deal_damage_player_to_enemy(state, t, current_damage(state));
    // v0.114.0 `SorrowfulStrike.cs`: `CardsVar(1)`.
    let n = if state.game_version >= sts2_core::GameVersion::V0_114_0 {
        1
    } else {
        2
    };
    generate_into_hand(state, CardId::Sadness, n);
    EffectResult::Resolved
}

/// `Jest.cs`: `GainBlock` (14, +4), then 1 Sadness to hand.
pub(crate) fn play_jest(state: &mut CombatState, _t: Option<CreatureUid>) -> EffectResult {
    card_effects::gain_block_player(state, current_block(state));
    generate_into_hand(state, CardId::Sadness, 1);
    EffectResult::Resolved
}

/// `Vitriol.cs`: Weak 2 (+1) on the target, then 1 Sadness to hand.
pub(crate) fn play_vitriol(state: &mut CombatState, t: Option<CreatureUid>) -> EffectResult {
    let t = target(t, "Vitriol");
    let n = var(state, 2, 3);
    apply_to_enemy(state, t, PowerKind::Weak, n);
    // v0.114.0 `Vitriol.cs`: `CardsVar(2)` Sadness.
    let sad = if state.game_version >= sts2_core::GameVersion::V0_114_0 {
        2
    } else {
        1
    };
    generate_into_hand(state, CardId::Sadness, sad);
    EffectResult::Resolved
}

/// `BrightenUp.cs`: 2 Sadness, then 2 (+1) Joy, to hand.
pub(crate) fn play_brighten_up(state: &mut CombatState, _t: Option<CreatureUid>) -> EffectResult {
    generate_into_hand(state, CardId::Sadness, 2);
    let n = var(state, 2, 3);
    generate_into_hand(state, CardId::Joy, n);
    EffectResult::Resolved
}

/// `Rummage.cs`: `Draw(3 (+1))`, then 1 Sadness to hand
/// ([`DrawThen::FoolSadness`] when the draw suspends).
pub(crate) fn play_rummage(state: &mut CombatState, _t: Option<CreatureUid>) -> EffectResult {
    let n = var(state, 3, 4);
    draw_then(state, n, DrawThen::FoolSadness);
    EffectResult::Resolved
}
