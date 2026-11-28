//! This turn's card-play history on a rebuilt fight.
//!
//! The mod's board names the fight's piles, powers and counters, but not
//! which cards were played this turn, and the engine derives several rules
//! from exactly that (C# `CombatManager.History.CardPlaysStarted` /
//! `CardPlaysFinished` scans, which store nothing on the board):
//!
//! * the Fool's melodies (`MelodyCmd.PlayedWahThisTurn` / `Cho` / `Ki`,
//!   `MelodiesThisTurn`; decompiled `MegaCrit.Sts2.Core.Commands/MelodyCmd.cs`):
//!   Coda costs 2 less per melody and Cho Limbs 2 less once Wah or Ki was
//!   played (`Coda.cs`, `ChoLimbs.cs` `TryModifyEnergyCostInCombat`), so a
//!   rebuild without them prices both at their base cost and drops them
//!   from the legal moves;
//! * the plays started this turn (Ringing's, Normality's and Velvet
//!   Choker's gates), which the wire seeds only while a Sloth discloses it;
//! * the plays finished this turn (Pale Blue Dot).
//!
//! It also carries the Fool's arrows (`arrows`: `PlayerCombatState.Arrows`
//! and the enemies' `ImpaledPower`s), which no board field shows.
//!
//! The request's `alphadefect` block carries the melodies and the finished
//! plays (the C# encoder's own records: `combat_stats` subtype 4, features
//! 7-9 and 11; subtype 0, feature 1), and the board's
//! `player.cards_played_this_turn` buckets count the started plays (the mod
//! scans `History.CardPlaysStarted`). [`seed`] puts them on the fight.

use serde_json::Value;
use sts2_core::fool::MelodyTurn;
use sts2_core::{CombatState, Side};

use sts2_advisor::py::{self, get};
use sts2_core::fool::{ArrowSlot, ArrowStatus};

use crate::overrides::{Arrows, Block};

/// The fight's creature for the board's `enemies[i]`: the roster's i-th
/// when the two agree on its HP, else the one creature of the roster with
/// the board enemy's HP and max HP.
fn enemy_uid(fight: &CombatState, enemies: &[Value], i: usize) -> Option<sts2_core::CreatureUid> {
    let e = enemies.get(i)?;
    let hp = get(e, "hp").as_i64()?;
    let max = get(e, "max_hp").as_i64();
    let matches = |u: &sts2_core::CreatureUid| {
        fight
            .creatures
            .iter()
            .find(|c| c.id == u.0)
            .is_some_and(|c| {
                i64::from(c.current_hp) == hp && max.is_none_or(|m| i64::from(c.max_hp) == m)
            })
    };
    if let Some(u) = fight.enemy_uids.get(i).filter(|u| matches(u)) {
        return Some(*u);
    }
    let mut found = fight.enemy_uids.iter().filter(|u| matches(u));
    let one = found.next().copied();
    one.filter(|_| found.next().is_none())
}

/// The Fool's arrows as the game holds them (the board shows none of it:
/// a fight rebuilt without them has no arrow to shoot, and a carried one
/// drifts): every slot's status, and each impaled enemy's stuck slots and
/// HitCounter (`ImpaledPower`; the power put on when the board lacks it).
fn seed_arrows(fight: &mut CombatState, a: &Arrows, enemies: &[Value]) {
    let n = a.slots.len();
    let impaled: Vec<(sts2_core::CreatureUid, Vec<u8>, i32)> = a
        .impaled
        .iter()
        .filter_map(|(i, stuck, hits)| {
            let uid = enemy_uid(fight, enemies, *i)?;
            let stuck = stuck
                .iter()
                .filter(|&&k| k < n)
                .filter_map(|&k| u8::try_from(k).ok())
                .collect();
            Some((uid, stuck, *hits))
        })
        .collect();
    {
        let f = sts2_core::fool::fool_mut(fight);
        f.arrows = a
            .slots
            .iter()
            .map(|&(retrieved, destroy)| ArrowSlot {
                status: if retrieved {
                    ArrowStatus::Retrieved
                } else {
                    ArrowStatus::Away
                },
                destroy_after_impaled: destroy,
            })
            .collect();
        f.impaled = impaled
            .iter()
            .map(|(u, s, _)| (*u, s.iter().copied().collect()))
            .collect();
    }
    for (uid, _, hits) in impaled {
        if sts2_core::fool::impaled_power_uid(fight, uid).is_none() {
            let me = fight.player.creature_uid;
            sts2_core::card_effects::apply_power_to_creature_with_applier(
                fight,
                uid,
                sts2_core::PowerKind::Impaled,
                1,
                me,
            );
        }
        if let Some(p) = sts2_core::fool::impaled_power_uid(fight, uid)
            .and_then(|p| fight.powers.get_mut_by_id(p.0))
        {
            p.counter = hits;
        }
    }
}

/// Put this turn's play history from `state` (a `combat_action` board, or
/// an in-fight screen with its `combat`) on `fight`.
pub fn seed(fight: &mut CombatState, state: &Value) {
    // `STS2_ALPHADEFECT_SEED=0`: the rebuild as it was without (the
    // fidelity check's before/after).
    if std::env::var("STS2_ALPHADEFECT_SEED").is_ok_and(|v| v == "0") {
        return;
    }
    let Some(block) = Block::of(state) else {
        return;
    };
    let enemies = [state, get(state, "combat")]
        .into_iter()
        .map(|s| py::list(s, "enemies"))
        .find(|l| !l.is_empty())
        .unwrap_or_default();
    seed_from(fight, &block, enemies);
}

/// [`seed`] from a parsed block; `enemies`: the board's (the block's
/// impaled enemies index them).
pub fn seed_from(fight: &mut CombatState, block: &Block, enemies: &[Value]) {
    let stat = |sub: i32, k: usize| {
        block
            .combat_stats
            .iter()
            .find(|(s, f, _)| *s == sub && *f == k)
            .map(|x| x.2)
    };
    if let (Some(w), Some(c), Some(k)) = (stat(4, 7), stat(4, 8), stat(4, 9)) {
        let notes = [w > 0.5, c > 0.5, k > 0.5];
        let cards =
            u8::try_from(stat(4, 11).unwrap_or(0.0).max(0.0).round() as i64).unwrap_or(u8::MAX);
        if notes.iter().any(|n| *n) || cards > 0 || fight.player.fool.is_some() {
            let stamp = (fight.turn_number(), fight.side == Side::Player);
            let f = sts2_core::fool::fool_mut(fight);
            if f.melody.stamp != Some(stamp) {
                f.melody = MelodyTurn {
                    stamp: Some(stamp),
                    ..MelodyTurn::default()
                };
            }
            for (i, &on) in notes.iter().enumerate() {
                if on {
                    if f.melody.started[i] == 0 {
                        // A play of this turn before the board: an earlier
                        // sequence number than any play the fight makes now.
                        f.play_seq = f.play_seq.wrapping_add(1).max(1);
                        f.melody.first_started_seq[i] = f.play_seq;
                    }
                    f.melody.started[i] = f.melody.started[i].max(1);
                    f.melody.finished[i] = f.melody.finished[i].max(1);
                } else {
                    f.melody.started[i] = 0;
                    f.melody.finished[i] = 0;
                    f.melody.first_started_seq[i] = 0;
                }
            }
            f.melody.melody_cards_finished = cards;
        }
    }
    if let Some(a) = &block.arrows {
        seed_arrows(fight, a, enemies);
    }
    let started: u32 = fight.player.cards_played_this_turn.iter().sum();
    fight.player.card_plays_started_this_turn =
        fight.player.card_plays_started_this_turn.max(started);
    if let Some(n) = stat(0, 1) {
        fight.combat_log.card_plays_finished_this_turn = n.max(0.0).round() as u32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use sts2_core::cards::CardTag;

    #[test]
    fn the_blocks_melodies_and_plays_land_on_the_fight() {
        let mut fight = CombatState {
            game_version: sts2_core::GameVersion::V0_114_0,
            side: Side::Player,
            ..CombatState::default()
        };
        fight.player.cards_played_this_turn = [1, 1, 0, 0, 0, 0];
        let state = json!({"alphadefect": {"v": 1, "combat_stats": {
            "0": {"1": 2}, "4": {"7": 1, "8": 1, "9": 1, "10": 3, "11": 2}}}});
        seed(&mut fight, &state);
        assert_eq!(sts2_core::fool::melodies_this_turn(&fight), 3);
        assert!(sts2_core::fool::played_this_turn(&fight, CardTag::Ki));
        assert_eq!(sts2_core::fool::melody_cards_played_this_turn(&fight), 2);
        assert_eq!(fight.player.card_plays_started_this_turn, 2);
        assert_eq!(fight.combat_log.card_plays_finished_this_turn, 2);
        // A later board of the same turn without Ki: the block wins.
        let state =
            json!({"alphadefect": {"v": 1, "combat_stats": {"4": {"7": 1, "8": 0, "9": 0}}}});
        seed(&mut fight, &state);
        assert_eq!(sts2_core::fool::melodies_this_turn(&fight), 1);
        // The game's arrows replace the rebuild's (none).
        let state = json!({"alphadefect": {"v": 1, "arrows": {
            "slots": [{"status": "Retrieved"}, {"status": "Away"}, {"status": "Retrieved"}],
            "impaled": [{"enemy": 0, "arrows": [1], "hit_counter": 2}]}}});
        seed(&mut fight, &state);
        let arrows: Vec<ArrowStatus> = sts2_core::fool::fool(&fight)
            .expect("the Fool's state")
            .arrows
            .iter()
            .map(|a| a.status)
            .collect();
        assert_eq!(
            arrows,
            [
                ArrowStatus::Retrieved,
                ArrowStatus::Away,
                ArrowStatus::Retrieved
            ]
        );
        assert!(
            sts2_core::fool::fool(&fight).unwrap().impaled.is_empty(),
            "no board enemy to stick it in"
        );
        // No block: untouched.
        seed(&mut fight, &json!({}));
        assert_eq!(sts2_core::fool::melodies_this_turn(&fight), 1);
    }
}
