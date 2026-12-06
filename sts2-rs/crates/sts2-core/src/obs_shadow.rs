//! Engine-owned display state (refactoring plan §3.5.3, Phase 2.6).
//!
//! C# model objects keep values the game shows but the Rust engine did not
//! store: the encoder rebuilt them by watching consecutive frames ("latches"
//! in the adapter), which goes wrong when frames are skipped, a search world
//! is swapped in, or a run is grafted. [`RunObsShadow`] holds such values on
//! the [`crate::RunState`], updated at the hook point where C# updates them,
//! so it clones, snapshots and restores with the run.
//!
//! Not part of the game-progress hashes or search keys
//! ([`crate::hashing`]); plain data only, within the plan's 64-byte budget.

use crate::{CombatState, PowerKind, RelicKind, Side, TurnStamp};

/// Run-level display state that outlives a combat.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunObsShadow {
    /// C# `PlayerCombatState.TurnNumber` as the last combat left it: the
    /// state outlives the combat, and Pael's Flesh shows it out of combat
    /// (1 before the run's first combat).
    pub last_combat_turn: TurnStamp,
    /// Conductor's Baton's "triggered this turn" as the last combat left it:
    /// the relic has no `AfterCombatEnd`, so the reward and map screens still
    /// show it until the next combat's turn start.
    pub baton_triggered: bool,
}

impl Default for RunObsShadow {
    fn default() -> Self {
        Self {
            last_combat_turn: TurnStamp::new(1),
            baton_triggered: false,
        }
    }
}

const _: () = assert!(
    core::mem::size_of::<RunObsShadow>() <= 64,
    "RunObsShadow grew past its 64-byte budget (plan §3.5.3)"
);

impl RunObsShadow {
    /// Record what the combat `c` leaves behind (called once, when the run
    /// manager leaves a finished combat).
    pub fn note_combat_end(&mut self, c: &CombatState) {
        // A combat that ends in the enemy side's turn-end phase (Doom and
        // other `BeforeSideTurnEnd` kills) still reaches
        // `CombatManager.SwitchSides`, which bumps the player's TurnNumber.
        // One ended during an enemy move (thorns, LS05579 301) returns from
        // `ExecuteEnemyTurn` before it; a Battleworn Dummy time limit ends
        // the combat at the player's turn end.
        let switched_sides = c.side == Side::Enemy
            && c.ended_at_enemy_turn_end
            && c.player.current_hp > 0
            && !c
                .powers
                .present_kinds()
                .contains(PowerKind::BattlewornDummyTimeLimit);
        let turn = c.turn_number().saturating_add(u16::from(switched_sides));
        self.last_combat_turn = TurnStamp::new(turn.max(1));
        if let Some(r) = c
            .relics
            .iter()
            .find(|r| r.kind == RelicKind::ConductorsBaton)
        {
            self.baton_triggered = r.counter & 1 == 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_run_shows_turn_one() {
        let s = RunObsShadow::default();
        assert_eq!(s.last_combat_turn, TurnStamp::new(1));
        assert!(!s.baton_triggered);
    }

    #[test]
    fn enemy_turn_end_finish_counts_the_side_switch() {
        let mut c = CombatState::default();
        c.round = 4;
        c.side = Side::Enemy;
        c.ended_at_enemy_turn_end = true;
        c.player.current_hp = 10;
        let mut s = RunObsShadow::default();
        s.note_combat_end(&c);
        assert_eq!(s.last_combat_turn, TurnStamp::new(5));
        c.ended_at_enemy_turn_end = false;
        s.note_combat_end(&c);
        assert_eq!(s.last_combat_turn, TurnStamp::new(4));
    }
}
