//! Engine-owned display state (refactoring plan §3.5.3, Phase 2.6).
//!
//! C# model objects keep values the game shows but the Rust engine did not
//! store: the encoder rebuilt them by watching consecutive frames ("latches"
//! in the adapter), which goes wrong when frames are skipped, a search world
//! is swapped in, or a run is grafted. [`RunObsShadow`] holds such values on
//! the [`crate::RunState`], updated at the hook point where C# updates them,
//! so it clones, snapshots and restores with the run. [`CombatObsShadow`] is
//! its per-combat half on the [`crate::CombatState`], for values the combat
//! encoder reads while only the combat is at hand.
//!
//! Not part of the game-progress hashes or search keys
//! ([`crate::hashing`]); plain data only, within the plan's 64-byte budget.

use crate::{CombatState, PowerKind, RelicId, RelicKind, RunState, Side, TurnStamp};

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
    /// Permafrost's `_activatedThisCombat` as the player last saw it in a
    /// combat: C# clears it only in the next room's `AfterRoomEntered`, so
    /// the reward and map screens still show it, while the engine re-arms
    /// the relic counter at combat end. Folded in from
    /// [`CombatObsShadow::permafrost_used`] when the combat is left.
    pub permafrost_used: bool,
}

impl Default for RunObsShadow {
    fn default() -> Self {
        Self {
            last_combat_turn: TurnStamp::new(1),
            baton_triggered: false,
            permafrost_used: false,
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
            // v0.115.0 keeps one bit per completion: read the one the
            // melodies held at the end belong to.
            let bit = crate::fool::completion_bit(crate::fool::melody_resets(c));
            self.baton_triggered = r.counter & bit as i32 != 0;
        }
        self.permafrost_used = c.obs_shadow.permafrost_used;
    }
}

/// Per-combat display state, on [`CombatState::obs_shadow`].
///
/// Refreshed by the run manager at every combat decision point it hands
/// back ([`CombatObsShadow::note_decision`]): when it installs a fight and
/// after each action that leaves the fight running. A combat built outside
/// a run (combat-only drivers, fixtures) keeps the defaults, which are a
/// fresh process's values. Not part of the hashes or search keys; plain
/// data, within the 128-byte plan budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CombatObsShadow {
    /// Permafrost's "activated this combat" as of the latest decision point
    /// at which a non-melted Permafrost was held (C# `_activatedThisCombat`,
    /// engine `Relic.counter == 1`). A melted Permafrost no longer gets the
    /// hook that clears it, so it keeps showing this value; a fight that
    /// starts with it melted carries the run's value in.
    pub permafrost_used: bool,
    /// Ember Tea still had combats left when this fight started (it granted
    /// Strength). The engine writes the relic's run counter back only at
    /// combat end, so the run counter during the fight is the entry value.
    /// Refreshed only while an Ember Tea is held (the only time it is read).
    pub ember_tea_granted: bool,
}

impl Default for CombatObsShadow {
    fn default() -> Self {
        Self {
            permafrost_used: false,
            ember_tea_granted: true,
        }
    }
}

const _: () = assert!(
    core::mem::size_of::<CombatObsShadow>() <= 128,
    "CombatObsShadow grew past its 128-byte budget (plan §3.5.3)"
);

impl CombatObsShadow {
    /// Seed a freshly installed combat from the run: values carried over
    /// from earlier combats, before its first decision point.
    pub fn carry_in(&mut self, run: &RunObsShadow) {
        self.permafrost_used = run.permafrost_used;
    }

    /// Record the values the player sees at a combat decision point of the
    /// combat `c` in the run `rs` (the adapter's former per-frame latches).
    pub fn note_decision(c: &mut CombatState, rs: &RunState) {
        // This runs after every run action: skip the relic walk unless one
        // of the two relics is held. The owned-kind set leaves out melted
        // relics; a melted Permafrost never updates, and a melted Ember Tea
        // is in the run's melted set (combat relics take their melt flags
        // from it when the combat is built).
        if !(c.relics.owns(RelicKind::Permafrost)
            || c.relics.owns(RelicKind::EmberTea)
            || rs.melted_relics.contains(&RelicId::EmberTea))
        {
            return;
        }
        // One pass over the relics. The Ember Tea value is only read for a
        // held Ember Tea, so the run counter is looked up only then.
        let mut tea = false;
        let mut frost = None;
        for r in c.relics.iter() {
            match r.kind {
                RelicKind::EmberTea => tea = true,
                RelicKind::Permafrost if !r.is_melted && frost.is_none() => {
                    frost = Some(r.counter == 1);
                }
                _ => {}
            }
        }
        if tea {
            // The run counter of a countdown relic the run has not stored
            // yet is its initial value, as when the combat was built.
            let tea_left = rs
                .relic_counters
                .get(&RelicId::EmberTea)
                .copied()
                .unwrap_or_else(|| RelicKind::EmberTea.initial_counter());
            c.obs_shadow.ember_tea_granted = tea_left > 0;
        }
        if let Some(used) = frost {
            c.obs_shadow.permafrost_used = used;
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

    #[test]
    fn permafrost_latch_holds_the_last_decision_value_and_freezes_when_melted() {
        let rs = RunState::default();
        let mut c = CombatState::default();
        c.relics.push(crate::Relic::new(
            core::num::NonZeroU32::MIN,
            RelicKind::Permafrost,
        ));
        let mut run = RunObsShadow::default();
        c.obs_shadow.carry_in(&run);
        CombatObsShadow::note_decision(&mut c, &rs);
        assert!(!c.obs_shadow.permafrost_used);
        c.relics.iter_mut().for_each(|r| r.counter = 1);
        CombatObsShadow::note_decision(&mut c, &rs);
        assert!(c.obs_shadow.permafrost_used);
        // Combat end re-arms the counter; the shadow keeps the decision value.
        c.relics.iter_mut().for_each(|r| r.counter = 0);
        c.is_over = true;
        run.note_combat_end(&c);
        assert!(run.permafrost_used);
        // A later fight with it melted carries the value in and never updates.
        let mut d = CombatState::default();
        d.relics.push(crate::Relic::new(
            core::num::NonZeroU32::MIN,
            RelicKind::Permafrost,
        ));
        d.relics.set_melted(0, true);
        d.obs_shadow.carry_in(&run);
        CombatObsShadow::note_decision(&mut d, &rs);
        assert!(d.obs_shadow.permafrost_used);
    }

    #[test]
    fn ember_tea_reads_the_run_counter_with_its_initial_default() {
        let mut rs = RunState::default();
        let mut c = CombatState::default();
        assert!(c.obs_shadow.ember_tea_granted, "combat-only default");
        c.relics.push(crate::Relic::new(
            core::num::NonZeroU32::MIN,
            RelicKind::EmberTea,
        ));
        CombatObsShadow::note_decision(&mut c, &rs);
        assert!(
            c.obs_shadow.ember_tea_granted,
            "unstored counter = initial 5"
        );
        rs.relic_counters.insert(RelicId::EmberTea, 0);
        CombatObsShadow::note_decision(&mut c, &rs);
        assert!(!c.obs_shadow.ember_tea_granted);
    }
}
