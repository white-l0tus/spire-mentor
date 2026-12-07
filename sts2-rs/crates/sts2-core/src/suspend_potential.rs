//! Per-stage suspend potential (refactoring plan
//! `experiments/parity/fable_rust_sim_refactoring_plan_20261206.md` §3.1.3,
//! Phase 1.4).
//!
//! A player select can open inside a flow only if some live listener opens
//! it there. [`crate::suspender_sets_generated`] classifies every such
//! listener by the *stage* its hook fires in (turn boundary, inside an
//! action, per drawn card, a reshuffle, a hit, a death, a monster move) and
//! by its role: an *opener* calls a select or auto-play command itself; a
//! listener that only draws (a *conductor*) opens a select only through a
//! DRAW- or SHUFFLE-stage opener (Stratagem's reshuffle grid, Hellraiser's
//! auto-play of a drawn card).
//!
//! [`suspend_potential`] is the per-stage `SuspendPotential` of the plan: the
//! stages at which a present listener fires, from the power presence and
//! owned-relic bitsets the state already keeps (no allocation, a few word
//! ANDs) plus the monster roster. A capture gate asks only about the stages
//! the flow it guards runs ([`CaptureGate`]), so a turn-start-only listener
//! (Gambling Chip, Toasty Mittens: most of the golden corpus's potential)
//! never arms a snapshot around a card play.

use crate::suspender_sets_generated::{
    SUSPEND_STAGE_COUNT, SUSPEND_STAGE_NAMES, SUSPENDER_CARD_STAGES, SUSPENDER_MONSTERS,
    SUSPENDER_MONSTER_STAGES, SUSPENDER_OPENER_POWERS_BY_STAGE,
    SUSPENDER_OPENER_POWER_LISTS_BY_STAGE, SUSPENDER_OPENER_RELICS_BY_STAGE,
    SUSPENDER_OPENER_RELIC_LISTS_BY_STAGE, SUSPENDER_POWERS_BY_STAGE,
    SUSPENDER_POWER_LISTS_BY_STAGE, SUSPENDER_RELICS_BY_STAGE, SUSPENDER_RELIC_LISTS_BY_STAGE,
    STAGE_DRAW, STAGE_IN_ACTION, STAGE_MONSTER_MOVE, STAGE_ON_HIT, STAGE_ON_KILL, STAGE_SHUFFLE,
    STAGE_TURN_BOUNDARY,
};
use crate::{CombatState, PowerKindSet, RelicKind, RelicKindSet};

/// A set of hook stages (bit `i` = stage `i` of
/// [`SUSPEND_STAGE_NAMES`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SuspendStages(pub u8);

impl SuspendStages {
    /// No stage.
    pub const NONE: Self = Self(0);
    /// A side's turn start / end, hand draw, auto pre/post play phases.
    pub const TURN_BOUNDARY: Self = Self(STAGE_TURN_BOUNDARY);
    /// Inside a card play, a potion or another action's effects.
    pub const IN_ACTION: Self = Self(STAGE_IN_ACTION);
    /// Per drawn card, in any draw.
    pub const DRAW: Self = Self(STAGE_DRAW);
    /// A draw's reshuffle.
    pub const SHUFFLE: Self = Self(STAGE_SHUFFLE);
    /// A hit (damage received or given).
    pub const ON_HIT: Self = Self(STAGE_ON_HIT);
    /// A death.
    pub const ON_KILL: Self = Self(STAGE_ON_KILL);
    /// A monster's move body.
    pub const MONSTER_MOVE: Self = Self(STAGE_MONSTER_MOVE);
    /// Every stage.
    pub const ALL: Self = Self(((1u16 << SUSPEND_STAGE_COUNT) - 1) as u8);
    /// The stages a player action (a hand play, a potion, the answer to a
    /// select and the rest of the flow it resumes) can run listeners in:
    /// everything but the turn boundaries and monster moves.
    pub const PLAYER_ACTION: Self =
        Self(STAGE_IN_ACTION | STAGE_DRAW | STAGE_SHUFFLE | STAGE_ON_HIT | STAGE_ON_KILL);
    /// Stages of the card / enchantment listeners (census only: the piles
    /// are not scanned by [`suspend_potential`]).
    pub const CARD_LISTENERS: Self = Self(SUSPENDER_CARD_STAGES);

    /// Stage names, by bit index.
    pub const NAMES: [&'static str; SUSPEND_STAGE_COUNT] = SUSPEND_STAGE_NAMES;

    /// True if no stage is set.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// True if `self` and `other` share a stage.
    #[inline]
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }

    /// `self ∪ other`.
    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// True if stage `i` is set.
    #[inline]
    #[must_use]
    pub const fn has_index(self, i: usize) -> bool {
        i < SUSPEND_STAGE_COUNT && self.0 & (1 << i) != 0
    }
}

/// Union of `table`'s masks over the stages in `stages`.
pub const fn powers_in(table: &[PowerKindSet; SUSPEND_STAGE_COUNT], stages: u8) -> PowerKindSet {
    let mut acc = PowerKindSet::EMPTY;
    let mut i = 0;
    while i < SUSPEND_STAGE_COUNT {
        if stages & (1 << i) != 0 {
            acc = acc.union(table[i]);
        }
        i += 1;
    }
    acc
}

/// Union of `table`'s masks over the stages in `stages`.
pub const fn relics_in(table: &[RelicKindSet; SUSPEND_STAGE_COUNT], stages: u8) -> RelicKindSet {
    let mut acc = RelicKindSet::EMPTY;
    let mut i = 0;
    while i < SUSPEND_STAGE_COUNT {
        if stages & (1 << i) != 0 {
            acc = acc.union(table[i]);
        }
        i += 1;
    }
    acc
}

/// The stages at which a present power, owned relic or living monster
/// listener of the generated sets fires (plan §3.1.3 `SuspendPotential`, per
/// stage). Card and enchantment listeners (turn-boundary auto-plays only,
/// [`SuspendStages::CARD_LISTENERS`]) are left out: they would need a pile
/// scan.
#[must_use]
pub fn suspend_potential(state: &CombatState) -> SuspendStages {
    stages_of(state, &SUSPENDER_POWERS_BY_STAGE, &SUSPENDER_RELICS_BY_STAGE)
        .union(monster_stages(state))
}

/// [`suspend_potential`] restricted to openers (listeners whose hook at that
/// stage selects or auto-plays itself).
#[must_use]
pub fn opener_potential(state: &CombatState) -> SuspendStages {
    stages_of(
        state,
        &SUSPENDER_OPENER_POWERS_BY_STAGE,
        &SUSPENDER_OPENER_RELICS_BY_STAGE,
    )
    .union(monster_stages(state))
}

#[inline]
fn stages_of(
    state: &CombatState,
    powers: &[PowerKindSet; SUSPEND_STAGE_COUNT],
    relics: &[RelicKindSet; SUSPEND_STAGE_COUNT],
) -> SuspendStages {
    let present = state.powers.present_kinds();
    let owned = state.relics.owned_kinds();
    let mut bits = 0u8;
    for i in 0..SUSPEND_STAGE_COUNT {
        if present.intersects(&powers[i]) || owned.intersects(&relics[i]) {
            bits |= 1 << i;
        }
    }
    SuspendStages(bits)
}

fn monster_stages(state: &CombatState) -> SuspendStages {
    let live = state
        .creatures
        .iter()
        .any(|c| c.current_hp > 0 && c.species.is_some_and(|s| SUSPENDER_MONSTERS.contains(&s)));
    if live {
        SuspendStages(SUSPENDER_MONSTER_STAGES)
    } else {
        SuspendStages::NONE
    }
}

/// One in-place capture's listener condition: an *opener* at one of
/// `opener_stages` that the capture answers where it awaits, reached from a
/// *conductor* at one of `conductor_stages` whose draw the capture covers
/// (`conductor_stages == 0`: every draw in the flow runs under the capture).
/// The masks are folded at compile time, so the common-path test is one or
/// two bitset intersections.
#[derive(Clone, Copy, Debug)]
pub struct CaptureGate {
    /// Stages of the openers the capture answers in place.
    pub opener_stages: SuspendStages,
    /// Stages of the conductors whose draws run under the capture (empty:
    /// all of the flow's draws).
    pub conductor_stages: SuspendStages,
    opener_powers: PowerKindSet,
    opener_relics: RelicKindSet,
    conductor_powers: PowerKindSet,
    conductor_relics: RelicKindSet,
}

impl CaptureGate {
    const fn new(opener_stages: u8, conductor_stages: u8) -> Self {
        Self {
            opener_stages: SuspendStages(opener_stages),
            conductor_stages: SuspendStages(conductor_stages),
            opener_powers: powers_in(&SUSPENDER_OPENER_POWERS_BY_STAGE, opener_stages),
            opener_relics: relics_in(&SUSPENDER_OPENER_RELICS_BY_STAGE, opener_stages),
            conductor_powers: powers_in(&SUSPENDER_POWERS_BY_STAGE, conductor_stages),
            conductor_relics: relics_in(&SUSPENDER_RELICS_BY_STAGE, conductor_stages),
        }
    }

    /// Presence prefilter (no false negative): a power of an opener kind is
    /// in the arena or an opener relic is owned.
    #[inline]
    #[must_use]
    pub fn opener_present(&self, state: &CombatState) -> bool {
        state.powers.present_kinds().intersects(&self.opener_powers)
            || state.relics.owned_kinds().intersects(&self.opener_relics)
    }

    /// Presence prefilter for the conductors (always true when the gate
    /// covers every draw).
    #[inline]
    #[must_use]
    pub fn conductor_present(&self, state: &CombatState) -> bool {
        self.conductor_stages.is_empty()
            || state.powers.present_kinds().intersects(&self.conductor_powers)
            || state.relics.owned_kinds().intersects(&self.conductor_relics)
    }

    /// The exact opener test: the player holds a positive amount of an
    /// opener power, or owns an opener relic.
    #[must_use]
    pub fn opener_active(&self, state: &CombatState) -> bool {
        any_stage(self.opener_stages, |i| {
            SUSPENDER_OPENER_POWER_LISTS_BY_STAGE[i]
                .iter()
                .any(|&k| state.player_power_amount(k) > 0)
                || SUSPENDER_OPENER_RELIC_LISTS_BY_STAGE[i]
                    .iter()
                    .any(|&k| state.relics.owns(k))
        })
    }

    /// The exact conductor test: the player holds a positive amount of a
    /// conductor power, or owns a conductor relic that can still fire this
    /// combat ([`relic_listener_spent`]).
    #[must_use]
    pub fn conductor_ready(&self, state: &CombatState) -> bool {
        self.conductor_stages.is_empty()
            || any_stage(self.conductor_stages, |i| {
                SUSPENDER_POWER_LISTS_BY_STAGE[i]
                    .iter()
                    .any(|&k| state.player_power_amount(k) > 0)
                    || SUSPENDER_RELIC_LISTS_BY_STAGE[i]
                        .iter()
                        .any(|&k| state.relics.owns(k) && !relic_listener_spent(state, k))
            })
    }
}

fn any_stage(stages: SuspendStages, mut f: impl FnMut(usize) -> bool) -> bool {
    (0..SUSPEND_STAGE_COUNT).any(|i| stages.has_index(i) && f(i))
}

/// A once-per-combat listener relic that has already fired this combat:
/// Centennial Puzzle draws on its first `AfterDamageReceived` only
/// (`CentennialPuzzle.cs` `_usedThisCombat`; Rust `Relic.counter != 0`).
#[must_use]
pub fn relic_listener_spent(state: &CombatState, kind: RelicKind) -> bool {
    match kind {
        RelicKind::CentennialPuzzle => !state
            .relics
            .iter()
            .any(|r| !r.is_melted && r.kind == RelicKind::CentennialPuzzle && r.counter == 0),
        _ => false,
    }
}

/// The enemy side's capture (GH #1129): every draw of the enemy side runs
/// under it, and it answers a DRAW-stage opener (Hellraiser auto-playing a
/// drawn card) or a SHUFFLE-stage one (Stratagem's reshuffle grid) where C#
/// awaits it.
pub const ENEMY_SIDE_CAPTURE: CaptureGate = CaptureGate::new(STAGE_DRAW | STAGE_SHUFFLE, 0);

/// A player action's capture (audit A-1, A-2): it answers a SHUFFLE-stage
/// opener (Stratagem's grid) that the draw of an ON_HIT / ON_KILL conductor
/// (Centennial Puzzle, Gremlin Horn) opens in the middle of the action.
pub const ACTION_CAPTURE: CaptureGate =
    CaptureGate::new(STAGE_SHUFFLE, STAGE_ON_HIT | STAGE_ON_KILL);

/// The ON_KILL conductors whose `AfterDeath` draw a player action's dormant
/// capture covers ([`crate::damage`]'s kill dispatch).
pub const ON_KILL_CONDUCTOR_RELICS: RelicKindSet =
    relics_in(&SUSPENDER_RELICS_BY_STAGE, STAGE_ON_KILL);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PowerKind;

    #[test]
    fn capture_gates_name_the_hand_written_listeners() {
        // The sets the two gates were hand-written over before Phase 1.4.
        let e = ENEMY_SIDE_CAPTURE;
        assert_eq!(
            e.opener_powers,
            PowerKindSet::from_kinds(&[PowerKind::Hellraiser, PowerKind::Stratagem])
        );
        assert_eq!(e.opener_relics, RelicKindSet::EMPTY);
        let a = ACTION_CAPTURE;
        assert_eq!(a.opener_powers, PowerKindSet::from_kinds(&[PowerKind::Stratagem]));
        assert_eq!(a.opener_relics, RelicKindSet::EMPTY);
        assert_eq!(a.conductor_powers, PowerKindSet::EMPTY);
        assert_eq!(
            a.conductor_relics,
            RelicKindSet::from_kinds(&[RelicKind::CentennialPuzzle, RelicKind::GremlinHorn])
        );
        assert_eq!(
            ON_KILL_CONDUCTOR_RELICS,
            RelicKindSet::from_kinds(&[RelicKind::GremlinHorn])
        );
    }

    #[test]
    fn turn_boundary_listeners_stay_out_of_player_actions() {
        use crate::suspender_sets_generated::SUSPENDER_RELIC_LISTS_BY_STAGE as R;
        let tb = R[0];
        assert!(tb.contains(&RelicKind::GamblingChip));
        assert!(tb.contains(&RelicKind::ToastyMittens));
        for (i, list) in R.iter().enumerate() {
            if SuspendStages::PLAYER_ACTION.has_index(i) {
                assert!(!list.contains(&RelicKind::GamblingChip));
                assert!(!list.contains(&RelicKind::ToastyMittens));
            }
        }
        assert_eq!(SuspendStages::ALL.0, 0x7f);
        assert_eq!(SuspendStages::NAMES[0], "turn_boundary");
    }
}
