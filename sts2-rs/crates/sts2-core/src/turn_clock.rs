//! Turn clock, typed stamps and side guards (refactoring plan §3.4, Phase
//! 2.4).
//!
//! C# keeps two counters that coincide until an extra turn: the combat's
//! `RoundNumber` and the player's `TurnNumber` (`PlayerCombatState`), which an
//! extra turn (Pael's Eye, v0.111.0 Ambergris) bumps without a new round
//! (CombatManager.cs:1866-1888). `ICombatState.RoundNumber` itself warns that
//! callers usually want `TurnNumber`. Mixing the two was the bug class behind
//! B08 (this turn's play record), LS04869 (Yah re-arming) and the event-log
//! turn numbers. [`RoundStamp`] and [`TurnStamp`] are distinct types, so
//! "did this happen this turn" cannot be compared against a round: the
//! comparison does not compile.
//!
//! [`SideGuard`] names the participant test a turn-boundary hook applies
//! before its body (plan §3.4 "가드 등록"). The powers' `AfterTurnEnd` /
//! `AfterSideTurnEnd` guards are registered in
//! [`crate::hooks::after_turn_end_guard`] and applied by the dispatcher
//! before any arm runs.

use crate::{CombatState, Side};

/// A combat round number (C# `CombatState.RoundNumber`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RoundStamp(u16);

/// A player turn number (C# `PlayerCombatState.TurnNumber`): the round plus
/// the extra turns taken this combat.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TurnStamp(u16);

impl RoundStamp {
    #[inline]
    #[must_use]
    pub const fn new(round: u16) -> Self {
        Self(round)
    }

    /// The raw round number (for display, the wire, and arithmetic that
    /// C# does on `RoundNumber`).
    #[inline]
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0
    }
}

impl TurnStamp {
    #[inline]
    #[must_use]
    pub const fn new(turn: u16) -> Self {
        Self(turn)
    }

    /// The raw turn number (for display, the wire, and arithmetic that C#
    /// does on `TurnNumber`).
    #[inline]
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0
    }

    /// The first player turn of the combat.
    #[inline]
    #[must_use]
    pub const fn is_first(self) -> bool {
        self.0 <= 1
    }
}

/// A read-only view of where the combat is in its turn cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TurnClock {
    pub round: RoundStamp,
    pub player_turn: TurnStamp,
    pub side: Side,
    /// Extra player turns taken this combat (the gap between the two
    /// stamps).
    pub extra_turns: u16,
}

impl CombatState {
    /// This combat's [`TurnClock`].
    #[inline]
    #[must_use]
    pub fn turn_clock(&self) -> TurnClock {
        TurnClock {
            round: self.round_stamp(),
            player_turn: self.turn_stamp(),
            side: self.side,
            extra_turns: self.combat_log.extra_turns_taken_this_combat,
        }
    }

    /// The current round as a [`RoundStamp`].
    #[inline]
    #[must_use]
    pub fn round_stamp(&self) -> RoundStamp {
        RoundStamp(self.round)
    }

    /// The current player turn as a [`TurnStamp`]
    /// ([`Self::turn_number`]).
    #[inline]
    #[must_use]
    pub fn turn_stamp(&self) -> TurnStamp {
        TurnStamp(self.turn_number())
    }
}

/// One phase of the turn-boundary table (plan §3.4 "페이즈 표", Phase 2.4):
/// C# `CombatManager`'s order from the player's end of turn to the next
/// player turn's play phase. It is the state of
/// [`crate::exec::Frame::Turn`], and [`Self::END_TURN`] is the chain
/// `Action::EndTurn` runs (`combat_loop::end_turn_dispatch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TurnPhase {
    /// `EndPlayerTurnPhaseOneInternal` (`combat_loop::end_player_turn_phase_one`).
    PlayerTurnEndOne,
    /// `EndPlayerTurnPhaseTwoInternal` (`combat_loop::end_player_turn_phase_two`).
    PlayerTurnEndTwo,
    /// The enemy side's start (`combat_loop::enemy_turn_start`).
    EnemyTurnStart,
    /// `ExecuteEnemyTurn` (`combat_loop::enemy_turn_exec`).
    EnemyTurnExec,
    /// `EndEnemyTurnInternal` (`combat_loop::enemy_turn_end`).
    EnemyTurnEnd,
    /// The next player turn's start (`combat_loop::start_player_turn`).
    PlayerTurnStart,
}

impl TurnPhase {
    /// The `EndTurn` chain, in order. Its indices are the phase numbers of
    /// `combat_loop::end_turn_phase` / `end_turn_dispatch_from`.
    pub const END_TURN: [Self; 6] = [
        Self::PlayerTurnEndOne,
        Self::PlayerTurnEndTwo,
        Self::EnemyTurnStart,
        Self::EnemyTurnExec,
        Self::EnemyTurnEnd,
        Self::PlayerTurnStart,
    ];

    /// The phase's index in [`Self::END_TURN`].
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// The phase after this one, `None` after the last.
    #[inline]
    #[must_use]
    pub const fn next(self) -> Option<Self> {
        let i = self.index() + 1;
        if i < Self::END_TURN.len() {
            Some(Self::END_TURN[i])
        } else {
            None
        }
    }

    /// Whether the phase is part of the enemy side (the span an enemy-side
    /// capture covers).
    #[inline]
    #[must_use]
    pub const fn is_enemy_side(self) -> bool {
        matches!(
            self,
            Self::EnemyTurnStart | Self::EnemyTurnExec | Self::EnemyTurnEnd
        )
    }
}

/// Which creatures a turn-boundary hook fires for (plan §3.4). The guard is
/// part of the registration, so a body cannot forget it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SideGuard {
    /// The owner's side is the side whose turn starts or ends
    /// (`side == Owner.Side`).
    OwnerSide,
    /// The owner is among the turn's participants
    /// (`participants.Contains(Owner)`, v0.114.0 `AfterSideTurnEnd`).
    Participant,
    /// Only on the enemy side's turn.
    EnemySideOnly,
    /// Only on the player side's turn.
    PlayerSideOnly,
    /// No guard.
    Always,
}

impl SideGuard {
    /// Whether a hook for `owner` fires on `side`'s turn boundary, where
    /// `participant` says whether the owner takes part in that turn.
    #[inline]
    #[must_use]
    pub const fn admits(self, owner: Side, side: Side, participant: bool) -> bool {
        match self {
            Self::OwnerSide => matches!(
                (owner, side),
                (Side::Player, Side::Player) | (Side::Enemy, Side::Enemy)
            ),
            Self::Participant => participant,
            Self::EnemySideOnly => matches!(side, Side::Enemy),
            Self::PlayerSideOnly => matches!(side, Side::Player),
            Self::Always => true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hooks::after_turn_end_guard;
    use crate::{GameVersion, PowerKind};

    #[test]
    fn stamps_are_distinct_types_over_the_same_numbers() {
        let mut st = CombatState::default();
        st.round = 3;
        st.combat_log.extra_turns_taken_this_combat = 1;
        let clock = st.turn_clock();
        assert_eq!(clock.round, RoundStamp::new(3));
        assert_eq!(clock.player_turn, TurnStamp::new(4));
        assert_eq!(clock.extra_turns, 1);
        assert!(!clock.player_turn.is_first());
    }

    #[test]
    fn turn_phase_table_is_in_index_order() {
        for (i, p) in TurnPhase::END_TURN.iter().enumerate() {
            assert_eq!(p.index(), i);
            assert_eq!(p.next(), TurnPhase::END_TURN.get(i + 1).copied(), "{p:?}");
        }
        let enemy: Vec<_> = TurnPhase::END_TURN
            .iter()
            .filter(|p| p.is_enemy_side())
            .map(|p| p.index())
            .collect();
        assert_eq!(enemy, [2, 3, 4]);
    }

    #[test]
    fn side_guards_admit_as_named() {
        use Side::{Enemy, Player};
        assert!(SideGuard::OwnerSide.admits(Player, Player, false));
        assert!(!SideGuard::OwnerSide.admits(Player, Enemy, true));
        assert!(SideGuard::Participant.admits(Player, Enemy, true));
        assert!(!SideGuard::Participant.admits(Player, Player, false));
        assert!(SideGuard::EnemySideOnly.admits(Player, Enemy, false));
        assert!(SideGuard::PlayerSideOnly.admits(Enemy, Player, false));
        assert!(SideGuard::Always.admits(Enemy, Player, false));
    }

    #[test]
    fn turn_end_guards_follow_the_version_gate() {
        // audit C-1 / 003224: the participant guard arrived with v0.113.1's
        // `AfterSideTurnEnd`.
        for k in [
            PowerKind::Strangle,
            PowerKind::NoDraw,
            PowerKind::NoEnergyGain,
        ] {
            assert_eq!(
                after_turn_end_guard(k, GameVersion::V0_114_0),
                SideGuard::Participant
            );
            assert_eq!(
                after_turn_end_guard(k, GameVersion::V0_111_0),
                SideGuard::Always
            );
        }
        assert_eq!(
            after_turn_end_guard(PowerKind::Constrict, GameVersion::V0_107_1),
            SideGuard::Participant
        );
        assert_eq!(
            after_turn_end_guard(PowerKind::ChoBarbs, GameVersion::V0_114_0),
            SideGuard::Always
        );
    }
}
