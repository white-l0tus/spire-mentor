//! Host semantics profile: every flag that says "which host is driving this
//! simulation" rather than "what happened in the game", in one place.
//!
//! The real game and the AlphaDefect headless C# host
//! (`AlphaDefect-Public/engine/Sts2Headless`) run the same content but differ
//! in a handful of host-level behaviours (when `AfterSideTurnStart` fires
//! around a turn-start pick, the order a deck select hands back its picks,
//! `TestMode.IsOn`, ...). They used to be loose `bool`s on [`crate::RunState`]
//! and [`crate::CombatState`]; [`HostProfile`] folds them into one small
//! `Copy` value that the run carries and the run→combat builder copies once
//! ([`crate::RunState::combat_host_profile`]).
//!
//! A newly found host-specific behaviour adds one field here and one entry in
//! each of [`HostProfile::GAME`] / [`HostProfile::ALPHADEFECT_HOST`], instead
//! of another loose flag.
//!
//! Every field's default is the old flag's `false` default:
//! `HostProfile::default() == HostProfile::GAME`. Like the flags it replaces,
//! the profile is constant for a run / fight and is not hashed
//! ([`crate::hashing`]).

/// How a select opened by a hook listener inside another action is shown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SelectSemantics {
    /// The real game: `HookPlayerChoiceContext` detaches the rest of the
    /// listener walk onto the action queue and the select surfaces once the
    /// outer action ends (modelled in part by [`crate::ParkedHookChoice`];
    /// the full queue semantics is Phase 3).
    #[default]
    QueuedHook,
    /// The AlphaDefect host (and selector-driven play): the select is shown
    /// where the listener awaits it, in place.
    InPlace,
}

/// When `AfterSideTurnStart` (Furnace) and Plasma run relative to a
/// turn-start setup pick (Entropy's `FromHand` select).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SideTurnStartOnPick {
    /// The game's own order: the pick pauses `SetupPlayerTurn`, and the side
    /// turn start fires while the screen is open.
    #[default]
    Early,
    /// The AlphaDefect host: a setup pick does not pause `StartTurn`, so the
    /// side turn start waits for the pick (and the rest of
    /// `SetupPlayerTurn`).
    Deferred,
}

/// The order a pick-N deck select hands its cards back in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SelectionOrder {
    /// Ascending offer order, as the game's selector returns them.
    #[default]
    Offer,
    /// The order the cards were picked (the AlphaDefect host's
    /// `CardSelectDecision` resolves `_selected` as clicked).
    Pick,
}

/// The host-level semantics a run or combat is simulated under. See the
/// module docs.
///
/// Five one-byte fields (alignment 1): it replaces three loose `bool`s on
/// [`crate::CombatState`] without growing it.
/// How the engine drives the commands that have a frame form (plan §3.1.3,
/// §6.1 rule 4). Not a host semantic: both drives must produce the same
/// state (I-X1, the Z-6 fuzzer), so it is a migration switch carried next
/// to the profile.
///
/// Phase 3 made `Frames` the default (both profiles) after the Phase 2
/// shadow soak. `Inline` stays as a debug fallback (the adapter's
/// `STS2_EXEC_FRAMES=0`) and as the reference side of the I-X1 fuzzers
/// until the inline loops are removed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ExecDrive {
    /// The native call stack (the pre-Phase-2 code); the debug fallback.
    Inline,
    /// [`crate::exec`] frames, one step per frame boundary.
    #[default]
    Frames,
}

impl ExecDrive {
    #[inline]
    #[must_use]
    pub const fn frames(self) -> bool {
        matches!(self, Self::Frames)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct HostProfile {
    /// How a select opened inside a hook listener is shown. Read by
    /// [`Self::captures_in_place_selects`] (Phase 1.4): `InPlace` captures a
    /// player action's listener select for every character, `QueuedHook`
    /// only for the Fool (its pre-profile behaviour).
    pub select: SelectSemantics,
    /// When the side turn start fires around a turn-start setup pick
    /// (formerly `RunState::host_defers_side_turn_start` /
    /// `CombatState::defer_side_turn_start_on_pick`).
    pub side_turn_start_on_pick: SideTurnStartOnPick,
    /// The order deck selects return their picks in (formerly
    /// `RunState::host_selections_in_pick_order`). Read by the run layer
    /// only (Pael's Tooth's stash order).
    pub selection_order: SelectionOrder,
    /// The host runs the game with `TestMode.IsOn`, so the few combat
    /// branches that read it take the test-mode path: Rolling Boulder hits
    /// every enemy in one `CreatureCmd.Damage` (`RollingBoulderPower.cs`
    /// `TestMode.IsOn` branch) instead of one call per enemy as the boulder
    /// rolls (formerly `RunState::host_test_mode` /
    /// `CombatState::host_test_mode`).
    pub test_mode: bool,
    /// The host's turn-start picks are real screens (the C# headless host's
    /// `STS2_INTERACTIVE_TURN_START_PICKS`, and the game): `EntropyPower`'s
    /// `FromHand` select signals `SignalPlayerChoiceBegun` and pauses
    /// `SetupPlayerTurn` (GH #1642). Off in parity mode, where the host
    /// patches Entropy to auto-take synchronously (formerly
    /// `CombatState::interactive_turn_start_picks`).
    ///
    /// Not a host constant: it is derived from the run's decision mode.
    /// The run→combat builder sets it from
    /// [`crate::RunState::has_agent_decisions`]
    /// ([`crate::RunState::combat_host_profile`]), so the value stored on
    /// `RunState::host` is ignored. Combat-only states built outside a run
    /// set it directly.
    pub interactive_turn_start_picks: bool,
    /// Frame or inline drive ([`ExecDrive`]); `Frames` in both profiles.
    pub drive: ExecDrive,
}

impl HostProfile {
    /// The real game, and the parity harness's headless C# oracle: every
    /// field at its old `false` default.
    pub const GAME: Self = Self {
        select: SelectSemantics::QueuedHook,
        side_turn_start_on_pick: SideTurnStartOnPick::Early,
        selection_order: SelectionOrder::Offer,
        test_mode: false,
        interactive_turn_start_picks: false,
        drive: ExecDrive::Frames,
    };

    /// The AlphaDefect headless C# host (the `rust-adapter`'s reference
    /// host): the combination its `configure` turns on.
    /// `interactive_turn_start_picks` is `true` because that host runs with
    /// agent decisions; a run re-derives it at combat entry
    /// ([`crate::RunState::combat_host_profile`]).
    pub const ALPHADEFECT_HOST: Self = Self {
        select: SelectSemantics::InPlace,
        side_turn_start_on_pick: SideTurnStartOnPick::Deferred,
        selection_order: SelectionOrder::Pick,
        test_mode: true,
        interactive_turn_start_picks: true,
        drive: ExecDrive::Frames,
    };

    /// The side turn start waits for a turn-start setup pick
    /// ([`SideTurnStartOnPick::Deferred`]).
    #[inline]
    #[must_use]
    pub const fn defers_side_turn_start(self) -> bool {
        matches!(self.side_turn_start_on_pick, SideTurnStartOnPick::Deferred)
    }

    /// Deck selects hand their picks back in pick order
    /// ([`SelectionOrder::Pick`]).
    #[inline]
    #[must_use]
    pub const fn selections_in_pick_order(self) -> bool {
        matches!(self.selection_order, SelectionOrder::Pick)
    }

    /// This profile with `drive` replaced.
    #[inline]
    #[must_use]
    pub const fn with_drive(self, drive: ExecDrive) -> Self {
        Self { drive, ..self }
    }

    /// This profile with `interactive_turn_start_picks` replaced.
    #[inline]
    #[must_use]
    pub const fn with_interactive_turn_start_picks(self, on: bool) -> Self {
        Self {
            interactive_turn_start_picks: on,
            ..self
        }
    }

    /// Can a select opened by a listener inside one player action be shown
    /// in place, where the listener awaits it (audit A-1, A-2)? The host
    /// half of [`crate::combat_loop`]'s `action_capture_possible`; the
    /// listener half is the generated per-stage sets
    /// ([`crate::suspend_potential::ACTION_CAPTURE`]).
    ///
    /// v0.114.0 or later (the AlphaDefect host's build), and:
    /// - [`SelectSemantics::InPlace`] (the AlphaDefect host): every
    ///   character. The host awaits the select in place whoever plays.
    /// - [`SelectSemantics::QueuedHook`] ([`Self::GAME`]): the Fool only,
    ///   as before the profile existed. The real game queues such a select
    ///   (Phase 3); core tests and the live advisor that run the Fool under
    ///   the default profile keep the capture they had.
    #[inline]
    #[must_use]
    pub fn captures_in_place_selects(self, state: &crate::CombatState) -> bool {
        state.game_version >= crate::GameVersion::V0_114_0
            && match self.select {
                SelectSemantics::InPlace => true,
                SelectSemantics::QueuedHook => state.player.fool.is_some(),
            }
    }

    /// Does the enemy side capture a select opened by one of its draws and
    /// answer it where it opened? Yes under every profile: C# runs monster
    /// attacks' hooks under a `BlockingPlayerChoiceContext`
    /// (`AttackCommand.cs:670`), which halts the enemy turn at the select in
    /// the game and in the host alike (GH #1129). The host half of
    /// [`crate::combat_loop`]'s `enemy_side_select_possible`.
    #[inline]
    #[must_use]
    pub const fn captures_enemy_side_selects(self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn game_profile_is_the_all_false_default() {
        assert_eq!(HostProfile::default(), HostProfile::GAME);
        let g = HostProfile::GAME;
        assert!(!g.defers_side_turn_start());
        assert!(!g.selections_in_pick_order());
        assert!(!g.test_mode);
        assert!(!g.interactive_turn_start_picks);
        // Phase 3: the frame drive is the default in both profiles.
        assert_eq!(g.drive, ExecDrive::Frames);
        assert_eq!(HostProfile::ALPHADEFECT_HOST.drive, ExecDrive::Frames);
    }

    #[test]
    fn alphadefect_host_profile_turns_every_host_flag_on() {
        let h = HostProfile::ALPHADEFECT_HOST;
        assert!(h.defers_side_turn_start());
        assert!(h.selections_in_pick_order());
        assert!(h.test_mode);
        assert!(h.interactive_turn_start_picks);
        assert!(
            !h.with_interactive_turn_start_picks(false)
                .interactive_turn_start_picks
        );
    }

    #[test]
    fn host_profile_fits_in_a_word() {
        assert!(core::mem::size_of::<HostProfile>() <= 8);
    }
}
