//! Room-transition and combat-end step tables (refactoring plan §3.4,
//! Phase 2.8).
//!
//! The run manager used to spell both sequences out as one long function
//! each. They are now value tables of steps, like
//! [`crate::turn_clock::TurnPhase::END_TURN`]: plain `Copy` enums, no
//! function pointers. [`crate::RunManager`] walks a table and runs each step
//! through a `match`; a step either continues or finishes the walk with the
//! action's result. The order of the steps is the order of the statements
//! they replace.

/// One step of entering the room a map move chose (C# `RunManager.EnterRoom`
/// after `CreateRoom`), run in [`RoomEntryStep::MAP_MOVE`] order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoomEntryStep {
    /// Resolve an Unknown node to its concrete room type (the
    /// `Rng.UnknownMapPoint` roll) — `CreateRoom`'s room kind.
    ResolveRoomType,
    /// An event room pulls and binds its event before it is entered
    /// (`ActModel.PullNextEvent`, `EventModel.BeginEvent`), taking the
    /// [`crate::events::RoomEntrySnap`].
    BindEvent,
    /// `Hook.BeforeRoomEntered` (v0.111.0+, Dowsing quests on `?` nodes).
    BeforeRoomEntered,
    /// Push the coord-bearing room and fire `AfterRoomEntered`
    /// ([`crate::RunState::enter_room`]).
    EnterRoom,
    /// Open the room's screen by its type (combat, shop, rest site,
    /// treasure, event). Always finishes the walk.
    OpenRoom,
}

impl RoomEntryStep {
    /// The map move's room entry.
    pub const MAP_MOVE: [Self; 5] = [
        Self::ResolveRoomType,
        Self::BindEvent,
        Self::BeforeRoomEntered,
        Self::EnterRoom,
        Self::OpenRoom,
    ];
}

/// One step of leaving a finished combat (C# `CombatManager.EndCombatInternal`
/// tail and `RewardsCmd.OfferForRoomEnd`), run in
/// [`CombatEndStep::EXIT`] order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CombatEndStep {
    /// Record what the finished combat leaves on screen
    /// ([`crate::obs_shadow::RunObsShadow::note_combat_end`]).
    NoteObsShadow,
    /// The content `exit_combat` callback: combat → run write-back (HP,
    /// gold, relic counters, deck, Swipe steals), then the Swipe ledger is
    /// cleared.
    WriteBack,
    /// A lost fight ends the run here.
    Defeat,
    /// Run-side `Hook.AfterCombatEnd` (relic models), then Guilty's own.
    AfterCombatEnd,
    /// Run-side `Hook.AfterCombatVictory` (Sword of Stone, War Hammer).
    AfterCombatVictory,
    /// Killed Swipe thieves' cards come back (`SpecialCardReward`).
    SwipeReturns,
    /// A fight launched from an event option resumes the event.
    EventResume,
    /// The room's reward set: boss (run win, second boss, act-1/2 boss
    /// chain) or Monster / Elite rewards. Always finishes the walk.
    RoomRewards,
}

impl CombatEndStep {
    /// Leaving a finished combat.
    pub const EXIT: [Self; 8] = [
        Self::NoteObsShadow,
        Self::WriteBack,
        Self::Defeat,
        Self::AfterCombatEnd,
        Self::AfterCombatVictory,
        Self::SwipeReturns,
        Self::EventResume,
        Self::RoomRewards,
    ];
}

/// What a table step tells the walker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepFlow<R> {
    /// Run the next step.
    Next,
    /// Stop; the action's result.
    Done(R),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_end_with_their_finishing_step() {
        assert_eq!(
            RoomEntryStep::MAP_MOVE.last(),
            Some(&RoomEntryStep::OpenRoom)
        );
        assert_eq!(
            CombatEndStep::EXIT.last(),
            Some(&CombatEndStep::RoomRewards)
        );
        // The obs shadow reads the combat before the write-back takes it.
        assert_eq!(CombatEndStep::EXIT[0], CombatEndStep::NoteObsShadow);
        assert_eq!(CombatEndStep::EXIT[1], CombatEndStep::WriteBack);
    }
}
