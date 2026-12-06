//! Phase 2 execution kernel (refactoring plan §3.1): an explicit, value-typed
//! frame stack and its driver.
//!
//! C# runs every command as an `async` method, so a card select opened deep
//! inside a draw, an auto-play or a hook walk simply awaits where it stands.
//! The Rust engine is direct-call code that cannot stop half way, so each
//! such point grew a hand-written resume slot (`pending_*` on
//! [`CombatState`]). A [`Frame`] is the data form of "where a command is":
//! the stack of frames is the continuation, it clones with the state, and it
//! holds no function pointers (a continuation is a table index, never an
//! address), so it hashes and compares like any other state.
//!
//! # Two drivers, one implementation (plan §3.1.3)
//!
//! A command with a frame form is written as a step function that both
//! drivers call:
//!
//! * the **inline drive** loops over the step on the native call stack (the
//!   pre-Phase-2 code, byte for byte);
//! * the **frame drive** ([`ExecDrive::Frames`](crate::ExecDrive)) pushes a
//!   frame and lets [`run_to`] step it one frame boundary at a time.
//!
//! The two must reach the same state on every input (I-X1, fuzzer Z-6:
//! [`fuzz::z6_draw`]), and stopping at any frame boundary and resuming on a
//! clone must equal not stopping (I-A4, fuzzer Z-2: [`fuzz::z2_draw`]).
//!
//! # Transition rule (until Phase 3)
//!
//! The legacy resume slots still own every continuation that crosses an
//! [`apply`](crate::apply) return. A frame that suspends on an open select
//! therefore *unwinds*: its step parks the owed remainder in the legacy slot
//! exactly as the inline drive does (the step function is shared, so this is
//! the same code), and the frame pops. The stack is empty whenever control
//! leaves the engine (I-A2 holds for it trivially), and Phase 3 replaces the
//! unwind by leaving the frame in place.
//!
//! # Frames
//!
//! Only the frames with a step function exist; plan §3.1.2 lists the rest
//! (`Turn`, `PlayCard`, `Attack`, `Damage`, `Kill`, …), each added with its
//! driver step. `Draw` is the first vertical slice (Phase 2.1): C#
//! `CardPileCmd.Draw`'s per-card loop. `HookWalk` (Phase 2.2) is a resumed
//! `Hook.AfterCardPlayed` listener walk, and `AutoPlay` (Phase 2.3) is the
//! per-card loop that awaits each collected `CardCmd.AutoPlay`. `PlayCard`
//! (Phase 2.3) is a hand play's `OnPlayWrapper` tail after the first
//! `OnPlay`: one step per play iteration (`AfterCardPlayed`, each replay, the
//! Echo copy) and one for the result-pile move, with the play's captured
//! state in the `PlayRecord` table.
//!
//! # Parked walks (Phase 2.2)
//!
//! A walk whose listener surfaced a select is the one continuation that
//! already outlives an [`apply`](crate::apply) return as a *value*: a
//! [`HookWalk`] cursor (event and listener range, `Copy`) parked on the
//! stack with its listener snapshot in the shared `ExecStack` `walk_buf`.
//! Parked walks are not frames (the driver never steps them); resuming one
//! moves it onto the frame stack as [`Frame::HookWalk`]. Phase 3 merges the
//! two once frames stop unwinding.

use std::num::NonZeroU32;

use smallvec::SmallVec;

use crate::cards::{CardTags, CardType};
use crate::{CardUid, CombatState, StepResult};

/// What one step of the per-card draw loop did
/// ([`CombatState::draw_loop_step`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawStep {
    /// A card was taken and nothing opened: the loop goes on.
    Next,
    /// The loop ends (hand full, combat ending, nothing left to draw).
    Stop,
    /// A select opened; the owed remainder is parked on
    /// [`CombatState::pending_draw_resume`].
    Suspended,
}

/// `Frame::Draw` options (C# `CardPileCmd.Draw(…, fromHandDraw)`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DrawFlags(u8);

impl DrawFlags {
    const HAND: u8 = 1;

    #[inline]
    #[must_use]
    pub const fn new(from_hand_draw: bool) -> Self {
        Self(if from_hand_draw { Self::HAND } else { 0 })
    }

    #[inline]
    #[must_use]
    pub const fn from_hand_draw(self) -> bool {
        self.0 & Self::HAND != 0
    }
}

/// Which hook a [`HookWalk`] walks. Only `AfterCardPlayed` parks today
/// (plan §6.2 item 2.2 starts there).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HookId {
    /// C# `Hook.AfterCardPlayed`.
    AfterCardPlayed,
}

/// One listener of a walk's snapshot (plan §3.3 `ListenerRef`): the power
/// instance and the per-play amount its arming handed the walk when it
/// parked (C# `amountsForPlayedCards`, keyed by card; `0` when the listener
/// owns none).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ListenerRef {
    pub uid: NonZeroU32,
    pub owned: i32,
}

/// The `AfterCardPlayed` event a walk delivers (the parts of C# `CardPlay`
/// its listeners read).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CardPlayEv {
    /// The play's sequence number: the innermost (largest) parked play
    /// resumes first.
    pub seq: u32,
    /// The played card (Stretch's latch).
    pub card: Option<CardUid>,
    /// The played card's tags.
    pub tags: CardTags,
    /// The played card's type: Storm / Subroutine fire for a Power, Master
    /// Planner for a Skill.
    pub card_type: Option<CardType>,
    /// Whether the played card is an Attack (Calamity).
    pub is_attack: bool,
    /// Whether the played card is a Soul (Haunt, Devour Life).
    pub is_soul: bool,
}

/// A hook walk's cursor state (plan §3.1.2 `HookWalk`): the hook, its event
/// and the walk's listener snapshot, a range of `ExecStack` `walk_buf`.
/// `Copy` and at most 20 bytes, so it rides in a [`Frame`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HookWalk {
    pub hook: HookId,
    pub ev: CardPlayEv,
    start: u8,
    len: u8,
}

impl HookWalk {
    /// Listeners in the walk's snapshot.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// `Frame::AutoPlay` options.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AutoPlayFlags(u8);

impl AutoPlayFlags {
    const EXHAUST: u8 = 1;
    const TOP_LEVEL: u8 = 2;

    #[inline]
    #[must_use]
    pub const fn new(force_exhaust: bool, top_level: bool) -> Self {
        Self(
            if force_exhaust { Self::EXHAUST } else { 0 }
                | if top_level { Self::TOP_LEVEL } else { 0 },
        )
    }

    /// `card.ExhaustOnNextPlay` for every collected card.
    #[inline]
    #[must_use]
    pub const fn force_exhaust(self) -> bool {
        self.0 & Self::EXHAUST != 0
    }

    /// A batch outside any card or potion (turn-start Mayhem): each play
    /// ends with `CheckForEmptyHand`.
    #[inline]
    #[must_use]
    pub const fn top_level(self) -> bool {
        self.0 & Self::TOP_LEVEL != 0
    }
}

/// What one step of the collected auto-play loop did
/// ([`crate::combat_loop::auto_play_loop_step`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoPlayStep {
    /// The card was played and nothing parked: the loop goes on.
    Next,
    /// Combat is over or ending: the rest stay on Play unplayed.
    Stop,
    /// The card surfaced a select; the not-yet-played siblings are parked
    /// on [`CombatState::pending_autoplay_resume`].
    Suspended,
}

/// Where a hand-play tail stands (`Frame::PlayCard`): C# `OnPlayWrapper`'s
/// play loop after the first `OnPlay`, one play iteration per step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PlayCursor {
    /// The first play's post-`OnPlay` half (enchantment and affliction
    /// `OnPlay`, `CardPlayFinished`, `AfterCardPlayed`), or the iteration a
    /// parked tail resumes in (`TailResume`).
    Head,
    /// `extra_plays` replay `i` (0-based), from its `BeforeCardPlayed`.
    Replay(i32),
    /// The Echo Form copy.
    Echo,
    /// The result-pile move, `CheckForEmptyHand`, the Void Form end turn and
    /// the combat-end check.
    Cleanup,
}

/// What one step of a hand-play tail did
/// ([`crate::combat_loop::play_tail_step`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlayStep {
    /// Go on at the cursor.
    Next(PlayCursor),
    /// The tail ended: finished, faulted, or parked on a surfaced choice
    /// ([`StepResult::PendingChoice`], the record moved to the legacy
    /// `pending_play` slot).
    Done(StepResult),
}

/// A hand play's captured state (the `PlayRecord` of plan §3.1.2 `plays`):
/// the play-start card snapshot, cost, replay count, Echo inputs and the
/// result-pile decisions taken before `OnPlay`.
pub type PlayRecord = crate::combat_loop::CardPlayFinish;

/// `StepResult` as a frame return value.
const fn step_result_code(r: StepResult) -> u32 {
    match r {
        StepResult::Advanced => 0,
        StepResult::PendingChoice => 1,
        StepResult::CombatWon => 2,
        StepResult::CombatLost => 3,
        StepResult::InvalidTarget => 4,
        StepResult::IllegalPlay => 5,
    }
}

const fn step_result_of(code: u32) -> StepResult {
    match code {
        0 => StepResult::Advanced,
        1 => StepResult::PendingChoice,
        2 => StepResult::CombatWon,
        3 => StepResult::CombatLost,
        4 => StepResult::InvalidTarget,
        _ => StepResult::IllegalPlay,
    }
}

/// One execution frame (plan §3.1.2). `Copy`, at most 32 bytes, no function
/// pointers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Frame {
    /// C# `CardPileCmd.Draw`'s per-card loop: `left` cards still to take,
    /// `moved` taken so far (the command's return value).
    Draw {
        left: i32,
        moved: u32,
        flags: DrawFlags,
    },
    /// A resumed hook walk: `next` is the cursor into `walk`'s listener
    /// snapshot. Returns `1` when a listener surfaced a select again (the
    /// rest parked), else `0`.
    HookWalk { walk: HookWalk, next: u8 },
    /// The collected auto-play loop (`play_collected_auto_plays`: C#
    /// `await CardCmd.AutoPlay` per card): `len` cards from
    /// `ExecStack` `card_buf[start..]`, `next` the cursor. Returns `1`
    /// when a card surfaced a select (the rest parked), else `0`.
    AutoPlay {
        start: u8,
        len: u8,
        next: u8,
        flags: AutoPlayFlags,
    },
    /// A hand play's tail (`combat_loop::finish_card_play`): the play's
    /// record is the topmost of `ExecStack` `plays`. Returns the play's
    /// `StepResult`.
    PlayCard { cursor: PlayCursor },
}

const _: () = assert!(
    core::mem::size_of::<Frame>() <= 32,
    "Frame must stay <= 32 bytes"
);
const _: () = assert!(
    core::mem::size_of::<HookWalk>() <= 20,
    "HookWalk must stay <= 20 bytes"
);

/// Inline frame capacity: the deepest frame nesting the engine reaches
/// without a heap spill (a draw inside a rider's draw inside an auto-play's
/// draw is 3).
const INLINE_FRAMES: usize = 4;

/// The frame stack (plan §3.1.2). Lives on [`CombatState::exec`].
#[derive(Debug, Default, PartialEq, Eq, Hash)]
pub struct ExecStack {
    frames: SmallVec<[Frame; INLINE_FRAMES]>,
    /// The return value of the frame that popped last (a frame's result is
    /// read by the code that pushed it, right after [`run_to`]).
    ret: u32,
    /// The walk and auto-play buffers. `None` whenever all of them are
    /// empty (always at rest without a parked walk, and always under the
    /// inline drive without one), so a resting state pays one pointer of
    /// size and nothing to clone; two equal stacks never differ by an empty
    /// box ([`Self::trim`]).
    aux: Option<Box<ExecAux>>,
}

/// [`ExecStack`]'s buffers (plan §3.1.2 `walk_buf`), boxed off the hot
/// clone path.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct ExecAux {
    /// Listener snapshots of the parked walks and the `HookWalk` frames,
    /// each a range.
    walk_buf: SmallVec<[ListenerRef; 4]>,
    /// Walks parked behind a surfaced select, in park order (see the module
    /// docs). Resumed innermost play first.
    parked: SmallVec<[HookWalk; 1]>,
    /// The collected cards of the `AutoPlay` frames, each a range; a stack
    /// (a frame's range is always the topmost one while it runs).
    card_buf: SmallVec<[CardUid; 4]>,
    /// The `PlayRecord` table: one record per `PlayCard` frame, a stack (a
    /// frame's record is the topmost one between its steps; a step takes it
    /// out while it runs and puts it back unless the tail ended).
    plays: Vec<PlayRecord>,
}

impl ExecAux {
    fn is_empty(&self) -> bool {
        self.walk_buf.is_empty()
            && self.parked.is_empty()
            && self.card_buf.is_empty()
            && self.plays.is_empty()
    }
}

impl Clone for ExecStack {
    #[inline]
    fn clone(&self) -> Self {
        // `Frame: Copy`: one memcpy, and nothing at all at rest.
        Self {
            frames: SmallVec::from_slice(&self.frames),
            ret: self.ret,
            aux: self.aux.clone(),
        }
    }
}

const _: () = assert!(
    core::mem::size_of::<ExecStack>() <= 32 * INLINE_FRAMES + 24,
    "ExecStack grew past its inline budget"
);

impl ExecStack {
    #[must_use]
    pub fn new() -> Self {
        Self {
            frames: SmallVec::new(),
            ret: 0,
            aux: None,
        }
    }

    #[inline]
    fn aux_mut(&mut self) -> &mut ExecAux {
        self.aux.get_or_insert_with(Box::default)
    }

    /// Drop the buffers once they are all empty.
    #[inline]
    fn trim(&mut self) {
        if self.aux.as_deref().is_some_and(ExecAux::is_empty) {
            self.aux = None;
        }
    }

    #[inline]
    fn walk_slot(&self, i: usize) -> ListenerRef {
        self.aux
            .as_deref()
            .expect("walk range without buffers")
            .walk_buf[i]
    }

    #[inline]
    fn card_slot(&self, i: usize) -> CardUid {
        self.aux
            .as_deref()
            .expect("auto-play range without buffers")
            .card_buf[i]
    }

    #[inline]
    fn card_range(&self, s: usize, e: usize) -> &[CardUid] {
        self.aux.as_deref().map_or(&[], |a| &a.card_buf[s..e])
    }

    /// Drop every frame and its buffers, keeping the parked walks: a state
    /// cloned mid-command whose continuation is a snapshot replay, not
    /// these frames (Z-1, `combat_loop`'s enemy-side capture).
    pub fn clear_frames(&mut self) {
        while let Some(f) = self.frames.pop() {
            if let Frame::HookWalk { walk, .. } = f {
                self.remove_walk_range(walk.start, walk.len);
            }
        }
        if let Some(a) = self.aux.as_deref_mut() {
            a.card_buf.clear();
            a.plays.clear();
        }
        self.trim();
        self.ret = 0;
    }

    // ── parked walks (Phase 2.2) ──

    /// Whether any walk is parked behind a select.
    #[inline]
    #[must_use]
    pub fn has_parked_walks(&self) -> bool {
        self.aux.as_deref().is_some_and(|a| !a.parked.is_empty())
    }

    /// The parked walks, in park order.
    #[inline]
    #[must_use]
    pub fn parked_walks(&self) -> &[HookWalk] {
        self.aux.as_deref().map_or(&[], |a| &a.parked)
    }

    /// The listener snapshot of `walk` (a parked walk or a frame's).
    #[inline]
    #[must_use]
    pub fn listeners(&self, walk: &HookWalk) -> &[ListenerRef] {
        let s = walk.start as usize;
        let n = walk.len as usize;
        self.aux.as_deref().map_or(&[], |a| &a.walk_buf[s..s + n])
    }

    /// Append `slots` to the snapshot buffer as a new walk's range.
    fn alloc_walk(&mut self, hook: HookId, ev: CardPlayEv, slots: &[ListenerRef]) -> HookWalk {
        let buf = &mut self.aux_mut().walk_buf;
        let start = u8::try_from(buf.len()).expect("walk_buf overflow");
        let len = u8::try_from(slots.len()).expect("walk listener overflow");
        buf.extend_from_slice(slots);
        HookWalk {
            hook,
            ev,
            start,
            len,
        }
    }

    /// Park a walk with listener snapshot `slots` (pushed last, like the
    /// pre-2.2 `deferred_walks.push`).
    pub fn park_walk(&mut self, hook: HookId, ev: CardPlayEv, slots: &[ListenerRef]) {
        let w = self.alloc_walk(hook, ev, slots);
        self.aux_mut().parked.push(w);
    }

    /// Remove the parked walk at `i` and its snapshot range, returning the
    /// cursor and a copy of its listeners.
    fn unpark_at(&mut self, i: usize) -> (HookWalk, SmallVec<[ListenerRef; 4]>) {
        let w = self.aux_mut().parked.remove(i);
        let slots = SmallVec::from_slice(self.listeners(&w));
        self.remove_walk_range(w.start, w.len);
        self.trim();
        (w, slots)
    }

    /// Take the parked walk of the innermost play (the largest `seq`; the
    /// last of equals, as `Iterator::max_by_key`).
    pub fn take_innermost_walk(&mut self) -> Option<(HookWalk, SmallVec<[ListenerRef; 4]>)> {
        let parked = self.parked_walks();
        let i = (0..parked.len()).max_by_key(|&i| parked[i].ev.seq)?;
        Some(self.unpark_at(i))
    }

    /// Take the first parked walk of the play with sequence `seq`.
    pub fn take_walk_of(&mut self, seq: u32) -> Option<(HookWalk, SmallVec<[ListenerRef; 4]>)> {
        let i = self.parked_walks().iter().position(|w| w.ev.seq == seq)?;
        Some(self.unpark_at(i))
    }

    /// Cut `[start, start + len)` out of the snapshot buffer and shift every
    /// range above it (parked walks and `HookWalk` frames) down.
    fn remove_walk_range(&mut self, start: u8, len: u8) {
        if len == 0 {
            return;
        }
        let (s, n) = (start as usize, len as usize);
        let fix = |w: &mut HookWalk| {
            if w.start > start {
                w.start -= len;
            }
        };
        let aux = self.aux_mut();
        aux.walk_buf.drain(s..s + n);
        aux.parked.iter_mut().for_each(fix);
        for f in &mut self.frames {
            if let Frame::HookWalk { walk, .. } = f {
                fix(walk);
            }
        }
    }

    /// Frames on the stack.
    #[inline]
    #[must_use]
    pub fn depth(&self) -> usize {
        self.frames.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// The frames, bottom first.
    #[inline]
    #[must_use]
    pub fn frames(&self) -> &[Frame] {
        &self.frames
    }

    #[inline]
    #[must_use]
    pub fn top(&self) -> Option<Frame> {
        self.frames.last().copied()
    }

    #[inline]
    pub fn push(&mut self, f: Frame) {
        self.frames.push(f);
    }

    /// Replace the top frame (a step that advanced its own cursor).
    #[inline]
    fn set_top(&mut self, f: Frame) {
        if let Some(t) = self.frames.last_mut() {
            *t = f;
        }
    }

    /// Pop the top frame, recording its return value and releasing its
    /// buffer range.
    #[inline]
    fn pop_returning(&mut self, ret: u32) {
        match self.frames.pop() {
            Some(Frame::HookWalk { walk, .. }) => {
                self.remove_walk_range(walk.start, walk.len);
                self.trim();
            }
            Some(Frame::AutoPlay { start, .. }) => {
                self.aux_mut().card_buf.truncate(start as usize);
                self.trim();
            }
            _ => {}
        }
        self.ret = ret;
    }

    /// Push a `PlayCard` frame's record.
    #[inline]
    fn push_play(&mut self, rec: PlayRecord) {
        self.aux_mut().plays.push(rec);
    }

    /// Take the topmost `PlayCard` record out (its frame is stepping).
    #[inline]
    fn pop_play(&mut self) -> PlayRecord {
        let rec = self
            .aux
            .as_deref_mut()
            .and_then(|a| a.plays.pop())
            .expect("PlayCard frame without its record");
        self.trim();
        rec
    }

    /// The `PlayCard` records, bottom first.
    #[inline]
    #[must_use]
    pub fn plays(&self) -> &[PlayRecord] {
        self.aux.as_deref().map_or(&[], |a| &a.plays)
    }

    /// Take the return value of the frame that popped last, leaving the
    /// register at `0`: a transient, so it never outlives the read that
    /// follows [`run_to`] and two equal states never differ by it.
    #[inline]
    pub fn take_ret(&mut self) -> u32 {
        core::mem::take(&mut self.ret)
    }
}

/// Step the top frame once: advance its cursor, push a child, or pop it.
pub fn step(st: &mut CombatState) {
    let Some(top) = st.exec.top() else {
        return;
    };
    match top {
        Frame::Draw { left, moved, flags } => {
            let mut remaining = left;
            let mut mv = moved as usize;
            let r = if remaining > 0 {
                st.draw_loop_step(&mut remaining, &mut mv, flags.from_hand_draw(), None)
            } else {
                DrawStep::Stop
            };
            let mv = u32::try_from(mv).unwrap_or(u32::MAX);
            match r {
                DrawStep::Next if remaining > 0 => st.exec.set_top(Frame::Draw {
                    left: remaining,
                    moved: mv,
                    flags,
                }),
                // `Suspended` unwinds: the step already parked the remainder
                // on `pending_draw_resume`, as the inline loop does.
                _ => st.exec.pop_returning(mv),
            }
        }
        Frame::HookWalk { walk, next } => {
            if next >= walk.len {
                st.exec.pop_returning(0);
                return;
            }
            let slot = st.exec.walk_slot(walk.start as usize + next as usize);
            let suspended = crate::fool::walk_listener_step(st, &walk.ev, slot);
            // Re-read the cursor: a nested walk that finished below this
            // one shifted its range.
            let Some(Frame::HookWalk { walk, .. }) = st.exec.top() else {
                unreachable!("a nested command left its frame on the stack");
            };
            if suspended {
                // Unwind (transition rule): the rest parks, as inline.
                let rest: SmallVec<[ListenerRef; 4]> =
                    SmallVec::from_slice(&st.exec.listeners(&walk)[next as usize + 1..]);
                st.exec.pop_returning(1);
                crate::fool::park_after_card_played(st, walk.ev, &rest);
            } else {
                st.exec.set_top(Frame::HookWalk {
                    walk,
                    next: next + 1,
                });
            }
        }
        Frame::AutoPlay {
            start,
            len,
            next,
            flags,
        } => {
            if next >= len {
                st.exec.pop_returning(0);
                return;
            }
            let uid = st.exec.card_slot(start as usize + next as usize);
            match crate::combat_loop::auto_play_loop_step(
                st,
                uid,
                flags.force_exhaust(),
                flags.top_level(),
            ) {
                AutoPlayStep::Next => st.exec.set_top(Frame::AutoPlay {
                    start,
                    len,
                    next: next + 1,
                    flags,
                }),
                AutoPlayStep::Stop => st.exec.pop_returning(0),
                AutoPlayStep::Suspended => {
                    let (s, e) = (
                        start as usize + next as usize + 1,
                        start as usize + len as usize,
                    );
                    let rest: SmallVec<[CardUid; 8]> =
                        SmallVec::from_slice(st.exec.card_range(s, e));
                    st.exec.pop_returning(1);
                    crate::combat_loop::park_auto_play_rest(st, &rest, flags.force_exhaust());
                }
            }
        }
        Frame::PlayCard { cursor } => {
            // The record leaves the table while its step runs (a nested
            // play pushes and pops its own above it) and goes back unless
            // the tail ended. A tail that parks on a choice already moved a
            // copy to `pending_play` (transition rule), so it just pops.
            let mut rec = st.exec.pop_play();
            let outer = core::mem::replace(&mut st.coop.card_target, rec.card_target());
            let r = crate::combat_loop::play_tail_step(st, &mut rec, cursor);
            st.coop.card_target = outer;
            match r {
                PlayStep::Next(cursor) => {
                    st.exec.push_play(rec);
                    st.exec.set_top(Frame::PlayCard { cursor });
                }
                PlayStep::Done(res) => st.exec.pop_returning(step_result_code(res)),
            }
        }
    }
}

/// The driver: step until the stack is back to `base` frames. Re-entrant: a
/// step that runs a nested command pushes its frame and drives it to its own
/// base before returning, so the outer frame is on top again afterwards.
pub fn run_to(st: &mut CombatState, base: usize) {
    while st.exec.depth() > base {
        step(st);
    }
}

/// Frame drive of [`CombatState::draw_suspending`]'s loop: `n > 0` cards,
/// returns the cards taken.
pub(crate) fn draw_framed(st: &mut CombatState, n: i32, from_hand_draw: bool) -> usize {
    let base = st.exec.depth();
    st.exec.push(Frame::Draw {
        left: n,
        moved: 0,
        flags: DrawFlags::new(from_hand_draw),
    });
    run_to(st, base);
    st.exec.take_ret() as usize
}

/// Frame drive of a resumed walk (`fool::run_walk`): returns whether a
/// listener surfaced a select again.
pub(crate) fn walk_framed(st: &mut CombatState, walk: HookWalk, slots: &[ListenerRef]) -> bool {
    let base = push_walk(st, walk, slots);
    run_to(st, base);
    st.exec.take_ret() != 0
}

/// Push a `HookWalk` frame over `slots`; returns the stack base to drive to.
fn push_walk(st: &mut CombatState, walk: HookWalk, slots: &[ListenerRef]) -> usize {
    let base = st.exec.depth();
    let walk = st.exec.alloc_walk(walk.hook, walk.ev, slots);
    st.exec.push(Frame::HookWalk { walk, next: 0 });
    base
}

/// Frame drive of `combat_loop::play_collected_auto_plays`: returns whether
/// a collected card surfaced a select.
pub(crate) fn auto_play_framed(
    st: &mut CombatState,
    collected: &[CardUid],
    force_exhaust: bool,
    top_level: bool,
) -> bool {
    let base = push_auto_play(st, collected, force_exhaust, top_level);
    run_to(st, base);
    st.exec.take_ret() != 0
}

/// Push an `AutoPlay` frame over `collected`; returns the stack base.
fn push_auto_play(
    st: &mut CombatState,
    collected: &[CardUid],
    force_exhaust: bool,
    top_level: bool,
) -> usize {
    let base = st.exec.depth();
    let buf = &mut st.exec.aux_mut().card_buf;
    let start = u8::try_from(buf.len()).expect("card_buf overflow");
    let len = u8::try_from(collected.len()).expect("auto-play batch overflow");
    buf.extend_from_slice(collected);
    st.exec.push(Frame::AutoPlay {
        start,
        len,
        next: 0,
        flags: AutoPlayFlags::new(force_exhaust, top_level),
    });
    base
}

/// Frame drive of `combat_loop::finish_card_play`: the tail of the play
/// `fin` (its imitation clone moves to the record).
pub(crate) fn play_framed(st: &mut CombatState, fin: &mut PlayRecord) -> StepResult {
    let rec = fin.take_for_frame();
    if fuzz::CAPTURE_PLAY.with(std::cell::Cell::get) {
        fuzz::capture_play(st, &rec);
    }
    let base = push_play(st, rec);
    run_to(st, base);
    step_result_of(st.exec.take_ret())
}

/// Push a `PlayCard` frame over `rec`; returns the stack base.
fn push_play(st: &mut CombatState, rec: PlayRecord) -> usize {
    let base = st.exec.depth();
    st.exec.push_play(rec);
    st.exec.push(Frame::PlayCard {
        cursor: PlayCursor::Head,
    });
    base
}

/// Rust-only fuzzers over the frame drive (plan §5.3 Z-2, Z-6). They clone
/// the state they are given and leave the caller's state and this thread's
/// [`crate::parity_counters`] untouched, except for bumping the mismatch
/// counters ([`crate::parity_counters::Counter::ExecResumeMismatch`],
/// [`crate::parity_counters::Counter::ExecPathMismatch`]).
pub mod fuzz {
    use super::{
        auto_play_framed, draw_framed, push_auto_play, push_walk, run_to, step, DrawFlags, Frame,
    };
    use crate::parity_counters::{self, Counter};
    use crate::{CombatState, ExecDrive};

    /// Auto-play batch sizes the Phase 2.3 fuzzers collect from the draw top.
    pub const AUTO_PLAY_SIZES: [i32; 2] = [1, 3];

    /// Whether the auto-play fuzzers may start from `st`: a live combat at
    /// rest between commands (no open select, nothing parked).
    fn auto_play_fuzzable(st: &CombatState) -> bool {
        !st.is_over
            && st.pending_choice.is_none()
            && st.pending_autoplay_resume.is_none()
            && st.pending_collect_resume.is_none()
            && st.pending_draw_resume.is_none()
            && !st.player.draw.is_empty()
    }

    fn bump_n(c: Counter, n: u32) {
        for _ in 0..n {
            parity_counters::bump(c);
        }
    }

    /// Z-6 / I-X1 for the collected auto-play loop (Phase 2.3): Havoc-style
    /// `auto_play_n_from_draw_top` under the inline loop and under
    /// `Frame::AutoPlay` reach equal states. Returns the mismatches.
    pub fn z6_auto_play(st: &CombatState) -> u32 {
        if !auto_play_fuzzable(st) {
            return 0;
        }
        let saved = parity_counters::save();
        let mut bad = 0;
        for &n in &AUTO_PLAY_SIZES {
            for force_exhaust in [false, true] {
                let mut a = with_drive(st, ExecDrive::Inline);
                crate::combat_loop::auto_play_n_from_draw_top(&mut a, n, force_exhaust);
                let mut b = with_drive(st, ExecDrive::Frames);
                crate::combat_loop::auto_play_n_from_draw_top(&mut b, n, force_exhaust);
                inline_drive(&mut b);
                if a != b || !b.exec.is_empty() {
                    report_diff(
                        &format!("z6 autoplay n={n} exhaust={force_exhaust}"),
                        &a,
                        &b,
                    );
                    bad += 1;
                }
            }
        }
        parity_counters::restore(saved);
        bump_n(Counter::ExecPathMismatch, bad);
        bad
    }

    /// Z-2 / I-A4 for `Frame::AutoPlay`: collect a batch, stop the frame
    /// drive at every boundary, resume on a clone and compare with the
    /// uninterrupted drive. Returns the mismatching boundaries.
    pub fn z2_auto_play(st: &CombatState) -> u32 {
        if !auto_play_fuzzable(st) {
            return 0;
        }
        let saved = parity_counters::save();
        let mut bad = 0;
        for &n in &AUTO_PLAY_SIZES {
            let mut start = with_drive(st, ExecDrive::Frames);
            let Some(collected) = crate::combat_loop::collect_for_fuzz(&mut start, n) else {
                continue;
            };
            let mut want = start.clone();
            let want_ret = auto_play_framed(&mut want, &collected, false, false);
            for k in 1..=collected.len() + 1 {
                let mut b = start.clone();
                let base = push_auto_play(&mut b, &collected, false, false);
                for _ in 0..k {
                    if b.exec.depth() <= base {
                        break;
                    }
                    step(&mut b);
                }
                let mut c = b.clone();
                drop(b);
                run_to(&mut c, base);
                if (c.exec.take_ret() != 0) != want_ret || c != want {
                    report_diff(&format!("z2 autoplay n={n} k={k}"), &want, &c);
                    bad += 1;
                }
            }
        }
        parity_counters::restore(saved);
        bump_n(Counter::ExecResumeMismatch, bad);
        bad
    }

    /// Z-6 / I-X1 for a parked walk (Phase 2.2): resuming the parked
    /// `AfterCardPlayed` walks inline and through `Frame::HookWalk` reach
    /// equal states. Only states with a parked walk count; returns
    /// `(states tried, mismatches)`.
    pub fn z6_walk(st: &CombatState) -> (u32, u32) {
        if !st.exec.has_parked_walks() {
            return (0, 0);
        }
        let saved = parity_counters::save();
        let mut a = with_drive(st, ExecDrive::Inline);
        let ra = crate::fool::run_deferred_walks(&mut a);
        let mut b = with_drive(st, ExecDrive::Frames);
        let rb = crate::fool::run_deferred_walks(&mut b);
        inline_drive(&mut b);
        let bad = u32::from(ra != rb || a != b || !b.exec.is_empty());
        if bad != 0 {
            report_diff("z6 walk", &a, &b);
        }
        parity_counters::restore(saved);
        bump_n(Counter::ExecPathMismatch, bad);
        (1, bad)
    }

    /// Z-2 / I-A4 for `Frame::HookWalk`: stop the innermost parked walk at
    /// every listener boundary, resume on a clone, compare. Returns
    /// `(states tried, mismatches)`.
    pub fn z2_walk(st: &CombatState) -> (u32, u32) {
        let mut start = with_drive(st, ExecDrive::Frames);
        let Some((walk, slots)) = start.exec.take_innermost_walk() else {
            return (0, 0);
        };
        let saved = parity_counters::save();
        let mut want = start.clone();
        let want_ret = super::walk_framed(&mut want, walk, &slots);
        let mut bad = 0;
        for k in 1..=slots.len() + 1 {
            let mut b = start.clone();
            let base = push_walk(&mut b, walk, &slots);
            for _ in 0..k {
                if b.exec.depth() <= base {
                    break;
                }
                step(&mut b);
            }
            let mut c = b.clone();
            drop(b);
            run_to(&mut c, base);
            if (c.exec.take_ret() != 0) != want_ret || c != want {
                report_diff(&format!("z2 walk k={k}"), &want, &c);
                bad += 1;
            }
        }
        parity_counters::restore(saved);
        bump_n(Counter::ExecResumeMismatch, bad);
        (1, bad)
    }

    std::thread_local! {
        /// Armed by [`z2_play`]: the next `play_framed` records its start.
        pub(super) static CAPTURE_PLAY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        static CAPTURED_PLAY: std::cell::RefCell<Option<(CombatState, super::PlayRecord)>> =
            const { std::cell::RefCell::new(None) };
    }

    /// Record the state and record a `PlayCard` frame starts from (once per
    /// arming).
    pub(super) fn capture_play(st: &CombatState, rec: &super::PlayRecord) {
        CAPTURE_PLAY.with(|c| c.set(false));
        CAPTURED_PLAY.with(|c| *c.borrow_mut() = Some((st.clone(), rec.clone())));
    }

    /// Whether the hand-play fuzzers may start from `st`: a live combat at
    /// rest in the play phase.
    fn play_fuzzable(st: &CombatState) -> bool {
        !st.is_over
            && st.pending_choice.is_none()
            && st.phase == crate::CombatPhase::PlayerPlayPhase
    }

    /// The legal hand plays of `st`, at most `max`.
    fn hand_plays(st: &CombatState, max: usize) -> smallvec::SmallVec<[crate::Action; 8]> {
        crate::legal_actions(st)
            .into_iter()
            .filter(|a| {
                matches!(
                    a,
                    crate::Action::PlayCard { .. } | crate::Action::PlayCardAtAlly { .. }
                )
            })
            .take(max)
            .collect()
    }

    /// Hand plays the Phase 2.3 `PlayCard` fuzzers try from each state.
    pub const MAX_PLAYS: usize = 4;

    /// Z-6 / I-X1 for hand plays (Phase 2.3): `apply(PlayCard)` under the
    /// inline drive and under the frame drive (`Frame::PlayCard` and every
    /// nested frame) reach equal states and results. Returns
    /// `(plays tried, mismatches)`.
    pub fn z6_play(st: &CombatState) -> (u32, u32) {
        if !play_fuzzable(st) {
            return (0, 0);
        }
        let saved = parity_counters::save();
        let (mut tried, mut bad) = (0, 0);
        for act in hand_plays(st, MAX_PLAYS) {
            let mut a = with_drive(st, ExecDrive::Inline);
            let ra = crate::apply(&mut a, act.clone());
            let mut b = with_drive(st, ExecDrive::Frames);
            let rb = crate::apply(&mut b, act.clone());
            inline_drive(&mut b);
            tried += 1;
            if ra != rb || a != b || !b.exec.is_empty() {
                report_diff(&format!("z6 play {act:?} {ra:?}/{rb:?}"), &a, &b);
                bad += 1;
            }
        }
        parity_counters::restore(saved);
        bump_n(Counter::ExecPathMismatch, bad);
        (tried, bad)
    }

    /// Z-2 / I-A4 for `Frame::PlayCard`: capture where each hand play's tail
    /// frame starts, stop it at every step boundary (each play iteration),
    /// resume on a clone and compare with the uninterrupted tail. Returns
    /// `(tails tried, mismatching boundaries)`.
    pub fn z2_play(st: &CombatState) -> (u32, u32) {
        if !play_fuzzable(st) {
            return (0, 0);
        }
        let saved = parity_counters::save();
        let (mut tried, mut bad) = (0, 0);
        for act in hand_plays(st, MAX_PLAYS) {
            let mut probe = with_drive(st, ExecDrive::Frames);
            CAPTURE_PLAY.with(|c| c.set(true));
            let _ = crate::apply(&mut probe, act.clone());
            CAPTURE_PLAY.with(|c| c.set(false));
            let Some((start, rec)) = CAPTURED_PLAY.with(|c| c.borrow_mut().take()) else {
                continue;
            };
            drop(probe);
            tried += 1;
            let mut want = start.clone();
            let base = super::push_play(&mut want, rec.clone());
            run_to(&mut want, base);
            let want_ret = want.exec.take_ret();
            // Head, each replay, Echo, Cleanup, and one past the end.
            let bound = usize::try_from(rec.extra_plays_for_fuzz()).unwrap_or(0) + 4;
            for k in 1..=bound {
                let mut b = start.clone();
                let base = super::push_play(&mut b, rec.clone());
                let mut ran = 0;
                while ran < k && b.exec.depth() > base {
                    step(&mut b);
                    ran += 1;
                }
                let mut c = b.clone();
                drop(b);
                run_to(&mut c, base);
                if c.exec.take_ret() != want_ret || c != want {
                    report_diff(&format!("z2 play {act:?} k={k}"), &want, &c);
                    bad += 1;
                }
                if ran < k {
                    break;
                }
            }
        }
        parity_counters::restore(saved);
        bump_n(Counter::ExecResumeMismatch, bad);
        (tried, bad)
    }

    /// Draw sizes the fuzzers try from each state: one card, a typical card
    /// draw, and enough to force a reshuffle from a starting-size pile.
    pub const DRAW_SIZES: [i32; 3] = [1, 3, 7];

    /// With `STS2_EXEC_FUZZ_DIFF` set, print the first `{:#?}` line where
    /// two states that should be equal differ (diagnosis only).
    fn report_diff(what: &str, a: &CombatState, b: &CombatState) {
        if std::env::var_os("STS2_EXEC_FUZZ_DIFF").is_none() {
            return;
        }
        let (da, db) = (format!("{a:#?}"), format!("{b:#?}"));
        if let Some((i, (la, lb))) = da
            .lines()
            .zip(db.lines())
            .enumerate()
            .find(|(_, (x, y))| x != y)
        {
            eprintln!("{what}: first diff at line {i}: {la:?} vs {lb:?}");
        }
    }

    /// Put `st` back on the inline drive for comparison, including the
    /// enemy-side capture snapshots it carries: a snapshot cloned under the
    /// frame drive keeps its own copy of the profile (Z-1's enemy-side
    /// capture of a select a play opened).
    fn inline_drive(st: &mut CombatState) {
        st.host.drive = ExecDrive::Inline;
        st.for_each_enemy_side_snapshot(inline_drive);
        if let Some(c) = st
            .enemy_side_capture
            .as_mut()
            .and_then(|c| c.captured.as_deref_mut())
        {
            inline_drive(c);
        }
        if let Some(c) = st
            .combat_log
            .card_death_capture
            .as_mut()
            .and_then(|c| c.captured.as_deref_mut())
        {
            inline_drive(c);
        }
    }

    fn with_drive(st: &CombatState, drive: ExecDrive) -> CombatState {
        let mut c = st.clone();
        c.host.drive = drive;
        c
    }

    /// Z-6 / I-X1 for draws: the inline loop and the frame drive of
    /// [`CombatState::draw_suspending`] reach equal states and return the
    /// same count, for every draw size and both `fromHandDraw` values.
    /// Suspending draws are compared too: the frame drive unwinds into the
    /// same legacy slot. Returns the number of mismatching cases.
    pub fn z6_draw(st: &CombatState) -> u32 {
        let saved = parity_counters::save();
        let mut bad = 0;
        for &n in &DRAW_SIZES {
            for from_hand in [false, true] {
                let mut a = with_drive(st, ExecDrive::Inline);
                let ma = a.draw_suspending(n, from_hand);
                let mut b = with_drive(st, ExecDrive::Frames);
                let mb = b.draw_suspending(n, from_hand);
                inline_drive(&mut b);
                if ma != mb || a != b || !b.exec.is_empty() {
                    report_diff(
                        &format!("z6 n={n} hand={from_hand} moved {ma}/{mb}"),
                        &a,
                        &b,
                    );
                    bad += 1;
                }
            }
        }
        parity_counters::restore(saved);
        for _ in 0..bad {
            parity_counters::bump(Counter::ExecPathMismatch);
        }
        bad
    }

    /// Z-2 / I-A4 for draws: stop the frame drive at every frame boundary,
    /// resume on a clone (the stopped original is dropped), and compare with
    /// the uninterrupted drive. A mismatch means part of the continuation
    /// lives outside [`CombatState`] (the native stack, a thread-local, a
    /// shared cache). Returns the number of mismatching boundaries.
    pub fn z2_draw(st: &CombatState) -> u32 {
        let saved = parity_counters::save();
        let mut bad = 0;
        for &n in &DRAW_SIZES {
            for from_hand in [false, true] {
                let mut want = with_drive(st, ExecDrive::Frames);
                let want_moved = draw_framed(&mut want, n, from_hand);
                for k in 1..=n {
                    let mut b = with_drive(st, ExecDrive::Frames);
                    let base = b.exec.depth();
                    b.exec.push(Frame::Draw {
                        left: n,
                        moved: 0,
                        flags: DrawFlags::new(from_hand),
                    });
                    for _ in 0..k {
                        if b.exec.depth() <= base {
                            break;
                        }
                        step(&mut b);
                    }
                    let mut c = b.clone();
                    drop(b);
                    run_to(&mut c, base);
                    if c.exec.take_ret() as usize != want_moved || c != want {
                        report_diff(&format!("z2 n={n} hand={from_hand} k={k}"), &want, &c);
                        bad += 1;
                    }
                }
            }
        }
        parity_counters::restore(saved);
        for _ in 0..bad {
            parity_counters::bump(Counter::ExecResumeMismatch);
        }
        bad
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_is_copy_and_small() {
        fn is_copy<T: Copy>() {}
        is_copy::<Frame>();
        assert!(core::mem::size_of::<Frame>() <= 32);
    }

    #[test]
    fn stack_clone_keeps_frames_and_ret() {
        let mut s = ExecStack::new();
        s.push(Frame::Draw {
            left: 3,
            moved: 1,
            flags: DrawFlags::new(true),
        });
        s.ret = 7;
        let c = s.clone();
        assert_eq!(c, s);
        assert!(c.top().is_some());
    }

    fn ev(seq: u32) -> CardPlayEv {
        CardPlayEv {
            seq,
            card: None,
            tags: CardTags::default(),
            card_type: None,
            is_attack: false,
            is_soul: false,
        }
    }

    fn slots(uids: &[u32]) -> SmallVec<[ListenerRef; 4]> {
        uids.iter()
            .map(|&u| ListenerRef {
                uid: NonZeroU32::new(u).unwrap(),
                owned: i32::try_from(u).unwrap() * 10,
            })
            .collect()
    }

    #[test]
    fn parked_walks_keep_their_snapshots_across_removals() {
        let mut s = ExecStack::new();
        s.park_walk(HookId::AfterCardPlayed, ev(1), &slots(&[1, 2]));
        s.park_walk(HookId::AfterCardPlayed, ev(3), &slots(&[]));
        s.park_walk(HookId::AfterCardPlayed, ev(2), &slots(&[3, 4, 5]));
        // A HookWalk frame above them, as a resumed walk.
        let w = s.alloc_walk(HookId::AfterCardPlayed, ev(9), &slots(&[6]));
        s.push(Frame::HookWalk { walk: w, next: 0 });
        // Innermost play first: seq 3 (the empty one).
        let (w3, l3) = s.take_innermost_walk().unwrap();
        assert_eq!((w3.ev.seq, l3.len()), (3, 0));
        let (w1, l1) = s.take_walk_of(1).unwrap();
        assert_eq!(w1.ev.seq, 1);
        assert_eq!(&l1[..], &slots(&[1, 2])[..]);
        // The survivors still read their own listeners.
        assert_eq!(s.listeners(&s.parked_walks()[0]), &slots(&[3, 4, 5])[..]);
        let Some(Frame::HookWalk { walk, .. }) = s.top() else {
            panic!()
        };
        assert_eq!(s.listeners(&walk), &slots(&[6])[..]);
        // Dropping the frames keeps the parked walk and its range only.
        s.clear_frames();
        assert!(s.is_empty());
        assert_eq!(s.aux.as_ref().unwrap().walk_buf.len(), 3);
        let c = s.clone();
        assert_eq!(c, s);
        let (w2, l2) = s.take_innermost_walk().unwrap();
        assert_eq!((w2.ev.seq, &l2[..]), (2, &slots(&[3, 4, 5])[..]));
        assert!(!s.has_parked_walks() && s.aux.is_none());
        assert_eq!(s, ExecStack::new());
    }

    #[test]
    fn auto_play_flags_round_trip() {
        for fe in [false, true] {
            for tl in [false, true] {
                let f = AutoPlayFlags::new(fe, tl);
                assert_eq!((f.force_exhaust(), f.top_level()), (fe, tl));
            }
        }
    }

    #[test]
    fn draw_flags_round_trip() {
        assert!(DrawFlags::new(true).from_hand_draw());
        assert!(!DrawFlags::new(false).from_hand_draw());
    }
}
