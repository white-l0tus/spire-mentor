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
//! (`Turn`, `PlayCard`, `HookWalk`, `Attack`, `Damage`, `Kill`, …), each
//! added with its driver step. `Draw` is the first vertical slice (Phase
//! 2.1): C# `CardPileCmd.Draw`'s per-card loop.

use smallvec::SmallVec;

use crate::CombatState;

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
}

const _: () = assert!(
    core::mem::size_of::<Frame>() <= 32,
    "Frame must stay <= 32 bytes"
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
}

impl Clone for ExecStack {
    #[inline]
    fn clone(&self) -> Self {
        // `Frame: Copy`: one memcpy, and nothing at all at rest.
        Self {
            frames: SmallVec::from_slice(&self.frames),
            ret: self.ret,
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

    /// Pop the top frame, recording its return value.
    #[inline]
    fn pop_returning(&mut self, ret: u32) {
        self.frames.pop();
        self.ret = ret;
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

/// Rust-only fuzzers over the frame drive (plan §5.3 Z-2, Z-6). They clone
/// the state they are given and leave the caller's state and this thread's
/// [`crate::parity_counters`] untouched, except for bumping the mismatch
/// counters ([`crate::parity_counters::Counter::ExecResumeMismatch`],
/// [`crate::parity_counters::Counter::ExecPathMismatch`]).
pub mod fuzz {
    use super::{draw_framed, run_to, step, DrawFlags, Frame};
    use crate::parity_counters::{self, Counter};
    use crate::{CombatState, ExecDrive};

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
                b.host.drive = ExecDrive::Inline;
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

    #[test]
    fn draw_flags_round_trip() {
        assert!(DrawFlags::new(true).from_hand_draw());
        assert!(!DrawFlags::new(false).from_hand_draw());
    }
}
