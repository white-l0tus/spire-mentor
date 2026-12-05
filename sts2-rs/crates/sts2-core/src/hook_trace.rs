//! Opt-in hook execution trace (refactoring plan §5.2, Phase 0.5).
//!
//! The Rust half of a C# ↔ Rust hook-trace diff: every live power-hook
//! dispatch, every live guarded relic dispatch, every card `OnPlay` dispatch
//! and every HP-loss hit append a [`Row`]; a decision that leaves a select
//! open appends [`Event::Select`]. A Phase 1–2 shadow run (old path vs new
//! path on the same tape) diffs two such traces to name the first hook whose
//! order or effect differs, instead of the state hash that diverged later.
//!
//! # Cost
//!
//! * Without the `hook-trace` cargo feature (the default) every call site is
//!   `#[cfg]`-ed out and [`armed`] is a constant `false`: zero instructions.
//! * With the feature but disarmed: one thread-local `bool` read per live
//!   dispatch; nothing is allocated.
//! * Armed: rows are buffered per thread up to [`MAX_ROWS`]; overflow is
//!   counted in [`dropped`], never silently truncated.
//!
//! # Threading
//!
//! Arming and the buffer are thread-local, as in [`crate::damage_trace`]: a
//! rollout fanned out across workers records nothing it was not armed for.

/// Hard cap on buffered rows per thread.
pub const MAX_ROWS: usize = 1 << 16;

/// What happened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// A live dispatcher started: `family` is `"power"` or `"relic"`, `hook`
    /// the power hook name or the relic dispatcher's source location.
    Enter { family: &'static str, hook: String },
    /// The matching dispatcher returned.
    Exit { family: &'static str, hook: String },
    /// A command: `"play"` (card `OnPlay` dispatch: `a` = card uid, `label` =
    /// card id) or `"damage"` (HP-loss hit: `a` = target uid, `b` = final
    /// damage, `c` = HP lost).
    Cmd {
        kind: &'static str,
        label: String,
        a: i64,
        b: i64,
        c: i64,
    },
    /// A decision left a select open (`label` = choice kind).
    Select { label: String },
}

/// One trace row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    /// Index within the current trace window.
    pub seq: u32,
    /// Enter/Exit nesting depth at the time of the row.
    pub depth: u16,
    pub event: Event,
}

#[cfg(feature = "hook-trace")]
mod imp {
    use super::{Event, Row, MAX_ROWS};
    use std::cell::{Cell, RefCell};

    thread_local! {
        pub(super) static ARMED: Cell<bool> = const { Cell::new(false) };
        static DEPTH: Cell<u16> = const { Cell::new(0) };
        static SEQ: Cell<u32> = const { Cell::new(0) };
        static DROPPED: Cell<u64> = const { Cell::new(0) };
        static ROWS: RefCell<Vec<Row>> = const { RefCell::new(Vec::new()) };
    }

    pub(super) fn push(event: Event) {
        let depth = DEPTH.with(Cell::get);
        let seq = SEQ.with(|s| {
            let v = s.get();
            s.set(v.wrapping_add(1));
            v
        });
        ROWS.with(|r| {
            let mut r = r.borrow_mut();
            if r.len() < MAX_ROWS {
                r.push(Row { seq, depth, event });
            } else {
                DROPPED.with(|d| d.set(d.get() + 1));
            }
        });
    }

    pub(super) fn depth_add(delta: i32) {
        DEPTH.with(|d| {
            d.set(u16::try_from((i32::from(d.get()) + delta).max(0)).unwrap_or(u16::MAX));
        });
    }

    pub(super) fn take() -> Vec<Row> {
        SEQ.with(|s| s.set(0));
        DEPTH.with(|d| d.set(0));
        ROWS.with(|r| std::mem::take(&mut *r.borrow_mut()))
    }

    pub(super) fn dropped() -> u64 {
        DROPPED.with(Cell::get)
    }

    pub(super) fn reset_dropped() {
        DROPPED.with(|d| d.set(0));
    }
}

/// Whether this build carries the trace (the `hook-trace` feature).
#[must_use]
pub const fn available() -> bool {
    cfg!(feature = "hook-trace")
}

/// Whether tracing is armed on this thread. Always `false` without the
/// feature.
#[inline]
#[must_use]
pub fn armed() -> bool {
    #[cfg(feature = "hook-trace")]
    {
        imp::ARMED.with(std::cell::Cell::get)
    }
    #[cfg(not(feature = "hook-trace"))]
    {
        false
    }
}

/// Arm or disarm tracing on this thread. Returns whether the build can trace
/// at all ([`available`]); arming a build without the feature is a no-op.
pub fn set_armed(on: bool) -> bool {
    #[cfg(feature = "hook-trace")]
    imp::ARMED.with(|a| a.set(on));
    let _ = on;
    available()
}

/// Drain this thread's rows and restart numbering.
#[must_use]
pub fn take() -> Vec<Row> {
    #[cfg(feature = "hook-trace")]
    {
        imp::take()
    }
    #[cfg(not(feature = "hook-trace"))]
    {
        Vec::new()
    }
}

/// Rows discarded on this thread since the last [`reset_dropped`] because the
/// buffer was full.
#[must_use]
pub fn dropped() -> u64 {
    #[cfg(feature = "hook-trace")]
    {
        imp::dropped()
    }
    #[cfg(not(feature = "hook-trace"))]
    {
        0
    }
}

/// Zero the overflow count.
pub fn reset_dropped() {
    #[cfg(feature = "hook-trace")]
    imp::reset_dropped();
}

/// Append `event` when armed. `make` runs only when armed.
#[inline]
pub fn record(make: impl FnOnce() -> Event) {
    #[cfg(feature = "hook-trace")]
    if armed() {
        imp::push(make());
    }
    #[cfg(not(feature = "hook-trace"))]
    let _ = make;
}

/// RAII Enter/Exit pair around a dispatcher body.
#[derive(Debug)]
#[must_use = "the Exit row is written when the guard drops"]
pub struct Scope {
    #[cfg_attr(not(feature = "hook-trace"), allow(dead_code))]
    open: Option<(&'static str, String)>,
}

impl Drop for Scope {
    fn drop(&mut self) {
        #[cfg(feature = "hook-trace")]
        if let Some((family, hook)) = self.open.take() {
            imp::depth_add(-1);
            imp::push(Event::Exit { family, hook });
        }
    }
}

/// Open a dispatcher scope when armed (`hook` is built only then).
#[inline]
pub fn enter(family: &'static str, hook: impl FnOnce() -> String) -> Scope {
    #[cfg(feature = "hook-trace")]
    if armed() {
        let hook = hook();
        imp::push(Event::Enter {
            family,
            hook: hook.clone(),
        });
        imp::depth_add(1);
        return Scope {
            open: Some((family, hook)),
        };
    }
    let _ = (family, hook);
    Scope { open: None }
}

#[cfg(all(test, feature = "hook-trace"))]
mod tests {
    use super::*;

    #[test]
    fn armed_scope_records_enter_cmd_exit() {
        let _ = take();
        assert!(set_armed(true));
        {
            let _s = enter("power", || "AfterCardPlayed".into());
            record(|| Event::Cmd {
                kind: "play",
                label: "Strike".into(),
                a: 1,
                b: 0,
                c: 0,
            });
        }
        set_armed(false);
        record(|| unreachable!("disarmed record must not build its event"));
        let rows = take();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[1].depth, 1);
        assert!(matches!(
            rows[2].event,
            Event::Exit {
                family: "power",
                ..
            }
        ));
    }
}

#[cfg(all(test, not(feature = "hook-trace")))]
mod tests {
    #[test]
    fn compiled_out_without_feature() {
        assert!(!super::set_armed(true));
        assert!(!super::armed());
        assert!(super::take().is_empty());
    }
}
