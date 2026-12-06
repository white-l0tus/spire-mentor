//! Attack commands as first-class values and records (refactoring plan
//! `experiments/parity/fable_rust_sim_refactoring_plan_20261206.md` §3.2.2,
//! appendix A).
//!
//! * [`Attack`] is the value a card body builds: who it hits, the damage per
//!   hit (read once, when the value is built), how many hits and the
//!   [`AttackKind`]. Building it has no side effects;
//!   [`crate::card_cx::CardCx::attack`] runs it.
//! * [`AttackRec`] is the record of one attack command in flight: a
//!   combat-local [`AttackId`] (monotone), its card source, its phase
//!   ([`AttackPhase`]), the hit results and the **latch table** C# hangs on
//!   the `AttackCommand` object ([`AttackLatches`]: `AimPower`'s
//!   `amountWhenAttackStarted` and `commandToModify.ModelSource`,
//!   `QuietusPower`'s latch). [`AttackTable`] holds it on
//!   [`crate::CombatState::attacks`].
//!
//! # Phase 1.7 scope
//!
//! Only the Fool's arrow attack commands (`Move | FromArrow`,
//! [`crate::fool::begin_arrow_attack`] / [`crate::fool::end_arrow_attack`])
//! open records. Their latches moved here from `FoolState` (`aim_latch`,
//! `aim_source`, `quietus_latched`, `arrow_attack_depth`) with the same values
//! and update points. Nested arrow commands (an arrow attack begun inside
//! another) share the outermost record and its latch table, exactly as the
//! old `FoolState` fields did; [`AttackRec::depth`] counts them. Every other
//! attack keeps its legacy latches (`TurnEvents::player_attack_hit_open`,
//! `osty_attack_command_open`, `bone_flute_latched`; Phase 2.5).
//!
//! # Size and state semantics
//!
//! [`AttackTable`] is 32 bytes, the size of the `Option<ActiveAttack>` it
//! replaces (the Python-port frame whose `results: Vec` was the only heap
//! field; results are now inline: the last one and a count). At rest the
//! table holds no open record (census slot `attack_rec`, I-A2). The id
//! counter is bookkeeping and is not hashed.
//!
//! # I-B1 (plan §5.1)
//!
//! Opening an outermost record bumps
//! [`crate::parity_counters::Counter::AttackOpened`], retiring it
//! [`crate::parity_counters::Counter::AttackCleanedUp`]; a close with no open
//! record (an `AfterAttack` without its `BeforeAttack`) bumps the invariant
//! counter [`crate::parity_counters::Counter::AttackCloseUnopened`], and an
//! [`crate::card_cx::AttackScope`] dropped without
//! [`crate::card_cx::AttackScope::finish`] bumps
//! [`crate::parity_counters::Counter::AttackScopeUnfinished`].

use core::num::NonZeroU32;

use crate::hooks::ValueProps;
use crate::parity_counters::{bump, Counter};
use crate::{CardUid, CreatureUid};

/// Combat-local attack command id: 1 for the first attack record of the
/// combat, then increasing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AttackId(pub NonZeroU32);

/// Where an [`AttackRec`] is in its lifecycle. `Idle`: no record is open.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AttackPhase {
    /// No attack command is open.
    #[default]
    Idle,
    /// `BeforeAttack`: the record is open and its latches are being taken.
    Before,
    /// The hits are landing.
    Hits,
    /// `AfterAttack`: the latches are handed to their spend.
    After,
    /// The record is being retired.
    Cleanup,
}

/// Per-target outcome of one hit inside an open attack record. Mirrors
/// Python `AttackResult { target, blocked, hp_loss }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AttackResult {
    /// Hit target (the creature that the damage was applied to).
    pub target: CreatureUid,
    /// Damage absorbed by the target's block before HP loss.
    pub blocked: i32,
    /// HP loss actually inflicted (post-block, post-`modify_hp_lost`).
    pub hp_loss: i32,
}

/// The latches C# keeps on the attack command object (plan appendix A).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AttackLatches {
    /// `AimPower.Data.amountWhenAttackStarted` for the latched command;
    /// `None` = no command latched (was `FoolState::aim_latch`).
    pub aim: Option<i32>,
    /// The latched command's `ModelSource`: the card resolving when
    /// [`Self::aim`] was taken (was `FoolState::aim_source`).
    pub aim_source: Option<CardUid>,
    /// `QuietusPower` latched this command (was `FoolState::quietus_latched`).
    pub quietus: bool,
}

impl AttackLatches {
    /// No latch taken.
    pub const NONE: Self = Self {
        aim: None,
        aim_source: None,
        quietus: false,
    };

    /// Whether any latch is set.
    #[must_use]
    pub const fn any(&self) -> bool {
        self.aim.is_some() || self.aim_source.is_some() || self.quietus
    }
}

/// One open attack command (a snapshot read out of [`AttackTable`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttackRec {
    pub id: AttackId,
    /// The card resolving when the outermost command began (its
    /// `ModelSource`); `None` for a cardless command.
    pub card: Option<CardUid>,
    pub phase: AttackPhase,
    /// Open commands sharing this record: 1 for a lone command, more for
    /// arrow attacks begun inside it (was `FoolState::arrow_attack_depth`).
    pub depth: u8,
    pub latches: AttackLatches,
    /// The latest hit result, and how many hits were recorded (saturating).
    pub last_result: Option<AttackResult>,
    pub results_len: u8,
}

const AIM_LATCHED: u8 = 1;
const QUIETUS: u8 = 2;

/// The attack-command record slot of a combat ([`crate::CombatState::attacks`]).
///
/// Flat on purpose: 32 bytes with the id counter, the open record's fields
/// and its latch table (see the module docs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttackTable {
    /// Id of the open record, or of the last one retired (0: none yet).
    last_id: u32,
    /// [`AttackLatches::aim`] when `flags & AIM_LATCHED`.
    aim: i32,
    aim_source: Option<CardUid>,
    card: Option<CardUid>,
    last_result: Option<AttackResult>,
    phase: AttackPhase,
    depth: u8,
    flags: u8,
    results_len: u8,
}

const _: () = assert!(core::mem::size_of::<AttackTable>() == 32);

impl AttackTable {
    /// Whether an attack record is open.
    #[inline]
    #[must_use]
    pub const fn is_open(&self) -> bool {
        !matches!(self.phase, AttackPhase::Idle)
    }

    /// The open record, if any.
    #[must_use]
    pub fn open_rec(&self) -> Option<AttackRec> {
        let id = NonZeroU32::new(self.last_id).filter(|_| self.is_open())?;
        Some(AttackRec {
            id: AttackId(id),
            card: self.card,
            phase: self.phase,
            depth: self.depth,
            latches: self.latches(),
            last_result: self.last_result,
            results_len: self.results_len,
        })
    }

    /// The open record's latch table ([`AttackLatches::NONE`] when none is
    /// open).
    #[inline]
    #[must_use]
    pub const fn latches(&self) -> AttackLatches {
        AttackLatches {
            aim: if self.flags & AIM_LATCHED != 0 {
                Some(self.aim)
            } else {
                None
            },
            aim_source: self.aim_source,
            quietus: self.flags & QUIETUS != 0,
        }
    }

    /// Open commands (0 when none): the old `FoolState::arrow_attack_depth`.
    #[inline]
    #[must_use]
    pub const fn depth(&self) -> u8 {
        self.depth
    }

    /// `BeforeAttack` of an attack command from `card`: open a record, or
    /// join the open one as a nested command. Returns whether this opened
    /// the record (the outermost command).
    pub fn open(&mut self, card: Option<CardUid>) -> bool {
        let outermost = !self.is_open();
        if outermost {
            self.last_id = self.last_id.wrapping_add(1).max(1);
            self.card = card;
            self.phase = AttackPhase::Before;
            self.last_result = None;
            self.results_len = 0;
            bump(Counter::AttackOpened);
        }
        self.depth = self.depth.saturating_add(1);
        outermost
    }

    /// The `BeforeAttack` latches are taken: the hits begin.
    #[inline]
    pub fn begin_hits(&mut self) {
        if self.is_open() {
            self.phase = AttackPhase::Hits;
        }
    }

    /// Latch `AimPower`'s start amount and the command's source.
    #[inline]
    pub fn latch_aim(&mut self, amount: i32, source: Option<CardUid>) {
        self.aim = amount;
        self.flags |= AIM_LATCHED;
        self.aim_source = source;
    }

    /// Latch `QuietusPower` on this command.
    #[inline]
    pub fn latch_quietus(&mut self) {
        self.flags |= QUIETUS;
    }

    /// Record one hit's result into the open record (no-op when none is
    /// open). Called from the damage pipeline after the block / HP write.
    #[inline]
    pub fn record_hit(&mut self, target: CreatureUid, blocked: i32, hp_loss: i32) {
        if self.is_open() {
            self.last_result = Some(AttackResult {
                target,
                blocked,
                hp_loss,
            });
            self.results_len = self.results_len.saturating_add(1);
        }
    }

    /// `AfterAttack` of one command. A nested command only leaves
    /// (`None`); the outermost one retires the record — `After`, then
    /// `Cleanup`, then `Idle` — and hands its latch table out for the
    /// `AfterAttack` spend, so a command a spend listener begins starts with
    /// a clean table. A close with nothing open still hands out (and clears)
    /// whatever latches a restored state carried, as the `FoolState` fields
    /// did, and counts I-B1.
    pub fn close(&mut self) -> Option<AttackLatches> {
        if !self.is_open() {
            bump(Counter::AttackCloseUnopened);
        }
        self.depth = self.depth.saturating_sub(1);
        if self.depth > 0 {
            return None;
        }
        let was_open = self.is_open();
        self.phase = AttackPhase::After;
        let latches = self.latches();
        self.phase = AttackPhase::Cleanup;
        self.retire();
        if was_open {
            bump(Counter::AttackCleanedUp);
        }
        Some(latches)
    }

    /// Clear the record's fields back to `Idle` (the id counter stays).
    fn retire(&mut self) {
        *self = Self {
            last_id: self.last_id,
            ..Self::default()
        };
    }

    /// Restore a record from a serialized state (the wire's `FoolState`
    /// words): `depth` open commands with `latches`. A non-empty latch table
    /// with `depth == 0` (a capture between an attack's latch and its spend)
    /// is kept on an open record of depth 0, which the next close retires,
    /// as the old fields behaved.
    pub fn restore(&mut self, depth: u8, latches: AttackLatches, card: Option<CardUid>) {
        self.retire();
        if depth == 0 && !latches.any() {
            return;
        }
        self.last_id = self.last_id.wrapping_add(1).max(1);
        self.phase = AttackPhase::Hits;
        self.depth = depth;
        self.card = card;
        if let Some(a) = latches.aim {
            self.latch_aim(a, latches.aim_source);
        } else {
            self.aim_source = latches.aim_source;
        }
        if latches.quietus {
            self.latch_quietus();
        }
    }
}

/// How an [`Attack`] lands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttackKind {
    /// A card's own `DamageCmd.Attack` (`ValueProp.Move`). Phase 1.7 runs
    /// its hits through the legacy per-hit path; it opens no record yet.
    Card,
    /// An arrow attack command (`Move | FromArrow`): Aim / Quietus latch in
    /// an [`AttackRec`].
    Arrow,
}

impl AttackKind {
    /// The hit's value props.
    #[must_use]
    pub const fn props(self) -> ValueProps {
        match self {
            Self::Card => ValueProps::MOVE,
            Self::Arrow => ValueProps::MOVE.union(ValueProps::FROM_ARROW),
        }
    }
}

/// An attack command as a value (plan §3.2.2): building one has no side
/// effects and reads the damage once.
///
/// ```ignore
/// let atk = Attack::single(target).per_hit(dmg).hits(n).arrow();
/// cx.attack(atk);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub struct Attack {
    pub target: CreatureUid,
    pub per_hit: i32,
    pub hits: u32,
    pub kind: AttackKind,
}

impl Attack {
    /// One hit of 0 on `target` (set the rest with the builders).
    pub const fn single(target: CreatureUid) -> Self {
        Self {
            target,
            per_hit: 0,
            hits: 1,
            kind: AttackKind::Card,
        }
    }

    /// Damage per hit (the card's calculated base, read once here).
    pub const fn per_hit(self, per_hit: i32) -> Self {
        Self { per_hit, ..self }
    }

    /// Number of hits.
    pub const fn hits(self, hits: u32) -> Self {
        Self { hits, ..self }
    }

    /// An arrow attack command (`Move | FromArrow`).
    pub const fn arrow(self) -> Self {
        Self {
            kind: AttackKind::Arrow,
            ..self
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uid(n: u32) -> CreatureUid {
        CreatureUid::new(n).unwrap()
    }

    #[test]
    fn nested_commands_share_the_outer_record() {
        let mut t = AttackTable::default();
        assert!(!t.is_open() && t.open_rec().is_none());
        let card = CardUid::new(3);
        assert!(t.open(card));
        t.latch_aim(4, card);
        t.begin_hits();
        assert!(!t.open(CardUid::new(9)), "nested joins");
        t.latch_quietus();
        t.record_hit(uid(2), 1, 5);
        let r = t.open_rec().unwrap();
        assert_eq!((r.id.0.get(), r.card, r.depth, r.phase), (1, card, 2, AttackPhase::Hits));
        assert_eq!(r.latches.aim, Some(4));
        assert!(r.latches.quietus);
        assert_eq!((r.last_result.unwrap().hp_loss, r.results_len), (5, 1));
        assert_eq!(t.close(), None, "nested close leaves the record open");
        let l = t.close().expect("outermost close hands the latches out");
        assert_eq!((l.aim, l.aim_source, l.quietus), (Some(4), card, true));
        assert!(!t.is_open());
        assert_eq!(t.latches(), AttackLatches::NONE);
        assert!(t.open(None));
        assert_eq!(t.open_rec().unwrap().id.0.get(), 2, "ids are monotone");
    }

    #[test]
    fn restore_round_trips_latches() {
        let mut t = AttackTable::default();
        let l = AttackLatches {
            aim: Some(3),
            aim_source: CardUid::new(5),
            quietus: true,
        };
        t.restore(1, l, None);
        assert_eq!((t.depth(), t.latches()), (1, l));
        t.restore(0, AttackLatches::NONE, None);
        assert!(!t.is_open());
    }
}
