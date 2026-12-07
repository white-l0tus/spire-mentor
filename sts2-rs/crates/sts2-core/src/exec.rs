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
//! Phase 2.5 adds the combat action primitives: `EnemyMoves` (C#
//! `CombatManager.ExecuteEnemyTurn`'s walk over the acting roster, one
//! monster per child), `MonsterMove` (one monster's `PerformMove`, in a
//! `Perform` and a `Finish` stage) and `Attack` (a multi-hit attack
//! command's per-hit loop).
//! `Damage` is one creature-target `CreatureCmd.Damage` hit in four stages
//! (`BeforeDamageReceived`, the HP write, the after-hit hooks, the close
//! after its kill), its record in the `damages` table, and `Kill` is
//! `CreatureCmd.Kill` for one felled creature (`BeforeDeath`, the player
//! side's `AfterDeath`, the enemy half, the death power's tail).
//!
//! Phase 2.4 adds `Turn`: the turn-boundary chain `EndTurn` runs, one
//! [`TurnPhase`] per step, the phases a table of values
//! ([`TurnPhase::END_TURN`]) instead of function pointers.
//!
//! `CardBody` (Phase 3, plan §3.1.4) is one segment of a card's `OnPlay`
//! that C# awaits behind a command that can suspend (a `CardPileCmd.Draw`
//! whose reshuffle opens a Stratagem pick): a [`BodySeg`] index into the
//! segment registry plus two integers. The card runs it right after the
//! command when nothing suspended, and the suspended draw's resume
//! (`CombatState::resume_suspended_draw`) runs it at its fixed place in the
//! resume order otherwise; both through [`card_body`], so the segment's code
//! exists once. While frames still unwind, the owed amount waits on the
//! legacy `PendingDrawResume` field and its merge rule. The resume's stage
//! order, each stage's field, segment, merge rule and stop policy are one
//! declarative table, [`crate::draw_resume::DRAW_TAILS`] (Phase 3 slice 7).
//!
//! A segment may *suspend*: open a player choice that the rest of the body
//! waits on (Phase 3 slice 5, [`BodySeg::PutBackFromHand`]). The convention:
//! the segment returns `true` when it leaves a choice open, its frame pops in
//! the same step all the same (frames do not outlive a choice yet) and
//! returns `1`, and [`card_body`] hands `true` back. The caller then stops
//! where the old inline code stopped (`StepResult::PendingChoice` out of the
//! draw's resume) and runs nothing after the segment. What the choice still
//! owes is the choice's own resolver's (the `PutBack` arm), or a slot the
//! caller filled before the call. A non-suspending segment always returns
//! `false`.
//!
//! A segment that drives a draw of its own ([`BodySeg::PillageLoop`],
//! [`BodySeg::ThunderclapVulnerable`] through Vicious) may instead leave that
//! draw *suspended again* (a fresh `CombatState::pending_draw_resume`), and
//! returns `true` for that too (Phase 3 slice 6). The draw's resume then
//! hands what it still owes to the new suspension
//! (`carry_into_resuspended_draw`) and stops. Each segment's `true` is
//! exactly the stop condition the inline code it replaced tested (listed per
//! segment), so a resume stops, carries and falls through where it did.
//!
//! `ReplayScope` (Phase 2.5, plan §3.1.4) is the fallback for a body not
//! yet in segments: a player action run under its dormant capture
//! (`lib::run_captured_action`), the action whole in a `Body` step and the
//! capture's end in a `Finish` step. The scope and the capture points are
//! the pre-Phase-2 ones; narrowing the scope from the action to one body
//! moves the capture point and is left for the lockstep-checked change.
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

use crate::attack::AttackKind;
use crate::calc::CardSource;
use crate::cards::{CardId, CardTags, CardType};
use crate::damage::{DamageOutcome, DamageRec, DamageStage, KillCursor};
use crate::monsters::Intent;
use crate::{CardUid, CombatState, CreatureUid, StepResult, TurnPhase};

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

/// Where a `MonsterMove` frame stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MoveStage {
    /// Before the move: the skip check, `begin_move`, the body, and
    /// `on_move_performed`.
    Perform,
    /// After the move: combat-end checks, intent history, `AfterDeath`, the
    /// KnowledgeDemon suspend.
    Finish,
}

/// The card a hit names (`apply_damage`'s `card`): read live at each hit
/// from the body's source (a card's own `DamageCmd.Attack`), or fixed when
/// the command began (an arrow attack command).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HitCard {
    Live(CardSource),
    Fixed(Option<CardId>),
}

impl HitCard {
    #[inline]
    fn card_id(self, st: &CombatState) -> Option<CardId> {
        match self {
            Self::Live(src) => src.inst(st).map(|c| c.card_id),
            Self::Fixed(id) => id,
        }
    }
}

/// A multi-hit attack command's per-hit values (`Frame::Attack`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AttackHits {
    pub target: CreatureUid,
    pub per_hit: i32,
    pub kind: AttackKind,
    pub card: HitCard,
}

/// A card-body segment (plan §3.1.4 `CardBody`): the code a card's `OnPlay`
/// runs after an awaited command that can suspend. The value is an index
/// into the segment registry ([`BodySeg::REGISTRY`]), never a function
/// pointer, so a `Frame::CardBody` hashes and compares as data.
///
/// Each segment reads its operands from the frame's two integers `a` and
/// `b`; their meaning is per segment (below).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BodySeg {
    /// Escape Plan after its `Draw(1)` (EscapePlan.cs:24-29, both builds):
    /// gain `a` block if the card the draw RETURNED (`b`, a [`CardUid`]'s raw
    /// value, `0` for none) is a Skill. `a == `[`BodySeg::LIVE_BLOCK`] reads
    /// the resolving card's block only once the test passed (the unsuspended
    /// play, whose block read is a card-source lookup).
    EscapePlanBlock,
    /// Brightest Flame after its `Draw` (BrightestFlame.cs:29-31, both
    /// builds): the player loses `a` max HP (`isFromCard: true`).
    BrightestFlameMaxHp,
    /// v0.107.1 Toasty Mittens after its awaited `CardCmd.Exhaust`
    /// (ToastyMittens.cs:48-50): the player gains `a` Strength. `b != 0`:
    /// without a player creature, fall back to the legacy player power (the
    /// `PostChoiceEffect::GainStrength` form the resume used).
    ToastyMittensStrength,
    /// Thinking Ahead, Glimmer and Photon Cut after their awaited `Draw`
    /// (ThinkingAhead.cs, Glimmer.cs, PhotonCut.cs `OnPlay`): the hand
    /// put-back select `CardSelectCmd.FromHand`
    /// ([`CombatState::open_put_back_from_hand`]) for card `a` (a
    /// [`CardId`](crate::cards::CardId) as `i32`). Suspending: `true` when
    /// a choice is open afterwards.
    PutBackFromHand,
    /// Decisions, Decisions after its awaited `Draw` (DecisionsDecisions.cs:
    /// 29-44): pick a Skill in hand and auto-play it 3 times
    /// ([`CombatState::open_auto_play_skill_from_hand`]; a lone Skill is
    /// replayed without a prompt). No operands. Suspending: `true` when a
    /// choice is open afterwards (the pick, or a repeat's own select).
    AutoPlaySkillFromHand,
    /// Prepared, Acrobatics and Dagger Throw after their awaited `Draw`
    /// (Prepared.cs, Acrobatics.cs, DaggerThrow.cs `OnPlay`): the discard
    /// select `CardSelectCmd.FromHandForDiscard` for `a` cards, card `b` (a
    /// [`CardId`](crate::cards::CardId) operand) its source
    /// ([`crate::card_effects::request_discard_from_hand`], which parks the
    /// discard itself while a draw is suspended under an open select).
    /// Suspending: `true` when a choice is open afterwards.
    DiscardFromHand,
    /// Thunderclap's Vulnerable after its damage (Thunderclap.cs; each
    /// target's apply awaited, PowerCmd.cs:36-48) over the enemies in mask
    /// `a` (a `u16` arena-id bit mask, [`CombatState::thunderclap_vulnerable`]).
    /// Suspending: `true` when a draw is suspended afterwards (an apply's
    /// Vicious draw stopped again; the remaining targets parked on it) or a
    /// choice is open.
    ThunderclapVulnerable,
    /// Pillage's draw loop after its hit (Pillage.cs:28-33, both builds;
    /// [`CombatState::pillage_draw_loop`]): `a != 0` re-enters a loop whose
    /// draw suspended, at the `while` test. Suspending: `true` when a draw is
    /// suspended afterwards (the loop parked on it). An open choice with no
    /// suspended draw is not a stop, as before.
    PillageLoop,
}

/// One registered segment body: `(state, a, b)`, returning whether it
/// suspended (a choice is open; see the module docs).
type SegFn = fn(&mut CombatState, i32, i32) -> bool;

impl BodySeg {
    /// Every segment, in registry order.
    pub const ALL: [Self; 8] = [
        Self::EscapePlanBlock,
        Self::BrightestFlameMaxHp,
        Self::ToastyMittensStrength,
        Self::PutBackFromHand,
        Self::AutoPlaySkillFromHand,
        Self::DiscardFromHand,
        Self::ThunderclapVulnerable,
        Self::PillageLoop,
    ];

    /// [`Self::EscapePlanBlock`]'s `a` for "the resolving card's block, read
    /// after the Skill test".
    pub const LIVE_BLOCK: i32 = i32::MIN;

    /// The segment registry: entry `seg as usize` runs `seg`.
    const REGISTRY: [SegFn; 8] = [
        seg_escape_plan_block,
        seg_brightest_flame_max_hp,
        seg_toasty_mittens_strength,
        seg_put_back_from_hand,
        seg_auto_play_skill_from_hand,
        seg_discard_from_hand,
        seg_thunderclap_vulnerable,
        seg_pillage_loop,
    ];

    /// Run this segment (both drives); `true` when it suspended.
    #[inline]
    pub fn run(self, st: &mut CombatState, a: i32, b: i32) -> bool {
        Self::REGISTRY[self as usize](st, a, b)
    }

    /// A [`CardId`](crate::cards::CardId) as a segment operand.
    #[must_use]
    pub const fn card_operand(card: crate::cards::CardId) -> i32 {
        card as i32
    }

    /// The [`CardId`](crate::cards::CardId) a segment operand names.
    ///
    /// # Panics
    ///
    /// If `a` is no card's operand.
    #[must_use]
    pub fn operand_card(a: i32) -> crate::cards::CardId {
        let all = crate::cards::CardId::all();
        // `all()` lists the cards in declaration order; the scan is the
        // fallback should that ever change.
        usize::try_from(a)
            .ok()
            .and_then(|i| all.get(i))
            .copied()
            .filter(|&c| Self::card_operand(c) == a)
            .or_else(|| all.iter().copied().find(|&c| Self::card_operand(c) == a))
            .unwrap_or_else(|| panic!("segment operand {a} names no card"))
    }
}

fn seg_escape_plan_block(st: &mut CombatState, a: i32, b: i32) -> bool {
    let skill = u32::try_from(b)
        .ok()
        .and_then(NonZeroU32::new)
        .and_then(|uid| st.cards.get(uid.get() as usize - 1))
        .is_some_and(|c| c.card_type == CardType::Skill);
    if skill {
        let block = if a == BodySeg::LIVE_BLOCK {
            crate::card_effects::resolving_card_base_block(st)
        } else {
            a
        };
        crate::card_effects::gain_block_player(st, block);
    }
    false
}

fn seg_brightest_flame_max_hp(st: &mut CombatState, a: i32, _b: i32) -> bool {
    if let Some(player_uid) = st.player.creature_uid {
        let _ = st.creature_lose_max_hp_from(player_uid, a, true);
    }
    false
}

fn seg_toasty_mittens_strength(st: &mut CombatState, a: i32, b: i32) -> bool {
    if let Some(player_uid) = st.player.creature_uid {
        crate::card_effects::apply_power_to_creature(
            st,
            player_uid,
            crate::powers::PowerKind::Strength,
            a,
        );
    } else if b != 0 {
        crate::apply_player_power_legacy(st, crate::powers::PowerKind::Strength, a);
    }
    false
}

fn seg_put_back_from_hand(st: &mut CombatState, a: i32, _b: i32) -> bool {
    st.open_put_back_from_hand(BodySeg::operand_card(a));
    st.pending_choice.is_some()
}

fn seg_auto_play_skill_from_hand(st: &mut CombatState, _a: i32, _b: i32) -> bool {
    st.open_auto_play_skill_from_hand();
    st.pending_choice.is_some()
}

fn seg_discard_from_hand(st: &mut CombatState, a: i32, b: i32) -> bool {
    crate::card_effects::request_discard_from_hand(
        st,
        usize::try_from(a).unwrap_or(0),
        BodySeg::operand_card(b),
    );
    st.pending_choice.is_some()
}

fn seg_thunderclap_vulnerable(st: &mut CombatState, a: i32, _b: i32) -> bool {
    st.thunderclap_vulnerable(u16::try_from(a).unwrap_or(0));
    st.pending_draw_resume.is_some() || st.pending_choice.is_some()
}

fn seg_pillage_loop(st: &mut CombatState, a: i32, _b: i32) -> bool {
    st.pillage_draw_loop(a != 0);
    st.pending_draw_resume.is_some()
}

/// Run card-body segment `seg` with operands `a`, `b`: under the frame drive
/// as a `Frame::CardBody`, under the inline drive by a direct call. The
/// frame pops in its one step. `true`: the segment suspended (a choice is
/// open, or the draw it drove suspended again) and the caller runs nothing
/// after it but the hand-over of its owed tails (module docs).
pub fn card_body(st: &mut CombatState, seg: BodySeg, a: i32, b: i32) -> bool {
    if !st.host.drive.frames() {
        return seg.run(st, a, b);
    }
    let base = st.exec.depth();
    st.exec.push(Frame::CardBody { seg, a, b });
    run_to(st, base);
    st.exec.take_ret() != 0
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
    /// The enemy turn's perform walk (`combat_loop::run_enemy_perform_walk`):
    /// `len` acting `(uid, intent)` entries from `ExecStack` `move_buf[start..]`,
    /// `next` the cursor. `waiting`: a `MonsterMove` child ran and its return
    /// value is in the register. Returns the walk's `StepResult`.
    EnemyMoves {
        start: u8,
        len: u8,
        next: u8,
        waiting: bool,
    },
    /// One monster's turn in the walk: roster `slot` of the `EnemyMoves`
    /// frame below it. `intent` is the snapshot intent before `Perform` and
    /// the performed one after; `result` the move's `StepResult` code.
    /// Returns `0` to go on, else `1 +` the code the walk returns.
    MonsterMove {
        who: CreatureUid,
        intent: Option<Intent>,
        slot: u8,
        stage: MoveStage,
        result: u8,
    },
    /// A multi-hit attack command's hits (`CardCx::attack`,
    /// `fool::arrow_attack_from`): `left` hits to land while the target
    /// lives, `total` the HP loss so far. Returns `total`.
    Attack {
        hits: AttackHits,
        left: u16,
        total: i32,
    },
    /// A creature-target `CreatureCmd.Damage` hit
    /// (`damage::apply_damage_with_final_impl`): the hit's record is the
    /// topmost of `ExecStack` `damages`. Leaves the hit's `DamageOutcome` in
    /// the damage return register.
    Damage { stage: DamageStage },
    /// C# `CreatureCmd.Kill` for one felled creature (`damage::kill_step`).
    Kill(KillCursor),
    /// The turn-boundary chain (`combat_loop::end_turn_dispatch_from`): the
    /// phase to run next. `resume` is where in `phase`'s body to re-enter:
    /// `None` runs the whole phase, `Some` the rest of a body that paused on
    /// a select at that point (`combat_loop::turn_resume_step`). Returns the
    /// chain's `StepResult`.
    Turn {
        phase: TurnPhase,
        resume: Option<crate::EndTurnResume>,
    },
    /// One segment of a card's `OnPlay` after an awaited command
    /// ([`card_body`]): registry entry `seg` with its operands. Returns `1`
    /// when the segment suspended, else `0`.
    CardBody { seg: BodySeg, a: i32, b: i32 },
    /// A player action under its dormant capture
    /// (`lib::run_captured_action`, plan §3.1.4 replay fallback): the action
    /// is the topmost of `ExecStack` `scopes`. `Body` runs the unconverted
    /// action whole; `Finish` ends the capture with the body's `result`
    /// code. Returns the action's `StepResult`.
    ReplayScope { stage: ScopeStage, result: u8 },
}

/// Where a `ReplayScope` frame stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScopeStage {
    /// The action's body.
    Body,
    /// The capture's end.
    Finish,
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
///
/// Equality, hashing and cloning see an empty buffer box as no box
/// ([`Self::live_aux`]): the box stays allocated while a command runs (its
/// frames take records out and put them back every step) and is dropped
/// when the outermost drive returns, so the two forms are the same state.
#[derive(Debug, Default)]
pub struct ExecStack {
    frames: SmallVec<[Frame; INLINE_FRAMES]>,
    /// The return value of the frame that popped last (a frame's result is
    /// read by the code that pushed it, right after [`run_to`]).
    ret: u32,
    /// The walk and auto-play buffers. `None` at rest whenever all of them
    /// are empty (always at rest without a parked walk, and always under the
    /// inline drive without one), so a resting state pays one pointer of
    /// size and nothing to clone. Mid-command an empty box may stay
    /// allocated ([`Self::trim`] runs when the outermost drive returns).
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
    /// The acting rosters of the `EnemyMoves` frames, each a range.
    move_buf: SmallVec<[(CreatureUid, Option<Intent>); 4]>,
    /// The `Damage` records, a stack like `plays`.
    damages: Vec<DamageRec>,
    /// The return register of the `Damage` frame that popped last (a
    /// transient, like `ExecStack::ret`).
    damage_out: Option<DamageOutcome>,
    /// The actions of the `ReplayScope` frames, a stack.
    scopes: Vec<crate::CapturedAction>,
}

impl ExecAux {
    fn is_empty(&self) -> bool {
        self.walk_buf.is_empty()
            && self.parked.is_empty()
            && self.card_buf.is_empty()
            && self.plays.is_empty()
            && self.move_buf.is_empty()
            && self.damages.is_empty()
            && self.damage_out.is_none()
            && self.scopes.is_empty()
    }
}

std::thread_local! {
    /// One empty [`ExecAux`] kept per thread by [`ExecStack::trim`] for the
    /// next [`ExecStack::aux_mut`]: under the frame drive nearly every
    /// player action needs the buffers once (a `PlayCard` or `Damage`
    /// record), and a fresh box plus its record vectors cost several
    /// allocations per action. Only empty boxes go in, so which box a stack
    /// gets is unobservable.
    static SPARE_AUX: core::cell::Cell<Option<Box<ExecAux>>> = const { core::cell::Cell::new(None) };
}

impl Clone for ExecStack {
    #[inline]
    fn clone(&self) -> Self {
        // `Frame: Copy`: one memcpy, and nothing at all at rest.
        Self {
            frames: SmallVec::from_slice(&self.frames),
            ret: self.ret,
            aux: self.live_aux().map(|a| Box::new(a.clone())),
        }
    }
}

impl PartialEq for ExecStack {
    fn eq(&self, other: &Self) -> bool {
        self.frames == other.frames && self.ret == other.ret && self.live_aux() == other.live_aux()
    }
}

impl Eq for ExecStack {}

impl core::hash::Hash for ExecStack {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        // The derived hash of the fields, with an empty box hashed as `None`
        // (`Option<&T>` and `Option<Box<T>>` hash alike).
        self.frames.hash(state);
        self.ret.hash(state);
        self.live_aux().hash(state);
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

    /// The buffers, `None` when there are none or all are empty.
    #[inline]
    fn live_aux(&self) -> Option<&ExecAux> {
        self.aux.as_deref().filter(|a| !a.is_empty())
    }

    #[inline]
    fn aux_mut(&mut self) -> &mut ExecAux {
        self.aux
            .get_or_insert_with(|| SPARE_AUX.with(core::cell::Cell::take).unwrap_or_default())
    }

    /// Drop the buffers once they are all empty (into this thread's spare
    /// slot, so the next command's frames reuse the box and its capacity).
    #[inline]
    fn trim(&mut self) {
        if self.aux.as_deref().is_some_and(ExecAux::is_empty) {
            let spare = self.aux.take();
            SPARE_AUX.with(|c| c.set(spare));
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
            a.move_buf.clear();
            a.damages.clear();
            a.damage_out = None;
            a.scopes.clear();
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

    /// No frame, no parked walk, no buffer and no return value: equal to
    /// [`ExecStack::new`]. Every rest state's stack is idle (I-A2).
    #[inline]
    #[must_use]
    pub fn is_idle(&self) -> bool {
        self.frames.is_empty() && self.ret == 0 && self.live_aux().is_none()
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
            }
            Some(Frame::AutoPlay { start, .. }) => {
                self.aux_mut().card_buf.truncate(start as usize);
            }
            Some(Frame::EnemyMoves { start, .. }) => {
                self.aux_mut().move_buf.truncate(start as usize);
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
        rec
    }

    /// Push a `Damage` frame's record.
    #[inline]
    fn push_damage(&mut self, rec: DamageRec) {
        self.aux_mut().damages.push(rec);
    }

    /// Take the topmost `Damage` record out (its frame is stepping).
    #[inline]
    fn pop_damage(&mut self) -> DamageRec {
        let rec = self
            .aux
            .as_deref_mut()
            .and_then(|a| a.damages.pop())
            .expect("Damage frame without its record");
        rec
    }

    /// Pop a finished `Damage` frame, leaving its outcome in the damage
    /// return register.
    #[inline]
    fn pop_damage_returning(&mut self, out: DamageOutcome) {
        self.aux_mut().damage_out = Some(out);
        self.pop_returning(0);
    }

    /// Take the topmost `ReplayScope` action out (its frame is stepping).
    #[inline]
    fn pop_scope(&mut self) -> crate::CapturedAction {
        let a = self
            .aux
            .as_deref_mut()
            .and_then(|a| a.scopes.pop())
            .expect("ReplayScope frame without its action");
        a
    }

    /// Take the damage return register (see [`Self::take_ret`]).
    #[inline]
    fn take_damage_out(&mut self) -> Option<DamageOutcome> {
        let out = self.aux.as_deref_mut().and_then(|a| a.damage_out.take());
        if self.frames.is_empty() {
            self.trim();
        }
        out
    }

    /// The acting roster `[s, e)` of an `EnemyMoves` frame.
    #[inline]
    fn move_range(&self, s: usize, e: usize) -> &[(CreatureUid, Option<Intent>)] {
        self.aux.as_deref().map_or(&[], |a| &a.move_buf[s..e])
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
        Frame::EnemyMoves {
            start,
            len,
            next,
            waiting,
        } => {
            if waiting {
                let r = st.exec.take_ret();
                if r != 0 {
                    st.exec.pop_returning(r - 1);
                    return;
                }
            }
            if next >= len {
                let r = crate::combat_loop::enemy_perform_walk_done(st);
                st.exec.pop_returning(step_result_code(r));
                return;
            }
            let (who, intent) =
                st.exec.move_range(0, usize::from(start + len))[usize::from(start + next)];
            st.exec.set_top(Frame::EnemyMoves {
                start,
                len,
                next: next + 1,
                waiting: true,
            });
            st.exec.push(Frame::MonsterMove {
                who,
                intent,
                slot: next,
                stage: MoveStage::Perform,
                result: 0,
            });
        }
        Frame::MonsterMove {
            who,
            intent,
            slot,
            stage: MoveStage::Perform,
            ..
        } => match crate::combat_loop::monster_move_perform(st, who, intent) {
            None => st.exec.pop_returning(0),
            Some((intent, r)) => st.exec.set_top(Frame::MonsterMove {
                who,
                intent,
                slot,
                stage: MoveStage::Finish,
                result: u8::try_from(step_result_code(r)).unwrap_or(u8::MAX),
            }),
        },
        Frame::MonsterMove {
            who,
            intent,
            slot,
            stage: MoveStage::Finish,
            result,
        } => {
            let frames = st.exec.frames();
            let Some(&Frame::EnemyMoves { start, len, .. }) =
                frames.len().checked_sub(2).map(|i| &frames[i])
            else {
                unreachable!("a MonsterMove frame without its EnemyMoves walk");
            };
            let acting: SmallVec<[(CreatureUid, Option<Intent>); 8]> = SmallVec::from_slice(
                st.exec
                    .move_range(usize::from(start), usize::from(start) + usize::from(len)),
            );
            let r = crate::combat_loop::monster_move_finish(
                st,
                &acting,
                usize::from(slot),
                who,
                intent,
                step_result_of(u32::from(result)),
            );
            st.exec
                .pop_returning(r.map_or(0, |r| step_result_code(r) + 1));
        }
        Frame::Attack { hits, left, total } => {
            if left == 0 || !crate::fool::is_alive(st, hits.target) {
                #[allow(clippy::cast_sign_loss)]
                st.exec.pop_returning(total as u32);
                return;
            }
            let card = hits.card.card_id(st);
            let d = crate::damage::apply_damage(
                st,
                crate::hooks::CreatureRef::Player,
                hits.target,
                hits.per_hit,
                hits.kind.props(),
                card,
            );
            st.exec.set_top(Frame::Attack {
                hits,
                left: left - 1,
                total: total + d,
            });
        }
        Frame::Damage { stage } => damage_step(st, stage),
        Frame::ReplayScope {
            stage: ScopeStage::Body,
            ..
        } => {
            let action = st.exec.pop_scope();
            let r = crate::captured_action_body(st, &action);
            st.exec.aux_mut().scopes.push(action);
            st.exec.set_top(Frame::ReplayScope {
                stage: ScopeStage::Finish,
                result: u8::try_from(step_result_code(r)).unwrap_or(u8::MAX),
            });
        }
        Frame::ReplayScope {
            stage: ScopeStage::Finish,
            result,
        } => {
            let action = st.exec.pop_scope();
            let r = crate::captured_action_finish(st, &action, step_result_of(u32::from(result)));
            // A captured select replaced the state: its stack is empty and
            // this pops nothing.
            st.exec.pop_returning(step_result_code(r));
        }
        Frame::Turn { phase, resume } => match match resume {
            None => crate::combat_loop::turn_phase_step(st, phase),
            Some(at) => crate::combat_loop::turn_resume_step(st, at),
        } {
            // A stop, including an enemy-side capture that replaced the
            // state (its stack is empty then, so this pops nothing).
            Some(r) => st.exec.pop_returning(step_result_code(r)),
            None => match phase.next() {
                Some(phase) => st.exec.set_top(Frame::Turn {
                    phase,
                    resume: None,
                }),
                None => st
                    .exec
                    .pop_returning(step_result_code(StepResult::Advanced)),
            },
        },
        Frame::CardBody { seg, a, b } => {
            let suspended = seg.run(st, a, b);
            st.exec.pop_returning(u32::from(suspended));
        }
        Frame::Kill(mut k) => {
            if crate::damage::kill_step(st, &mut k) {
                st.exec.set_top(Frame::Kill(k));
            } else {
                st.exec.pop_returning(0);
            }
        }
    }
}

/// One `Damage` stage. The record leaves the table while the stage runs (a
/// nested hit pushes and pops its own above it) and goes back unless the hit
/// is done.
fn damage_step(st: &mut CombatState, stage: DamageStage) {
    use crate::damage::{damage_apply, damage_hit, hit_tail_close, hit_tail_hooks, hit_tail_open};
    let mut rec = st.exec.pop_damage();
    let next = match stage {
        DamageStage::Hit => damage_hit(st, &mut rec).then_some(DamageStage::Apply),
        DamageStage::Apply => damage_apply(st, &mut rec).map(|tail| {
            rec.set_tail(tail);
            DamageStage::Tail
        }),
        DamageStage::Tail => {
            let tail = rec.owed_tail();
            let outer = hit_tail_open(st, &tail);
            rec.set_outer_hit_open(outer);
            hit_tail_hooks(st, &tail);
            if tail.runs_kill() {
                st.exec.push_damage(rec);
                st.exec.set_top(Frame::Damage {
                    stage: DamageStage::Close,
                });
                st.exec.push(Frame::Kill(tail.kill()));
                return;
            }
            hit_tail_close(st, outer);
            None
        }
        DamageStage::Close => {
            hit_tail_close(st, rec.outer_hit_open());
            None
        }
    };
    match next {
        Some(stage) => {
            st.exec.push_damage(rec);
            st.exec.set_top(Frame::Damage { stage });
        }
        None => st.exec.pop_damage_returning(rec.outcome),
    }
}

/// The driver: step until the stack is back to `base` frames. Re-entrant: a
/// step that runs a nested command pushes its frame and drives it to its own
/// base before returning, so the outer frame is on top again afterwards.
pub fn run_to(st: &mut CombatState, base: usize) {
    while st.exec.depth() > base {
        step(st);
    }
    // The buffer box lives as long as the outermost command (its frames
    // take records out and put them back every step); drop it once empty.
    if base == 0 {
        st.exec.trim();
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
    let base = push_play(st, rec);
    fuzz::note_push(st, base, fuzz::Kind::PlayCard);
    run_to(st, base);
    step_result_of(st.exec.take_ret())
}

/// Frame drive of `combat_loop::run_enemy_perform_walk` from roster index
/// `start_index`.
pub(crate) fn enemy_moves_framed(
    st: &mut CombatState,
    acting: &[(CreatureUid, Option<Intent>)],
    start_index: usize,
) -> StepResult {
    let base = st.exec.depth();
    let buf = &mut st.exec.aux_mut().move_buf;
    let start = u8::try_from(buf.len()).expect("move_buf overflow");
    let len = u8::try_from(acting.len()).expect("acting roster overflow");
    buf.extend_from_slice(acting);
    st.exec.push(Frame::EnemyMoves {
        start,
        len,
        next: u8::try_from(start_index.min(acting.len())).expect("roster index overflow"),
        waiting: false,
    });
    fuzz::note_push(st, base, fuzz::Kind::EnemyMoves);
    run_to(st, base);
    step_result_of(st.exec.take_ret())
}

/// Frame drive of a multi-hit attack command's hits; `None` when the hit
/// count does not fit a frame (the caller loops inline).
pub(crate) fn attack_framed(
    st: &mut CombatState,
    atk: crate::attack::Attack,
    card: HitCard,
) -> Option<i32> {
    let left = u16::try_from(atk.hits).ok()?;
    let base = st.exec.depth();
    st.exec.push(Frame::Attack {
        hits: AttackHits {
            target: atk.target,
            per_hit: atk.per_hit,
            kind: atk.kind,
            card,
        },
        left,
        total: 0,
    });
    fuzz::note_push(st, base, fuzz::Kind::Attack);
    run_to(st, base);
    #[allow(clippy::cast_possible_wrap)]
    Some(st.exec.take_ret() as i32)
}

/// Frame drive of one creature-target hit
/// (`damage::apply_damage_with_final_impl`).
pub(crate) fn damage_framed(st: &mut CombatState, rec: DamageRec) -> DamageOutcome {
    let base = st.exec.depth();
    st.exec.push_damage(rec);
    st.exec.push(Frame::Damage {
        stage: DamageStage::Hit,
    });
    fuzz::note_push(st, base, fuzz::Kind::Damage);
    run_to(st, base);
    // An enemy-side capture that swapped the state mid-hit leaves no
    // register; its continuation is the snapshot replay (as inline, where
    // the native stack is dropped).
    st.exec
        .take_damage_out()
        .unwrap_or(crate::damage::NO_DAMAGE)
}

/// Frame drive of the turn-boundary chain from `first`
/// (`combat_loop::end_turn_dispatch_from`).
pub(crate) fn turn_framed(st: &mut CombatState, first: TurnPhase) -> StepResult {
    turn_framed_at(st, first, None)
}

/// Frame drive of the turn-boundary chain re-entered inside `phase`'s body
/// at `resume` (`combat_loop::resume_end_turn_framed`): the rest of that
/// body, then the chain's later phases.
pub(crate) fn turn_framed_at(
    st: &mut CombatState,
    phase: TurnPhase,
    resume: Option<crate::EndTurnResume>,
) -> StepResult {
    let base = st.exec.depth();
    st.exec.push(Frame::Turn { phase, resume });
    fuzz::note_push(st, base, fuzz::Kind::Turn);
    run_to(st, base);
    step_result_of(st.exec.take_ret())
}

/// Frame drive of a captured player action (`lib::run_captured_action`).
pub(crate) fn replay_scope_framed(
    st: &mut CombatState,
    action: crate::CapturedAction,
) -> StepResult {
    let base = st.exec.depth();
    st.exec.aux_mut().scopes.push(action);
    st.exec.push(Frame::ReplayScope {
        stage: ScopeStage::Body,
        result: 0,
    });
    fuzz::note_push(st, base, fuzz::Kind::ReplayScope);
    run_to(st, base);
    step_result_of(st.exec.take_ret())
}

/// Frame drive of one `Kill` (`damage::run_kill`).
pub(crate) fn kill_framed(st: &mut CombatState, k: KillCursor) {
    let base = st.exec.depth();
    st.exec.push(Frame::Kill(k));
    fuzz::note_push(st, base, fuzz::Kind::Kill);
    run_to(st, base);
    st.exec.take_ret();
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

    /// The frame kinds the Z-2 fuzzers capture at their push.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Kind {
        PlayCard = 1,
        EnemyMoves = 2,
        Attack = 3,
        Damage = 4,
        Kill = 5,
        Turn = 6,
        ReplayScope = 7,
    }

    std::thread_local! {
        /// The kind armed for capture (`0`: none).
        static ARMED: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
        static CAPTURED: std::cell::RefCell<Option<(CombatState, usize)>> =
            const { std::cell::RefCell::new(None) };
    }

    /// A `*_framed` entry pushed its frame of `kind` over stack `base`:
    /// record the state for the armed fuzzer (the first push of its kind).
    #[inline]
    pub(super) fn note_push(st: &CombatState, base: usize, kind: Kind) {
        if ARMED.with(std::cell::Cell::get) == kind as u8 {
            ARMED.with(|c| c.set(0));
            CAPTURED.with(|c| *c.borrow_mut() = Some((st.clone(), base)));
        }
    }

    /// Run `act` on a frame-drive clone of `st` with `kind` armed; the state
    /// and base of the first such frame's push.
    fn capture(st: &CombatState, act: crate::Action, kind: Kind) -> Option<(CombatState, usize)> {
        let mut probe = with_drive(st, ExecDrive::Frames);
        ARMED.with(|c| c.set(kind as u8));
        let _ = crate::apply(&mut probe, act);
        ARMED.with(|c| c.set(0));
        CAPTURED.with(|c| c.borrow_mut().take())
    }

    /// Most stops a Z-2 run tries per captured frame.
    pub const MAX_STOPS: usize = 48;

    /// Z-2 over a captured push: stop after `k` steps for every `k` until the
    /// frame finishes, resume on a clone, compare with the uninterrupted
    /// drive. Returns the mismatching stops.
    fn z2_from(start: &CombatState, base: usize, what: &str) -> u32 {
        let mut want = start.clone();
        run_to(&mut want, base);
        let want_ret = want.exec.take_ret();
        let mut bad = 0;
        for k in 1..=MAX_STOPS {
            let mut b = start.clone();
            let mut ran = 0;
            while ran < k && b.exec.depth() > base {
                step(&mut b);
                ran += 1;
            }
            let mut c = b.clone();
            drop(b);
            run_to(&mut c, base);
            if c.exec.take_ret() != want_ret || c != want {
                report_diff(&format!("{what} k={k}"), &want, &c);
                bad += 1;
            }
            if ran < k {
                break;
            }
        }
        bad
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
        z2_hand_plays(st, Kind::PlayCard, "z2 play")
    }

    /// Z-2 / I-A4 for `Frame::Attack` (Phase 2.5): the first multi-hit attack
    /// command each hand play runs, stopped after every hit. Returns
    /// `(attacks tried, mismatching stops)`.
    pub fn z2_attack(st: &CombatState) -> (u32, u32) {
        z2_hand_plays(st, Kind::Attack, "z2 attack")
    }

    /// Z-2 / I-A4 for `Frame::Damage` (Phase 2.5): the first creature-target
    /// hit each hand play runs, stopped at every stage (and inside its
    /// `Kill`). Returns `(hits tried, mismatching stops)`.
    pub fn z2_damage(st: &CombatState) -> (u32, u32) {
        z2_hand_plays(st, Kind::Damage, "z2 damage")
    }

    /// Z-2 / I-A4 for `Frame::Kill` (Phase 2.5): the first kill each hand
    /// play runs, stopped at every stage. Returns `(kills tried, mismatching
    /// stops)`.
    pub fn z2_kill(st: &CombatState) -> (u32, u32) {
        z2_hand_plays(st, Kind::Kill, "z2 kill")
    }

    /// Z-2 / I-A4 for the kills of the enemy turn (Thorns, a dying enemy's
    /// own damage, Poison at the turn start): the first `Kill` an `EndTurn`
    /// runs. Returns `(kills tried, mismatching stops)`.
    pub fn z2_end_turn_kill(st: &CombatState) -> (u32, u32) {
        if !play_fuzzable(st) {
            return (0, 0);
        }
        let saved = parity_counters::save();
        let Some((start, base)) = capture(st, crate::Action::EndTurn, Kind::Kill) else {
            parity_counters::restore(saved);
            return (0, 0);
        };
        let bad = z2_from(&start, base, "z2 end-turn kill");
        parity_counters::restore(saved);
        bump_n(Counter::ExecResumeMismatch, bad);
        (1, bad)
    }

    fn z2_hand_plays(st: &CombatState, kind: Kind, what: &str) -> (u32, u32) {
        if !play_fuzzable(st) {
            return (0, 0);
        }
        let saved = parity_counters::save();
        let (mut tried, mut bad) = (0, 0);
        for act in hand_plays(st, MAX_PLAYS) {
            let Some((start, base)) = capture(st, act.clone(), kind) else {
                continue;
            };
            tried += 1;
            bad += z2_from(&start, base, &format!("{what} {act:?}"));
        }
        parity_counters::restore(saved);
        bump_n(Counter::ExecResumeMismatch, bad);
        (tried, bad)
    }

    /// Z-6 / I-X1 for the end of the player turn (Phase 2.5):
    /// `apply(EndTurn)` — the enemy turn's perform walk through
    /// `Frame::EnemyMoves` / `Frame::MonsterMove`, its attacks, the next turn
    /// start — under both drives. Returns `(tried, mismatches)`.
    pub fn z6_end_turn(st: &CombatState) -> (u32, u32) {
        if !play_fuzzable(st) {
            return (0, 0);
        }
        let saved = parity_counters::save();
        let mut a = with_drive(st, ExecDrive::Inline);
        let ra = crate::apply(&mut a, crate::Action::EndTurn);
        let mut b = with_drive(st, ExecDrive::Frames);
        let rb = crate::apply(&mut b, crate::Action::EndTurn);
        inline_drive(&mut b);
        let bad = u32::from(ra != rb || a != b || !b.exec.is_empty());
        if bad != 0 {
            report_diff(&format!("z6 end turn {ra:?}/{rb:?}"), &a, &b);
        }
        parity_counters::restore(saved);
        bump_n(Counter::ExecPathMismatch, bad);
        (1, bad)
    }

    /// Z-2 / I-A4 for `Frame::ReplayScope` (Phase 2.5): each hand play run
    /// under an action capture (a live Stratagem grid with an ON_KILL /
    /// ON_HIT draw listener), stopped inside its body's frames and between
    /// the body and the capture's end. Returns `(scopes tried, mismatching
    /// stops)`.
    pub fn z2_scope(st: &CombatState) -> (u32, u32) {
        z2_hand_plays(st, Kind::ReplayScope, "z2 scope")
    }

    /// Z-2 / I-A4 for `Frame::Turn` (Phase 2.4): the turn-boundary chain
    /// `EndTurn` runs, stopped after every phase. Returns `(turns tried,
    /// mismatches)`.
    pub fn z2_turn(st: &CombatState) -> (u32, u32) {
        if !play_fuzzable(st) {
            return (0, 0);
        }
        let saved = parity_counters::save();
        let Some((start, base)) = capture(st, crate::Action::EndTurn, Kind::Turn) else {
            parity_counters::restore(saved);
            return (0, 0);
        };
        let bad = z2_from(&start, base, "z2 turn");
        parity_counters::restore(saved);
        bump_n(Counter::ExecResumeMismatch, bad);
        (1, bad)
    }

    /// Z-2 / I-A4 for `Frame::EnemyMoves`: the perform walk `EndTurn` runs,
    /// stopped at every monster stage. Returns `(walks tried, mismatches)`.
    pub fn z2_moves(st: &CombatState) -> (u32, u32) {
        if !play_fuzzable(st) {
            return (0, 0);
        }
        let saved = parity_counters::save();
        let Some((start, base)) = capture(st, crate::Action::EndTurn, Kind::EnemyMoves) else {
            parity_counters::restore(saved);
            return (0, 0);
        };
        let bad = z2_from(&start, base, "z2 moves");
        parity_counters::restore(saved);
        bump_n(Counter::ExecResumeMismatch, bad);
        (1, bad)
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
        let al: Vec<&str> = da.lines().collect();
        if let Some((i, (la, lb))) = al
            .iter()
            .zip(db.lines())
            .enumerate()
            .find(|(_, (x, y))| *x != y)
        {
            // The enclosing field path: each earlier line indented less.
            let indent = |l: &str| l.len() - l.trim_start().len();
            let mut path = Vec::new();
            let mut cur = indent(la);
            for l in al[..i].iter().rev() {
                if indent(l) < cur {
                    cur = indent(l);
                    path.push(l.trim());
                }
            }
            path.reverse();
            eprintln!(
                "{what}: first diff at line {i}: {la:?} vs {lb:?} in {}",
                path.join(" > ")
            );
        }
    }

    /// Put `st` back on the inline drive for comparison, including the
    /// enemy-side capture snapshots it carries: a snapshot cloned under the
    /// frame drive keeps its own copy of the profile (Z-1's enemy-side
    /// capture of a select a play opened).
    fn inline_drive(st: &mut CombatState) {
        set_drive(st, ExecDrive::Inline);
    }

    /// Put `st` and every capture snapshot it carries on `drive`.
    pub fn set_drive(st: &mut CombatState, drive: ExecDrive) {
        st.host.drive = drive;
        st.for_each_enemy_side_snapshot(|s| set_drive(s, drive));
        if let Some(c) = st
            .enemy_side_capture
            .as_mut()
            .and_then(|c| c.captured.as_deref_mut())
        {
            set_drive(c, drive);
        }
        if let Some(c) = st
            .combat_log
            .card_death_capture
            .as_mut()
            .and_then(|c| c.captured.as_deref_mut())
        {
            set_drive(c, drive);
        }
    }

    /// A copy of `st` (its capture snapshots included) on `drive`: since
    /// Phase 3 the frame drive is the default, so a state handed in usually
    /// carries `Frames` down to its snapshots, and the inline side of a
    /// comparison must not replay them on the frame drive.
    fn with_drive(st: &CombatState, drive: ExecDrive) -> CombatState {
        let mut c = st.clone();
        set_drive(&mut c, drive);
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
