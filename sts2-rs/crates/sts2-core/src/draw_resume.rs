//! A suspended draw's resume as one declarative table (Phase 3 slice 7).
//!
//! A `CardPileCmd.Draw` that suspends on a reshuffle's Stratagem pick leaves
//! a [`PendingDrawResume`]: the draw's own rest, plus every piece of awaited
//! C# code that waits behind it (a card's `OnPlay` tail, the rest of an
//! exhaust walk, an outer draw, the turn setup, …).
//! [`CombatState::resume_suspended_draw`] runs them in a fixed order once the
//! pick resolves. [`DRAW_TAILS`] is that order, one row per stage, and for
//! each stage:
//!
//! - the [`PendingDrawResume`] fields it consumes ([`TailField`]). Every
//!   field has exactly one owning row; the second card-tail row
//!   ([`DrawTail::CardTailAfterExhaust`]) reads the first's field
//!   ([`Merge::SameAs`]);
//! - the card-body segment it runs, if any ([`BodySeg`]);
//! - how a fresh suspension inherits the field when the resume suspends
//!   again ([`Merge`], `carry_into_resuspended_draw`);
//! - what a stop at this stage does with the later stages ([`Stop`]);
//! - whether the field is cleared once the stage ran ([`Clear`]), so a later
//!   hand-over does not carry it on.
//!
//! The table names what the hand-written resume did up to slice 6; the order,
//! the merge rules, the tails dropped behind an opened select and the
//! hand-over at a re-suspension are unchanged, bit for bit. Two of its
//! properties differ from C#, where every awaited tail runs exactly once,
//! innermost first (phase 3 progress §11.4, §12.2, §13; cs_repro track
//! 2026-12-07):
//!
//! - a [`Stop::DropRest`] stage that opens a select drops every later stage
//!   (they are neither run nor carried);
//! - a [`Clear::Never`] stage ahead of a later hand-over
//!   ([`CARRIED_AGAIN`]: Escape Plan's block, the Sly auto-plays, Toasty
//!   Mittens' Strength) is carried to the new suspension even though it ran,
//!   so it runs again once that suspension resolves.
//!
//! Neither state is reachable with v0.114.0 content: a later tail joins a
//! drop-rest or carried-again tail only through a nested play inside the
//! resumed draw, and no Strike-tagged card (Hellraiser) or Sly card owns
//! one. A random real-card exploration (200,000 plays, every drop-rest and
//! carried-again trip instrumented) and 19,000 C#-compared scenarios reached
//! neither, so the rows stay as they are.
//!
//! The resume restores the card the awaiting draw returns after the walk of
//! its drawn card ([`DrawTail::AfterCardDrawnWalk`]) and the rest of an
//! outer draw ([`DrawTail::OuterDraw`]): Escape Plan and Pillage test that
//! card, not the listener's last (cs_repro track F1, F3).

use crate::exec::BodySeg;
use crate::{
    CardUid, CombatState, DrawThen, EndTurnResume, OuterDraw, PendingDrawResume, ScrapeDiscardOwed,
    StepResult,
};

/// One stage of [`CombatState::resume_suspended_draw`], in [`DRAW_TAILS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DrawTail {
    /// The suspended draw's own rest (and Scrape's share of its cards).
    OwnDraw,
    /// The rest of a drawn card's `AfterCardDrawn` walk whose listener's draw
    /// this was (Pagestorm, Iteration).
    AfterCardDrawnWalk,
    /// The rest of the outer draw whose per-card rider started this draw.
    OuterDraw,
    /// Joss Paper's counter, settled once the draw is done.
    JossPaperSettle,
    /// Scrape's discard / v0.111.0 Expertise's retain of the draw's cards.
    ScrapeDiscard,
    /// Escape Plan's Skill-gated block ([`BodySeg::EscapePlanBlock`]).
    EscapePlanBlock,
    /// The drawing card's `OnPlay` tail ([`DrawThen`]) unless it waits on an
    /// exhaust walk.
    CardTail,
    /// A `DiscardAndDraw`'s Sly auto-plays.
    PlaySly,
    /// The rest of an exhaust's walk whose Dark Embrace draw this was: Feel No
    /// Pain's block, then the relic and card listeners.
    ExhaustWalk,
    /// The card tail behind an exhaust loop (Stoke, Fiend Fire, …).
    CardTailAfterExhaust,
    /// v0.107.1 Toasty Mittens' Strength ([`BodySeg::ToastyMittensStrength`]).
    ToastyMittensStrength,
    /// Pillage's draw loop ([`BodySeg::PillageLoop`]).
    PillageLoop,
    /// A `PostChoiceEffect::DrawCards` draw (Burning Pact).
    ThenDraw,
    /// Brightest Flame's max HP loss ([`BodySeg::BrightestFlameMaxHp`]).
    BrightestFlameMaxHp,
    /// The hand put-back select ([`BodySeg::PutBackFromHand`]).
    PutBackFromHand,
    /// Decisions, Decisions' Skill pick ([`BodySeg::AutoPlaySkillFromHand`]).
    AutoPlaySkillFromHand,
    /// The draw-then-discard select ([`BodySeg::DiscardFromHand`]).
    DiscardFromHand,
    /// Thunderclap's remaining Vulnerable ([`BodySeg::ThunderclapVulnerable`]).
    ThunderclapVulnerable,
    /// The turn-start setup after the turn's hand draw.
    TurnSetup,
    /// Snecko's hand cost randomize (a state flag, not a resume field).
    SneckoCostRandomize,
}

/// A field of [`PendingDrawResume`]. [`set_fields`] destructures the struct
/// exhaustively, so a new field does not compile until it is named here and
/// owned by a row of [`DRAW_TAILS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TailField {
    Remaining,
    FromHandDraw,
    PostShuffleTake,
    LastDrawn,
    ResumeTurnSetup,
    TurnSetupSideFired,
    ThenPutBackFromHand,
    ThenAutoPlaySkillFromHand,
    ThenDiscardFromHand,
    ThenDiscardCard,
    ThenDraw,
    OuterDraw,
    ThenPillageLoop,
    ThenLoseMaxHpFromCard,
    ThenEscapePlanBlock,
    ThenBlockUnpowered,
    ThenRelicAfterCardExhausted,
    ThenGainStrength,
    ThenScrapeDiscard,
    ThenPlaySly,
    ThenAfterDrawn,
    ThenThunderclapVulnerable,
    ThenCardTail,
}

impl TailField {
    /// Every field, in [`PendingDrawResume`] declaration order.
    pub const ALL: [Self; 23] = [
        Self::Remaining,
        Self::FromHandDraw,
        Self::ResumeTurnSetup,
        Self::TurnSetupSideFired,
        Self::ThenPutBackFromHand,
        Self::ThenAutoPlaySkillFromHand,
        Self::ThenDiscardFromHand,
        Self::ThenDiscardCard,
        Self::ThenDraw,
        Self::OuterDraw,
        Self::ThenPillageLoop,
        Self::ThenLoseMaxHpFromCard,
        Self::ThenEscapePlanBlock,
        Self::ThenBlockUnpowered,
        Self::ThenRelicAfterCardExhausted,
        Self::ThenGainStrength,
        Self::LastDrawn,
        Self::ThenScrapeDiscard,
        Self::ThenPlaySly,
        Self::ThenAfterDrawn,
        Self::ThenThunderclapVulnerable,
        Self::PostShuffleTake,
        Self::ThenCardTail,
    ];

    /// Reset this field to its "nothing owed" value.
    pub fn clear(self, pdr: &mut PendingDrawResume) {
        match self {
            Self::Remaining => pdr.remaining = 0,
            Self::FromHandDraw => pdr.from_hand_draw = false,
            Self::PostShuffleTake => pdr.post_shuffle_take = false,
            Self::LastDrawn => pdr.last_drawn = None,
            Self::ResumeTurnSetup => pdr.resume_turn_setup = false,
            Self::TurnSetupSideFired => pdr.turn_setup_side_fired = false,
            Self::ThenPutBackFromHand => pdr.then_put_back_from_hand = None,
            Self::ThenAutoPlaySkillFromHand => pdr.then_auto_play_skill_from_hand = false,
            Self::ThenDiscardFromHand => pdr.then_discard_from_hand = 0,
            Self::ThenDiscardCard => pdr.then_discard_card = None,
            Self::ThenDraw => pdr.then_draw = 0,
            Self::OuterDraw => pdr.outer_draw = OuterDraw::default(),
            Self::ThenPillageLoop => pdr.then_pillage_loop = false,
            Self::ThenLoseMaxHpFromCard => pdr.then_lose_max_hp_from_card = 0,
            Self::ThenEscapePlanBlock => pdr.then_escape_plan_block = 0,
            Self::ThenBlockUnpowered => pdr.then_block_unpowered = 0,
            Self::ThenRelicAfterCardExhausted => pdr.then_relic_after_card_exhausted = None,
            Self::ThenGainStrength => pdr.then_gain_strength = 0,
            Self::ThenScrapeDiscard => pdr.then_scrape_discard = ScrapeDiscardOwed::default(),
            Self::ThenPlaySly => pdr.then_play_sly = false,
            Self::ThenAfterDrawn => pdr.then_after_drawn = None,
            Self::ThenThunderclapVulnerable => pdr.then_thunderclap_vulnerable = 0,
            Self::ThenCardTail => pdr.then_card_tail = DrawThen::None,
        }
    }
}

/// Which fields of `pdr` hold something other than their "nothing owed"
/// value, in [`TailField::ALL`] order. The exhaustive destructuring is the
/// registration check for new fields.
#[must_use]
pub fn set_fields(pdr: &PendingDrawResume) -> [bool; TailField::ALL.len()] {
    let PendingDrawResume {
        remaining,
        from_hand_draw,
        resume_turn_setup,
        turn_setup_side_fired,
        then_put_back_from_hand,
        then_auto_play_skill_from_hand,
        then_discard_from_hand,
        then_discard_card,
        then_draw,
        outer_draw,
        then_pillage_loop,
        then_lose_max_hp_from_card,
        then_escape_plan_block,
        then_block_unpowered,
        then_relic_after_card_exhausted,
        then_gain_strength,
        last_drawn,
        then_scrape_discard,
        then_play_sly,
        then_after_drawn,
        then_thunderclap_vulnerable,
        post_shuffle_take,
        then_card_tail,
    } = *pdr;
    [
        remaining != 0,
        from_hand_draw,
        resume_turn_setup,
        turn_setup_side_fired,
        then_put_back_from_hand.is_some(),
        then_auto_play_skill_from_hand,
        then_discard_from_hand != 0,
        then_discard_card.is_some(),
        then_draw != 0,
        outer_draw != OuterDraw::default(),
        then_pillage_loop,
        then_lose_max_hp_from_card != 0,
        then_escape_plan_block != 0,
        then_block_unpowered != 0,
        then_relic_after_card_exhausted.is_some(),
        then_gain_strength != 0,
        last_drawn.is_some(),
        then_scrape_discard != ScrapeDiscardOwed::default(),
        then_play_sly,
        then_after_drawn.is_some(),
        then_thunderclap_vulnerable != 0,
        post_shuffle_take,
        then_card_tail != DrawThen::None,
    ]
}

/// How a fresh suspension inherits a row's fields from the resume that
/// re-suspended (`carry_into_resuspended_draw`). "New" is the fresh
/// suspension's own value, "old" the carried one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Merge {
    /// Never carried: the fresh suspension owns its own draw.
    Own,
    /// The row has no field.
    NoField,
    /// Boolean (or bit-mask) OR.
    Or,
    /// New if set, else old.
    FirstWins,
    /// Plain `+`.
    Sum,
    /// Saturating `+`.
    SaturatingSum,
    /// The larger count; the card comes with the old count only when it is
    /// strictly larger.
    LargerWithCard,
    /// [`OuterDraw::plus`]: counts add (capped), the hand flag is the first
    /// owed draw's.
    OuterPlus,
    /// Scrape's window: the old skip/take only when the new one waits on
    /// nothing, the old cards appended, `owed`/`retain` OR-ed; nothing when
    /// the old one waits on nothing.
    ScrapeWindow,
    /// Old walk and old block only when the new suspension owes no walk
    /// (block added to the new block).
    IfNoWalkOwed,
    /// The field is merged by that row.
    SameAs(DrawTail),
}

/// What a stage that stopped does with the stages after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// The stage never stops the resume.
    Never,
    /// Once it ran: if a draw suspended again, the fresh suspension takes
    /// every later stage (and this one, unless cleared) and the resume stops.
    HandOver,
    /// When it left a select open, the resume stops; the later stages are
    /// dropped, neither run nor carried.
    DropRest,
    /// When it stopped (its own draw suspended again), the later stages go to
    /// the fresh suspension and the resume stops.
    HandOverOnStop,
    /// When it stopped (a draw suspended again or a select is open), only the
    /// turn setup goes to the fresh suspension and the resume stops.
    TurnSetupOnStop,
    /// The stage returns the resume's result when owed.
    Finish,
}

/// When a stage's fields are cleared from what later hand-overs carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Clear {
    /// Never: a later hand-over carries the field again.
    Never,
    /// Once the stage ran.
    IfRan,
    /// Always, owed or not.
    Always,
}

/// One row of [`DRAW_TAILS`].
#[derive(Clone, Copy, Debug)]
pub struct TailSpec {
    pub tail: DrawTail,
    pub fields: &'static [TailField],
    pub seg: Option<BodySeg>,
    pub merge: Merge,
    pub stop: Stop,
    pub clear: Clear,
}

const fn row(
    tail: DrawTail,
    fields: &'static [TailField],
    seg: Option<BodySeg>,
    merge: Merge,
    stop: Stop,
    clear: Clear,
) -> TailSpec {
    TailSpec {
        tail,
        fields,
        seg,
        merge,
        stop,
        clear,
    }
}

/// The suspended draw's resume order (C#: the code awaiting the draw, from
/// the innermost await outwards).
pub const DRAW_TAILS: [TailSpec; 20] = {
    use DrawTail as T;
    use TailField as F;
    [
        row(
            T::OwnDraw,
            &[
                F::Remaining,
                F::FromHandDraw,
                F::PostShuffleTake,
                F::LastDrawn,
            ],
            None,
            Merge::Own,
            Stop::HandOver,
            Clear::Never,
        ),
        row(
            T::AfterCardDrawnWalk,
            &[F::ThenAfterDrawn],
            None,
            Merge::FirstWins,
            Stop::HandOver,
            Clear::IfRan,
        ),
        row(
            T::OuterDraw,
            &[F::OuterDraw],
            None,
            Merge::OuterPlus,
            Stop::HandOver,
            Clear::IfRan,
        ),
        row(
            T::JossPaperSettle,
            &[],
            None,
            Merge::NoField,
            Stop::Never,
            Clear::Never,
        ),
        row(
            T::ScrapeDiscard,
            &[F::ThenScrapeDiscard],
            None,
            Merge::ScrapeWindow,
            Stop::Never,
            Clear::Always,
        ),
        row(
            T::EscapePlanBlock,
            &[F::ThenEscapePlanBlock],
            Some(BodySeg::EscapePlanBlock),
            Merge::SaturatingSum,
            Stop::Never,
            Clear::Never,
        ),
        row(
            T::CardTail,
            &[F::ThenCardTail],
            None,
            Merge::FirstWins,
            Stop::Never,
            Clear::IfRan,
        ),
        row(
            T::PlaySly,
            &[F::ThenPlaySly],
            None,
            Merge::Or,
            Stop::DropRest,
            Clear::Never,
        ),
        row(
            T::ExhaustWalk,
            &[F::ThenBlockUnpowered, F::ThenRelicAfterCardExhausted],
            None,
            Merge::IfNoWalkOwed,
            Stop::HandOver,
            Clear::Always,
        ),
        row(
            T::CardTailAfterExhaust,
            &[F::ThenCardTail],
            None,
            Merge::SameAs(T::CardTail),
            Stop::HandOver,
            Clear::IfRan,
        ),
        row(
            T::ToastyMittensStrength,
            &[F::ThenGainStrength],
            Some(BodySeg::ToastyMittensStrength),
            Merge::SaturatingSum,
            Stop::Never,
            Clear::Never,
        ),
        row(
            T::PillageLoop,
            &[F::ThenPillageLoop],
            Some(BodySeg::PillageLoop),
            Merge::Or,
            Stop::HandOverOnStop,
            Clear::IfRan,
        ),
        row(
            T::ThenDraw,
            &[F::ThenDraw],
            None,
            Merge::Sum,
            Stop::HandOver,
            Clear::IfRan,
        ),
        row(
            T::BrightestFlameMaxHp,
            &[F::ThenLoseMaxHpFromCard],
            Some(BodySeg::BrightestFlameMaxHp),
            Merge::SaturatingSum,
            Stop::Never,
            Clear::Never,
        ),
        row(
            T::PutBackFromHand,
            &[F::ThenPutBackFromHand],
            Some(BodySeg::PutBackFromHand),
            Merge::FirstWins,
            Stop::DropRest,
            Clear::Never,
        ),
        row(
            T::AutoPlaySkillFromHand,
            &[F::ThenAutoPlaySkillFromHand],
            Some(BodySeg::AutoPlaySkillFromHand),
            Merge::Or,
            Stop::DropRest,
            Clear::Never,
        ),
        row(
            T::DiscardFromHand,
            &[F::ThenDiscardFromHand, F::ThenDiscardCard],
            Some(BodySeg::DiscardFromHand),
            Merge::LargerWithCard,
            Stop::DropRest,
            Clear::Never,
        ),
        row(
            T::ThunderclapVulnerable,
            &[F::ThenThunderclapVulnerable],
            Some(BodySeg::ThunderclapVulnerable),
            Merge::Or,
            Stop::TurnSetupOnStop,
            Clear::Never,
        ),
        row(
            T::TurnSetup,
            &[F::ResumeTurnSetup, F::TurnSetupSideFired],
            None,
            Merge::Or,
            Stop::Finish,
            Clear::Never,
        ),
        row(
            T::SneckoCostRandomize,
            &[],
            None,
            Merge::NoField,
            Stop::Never,
            Clear::Never,
        ),
    ]
};

/// The stages that run, are not cleared, and can still be handed over by a
/// later stage: a re-suspension there carries them again (module docs).
pub const CARRIED_AGAIN: [DrawTail; 3] = [
    DrawTail::EscapePlanBlock,
    DrawTail::PlaySly,
    DrawTail::ToastyMittensStrength,
];

/// What one stage did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TailRun {
    /// Nothing was owed; nothing ran.
    NotOwed,
    /// It ran and its stop test does not hold.
    Ran,
    /// It ran and its stop test holds (for [`Stop::HandOver`]: it is a
    /// hand-over point).
    Tripped,
    /// The resume's result ([`Stop::Finish`]).
    Finished(StepResult),
}

/// The resume's running state: what is still owed, and the card the resumed
/// draw returned (for Escape Plan's test).
struct ResumeCx {
    pdr: PendingDrawResume,
    returned: Option<CardUid>,
}

impl CombatState {
    /// Resume a draw suspended on a reshuffle's select: run [`DRAW_TAILS`] in
    /// order. `Some(PendingChoice)` when it stopped on an open select or a
    /// fresh suspension, the turn setup's result when that was owed, else
    /// `None`.
    pub(crate) fn resume_suspended_draw(&mut self, pdr: PendingDrawResume) -> Option<StepResult> {
        let mut cx = ResumeCx {
            pdr,
            returned: None,
        };
        for spec in &DRAW_TAILS {
            let run = self.run_draw_tail(spec.tail, &mut cx);
            if let TailRun::Finished(r) = run {
                return Some(r);
            }
            let cleared = match spec.clear {
                Clear::Never => false,
                Clear::IfRan => run != TailRun::NotOwed,
                Clear::Always => true,
            };
            if cleared {
                for f in spec.fields {
                    f.clear(&mut cx.pdr);
                }
            }
            if run != TailRun::Tripped {
                continue;
            }
            match spec.stop {
                Stop::Never | Stop::Finish => {}
                Stop::HandOver => {
                    if self.carry_into_resuspended_draw(&cx.pdr) {
                        return Some(StepResult::PendingChoice);
                    }
                }
                Stop::DropRest => return Some(StepResult::PendingChoice),
                Stop::HandOverOnStop => {
                    let _ = self.carry_into_resuspended_draw(&cx.pdr);
                    return Some(StepResult::PendingChoice);
                }
                Stop::TurnSetupOnStop => {
                    // Everything above has run; only the turn setup is owed.
                    let rest = PendingDrawResume {
                        resume_turn_setup: cx.pdr.resume_turn_setup,
                        turn_setup_side_fired: cx.pdr.turn_setup_side_fired,
                        ..PendingDrawResume::default()
                    };
                    let _ = self.carry_into_resuspended_draw(&rest);
                    return Some(StepResult::PendingChoice);
                }
            }
        }
        None
    }

    /// Run one stage of the resume.
    #[allow(clippy::too_many_lines)]
    fn run_draw_tail(&mut self, tail: DrawTail, cx: &mut ResumeCx) -> TailRun {
        let ResumeCx { pdr, returned } = cx;
        let ran = |stopped: bool| {
            if stopped {
                TailRun::Tripped
            } else {
                TailRun::Ran
            }
        };
        match tail {
            DrawTail::OwnDraw => {
                self.last_drawn_card = pdr.last_drawn;
                let mut scrape = pdr.then_scrape_discard;
                // Resumed right after the reshuffle's select: C# takes
                // `drawPile.FirstOrDefault()` with no second
                // `ShuffleIfNecessary`, and an empty pile ends the draw
                // (CardPileCmd.cs:857-866).
                let remaining = if pdr.post_shuffle_take && self.player.draw.is_empty() {
                    scrape.drop_upcoming(pdr.remaining);
                    0
                } else {
                    pdr.remaining
                };
                let mut own = crate::cards::OwnDraw::default();
                let _ =
                    self.draw_suspending_collecting(remaining, pdr.from_hand_draw, Some(&mut own));
                // The card the resumed draw returned, for an Escape Plan
                // waiting on it (a later outer draw or tail may draw more
                // before its test runs).
                *returned = self.last_drawn_card;
                // The cards the waiting Scrape's draw returned: this draw's
                // own cards, not a nested draw's (Iteration on a drawn
                // Status, Defect v0.107.1 5679), nor the Stratagem pick.
                scrape.take_from(&own.cards);
                self.defer_scrape_behind_resuspension(&mut scrape, &own);
                pdr.then_scrape_discard = scrape;
                TailRun::Tripped
            }
            // The listener's draw is done: the rest of the drawn card's
            // `AfterCardDrawn` walk runs before the outer draw goes on. Its
            // own later draw may suspend again; the rest waits behind it.
            //
            // The suspended draw was that listener's; the draw that awaits it
            // (the one whose card is walked) returns its own card, not the
            // listener's last (C# `CardPileCmd.Draw` returns `result`, the
            // cards IT took). The unsuspended path restores the report the
            // same way after the riders (`draw_suspending_collecting`).
            // Escape Plan's Skill test and Pillage's Attack test read it
            // (cs_repro track F1/F3: a Dazed drawn by Escape Plan or Pillage
            // whose Iteration draw reshuffled into a Stratagem pick granted
            // block or kept drawing on the listener's card).
            DrawTail::AfterCardDrawnWalk => match pdr.then_after_drawn {
                Some(uid) => {
                    self.resume_after_card_drawn_walk(uid);
                    self.last_drawn_card = Some(uid);
                    *returned = Some(uid);
                    TailRun::Tripped
                }
                None => TailRun::NotOwed,
            },
            // The rider's draw is done: the outer draw it interrupted goes on.
            DrawTail::OuterDraw => {
                if pdr.outer_draw.remaining() == 0 {
                    return TailRun::NotOwed;
                }
                let mut own = crate::cards::OwnDraw::default();
                let before = self.last_drawn_card;
                let _ = self.draw_suspending_collecting(
                    pdr.outer_draw.remaining(),
                    pdr.outer_draw.from_hand_draw(),
                    Some(&mut own),
                );
                // The outer draw returns its last card; one that took no
                // more still returns the card walked above.
                if own.cards.is_empty() {
                    self.last_drawn_card = before;
                } else {
                    *returned = self.last_drawn_card;
                }
                let mut scrape = pdr.then_scrape_discard;
                scrape.take_from(&own.cards);
                self.defer_scrape_behind_resuspension(&mut scrape, &own);
                pdr.then_scrape_discard = scrape;
                TailRun::Tripped
            }
            // The draw is done: a Joss Paper whose draw this was reduces its
            // counter now (JossPaper.cs:131-132, both builds).
            DrawTail::JossPaperSettle => {
                crate::relic_effects::joss_paper::joss_paper_settle_after_draw(self);
                TailRun::Ran
            }
            // Scrape's discard follows its own draw's completion (Scrape.cs
            // OnPlay); it was the play that owned this draw, so it comes
            // before any later code parked on the same draw.
            DrawTail::ScrapeDiscard => {
                if pdr.then_scrape_discard.owed {
                    crate::card_effects::scrape_discard_drawn(
                        self,
                        &pdr.then_scrape_discard.cards(),
                    );
                }
                if pdr.then_scrape_discard.retain {
                    for uid in pdr.then_scrape_discard.cards() {
                        if !self.player.retain_this_turn.contains(&uid) {
                            self.player.retain_this_turn.push(uid);
                        }
                    }
                }
                TailRun::Ran
            }
            // Escape Plan's Skill test reads the card its draw returned
            // (`None` when the pick left nothing to draw).
            DrawTail::EscapePlanBlock => {
                if pdr.then_escape_plan_block == 0 {
                    return TailRun::NotOwed;
                }
                ran(crate::exec::card_body(
                    self,
                    BodySeg::EscapePlanBlock,
                    i32::from(pdr.then_escape_plan_block),
                    returned.map_or(0, |uid| i32::try_from(uid.0.get()).unwrap_or(0)),
                ))
            }
            // The rest of the drawing card's `OnPlay` (Big Bang's stars,
            // energy and Forge), awaited behind its draw. A tail behind an
            // exhaust loop (Stoke, Fiend Fire) waits for that exhaust's walk.
            DrawTail::CardTail => {
                if pdr.then_card_tail.follows_exhaust_walk() {
                    return TailRun::NotOwed;
                }
                self.run_draw_then(pdr.then_card_tail);
                TailRun::Ran
            }
            // Likewise a `DiscardAndDraw`'s Sly auto-plays follow its draw.
            DrawTail::PlaySly => {
                if !pdr.then_play_sly {
                    return TailRun::NotOwed;
                }
                let sly = crate::card_effects::take_sly_owed_after_draw(self);
                crate::card_effects::play_discarded_sly(self, &sly, None);
                ran(self.pending_choice.is_some())
            }
            // The rest of the exhaust walk whose Dark Embrace draw this was.
            DrawTail::ExhaustWalk => {
                let mut run = TailRun::NotOwed;
                if pdr.then_block_unpowered > 0 {
                    crate::card_effects::gain_block_player_unpowered(
                        self,
                        pdr.then_block_unpowered,
                    );
                    run = TailRun::Ran;
                }
                if let Some(ctx) = pdr.then_relic_after_card_exhausted {
                    let _ = crate::relic_effects::dispatch_after_card_exhausted(self, &ctx);
                    crate::hooks::after_card_exhausted_card_listeners(
                        self,
                        Some(ctx.card_id),
                        ctx.card_uid,
                    );
                    run = TailRun::Tripped;
                }
                run
            }
            // The exhausting card's own code after its exhaust loop (Fiend
            // Fire's attack, FiendFire.cs:36-41; Stoke's cards): C# awaits
            // every exhaust, the relic half above included, first (loadout
            // Ironclad 6200 v0.107.1: Fiend Fire killed before a parked
            // Forgotten Soul rolled). An owed exhaust may have suspended
            // another draw: everything after the card's `OnPlay` waits on it.
            DrawTail::CardTailAfterExhaust => {
                if !pdr.then_card_tail.follows_exhaust_walk() {
                    return TailRun::NotOwed;
                }
                self.run_draw_then(pdr.then_card_tail);
                TailRun::Tripped
            }
            DrawTail::ToastyMittensStrength => {
                if pdr.then_gain_strength <= 0 {
                    return TailRun::NotOwed;
                }
                ran(crate::exec::card_body(
                    self,
                    BodySeg::ToastyMittensStrength,
                    i32::from(pdr.then_gain_strength),
                    1,
                ))
            }
            // Pillage's loop re-enters at its `while` test; it stops the
            // resume only when its draw suspended again (Phase 3 slice 6).
            DrawTail::PillageLoop => {
                if !pdr.then_pillage_loop {
                    return TailRun::NotOwed;
                }
                ran(crate::exec::card_body(self, BodySeg::PillageLoop, 1, 0))
            }
            DrawTail::ThenDraw => {
                if pdr.then_draw <= 0 {
                    return TailRun::NotOwed;
                }
                let _ = crate::cards::draw_via_state(self, pdr.then_draw);
                TailRun::Tripped
            }
            DrawTail::BrightestFlameMaxHp => {
                if pdr.then_lose_max_hp_from_card <= 0 {
                    return TailRun::NotOwed;
                }
                ran(crate::exec::card_body(
                    self,
                    BodySeg::BrightestFlameMaxHp,
                    i32::from(pdr.then_lose_max_hp_from_card),
                    0,
                ))
            }
            DrawTail::PutBackFromHand => match pdr.then_put_back_from_hand {
                Some(card) => ran(crate::exec::card_body(
                    self,
                    BodySeg::PutBackFromHand,
                    BodySeg::card_operand(card),
                    0,
                )),
                None => TailRun::NotOwed,
            },
            DrawTail::AutoPlaySkillFromHand => {
                if !pdr.then_auto_play_skill_from_hand {
                    return TailRun::NotOwed;
                }
                ran(crate::exec::card_body(
                    self,
                    BodySeg::AutoPlaySkillFromHand,
                    0,
                    0,
                ))
            }
            DrawTail::DiscardFromHand => {
                match (pdr.then_discard_from_hand, pdr.then_discard_card) {
                    (1.., Some(card)) => ran(crate::exec::card_body(
                        self,
                        BodySeg::DiscardFromHand,
                        i32::from(pdr.then_discard_from_hand),
                        BodySeg::card_operand(card),
                    )),
                    _ => TailRun::NotOwed,
                }
            }
            // Thunderclap's later targets wait on the draw an earlier
            // target's Vulnerable started (Vicious), the select inside it
            // included. The segment stops the resume when a draw is
            // suspended again or a choice is open (Phase 3 slice 6).
            DrawTail::ThunderclapVulnerable => {
                if pdr.then_thunderclap_vulnerable == 0 {
                    return TailRun::NotOwed;
                }
                ran(crate::exec::card_body(
                    self,
                    BodySeg::ThunderclapVulnerable,
                    i32::from(pdr.then_thunderclap_vulnerable),
                    0,
                ))
            }
            // The suspended draw was the turn-start hand draw: run the
            // remaining setup steps (after-energy hooks, side-turn-start, …).
            DrawTail::TurnSetup => {
                if !pdr.resume_turn_setup {
                    return TailRun::NotOwed;
                }
                TailRun::Finished(crate::combat_loop::resume_player_turn_start(
                    self,
                    EndTurnResume::FinishSetup {
                        side_fired: pdr.turn_setup_side_fired,
                    },
                ))
            }
            DrawTail::SneckoCostRandomize => {
                if !self.pending_snecko_cost_randomize {
                    return TailRun::NotOwed;
                }
                self.pending_snecko_cost_randomize = false;
                self.snecko_randomize_hand_costs();
                TailRun::Ran
            }
        }
    }

    /// A resumed draw that took `own` suspended again: the cards it still owes
    /// now come after whatever the new suspension draws first (a nested
    /// draw's), so the waiting Scrape's cards move back by that much.
    fn defer_scrape_behind_resuspension(
        &self,
        scrape: &mut ScrapeDiscardOwed,
        own: &crate::cards::OwnDraw,
    ) {
        if let Some(again) = self.pending_draw_resume.as_ref() {
            if scrape.waiting() {
                scrape.defer_behind(again.remaining + again.outer_draw.remaining() - own.rest);
            }
        }
    }

    /// If the draw just driven suspended again (a fresh
    /// [`Self::pending_draw_resume`]), hand it the continuations `pdr` still
    /// owes (each row's [`Merge`]) and return `true`: they run once the new
    /// suspension resolves.
    pub(crate) fn carry_into_resuspended_draw(&mut self, pdr: &PendingDrawResume) -> bool {
        let Some(again) = self.pending_draw_resume.as_mut() else {
            return false;
        };
        for spec in &DRAW_TAILS {
            merge_tail(spec.tail, again, pdr);
        }
        true
    }
}

/// Merge `tail`'s fields of `old` into the fresh suspension `new` (the
/// row's [`Merge`]; `merge_rules_are_the_declared_ones` checks the two agree).
fn merge_tail(tail: DrawTail, new: &mut PendingDrawResume, old: &PendingDrawResume) {
    match tail {
        // The fresh suspension owns its own draw; no field.
        DrawTail::OwnDraw
        | DrawTail::JossPaperSettle
        | DrawTail::SneckoCostRandomize
        // Merged by `CardTail`.
        | DrawTail::CardTailAfterExhaust => {}
        DrawTail::AfterCardDrawnWalk => {
            if new.then_after_drawn.is_none() {
                new.then_after_drawn = old.then_after_drawn;
            }
        }
        DrawTail::OuterDraw => {
            new.outer_draw = new
                .outer_draw
                .plus(old.outer_draw.remaining(), old.outer_draw.from_hand_draw());
        }
        DrawTail::ScrapeDiscard => {
            if old.then_scrape_discard.waiting() {
                if !new.then_scrape_discard.waiting() {
                    new.then_scrape_discard.skip = old.then_scrape_discard.skip;
                    new.then_scrape_discard.take = old.then_scrape_discard.take;
                }
                let cards = old.then_scrape_discard.cards();
                new.then_scrape_discard.push_cards(&cards);
                new.then_scrape_discard.owed |= old.then_scrape_discard.owed;
                new.then_scrape_discard.retain |= old.then_scrape_discard.retain;
            }
        }
        DrawTail::EscapePlanBlock => {
            new.then_escape_plan_block = new
                .then_escape_plan_block
                .saturating_add(old.then_escape_plan_block);
        }
        // The card that owns the tail awaits this whole draw, nested draws
        // included; a nested draw carries no card tail of its own here.
        DrawTail::CardTail => {
            if new.then_card_tail == DrawThen::None {
                new.then_card_tail = old.then_card_tail;
            }
        }
        DrawTail::PlaySly => new.then_play_sly |= old.then_play_sly,
        // The exhaust-walk tail is not merged: a re-suspension carries it
        // only when the draw that re-suspended is the one that still owes it.
        DrawTail::ExhaustWalk => {
            if new.then_relic_after_card_exhausted.is_none() {
                new.then_relic_after_card_exhausted = old.then_relic_after_card_exhausted;
                new.then_block_unpowered += old.then_block_unpowered;
            }
        }
        DrawTail::ToastyMittensStrength => {
            new.then_gain_strength = new.then_gain_strength.saturating_add(old.then_gain_strength);
        }
        DrawTail::PillageLoop => new.then_pillage_loop |= old.then_pillage_loop,
        DrawTail::ThenDraw => new.then_draw += old.then_draw,
        DrawTail::BrightestFlameMaxHp => {
            new.then_lose_max_hp_from_card = new
                .then_lose_max_hp_from_card
                .saturating_add(old.then_lose_max_hp_from_card);
        }
        DrawTail::PutBackFromHand => {
            new.then_put_back_from_hand = new.then_put_back_from_hand.or(old.then_put_back_from_hand);
        }
        DrawTail::AutoPlaySkillFromHand => {
            new.then_auto_play_skill_from_hand |= old.then_auto_play_skill_from_hand;
        }
        DrawTail::DiscardFromHand => {
            if old.then_discard_from_hand > new.then_discard_from_hand {
                new.then_discard_card = old.then_discard_card;
            }
            new.then_discard_from_hand = new.then_discard_from_hand.max(old.then_discard_from_hand);
        }
        DrawTail::ThunderclapVulnerable => {
            new.then_thunderclap_vulnerable |= old.then_thunderclap_vulnerable;
        }
        DrawTail::TurnSetup => {
            new.resume_turn_setup |= old.resume_turn_setup;
            new.turn_setup_side_fired |= old.turn_setup_side_fired;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::{CardId, CardType};
    use crate::{
        CombatPhase, Creature, CreatureUid, ExecDrive, IntentHistory, MonsterId, MonsterKind,
        Power, PowerKind, PowerUid,
    };
    use smallvec::SmallVec;
    use std::num::NonZeroU32;

    fn rows_of(tail: DrawTail) -> Vec<&'static TailSpec> {
        DRAW_TAILS.iter().filter(|s| s.tail == tail).collect()
    }

    #[test]
    fn the_resume_order_is_fixed() {
        use DrawTail as T;
        let order: Vec<DrawTail> = DRAW_TAILS.iter().map(|s| s.tail).collect();
        assert_eq!(
            order,
            [
                T::OwnDraw,
                T::AfterCardDrawnWalk,
                T::OuterDraw,
                T::JossPaperSettle,
                T::ScrapeDiscard,
                T::EscapePlanBlock,
                T::CardTail,
                T::PlaySly,
                T::ExhaustWalk,
                T::CardTailAfterExhaust,
                T::ToastyMittensStrength,
                T::PillageLoop,
                T::ThenDraw,
                T::BrightestFlameMaxHp,
                T::PutBackFromHand,
                T::AutoPlaySkillFromHand,
                T::DiscardFromHand,
                T::ThunderclapVulnerable,
                T::TurnSetup,
                T::SneckoCostRandomize,
            ]
        );
        for t in order {
            assert_eq!(rows_of(t).len(), 1, "{t:?} has one row");
        }
    }

    /// Every field has exactly one owning row; a `SameAs` row reads only its
    /// owner's fields.
    #[test]
    fn every_field_is_registered_once() {
        for f in TailField::ALL {
            let owners: Vec<DrawTail> = DRAW_TAILS
                .iter()
                .filter(|s| !matches!(s.merge, Merge::SameAs(_)) && s.fields.contains(&f))
                .map(|s| s.tail)
                .collect();
            assert_eq!(owners.len(), 1, "{f:?} owned by {owners:?}");
        }
        for s in &DRAW_TAILS {
            if let Merge::SameAs(owner) = s.merge {
                let o = rows_of(owner)[0];
                assert!(!matches!(o.merge, Merge::SameAs(_)));
                assert!(
                    s.fields.iter().all(|f| o.fields.contains(f)),
                    "{:?}",
                    s.tail
                );
            }
            assert_eq!(
                s.fields.is_empty(),
                s.merge == Merge::NoField,
                "{:?}",
                s.tail
            );
        }
        let mut all = TailField::ALL.to_vec();
        all.dedup();
        assert_eq!(all.len(), TailField::ALL.len());
    }

    /// Each card-body segment runs at exactly one stage of the resume.
    #[test]
    fn every_body_segment_has_one_stage() {
        for seg in BodySeg::ALL {
            let n = DRAW_TAILS.iter().filter(|s| s.seg == Some(seg)).count();
            assert_eq!(n, 1, "{seg:?}");
        }
    }

    /// The structure the stop policies rely on.
    #[test]
    fn the_stop_policies_are_where_the_resume_needs_them() {
        // The draw itself is first and always a hand-over point.
        assert_eq!(DRAW_TAILS[0].tail, DrawTail::OwnDraw);
        assert_eq!(DRAW_TAILS[0].stop, Stop::HandOver);
        assert_eq!(DRAW_TAILS[0].merge, Merge::Own);
        assert_eq!(
            DRAW_TAILS.iter().filter(|s| s.merge == Merge::Own).count(),
            1
        );
        // One finishing stage, the turn setup; after it only field-less ones.
        let fin: Vec<usize> = (0..DRAW_TAILS.len())
            .filter(|&i| DRAW_TAILS[i].stop == Stop::Finish)
            .collect();
        assert_eq!(fin.len(), 1);
        assert_eq!(DRAW_TAILS[fin[0]].tail, DrawTail::TurnSetup);
        assert!(DRAW_TAILS[fin[0] + 1..].iter().all(|s| s.fields.is_empty()));
        // A field that runs and is kept is carried again by a later
        // hand-over: exactly `CARRIED_AGAIN` (module docs).
        let hands_over = |s: &TailSpec| matches!(s.stop, Stop::HandOver | Stop::HandOverOnStop);
        let again: Vec<DrawTail> = (0..DRAW_TAILS.len())
            .filter(|&i| {
                let s = &DRAW_TAILS[i];
                s.clear == Clear::Never
                    && !s.fields.is_empty()
                    && !matches!(s.merge, Merge::Own)
                    && DRAW_TAILS[i + 1..].iter().any(hands_over)
            })
            .map(|i| DRAW_TAILS[i].tail)
            .collect();
        assert_eq!(again, CARRIED_AGAIN);
        // A stage's own hand-over clears its field first, unless it is the
        // draw itself (whose fields are never merged).
        for s in DRAW_TAILS.iter().filter(|s| hands_over(s)) {
            assert!(
                s.clear != Clear::Never || s.merge == Merge::Own,
                "{:?}",
                s.tail
            );
        }
    }

    fn uid(n: i64) -> CardUid {
        CardUid::new(u32::try_from(n).expect("u32")).expect("nz")
    }

    fn ctx(n: i64) -> crate::relic_effects::CardEventCtx {
        crate::relic_effects::CardEventCtx {
            card_id: CardId::StrikeIronclad,
            card_uid: None,
            target: None,
            card_tags: crate::cards::CardTags::default(),
            energy_spent: i32::try_from(n).expect("i32"),
        }
    }

    const TAILS: [DrawThen; 3] = [DrawThen::None, DrawThen::BattleTrance, DrawThen::Glowwater];

    /// Set scalar view `v` of field `f` (`0` = nothing owed).
    fn put(f: TailField, p: &mut PendingDrawResume, v: i64) {
        use TailField as F;
        let b = v != 0;
        match f {
            F::Remaining => p.remaining = i32::try_from(v).expect("i32"),
            F::FromHandDraw => p.from_hand_draw = b,
            F::PostShuffleTake => p.post_shuffle_take = b,
            F::LastDrawn => p.last_drawn = b.then(|| uid(v)),
            F::ResumeTurnSetup => p.resume_turn_setup = b,
            F::TurnSetupSideFired => p.turn_setup_side_fired = b,
            F::ThenPutBackFromHand => {
                p.then_put_back_from_hand =
                    b.then(|| CardId::all()[usize::try_from(v).expect("u")]);
            }
            F::ThenAutoPlaySkillFromHand => p.then_auto_play_skill_from_hand = b,
            F::ThenDiscardFromHand => p.then_discard_from_hand = u8::try_from(v).expect("u8"),
            F::ThenDiscardCard => {
                p.then_discard_card = b.then(|| CardId::all()[usize::try_from(v).expect("u")]);
            }
            F::ThenDraw => p.then_draw = i32::try_from(v).expect("i32"),
            F::OuterDraw => {
                p.outer_draw = OuterDraw::default().plus(i32::try_from(v).expect("i32"), false);
            }
            F::ThenPillageLoop => p.then_pillage_loop = b,
            F::ThenLoseMaxHpFromCard => {
                p.then_lose_max_hp_from_card = i16::try_from(v).expect("i16");
            }
            F::ThenEscapePlanBlock => p.then_escape_plan_block = u8::try_from(v).expect("u8"),
            F::ThenBlockUnpowered => p.then_block_unpowered = i32::try_from(v).expect("i32"),
            F::ThenRelicAfterCardExhausted => p.then_relic_after_card_exhausted = b.then(|| ctx(v)),
            F::ThenGainStrength => p.then_gain_strength = i16::try_from(v).expect("i16"),
            F::ThenScrapeDiscard => {
                p.then_scrape_discard = ScrapeDiscardOwed::default();
                if b {
                    p.then_scrape_discard.owed = true;
                    p.then_scrape_discard.push_cards(&[uid(v)]);
                }
            }
            F::ThenPlaySly => p.then_play_sly = b,
            F::ThenAfterDrawn => p.then_after_drawn = b.then(|| uid(v)),
            F::ThenThunderclapVulnerable => {
                p.then_thunderclap_vulnerable = u16::try_from(v).expect("u16");
            }
            F::ThenCardTail => p.then_card_tail = TAILS[usize::try_from(v).expect("u")],
        }
    }

    /// The scalar view [`put`] sets.
    fn get(f: TailField, p: &PendingDrawResume) -> i64 {
        use TailField as F;
        let card = |c: Option<CardId>| {
            c.map_or(0, |c| {
                i64::try_from(CardId::all().iter().position(|&x| x == c).expect("card"))
                    .expect("i64")
            })
        };
        let uidv = |u: Option<CardUid>| u.map_or(0, |u| i64::from(u.0.get()));
        match f {
            F::Remaining => i64::from(p.remaining),
            F::FromHandDraw => i64::from(p.from_hand_draw),
            F::PostShuffleTake => i64::from(p.post_shuffle_take),
            F::LastDrawn => uidv(p.last_drawn),
            F::ResumeTurnSetup => i64::from(p.resume_turn_setup),
            F::TurnSetupSideFired => i64::from(p.turn_setup_side_fired),
            F::ThenPutBackFromHand => card(p.then_put_back_from_hand),
            F::ThenAutoPlaySkillFromHand => i64::from(p.then_auto_play_skill_from_hand),
            F::ThenDiscardFromHand => i64::from(p.then_discard_from_hand),
            F::ThenDiscardCard => card(p.then_discard_card),
            F::ThenDraw => i64::from(p.then_draw),
            F::OuterDraw => i64::from(p.outer_draw.remaining()),
            F::ThenPillageLoop => i64::from(p.then_pillage_loop),
            F::ThenLoseMaxHpFromCard => i64::from(p.then_lose_max_hp_from_card),
            F::ThenEscapePlanBlock => i64::from(p.then_escape_plan_block),
            F::ThenBlockUnpowered => i64::from(p.then_block_unpowered),
            F::ThenRelicAfterCardExhausted => p
                .then_relic_after_card_exhausted
                .map_or(0, |c| i64::from(c.energy_spent)),
            F::ThenGainStrength => i64::from(p.then_gain_strength),
            F::ThenScrapeDiscard => uidv(p.then_scrape_discard.cards().first().copied()),
            F::ThenPlaySly => i64::from(p.then_play_sly),
            F::ThenAfterDrawn => uidv(p.then_after_drawn),
            F::ThenThunderclapVulnerable => i64::from(p.then_thunderclap_vulnerable),
            F::ThenCardTail => i64::try_from(
                TAILS
                    .iter()
                    .position(|&t| t == p.then_card_tail)
                    .expect("tail"),
            )
            .expect("i64"),
        }
    }

    /// `set_fields` and `TailField::clear` agree with the field each name.
    #[test]
    fn set_fields_names_each_field() {
        for (i, f) in TailField::ALL.into_iter().enumerate() {
            let mut p = PendingDrawResume::default();
            put(f, &mut p, 1);
            let set = set_fields(&p);
            for (j, s) in set.into_iter().enumerate() {
                assert_eq!(s, i == j, "{f:?} vs {:?}", TailField::ALL[j]);
            }
            f.clear(&mut p);
            assert_eq!(p, PendingDrawResume::default(), "{f:?}");
        }
    }

    fn is_bool(f: TailField) -> bool {
        use TailField as F;
        matches!(
            f,
            F::FromHandDraw
                | F::PostShuffleTake
                | F::ResumeTurnSetup
                | F::TurnSetupSideFired
                | F::ThenAutoPlaySkillFromHand
                | F::ThenPillageLoop
                | F::ThenPlaySly
        )
    }

    /// Carry `old` into a fresh suspension `new`.
    fn carried(new: PendingDrawResume, old: &PendingDrawResume) -> PendingDrawResume {
        let mut st = CombatState {
            pending_draw_resume: Some(new),
            ..CombatState::default()
        };
        assert!(st.carry_into_resuspended_draw(old));
        st.pending_draw_resume.expect("kept")
    }

    /// The merge each row declares is the one `carry_into_resuspended_draw`
    /// does, and a row's merge touches only its own fields.
    #[test]
    fn merge_rules_are_the_declared_ones() {
        let mut st = CombatState::default();
        assert!(!st.carry_into_resuspended_draw(&PendingDrawResume::default()));
        for s in &DRAW_TAILS {
            for &f in s.fields {
                let max = match f {
                    TailField::ThenEscapePlanBlock => i64::from(u8::MAX),
                    TailField::ThenLoseMaxHpFromCard | TailField::ThenGainStrength => {
                        i64::from(i16::MAX)
                    }
                    _ => 2,
                };
                for (n, o) in [(0, 0), (0, 1), (1, 0), (1, 2), (2, 1), (2, 2), (max, max)] {
                    let (n, o) = if f == TailField::ThenCardTail || max == 2 {
                        (n.min(2), o.min(2))
                    } else {
                        (n, o)
                    };
                    let mut new = PendingDrawResume::default();
                    let mut old = PendingDrawResume::default();
                    put(f, &mut new, n);
                    put(f, &mut old, o);
                    let got = carried(new, &old);
                    // Only this field may change.
                    let mut rest = got;
                    f.clear(&mut rest);
                    if s.tail == DrawTail::DiscardFromHand {
                        TailField::ThenDiscardFromHand.clear(&mut rest);
                        TailField::ThenDiscardCard.clear(&mut rest);
                    }
                    if s.tail == DrawTail::ExhaustWalk {
                        TailField::ThenBlockUnpowered.clear(&mut rest);
                        TailField::ThenRelicAfterCardExhausted.clear(&mut rest);
                    }
                    assert_eq!(rest, PendingDrawResume::default(), "{f:?} {n} {o}");
                    let g = get(f, &got);
                    let merge = match s.merge {
                        Merge::SameAs(owner) => rows_of(owner)[0].merge,
                        m => m,
                    };
                    let want = match merge {
                        Merge::Own | Merge::NoField | Merge::SameAs(_) => n,
                        Merge::Or => n | o,
                        Merge::FirstWins => {
                            if n != 0 {
                                n
                            } else {
                                o
                            }
                        }
                        Merge::Sum => n + o,
                        Merge::SaturatingSum => (n + o).min(max),
                        Merge::OuterPlus => (n + o).min(0x7f),
                        // A lone count or card: no card / count to go with it.
                        Merge::LargerWithCard => match f {
                            TailField::ThenDiscardFromHand => n.max(o),
                            _ => n,
                        },
                        // Old walk only when none is owed; a lone block adds.
                        Merge::IfNoWalkOwed => match f {
                            TailField::ThenBlockUnpowered => n + o,
                            _ => {
                                if n != 0 {
                                    n
                                } else {
                                    o
                                }
                            }
                        },
                        // Appends the old cards behind the new ones.
                        Merge::ScrapeWindow => {
                            if n != 0 {
                                n
                            } else {
                                o
                            }
                        }
                    };
                    let want = if is_bool(f) {
                        i64::from(want != 0)
                    } else {
                        want
                    };
                    assert_eq!(g, want, "{merge:?} {f:?} new {n} old {o}");
                }
            }
        }
        // The two-field rules.
        let disc = |count: u8, card: Option<CardId>| PendingDrawResume {
            then_discard_from_hand: count,
            then_discard_card: card,
            ..PendingDrawResume::default()
        };
        let (a, b) = (Some(CardId::Prepared), Some(CardId::Acrobatics));
        assert_eq!(carried(disc(1, a), &disc(2, b)), disc(2, b));
        assert_eq!(carried(disc(2, a), &disc(1, b)), disc(2, a));
        assert_eq!(carried(disc(1, a), &disc(1, b)), disc(1, a));
        let walk = |block: i32, relic: Option<i64>| PendingDrawResume {
            then_block_unpowered: block,
            then_relic_after_card_exhausted: relic.map(ctx),
            ..PendingDrawResume::default()
        };
        assert_eq!(
            carried(walk(1, Some(1)), &walk(2, Some(2))),
            walk(1, Some(1))
        );
        assert_eq!(carried(walk(1, None), &walk(2, Some(2))), walk(3, Some(2)));
        let scrape = |owed: bool, retain: bool, skip: u8, take: u8, cards: &[i64]| {
            let mut s = ScrapeDiscardOwed {
                owed,
                retain,
                skip,
                take,
                ..ScrapeDiscardOwed::default()
            };
            s.push_cards(&cards.iter().map(|&n| uid(n)).collect::<Vec<_>>());
            PendingDrawResume {
                then_scrape_discard: s,
                ..PendingDrawResume::default()
            }
        };
        // Old waits, new does not: old window, cards appended.
        assert_eq!(
            carried(
                scrape(false, false, 0, 0, &[]),
                &scrape(true, false, 1, 2, &[5])
            ),
            scrape(true, false, 1, 2, &[5])
        );
        // Both wait: new window kept, old cards behind the new.
        assert_eq!(
            carried(
                scrape(false, true, 3, 1, &[7]),
                &scrape(true, false, 1, 2, &[5])
            ),
            scrape(true, true, 3, 1, &[7, 5])
        );
        // Old waits on nothing: nothing carried.
        assert_eq!(
            carried(
                scrape(true, false, 3, 1, &[7]),
                &scrape(false, false, 1, 2, &[5])
            ),
            scrape(true, false, 3, 1, &[7])
        );
    }

    // ------------------------------------------------------------------
    // Differential check against the slice-6 hand-written resume.
    // ------------------------------------------------------------------

    /// xorshift64*.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        fn below(&mut self, n: u64) -> i64 {
            i64::try_from(self.next() % n).expect("i64")
        }
        fn one_in(&mut self, n: u64) -> bool {
            self.next().is_multiple_of(n)
        }
    }

    fn new_card(st: &mut CombatState, skill: bool) -> CardUid {
        let raw = u32::try_from(st.cards.len() + 1).expect("u32");
        let uid = CardUid::new(raw).expect("nz");
        st.cards.push(crate::cards::Card {
            uid,
            card_id: if skill {
                CardId::DefendIronclad
            } else {
                CardId::StrikeIronclad
            },
            card_type: if skill {
                CardType::Skill
            } else {
                CardType::Attack
            },
            ..crate::cards::Card::pod_defaults()
        });
        uid
    }

    /// A live combat: one 500-HP enemy (id 1), the player, cards in hand,
    /// draw and discard piles, and maybe Stratagem so a draw that empties
    /// the pile reshuffles into a pick (a re-suspension).
    fn scenario(rng: &mut Rng) -> CombatState {
        crate::relic_effects::ensure_installed();
        let mut st = CombatState::default();
        let id = NonZeroU32::new(1).expect("nz");
        st.creatures.push(Creature {
            id,
            current_hp: 500,
            max_hp: 500,
            block: 0,
            powers: SmallVec::new(),
            species: Some(MonsterKind::Nibbit),
            intent: None,
            intent_history: IntentHistory::default(),
            monster_id: MonsterId("Nibbit"),
            ai: None,
        });
        st.enemy_uids.push(CreatureUid(id));
        st.player.current_hp = 80;
        st.player.max_hp = 80;
        st.player.energy = 3;
        st.player.max_energy = 3;
        let _ = st.init_player_creature();
        st.phase = CombatPhase::PlayerPlayPhase;
        for _ in 0..rng.below(4) {
            let skill = rng.one_in(2);
            let u = new_card(&mut st, skill);
            st.player.hand.push(u);
        }
        for _ in 0..rng.below(4) {
            let skill = rng.one_in(2);
            let u = new_card(&mut st, skill);
            st.player.draw.push(u);
        }
        for _ in 0..rng.below(4) {
            let skill = rng.one_in(2);
            let u = new_card(&mut st, skill);
            st.player.discard.push(u);
        }
        if !rng.one_in(4) {
            let pid = NonZeroU32::new(50).expect("nz");
            st.powers.push(Power::new(pid, PowerKind::Stratagem, 1));
            st.player.powers.push(PowerUid(pid));
        }
        st.pending_snecko_cost_randomize = rng.one_in(6);
        st
    }

    fn random_pdr(rng: &mut Rng, st: &CombatState) -> PendingDrawResume {
        let mut p = PendingDrawResume {
            remaining: i32::try_from(rng.below(3)).expect("i32"),
            from_hand_draw: rng.one_in(2),
            post_shuffle_take: rng.one_in(3),
            ..PendingDrawResume::default()
        };
        let some = |rng: &mut Rng| rng.one_in(3);
        if some(rng) {
            p.then_draw = i32::try_from(1 + rng.below(2)).expect("i32");
        }
        if some(rng) {
            p.outer_draw = OuterDraw::default()
                .plus(i32::try_from(1 + rng.below(2)).expect("i32"), rng.one_in(2));
        }
        if some(rng) {
            p.then_escape_plan_block = 5;
        }
        if some(rng) {
            p.then_lose_max_hp_from_card = 2;
        }
        if some(rng) {
            p.then_gain_strength = 1;
        }
        if some(rng) {
            p.then_put_back_from_hand = Some(CardId::Glimmer);
        }
        if some(rng) {
            p.then_auto_play_skill_from_hand = true;
        }
        if some(rng) {
            p.then_discard_from_hand = 1;
            p.then_discard_card = Some(CardId::Prepared);
        }
        if some(rng) {
            p.then_thunderclap_vulnerable = 1;
        }
        if some(rng) {
            p.then_pillage_loop = true;
        }
        if some(rng) {
            p.then_block_unpowered = 3;
        }
        if some(rng) {
            p.then_relic_after_card_exhausted = Some(ctx(0));
        }
        if some(rng) {
            p.then_play_sly = true;
        }
        if some(rng) {
            p.then_card_tail = TAILS[usize::try_from(1 + rng.below(2)).expect("u")];
        }
        if some(rng) {
            p.then_scrape_discard.owed = rng.one_in(2);
            p.then_scrape_discard.retain = !p.then_scrape_discard.owed || rng.one_in(2);
            p.then_scrape_discard.take = u8::try_from(rng.below(3)).expect("u8");
            if let Some(&u) = st.player.hand.first() {
                p.then_scrape_discard.push_cards(&[u]);
            }
        }
        if rng.one_in(4) {
            p.last_drawn = st.player.hand.last().copied();
        }
        if rng.one_in(8) {
            p.resume_turn_setup = true;
            p.turn_setup_side_fired = rng.one_in(2);
        }
        p
    }

    /// The table-driven resume reaches the same state and result as the
    /// slice-6 code on random combinations of owed tails (co-occurring tails
    /// included, which no soak reaches), under both drives.
    #[test]
    fn the_table_resume_matches_the_slice6_resume() {
        let mut rng = Rng(0x5eed_0007_d7a1_1abe);
        let mut stops = [0u32; 4];
        for case in 0..20_000 {
            let st = scenario(&mut rng);
            let pdr = random_pdr(&mut rng, &st);
            for drive in [ExecDrive::Frames, ExecDrive::Inline] {
                let mut old = st.clone();
                crate::exec::fuzz::set_drive(&mut old, drive);
                let mut new = old.clone();
                let r_old = old.legacy_resume_suspended_draw(pdr);
                let r_new = new.resume_suspended_draw(pdr);
                assert_eq!(r_new, r_old, "case {case} {drive:?} {pdr:?}");
                assert!(new == old, "case {case} {drive:?} {pdr:?}");
                assert!(new.exec.is_idle());
                let i = usize::from(r_new.is_some())
                    + 2 * usize::from(new.pending_draw_resume.is_some());
                stops[i] += 1;
            }
        }
        // The cases reach every outcome: ran through, stopped on a select,
        // and handed over to a fresh suspension.
        eprintln!("outcomes (ran, stopped, -, handed over): {stops:?}");
        assert!(stops[0] > 50 && stops[1] > 50 && stops[3] > 50, "{stops:?}");
    }

    impl CombatState {
        // The slice-6 resume, verbatim (the differential oracle).
        fn legacy_resume_suspended_draw(&mut self, pdr: PendingDrawResume) -> Option<StepResult> {
            self.last_drawn_card = pdr.last_drawn;
            let mut scrape = pdr.then_scrape_discard;
            // Resumed right after the reshuffle's select: C# takes
            // `drawPile.FirstOrDefault()` with no second `ShuffleIfNecessary`, and
            // an empty pile ends the draw (CardPileCmd.cs:857-866).
            let remaining = if pdr.post_shuffle_take && self.player.draw.is_empty() {
                scrape.drop_upcoming(pdr.remaining);
                0
            } else {
                pdr.remaining
            };
            let mut own = crate::cards::OwnDraw::default();
            let _ = self.draw_suspending_collecting(remaining, pdr.from_hand_draw, Some(&mut own));
            // The card the resumed draw returned, for an Escape Plan waiting on it
            // (a later outer draw or tail may draw more before its test runs).
            let mut returned = self.last_drawn_card;
            // The cards the waiting Scrape's draw returned: this draw's own cards,
            // not a nested draw's (Iteration on a drawn Status, Defect v0.107.1
            // 5679), nor the Stratagem pick.
            scrape.take_from(&own.cards);
            self.defer_scrape_behind_resuspension(&mut scrape, &own);
            let pdr = PendingDrawResume {
                then_scrape_discard: scrape,
                ..pdr
            };
            if self.legacy_carry(&pdr) {
                return Some(StepResult::PendingChoice);
            }
            // The listener's draw is done: the rest of the drawn card's
            // `AfterCardDrawn` walk runs before the outer draw goes on. Its own
            // later draw may suspend again; the rest waits behind that one.
            // The awaiting draw returns the walked card (cs_repro track F1/F3,
            // applied to this reference as to the table).
            let pdr = if let Some(uid) = pdr.then_after_drawn {
                self.resume_after_card_drawn_walk(uid);
                self.last_drawn_card = Some(uid);
                returned = Some(uid);
                let rest = PendingDrawResume {
                    then_after_drawn: None,
                    ..pdr
                };
                if self.legacy_carry(&rest) {
                    return Some(StepResult::PendingChoice);
                }
                rest
            } else {
                pdr
            };
            // The rider's draw is done: the outer draw it interrupted goes on.
            let pdr = if pdr.outer_draw.remaining() > 0 {
                let mut own = crate::cards::OwnDraw::default();
                let before = self.last_drawn_card;
                let _ = self.draw_suspending_collecting(
                    pdr.outer_draw.remaining(),
                    pdr.outer_draw.from_hand_draw(),
                    Some(&mut own),
                );
                if own.cards.is_empty() {
                    self.last_drawn_card = before;
                } else {
                    returned = self.last_drawn_card;
                }
                let mut scrape = pdr.then_scrape_discard;
                scrape.take_from(&own.cards);
                self.defer_scrape_behind_resuspension(&mut scrape, &own);
                let rest = PendingDrawResume {
                    outer_draw: OuterDraw::default(),
                    then_scrape_discard: scrape,
                    ..pdr
                };
                if self.legacy_carry(&rest) {
                    return Some(StepResult::PendingChoice);
                }
                rest
            } else {
                pdr
            };
            // The draw is done: a Joss Paper whose draw this was reduces its
            // counter now (JossPaper.cs:131-132, both builds).
            crate::relic_effects::joss_paper::joss_paper_settle_after_draw(self);
            // Scrape's discard follows its own draw's completion (Scrape.cs
            // OnPlay); it was the play that owned this draw, so it comes before
            // any later code parked on the same draw.
            if pdr.then_scrape_discard.owed {
                crate::card_effects::scrape_discard_drawn(self, &pdr.then_scrape_discard.cards());
            }
            if pdr.then_scrape_discard.retain {
                for uid in pdr.then_scrape_discard.cards() {
                    if !self.player.retain_this_turn.contains(&uid) {
                        self.player.retain_this_turn.push(uid);
                    }
                }
            }
            // Discharged: a later step that re-suspends must not carry it on.
            let pdr = PendingDrawResume {
                then_scrape_discard: ScrapeDiscardOwed::default(),
                ..pdr
            };
            // Likewise Escape Plan's Skill test reads the card its draw returned
            // (`None` when the pick left nothing to draw).
            if pdr.then_escape_plan_block > 0 {
                crate::exec::card_body(
                    self,
                    crate::exec::BodySeg::EscapePlanBlock,
                    i32::from(pdr.then_escape_plan_block),
                    returned.map_or(0, |uid| i32::try_from(uid.0.get()).unwrap_or(0)),
                );
            }
            // The rest of the drawing card's `OnPlay` (Big Bang's stars, energy
            // and Forge), awaited behind its draw. A tail behind an exhaust loop
            // (Stoke, Fiend Fire) waits for that exhaust's walk below instead.
            let pdr = if pdr.then_card_tail.follows_exhaust_walk() {
                pdr
            } else {
                self.run_draw_then(pdr.then_card_tail);
                // Ran: a later step that re-suspends must not carry it on.
                PendingDrawResume {
                    then_card_tail: DrawThen::None,
                    ..pdr
                }
            };
            // Likewise a `DiscardAndDraw`'s Sly auto-plays follow its draw.
            if pdr.then_play_sly {
                let sly = crate::card_effects::take_sly_owed_after_draw(self);
                crate::card_effects::play_discarded_sly(self, &sly, None);
                if self.pending_choice.is_some() {
                    return Some(StepResult::PendingChoice);
                }
            }
            // The suspended draw is complete: run the awaited code that followed
            // it in C#. A step whose own draw suspends hands the later steps on.
            // First the rest of the exhaust walk whose Dark Embrace draw this was.
            if pdr.then_block_unpowered > 0 {
                crate::card_effects::gain_block_player_unpowered(self, pdr.then_block_unpowered);
            }
            if let Some(ctx) = pdr.then_relic_after_card_exhausted {
                let _ = crate::relic_effects::dispatch_after_card_exhausted(self, &ctx);
                crate::hooks::after_card_exhausted_card_listeners(
                    self,
                    Some(ctx.card_id),
                    ctx.card_uid,
                );
                let rest = PendingDrawResume {
                    then_block_unpowered: 0,
                    then_relic_after_card_exhausted: None,
                    ..pdr
                };
                if self.legacy_carry(&rest) {
                    return Some(StepResult::PendingChoice);
                }
            }
            // Ran: a later step that re-suspends (Burning Pact's own draw) must
            // not carry the walk's tail on, or it runs twice.
            let pdr = PendingDrawResume {
                then_block_unpowered: 0,
                then_relic_after_card_exhausted: None,
                ..pdr
            };
            // The exhausting card's own code after its exhaust loop (Fiend Fire's
            // attack, FiendFire.cs:36-41; Stoke's cards): C# awaits every exhaust,
            // the relic half above included, first (loadout Ironclad 6200
            // v0.107.1: Fiend Fire killed before a parked Forgotten Soul rolled).
            let pdr = if pdr.then_card_tail.follows_exhaust_walk() {
                self.run_draw_then(pdr.then_card_tail);
                // Ran: a later step that re-suspends must not carry it on.
                let rest = PendingDrawResume {
                    then_card_tail: DrawThen::None,
                    ..pdr
                };
                // An owed exhaust suspended another draw and the tail parked on
                // it again: everything after the card's `OnPlay` waits for it.
                if self.legacy_carry(&rest) {
                    return Some(StepResult::PendingChoice);
                }
                rest
            } else {
                pdr
            };
            if pdr.then_gain_strength > 0 {
                crate::exec::card_body(
                    self,
                    crate::exec::BodySeg::ToastyMittensStrength,
                    i32::from(pdr.then_gain_strength),
                    1,
                );
            }
            // Pillage's loop re-enters at its `while` test; it stops the resume
            // only when its draw suspended again, exactly when the hand-over
            // below finds a fresh suspension (Phase 3 slice 6).
            if pdr.then_pillage_loop
                && crate::exec::card_body(self, crate::exec::BodySeg::PillageLoop, 1, 0)
            {
                let rest = PendingDrawResume {
                    then_pillage_loop: false,
                    ..pdr
                };
                let _ = self.legacy_carry(&rest);
                return Some(StepResult::PendingChoice);
            }
            if pdr.then_draw > 0 {
                let _ = crate::cards::draw_via_state(self, pdr.then_draw);
                let rest = PendingDrawResume {
                    then_pillage_loop: false,
                    then_draw: 0,
                    ..pdr
                };
                if self.legacy_carry(&rest) {
                    return Some(StepResult::PendingChoice);
                }
            }
            if pdr.then_lose_max_hp_from_card > 0 {
                crate::exec::card_body(
                    self,
                    crate::exec::BodySeg::BrightestFlameMaxHp,
                    i32::from(pdr.then_lose_max_hp_from_card),
                    0,
                );
            }
            if let Some(card) = pdr.then_put_back_from_hand {
                if crate::exec::card_body(
                    self,
                    crate::exec::BodySeg::PutBackFromHand,
                    crate::exec::BodySeg::card_operand(card),
                    0,
                ) {
                    return Some(StepResult::PendingChoice);
                }
            }
            if pdr.then_auto_play_skill_from_hand
                && crate::exec::card_body(self, crate::exec::BodySeg::AutoPlaySkillFromHand, 0, 0)
            {
                return Some(StepResult::PendingChoice);
            }
            if let (1.., Some(card)) = (pdr.then_discard_from_hand, pdr.then_discard_card) {
                if crate::exec::card_body(
                    self,
                    crate::exec::BodySeg::DiscardFromHand,
                    i32::from(pdr.then_discard_from_hand),
                    crate::exec::BodySeg::card_operand(card),
                ) {
                    return Some(StepResult::PendingChoice);
                }
            }
            // Thunderclap's later targets wait on the draw an earlier target's
            // Vulnerable started (Vicious), the select inside it included.
            // The segment stops the resume when a draw is suspended again or a
            // choice is open; only then does the hand-over below have anything
            // to find (Phase 3 slice 6).
            if pdr.then_thunderclap_vulnerable != 0
                && crate::exec::card_body(
                    self,
                    crate::exec::BodySeg::ThunderclapVulnerable,
                    i32::from(pdr.then_thunderclap_vulnerable),
                    0,
                )
            {
                // Everything above has run; only the turn setup is still owed.
                let rest = PendingDrawResume {
                    resume_turn_setup: pdr.resume_turn_setup,
                    turn_setup_side_fired: pdr.turn_setup_side_fired,
                    ..PendingDrawResume::default()
                };
                let _ = self.legacy_carry(&rest);
                return Some(StepResult::PendingChoice);
            }
            if pdr.resume_turn_setup {
                // The suspended draw was the turn-start hand draw: run the
                // remaining setup steps (after-energy hooks, side-turn-start, …).
                return Some(crate::combat_loop::resume_player_turn_start(
                    self,
                    EndTurnResume::FinishSetup {
                        side_fired: pdr.turn_setup_side_fired,
                    },
                ));
            }
            if self.pending_snecko_cost_randomize {
                self.pending_snecko_cost_randomize = false;
                self.snecko_randomize_hand_costs();
            }
            None
        }
        /// If the draw just driven suspended again (a fresh
        /// [`Self::pending_draw_resume`]), hand it the continuations `pdr` still
        /// owes and return `true`: they run once the new suspension resolves.
        fn legacy_carry(&mut self, pdr: &PendingDrawResume) -> bool {
            let Some(again) = self.pending_draw_resume.as_mut() else {
                return false;
            };
            again.resume_turn_setup |= pdr.resume_turn_setup;
            again.turn_setup_side_fired |= pdr.turn_setup_side_fired;
            again.then_put_back_from_hand = again
                .then_put_back_from_hand
                .or(pdr.then_put_back_from_hand);
            again.then_auto_play_skill_from_hand |= pdr.then_auto_play_skill_from_hand;
            if pdr.then_discard_from_hand > again.then_discard_from_hand {
                again.then_discard_card = pdr.then_discard_card;
            }
            again.then_discard_from_hand =
                again.then_discard_from_hand.max(pdr.then_discard_from_hand);
            again.then_draw += pdr.then_draw;
            again.outer_draw = again
                .outer_draw
                .plus(pdr.outer_draw.remaining(), pdr.outer_draw.from_hand_draw());
            again.then_pillage_loop |= pdr.then_pillage_loop;
            again.then_lose_max_hp_from_card = again
                .then_lose_max_hp_from_card
                .saturating_add(pdr.then_lose_max_hp_from_card);
            again.then_escape_plan_block = again
                .then_escape_plan_block
                .saturating_add(pdr.then_escape_plan_block);
            again.then_gain_strength = again
                .then_gain_strength
                .saturating_add(pdr.then_gain_strength);
            if pdr.then_scrape_discard.waiting() {
                if !again.then_scrape_discard.waiting() {
                    again.then_scrape_discard.skip = pdr.then_scrape_discard.skip;
                    again.then_scrape_discard.take = pdr.then_scrape_discard.take;
                }
                let cards = pdr.then_scrape_discard.cards();
                again.then_scrape_discard.push_cards(&cards);
                again.then_scrape_discard.owed |= pdr.then_scrape_discard.owed;
                again.then_scrape_discard.retain |= pdr.then_scrape_discard.retain;
            }
            again.then_play_sly |= pdr.then_play_sly;
            // The exhaust-walk tail is not merged: a re-suspension carries it only
            // when the draw that re-suspended is the one that still owes it.
            if again.then_relic_after_card_exhausted.is_none() {
                again.then_relic_after_card_exhausted = pdr.then_relic_after_card_exhausted;
                again.then_block_unpowered += pdr.then_block_unpowered;
            }
            if again.then_after_drawn.is_none() {
                again.then_after_drawn = pdr.then_after_drawn;
            }
            again.then_thunderclap_vulnerable |= pdr.then_thunderclap_vulnerable;
            // The card that owns the tail awaits this whole draw, nested draws
            // included; a nested draw carries no card tail of its own here.
            if again.then_card_tail == DrawThen::None {
                again.then_card_tail = pdr.then_card_tail;
            }
            true
        }
    }
}
