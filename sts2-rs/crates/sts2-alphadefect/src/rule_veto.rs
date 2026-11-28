//! Rule 3: veto a wasted move. When the model's move X is dominated by not
//! making it (the same turn without X: the model's continuation after X,
//! copied move for move), X is vetoed and the next-ranked move that is not
//! vetoed is taken instead.
//!
//! The check is [`crate::dominance::dominates`] with its defaults: line A
//! is `[X]` with the model's greedy continuation to its end of turn, line
//! B is `[]` copying A's continuation (`BContinuation::CopyA`). Energy is
//! compared only when it outlives the turn, potions as a multiset (B ⊇ A),
//! everything else equal, through the enemy turn. So B dominates only when
//! not making X is strictly better somewhere and no worse anywhere: a
//! potion kept whose effect A wasted (an Energy Potion with nothing to
//! spend it on, a block potion on a turn the enemies do not attack), or a
//! play that only hurts (unspent energy Ice Cream would keep, a hit into
//! Thorns that changes nothing else). A card left unplayed goes to the
//! discard pile at the end of turn as the played one does; a Retain or
//! Ethereal card does not (`Hook.ShouldRetain`, `CardKeyword.Ethereal`),
//! so its piles differ and the check is "not dominant" there.
//!
//! A screen runs first: the same comparison with both lines ending the
//! turn at once (no model call, a few ms). Only a move the screen finds
//! dominated is checked with the model's continuation; the screen can miss
//! a move that only the continuation wastes (a block potion the
//! continuation's own block cards make redundant), never vetoes alone.
//!
//! **Fewest actions** ([`Cfg::equal`], on by default): the advisor's
//! tie-break policy, "if the outcomes are equal, take the line with fewer
//! actions". A move whose leaving out is equal to making it in every
//! outcome ([`Verdict::is_equal`], the comparator's exact normalization:
//! relic counters such as Letter Opener's, Tuning Fork's, Pen Nib's or
//! Shuriken's, the powers, the piles, the discard order where something
//! reads it, energy that carries) is skipped like a dominated one: a play
//! that does nothing (Uproot on an enemy with no arrow in it). A potion is
//! never equal (the belt shrinks), but for Potion-Shaped Rock under
//! Petrified Toad, which the comparator leaves out. [`VetoOut::equal`]
//! says which vetoes were ties ("skip: X (no effect)") and which were
//! dominated ("vetoed: X (worse)").
//!
//! Every option keeps the model's probability; only the crown moves.

use std::time::Instant;

use fool_alphadefect_adapter::Host;
use sts2_core::run_manager::{RunAction, RunManager};

use crate::dominance::{dominates, BContinuation, Continuation, Ctx, Opts, Verdict};
use crate::model::Model;
use crate::replay::Taken;

/// One candidate the rule checked.
#[derive(Clone, Debug)]
pub struct Checked {
    /// The host candidate.
    pub cand: usize,
    pub screen: Verdict,
    /// With the model's continuation (`None`: the screen did not pass).
    pub full: Option<Verdict>,
    pub ms: f64,
}

/// What the rule did.
#[derive(Clone, Debug, Default)]
pub struct VetoOut {
    pub checked: Vec<Checked>,
    /// The host candidates vetoed, in rank order.
    pub vetoed: Vec<usize>,
    /// Per vetoed candidate: leaving it out was equal, not better.
    pub equal: Vec<bool>,
    /// The candidate taken instead (`None`: nothing vetoed).
    pub pick: Option<usize>,
    /// The first veto's margin (what not making it keeps).
    pub margin: Option<String>,
    /// Why the walk down the ranks stopped early (`budget`, `cap`).
    pub stop: Option<String>,
    pub ms: f64,
}

/// The rule's knobs.
#[derive(Clone, Debug)]
pub struct Cfg {
    /// Candidates checked at most (each vetoed one moves to the next).
    pub max_checks: usize,
    /// No new check starts past this.
    pub budget_ms: f64,
    /// Fewest actions: a move equal to its leaving out is vetoed too.
    pub equal: bool,
    pub opts: Opts,
}

impl Default for Cfg {
    fn default() -> Self {
        Self {
            max_checks: 3,
            budget_ms: 400.0,
            equal: true,
            opts: rule_opts(),
        }
    }
}

/// The dominance check's knobs for rules 3 and 5: its defaults, the worlds
/// capped (a check past them is "not proven", so nothing fires).
#[must_use]
pub fn rule_opts() -> Opts {
    Opts {
        max_outcomes_per_event: 64,
        max_outcomes: 128,
        ..Opts::default()
    }
}

/// `opts` with [`Opts::deadline`] at most `budget_ms` past `t0`: one check
/// stops "not proven: budget" there instead of running on past the rule's
/// budget (an earlier deadline of the caller's stands).
#[must_use]
pub fn with_deadline(opts: &Opts, t0: Instant, budget_ms: f64) -> Opts {
    let end = t0 + std::time::Duration::from_secs_f64(budget_ms.max(0.0) / 1000.0);
    Opts {
        deadline: Some(opts.deadline.map_or(end, |d| d.min(end))),
        ..opts.clone()
    }
}

/// The model's candidates in rank order (probability, then index).
#[must_use]
pub fn ranked(probs: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
    order
}

/// Host candidate `c` as a move of this turn (a play or a potion).
#[must_use]
pub fn move_at(host: &Host, rm: &RunManager, c: usize) -> Option<Taken> {
    let a = *host.actions().get(c)?;
    if a == RunAction::EndTurn {
        return None;
    }
    crate::backend::taken_of(rm, a)
}

/// The screen: both lines end the turn at once.
pub(crate) fn screen(ctx: &Ctx<'_>, a: &[Taken], b: &[Taken], opts: &Opts) -> Verdict {
    let o = Opts {
        a_continuation: Continuation::Moves(Vec::new()),
        b_continuation: BContinuation::CopyA,
        ..opts.clone()
    };
    let start = Ctx {
        start: ctx.start,
        model: None,
    };
    dominates(&start, a, b, &o).verdict
}

/// With the model's continuation (A's, copied by B).
pub(crate) fn full(ctx: &Ctx<'_>, a: &[Taken], b: &[Taken], opts: &Opts) -> Verdict {
    let o = Opts {
        a_continuation: Continuation::Model,
        b_continuation: BContinuation::CopyA,
        ..opts.clone()
    };
    dominates(ctx, a, b, &o).verdict
}

/// Rule 3 from the host's position `rm` (the host as it observed it), the
/// model's policy `probs` over the host's candidates.
#[must_use]
pub fn check(model: &Model, host: &Host, rm: &RunManager, probs: &[f64], cfg: &Cfg) -> VetoOut {
    let t0 = Instant::now();
    let mut out = VetoOut::default();
    if rm
        .combat
        .as_ref()
        .is_none_or(|c| c.is_over || c.pending_choice.is_some())
    {
        return out;
    }
    let ctx = Ctx::with_model(model, host, rm);
    let opts = with_deadline(&cfg.opts, t0, cfg.budget_ms);
    for c in ranked(probs) {
        let Some(x) = move_at(host, rm, c) else {
            // The end of turn (or a move that is no play): never vetoed.
            if !out.vetoed.is_empty() {
                out.pick = Some(c);
            }
            break;
        };
        if out.checked.len() >= cfg.max_checks
            || t0.elapsed().as_secs_f64() * 1000.0 > cfg.budget_ms
        {
            out.stop = Some(
                if out.checked.len() >= cfg.max_checks {
                    "cap"
                } else {
                    "budget"
                }
                .into(),
            );
            if !out.vetoed.is_empty() {
                out.pick = Some(c);
            }
            break;
        }
        let t1 = Instant::now();
        let passes = |v: &Verdict| v.is_dominant() || (cfg.equal && v.is_equal());
        let s = screen(&ctx, &[x], &[], &opts);
        let f = passes(&s).then(|| full(&ctx, &[x], &[], &opts));
        let vetoed = f.as_ref().is_some_and(passes);
        if vetoed && out.margin.is_none() {
            out.margin = Some(match &f {
                Some(Verdict::Dominant { margin }) => margin.clone(),
                _ => "equal".into(),
            });
        }
        let tie = !f.as_ref().is_some_and(Verdict::is_dominant);
        out.checked.push(Checked {
            cand: c,
            screen: s,
            full: f,
            ms: t1.elapsed().as_secs_f64() * 1000.0,
        });
        if vetoed {
            out.vetoed.push(c);
            out.equal.push(tie);
            continue;
        }
        if !out.vetoed.is_empty() {
            out.pick = Some(c);
        }
        break;
    }
    out.ms = t0.elapsed().as_secs_f64() * 1000.0;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ranks_follow_the_policy() {
        assert_eq!(ranked(&[0.1, 0.6, 0.1, 0.2]), vec![1, 3, 0, 2]);
    }
}
