//! Fewest actions, the advisor's tie-break policy: **if the outcomes are
//! equal, take the line with the fewest actions.** "Equal" is the
//! dominance comparator's own verdict ([`Verdict::is_equal`]): every
//! compared field the same in every outcome after its normalization (the
//! relic counters, the powers, the piles, the play history something
//! reads, the discard order where something reads it, energy that carries
//! over). Nowhere else does a rule take "equal" as enough. It applies in
//! three places:
//!
//! * an in-fight choice that may take zero cards: the smallest part of the
//!   model's picks, none first ([`check`], below);
//! * the advice's move: rule 3 vetoes a move whose leaving out is equal
//!   ([`crate::rule_veto`], `Cfg::equal`), and the next-ranked move or the
//!   end of turn is taken;
//! * the turn plan: steps after the first whose leaving out is equal are
//!   dropped, from the plan's end ([`shorten`]).
//!
//! # Optional selections
//!
//! On an in-fight choice that may take zero cards ("choose up to N"), the
//! model's picks are dropped when the turn without them is proven at least
//! as good.
//!
//! The choices in scope are the ones whose engine choice offers an empty
//! selection when it opens (`legal_actions` holds `ResolveChoice([])`) and
//! whose options are cards of the fight (decompiled v0.114.0, the
//! `CardSelectorPrefs(prompt, 0, n)` callers in a fight):
//! `Cards/NeowsFury.cs` (up to 2, 3 upgraded, from the discard pile to the
//! hand), `Cards/Purity.cs` (exhaust up to N from the hand),
//! `Cards/Guards.cs` and `Potions/Ashwater.cs` (any number of hand cards),
//! `Potions/GamblersBrew.cs` (discard any number, draw as many). A choice
//! among generated cards (`FromChooseACardScreen(..., canSkip: true)`:
//! Discovery, Quasar, Splash, the Attack / Skill / Power / Colorless
//! potions) has no card of the fight to keep and is out of scope, as is a
//! choice a turn's hook opens (Gambling Chip's mulligan): the check starts
//! from a play.
//!
//! The check is [`crate::dominance::dominates`] with one tie-break, the
//! only place a rule takes "equal" as enough:
//!
//! * line A: the moves before the choice, the move that opened it, the
//!   model's picks (and its confirm), then the model's greedy continuation
//!   to the end of the turn ([`Continuation::Model`]);
//! * line B: the same with a subset of the picks (the empty one first),
//!   then the confirm, copying A's continuation (`BContinuation::CopyA`)
//!   with every play of a dropped card left out ([`Opts::b_skip`]);
//! * B is taken when it dominates A, or is equal to A in every outcome
//!   ([`Verdict::is_equal`]: the comparator's own normalization, so the
//!   discard pile's order counts only where something reads it). A dropped
//!   pick that is Ethereal (it would exhaust in A at the end of the turn,
//!   which the comparator folds away as it does for a played Ethereal
//!   card) takes strict dominance.
//!
//! The comparator keeps the model's pick wherever it matters: a returned
//! card played later this turn (B lacks that play), a Retain card (it stays
//! in A's hand), a hand-size or discard reader, a pick that triggers an
//! effect: each leaves the end states different.
//!
//! With k ≤ [`Cfg::max_subset`] picks every proper subset is tried, smallest
//! first (2^k − 1 checks at most): a pick that matters is kept while one
//! that does not is dropped. More picks try the empty selection only.

use std::time::Instant;

use fool_alphadefect_adapter::Host;
use serde_json::{json, Value};
use sts2_advisor::i18n::tr;
use sts2_advisor::py;
use sts2_core::run_manager::RunManager;
use sts2_core::{CardUid, CombatState};

use crate::dominance::{dominates, BContinuation, Continuation, Ctx, Opts, Verdict};
use crate::model::Model;
use crate::replay::{self, Taken};
use crate::rule_veto::{rule_opts, with_deadline};

/// The rule's knobs.
#[derive(Clone, Debug)]
pub struct Cfg {
    /// No new check starts past this.
    pub budget_ms: f64,
    /// Picks up to this many try every subset; more try none only.
    pub max_subset: usize,
    pub opts: Opts,
}

impl Default for Cfg {
    fn default() -> Self {
        Self {
            budget_ms: 600.0,
            max_subset: 3,
            opts: rule_opts(),
        }
    }
}

impl Cfg {
    /// The live (real-game) advisor's, for both of its passes (the select's
    /// fewest picks, `noop_select`, and the plan's fewest steps,
    /// `fewest_steps`): off unless `STS2_RULES=all` (every rule,
    /// [`crate::backend::live_rules_cfg`]) or `STS2_NOOP_SELECT=on`;
    /// `STS2_RULES=off` or `STS2_NOOP_SELECT=off` keeps it off.
    /// `STS2_NOOP_SELECT_BUDGET_MS` sets the budget.
    #[must_use]
    pub fn live() -> Option<Self> {
        Self::live_from(&crate::backend::process_env)
    }

    /// [`Self::live`] under the environment `env`.
    #[must_use]
    pub fn live_from(env: crate::backend::Env<'_>) -> Option<Self> {
        let rules = env("STS2_RULES");
        let on = match crate::backend::switch(env, "STS2_NOOP_SELECT") {
            Some(on) => on,
            None => rules.as_deref() == Some("all"),
        };
        if !on || rules.as_deref() == Some("off") {
            return None;
        }
        let mut c = Self::default();
        if let Some(ms) = env("STS2_NOOP_SELECT_BUDGET_MS").and_then(|v| v.parse::<f64>().ok()) {
            c.budget_ms = ms;
        }
        Some(c)
    }
}

/// One subset the rule tried.
#[derive(Clone, Debug)]
pub struct Tried {
    /// The picks B keeps (in the model's order).
    pub kept: Vec<CardUid>,
    pub verdict: Verdict,
    pub ms: f64,
}

/// What the rule did.
#[derive(Clone, Debug, Default)]
pub struct NoopOut {
    /// Why the choice is out of scope (nothing was tried).
    pub skip: Option<String>,
    /// The model's picks.
    pub picks: Vec<CardUid>,
    pub tried: Vec<Tried>,
    /// The picks to make instead (`None`: the model's stand).
    pub keep: Option<Vec<CardUid>>,
    /// `equal` or the dominance margin of the subset taken.
    pub margin: Option<String>,
    /// Why the subsets stopped early (`budget`).
    pub stop: Option<String>,
    pub ms: f64,
}

impl NoopOut {
    fn skipped(why: &str, t0: Instant) -> Self {
        Self {
            skip: Some(why.into()),
            ms: t0.elapsed().as_secs_f64() * 1000.0,
            ..Self::default()
        }
    }

    /// The picks dropped when the rule fired.
    #[must_use]
    pub fn dropped(&self) -> Vec<CardUid> {
        self.keep.as_ref().map_or_else(Vec::new, |k| {
            self.picks
                .iter()
                .copied()
                .filter(|u| !k.contains(u))
                .collect()
        })
    }
}

/// The proper subsets of `n` items as index lists, smallest first, each
/// in order; only the empty one past `max`.
#[must_use]
pub fn subsets(n: usize, max: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return Vec::new();
    }
    if n > max {
        return vec![Vec::new()];
    }
    let mut out: Vec<Vec<usize>> = (0u32..(1 << n) - 1)
        .map(|m| (0..n).filter(|&i| m & (1 << i) != 0).collect())
        .collect();
    out.sort_by(|a: &Vec<usize>, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    out
}

/// The choice `prefix` and `opener` open on `start`, when it may take
/// zero cards and offers cards of the fight.
fn open_choice(
    start: &CombatState,
    prefix: &[Taken],
    opener: Taken,
) -> Result<CombatState, &'static str> {
    let mut st = start.clone();
    replay::run(&mut st, prefix).map_err(|_| "the line does not replay")?;
    replay::exec(&mut st, opener).map_err(|_| "the opener does not replay")?;
    let Some(pc) = st.pending_choice.as_ref().filter(|_| !st.is_over) else {
        return Err("the move opens no choice");
    };
    if pc.options.iter().any(|o| o.card_uid.is_none()) {
        return Err("a choice among generated cards");
    }
    let empty = sts2_core::legal_actions(&st).into_iter().any(
        |a| matches!(a, sts2_core::Action::ResolveChoice { selection } if selection.is_empty()),
    );
    if !empty {
        return Err("the choice takes at least one card");
    }
    Ok(st)
}

/// The rule from `ctx.start`: `prefix` the line's moves before the choice,
/// `unit` the move that opens it followed by the model's picks (and its
/// confirm, when it stopped short of the most).
#[must_use]
pub fn check(ctx: &Ctx<'_>, prefix: &[Taken], unit: &[Taken], cfg: &Cfg) -> NoopOut {
    let t0 = Instant::now();
    let Some((&opener, picked)) = unit.split_first() else {
        return NoopOut::skipped("no move", t0);
    };
    if !matches!(opener, Taken::Play { .. } | Taken::Potion { .. }) {
        return NoopOut::skipped("the choice opens on no play", t0);
    }
    if picked.iter().any(|t| matches!(t, Taken::PickAt(_))) {
        return NoopOut::skipped("a choice among generated cards", t0);
    }
    let picks: Vec<CardUid> = picked
        .iter()
        .filter_map(|t| match t {
            Taken::Pick(u) => *u,
            _ => None,
        })
        .collect();
    if picks.is_empty() {
        return NoopOut::skipped("the model selects nothing", t0);
    }
    let open = match open_choice(ctx.start, prefix, opener) {
        Ok(st) => st,
        Err(why) => return NoopOut::skipped(why, t0),
    };
    let ethereal: Vec<CardUid> = picks
        .iter()
        .copied()
        .filter(|&u| {
            sts2_core::card_by_uid(&open.cards, u)
                .is_some_and(|c| sts2_core::combat_loop::card_is_ethereal_at_play(&open, c))
        })
        .collect();
    let mut out = NoopOut {
        picks: picks.clone(),
        ..NoopOut::default()
    };
    let line_a: Vec<Taken> = prefix.iter().chain(unit).copied().collect();
    let opts = with_deadline(&cfg.opts, t0, cfg.budget_ms);
    for s in subsets(picks.len(), cfg.max_subset) {
        if t0.elapsed().as_secs_f64() * 1000.0 > cfg.budget_ms {
            out.stop = Some("budget".into());
            break;
        }
        let t1 = Instant::now();
        let kept: Vec<CardUid> = s.iter().map(|&i| picks[i]).collect();
        let dropped: Vec<CardUid> = picks
            .iter()
            .copied()
            .filter(|u| !kept.contains(u))
            .collect();
        let mut line_b: Vec<Taken> = prefix.to_vec();
        line_b.push(opener);
        line_b.extend(kept.iter().map(|&u| Taken::Pick(Some(u))));
        line_b.push(Taken::Pick(None));
        let o = Opts {
            a_continuation: Continuation::Model,
            b_continuation: BContinuation::CopyA,
            b_skip: dropped.clone(),
            ..opts.clone()
        };
        let verdict = dominates(ctx, &line_a, &line_b, &o).verdict;
        let equal_enough = verdict.is_equal() && !dropped.iter().any(|u| ethereal.contains(u));
        let pass = verdict.is_dominant() || equal_enough;
        let margin = match &verdict {
            Verdict::Dominant { margin } => margin.clone(),
            _ => "equal".into(),
        };
        out.tried.push(Tried {
            kept: kept.clone(),
            verdict,
            ms: t1.elapsed().as_secs_f64() * 1000.0,
        });
        if pass {
            out.keep = Some(kept);
            out.margin = Some(margin);
            break;
        }
    }
    out.ms = t0.elapsed().as_secs_f64() * 1000.0;
    out
}

/// The rule's record (`advice.rules.noop_select`), the cards named by
/// `name`.
pub fn record(out: &NoopOut, name: &dyn Fn(CardUid) -> String) -> Value {
    let names = |v: &[CardUid]| v.iter().map(|&u| name(u)).collect::<Vec<_>>();
    json!({
        "skip": out.skip,
        "picks": names(&out.picks),
        "tried": out.tried.iter().map(|t| json!({
            "kept": names(&t.kept),
            "verdict": verdict_json(&t.verdict),
            "ms": py::round(t.ms, 1),
        })).collect::<Vec<_>>(),
        "keep": out.keep.as_ref().map(|k| names(k)),
        "margin": out.margin,
        "stop": out.stop,
        "ms": py::round(out.ms, 1),
    })
}

fn verdict_json(v: &Verdict) -> Value {
    match v {
        Verdict::Dominant { margin } => json!({"dominant": margin}),
        Verdict::NotDominant { reason } if v.is_equal() => json!({"equal": reason}),
        Verdict::NotDominant { reason } => json!({"not_dominant": reason}),
        Verdict::NotProven { reason } => json!({"not_proven": reason}),
    }
}

/// `advice.dominance` and the note's tail when the rule fired: `kept` and
/// `dropped` the cards' names.
#[must_use]
pub fn fired(out: &NoopOut, kept: &[String], dropped: &[String]) -> (Value, String) {
    let d = json!({"rule": "noop_select", "kept": kept, "dropped": dropped,
                   "margin": out.margin});
    let note = if kept.is_empty() {
        "select none (picking changes nothing)".to_string()
    } else {
        format!(
            "pick only {} ({} changes nothing)",
            kept.join(", "),
            dropped.join(", ")
        )
    };
    (d, note)
}

/// The engine card's id (where the plan step has no label for it).
fn card_name(st: &CombatState, u: CardUid) -> String {
    sts2_core::card_by_uid(&st.cards, u)
        .map_or_else(String::new, |c| c.card_id.to_python_name().to_string())
}

/// Put `d` on `advice.dominance` (beside a rule's already there, as
/// `and`) and `note` on the note.
fn mark(advice: &mut Value, d: Value, note: &str) {
    match advice.get_mut("dominance") {
        Some(old) if !old.is_null() => {
            if let Some(o) = old.as_object_mut() {
                let and = o.entry("and").or_insert_with(|| json!([]));
                if let Some(a) = and.as_array_mut() {
                    a.push(d);
                }
            }
        }
        _ => advice["dominance"] = d,
    }
    if let Some(n) = advice.get("note").and_then(Value::as_str) {
        advice["note"] = json!(format!("{n} · {note}"));
    }
}

/// Fewest actions on the turn plan (`backend::AlphaDefect::combat`'s hook,
/// after rules 3 and 5): `line` the shown plan's engine moves (the model's
/// plan, or the one rule 3 or 5 rebuilt).
///
/// 1. The plan's first choice that may take zero cards: [`check`]. When it
///    fires, that `choose` step shows the kept picks ([`tr`]`("select
///    none")` for none) and the plan ends there.
/// 2. Otherwise, a plan that ends the turn is shortened from its end: each
///    step after the first (the first is rule 3's) whose leaving out is
///    equal to the plan in every outcome, or better, is dropped
///    ([`shorten`]).
///
/// `best` stays as it is.
pub fn apply_plan(
    advice: &mut Value,
    timing: &mut Value,
    model: &Model,
    host: &Host,
    rm: &RunManager,
    line: &crate::draw_first::Line,
) {
    let Some(cfg) = Cfg::live() else {
        return;
    };
    let Some(start) = rm.combat.as_ref() else {
        return;
    };
    let shown: usize = line.units.iter().map(|u| u.steps).sum();
    let plan_len = advice
        .get("plan")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let ends = advice["plan"]
        .as_array()
        .and_then(|p| p.last())
        .is_some_and(|s| s.get("action").and_then(Value::as_str) == Some("end_turn"));
    // The line names every step of the plan (and the end of turn).
    if line.units.is_empty() || plan_len != shown + usize::from(ends) {
        return;
    }
    if select_on_plan(advice, timing, model, host, rm, start, line, &cfg) {
        return;
    }
    if ends {
        shorten_plan(advice, timing, rm, line, &cfg);
    }
}

/// Step 1 of [`apply_plan`]: whether it fired.
#[allow(clippy::too_many_arguments)]
fn select_on_plan(
    advice: &mut Value,
    timing: &mut Value,
    model: &Model,
    host: &Host,
    rm: &RunManager,
    start: &CombatState,
    line: &crate::draw_first::Line,
    cfg: &Cfg,
) -> bool {
    let Some(at) = line.units.iter().position(|u| {
        u.steps == 2
            && u.actions
                .iter()
                .skip(1)
                .any(|t| matches!(t, Taken::Pick(Some(_))))
    }) else {
        return false;
    };
    let step_at: usize = line.units[..at].iter().map(|u| u.steps).sum::<usize>() + 1;
    let is_choose = advice
        .get("plan")
        .and_then(|p| p.get(step_at))
        .is_some_and(|s| s.get("action").and_then(Value::as_str) == Some("choose"));
    if !is_choose {
        return false;
    }
    let prefix: Vec<Taken> = line.units[..at]
        .iter()
        .flat_map(|u| u.actions.iter().copied())
        .collect();
    let unit = &line.units[at].actions;
    let ctx = Ctx::with_model(model, host, rm);
    let out = check(&ctx, &prefix, unit, cfg);
    let step = advice["plan"][step_at].clone();
    let cards: Vec<Value> = py::list(&step, "cards").to_vec();
    // The step's cards are the picks, in order.
    let label_of = |u: CardUid| {
        out.picks
            .iter()
            .position(|&p| p == u)
            .and_then(|i| cards.get(i))
            .map(|c| py::str_of(&c["label"]))
            .filter(|l| !l.is_empty())
            .unwrap_or_else(|| card_name(start, u))
    };
    timing["noop_select"] = json!(py::round(out.ms, 1));
    let mut rules = advice
        .get("rules")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    rules.insert("noop_select".into(), record(&out, &label_of));
    advice["rules"] = Value::Object(rules);
    let Some(keep) = &out.keep else {
        return false;
    };
    let kept_cards: Vec<Value> = out
        .picks
        .iter()
        .enumerate()
        .filter(|(_, u)| keep.contains(u))
        .filter_map(|(i, _)| cards.get(i).cloned())
        .collect();
    let mut new_step = step.clone();
    new_step["cards"] = Value::Array(kept_cards);
    new_step["label"] = if keep.is_empty() {
        json!(tr("select none"))
    } else {
        json!(sts2_advisor::turn_plan::step_label(&Value::Null, &new_step))
    };
    let kept: Vec<String> = keep.iter().map(|&u| label_of(u)).collect();
    let dropped: Vec<String> = out.dropped().iter().map(|&u| label_of(u)).collect();
    let (mut d, note) = fired(&out, &kept, &dropped);
    if let Some(plan) = advice.get_mut("plan").and_then(Value::as_array_mut) {
        plan[step_at] = new_step;
        plan.truncate(step_at + 1);
        d["line"] = Value::Array(plan.iter().map(|s| s["label"].clone()).collect());
    }
    mark(advice, d, &note);
    true
}

/// What [`shorten`] did.
#[derive(Clone, Debug, Default)]
pub struct ShortOut {
    /// The units dropped, by index into the line.
    pub dropped: Vec<usize>,
    /// Per dropped unit: equal (not better).
    pub equal: Vec<bool>,
    /// Per check: the unit and its verdict.
    pub tried: Vec<(usize, Verdict)>,
    pub stop: Option<String>,
    pub ms: f64,
}

/// Fewest actions on a line that ends the turn: from its last unit back to
/// its second, each unit whose leaving out (the rest of the line as it
/// stands, then the end of turn) dominates or equals the line is dropped.
/// The first unit is the advice's move, rule 3's to judge.
#[must_use]
pub fn shorten(start: &CombatState, line: &crate::draw_first::Line, cfg: &Cfg) -> ShortOut {
    let t0 = Instant::now();
    let mut out = ShortOut::default();
    let opts = with_deadline(&cfg.opts, t0, cfg.budget_ms);
    let ctx = Ctx { start, model: None };
    let mut kept: Vec<usize> = (0..line.units.len()).collect();
    let moves = |ks: &[usize]| -> Vec<Taken> {
        ks.iter()
            .flat_map(|&k| line.units[k].actions.iter().copied())
            .collect()
    };
    for j in (1..line.units.len()).rev() {
        if t0.elapsed().as_secs_f64() * 1000.0 > cfg.budget_ms {
            out.stop = Some("budget".into());
            break;
        }
        let without: Vec<usize> = kept.iter().copied().filter(|&k| k != j).collect();
        let o = Opts {
            a_continuation: Continuation::Moves(Vec::new()),
            b_continuation: BContinuation::Moves(Vec::new()),
            ..opts.clone()
        };
        let v = dominates(&ctx, &moves(&kept), &moves(&without), &o).verdict;
        let pass = v.is_dominant() || v.is_equal();
        let tie = !v.is_dominant();
        out.tried.push((j, v));
        if pass {
            kept = without;
            out.dropped.push(j);
            out.equal.push(tie);
        }
    }
    out.ms = t0.elapsed().as_secs_f64() * 1000.0;
    out
}

/// Step 2 of [`apply_plan`].
fn shorten_plan(
    advice: &mut Value,
    timing: &mut Value,
    rm: &RunManager,
    line: &crate::draw_first::Line,
    cfg: &Cfg,
) {
    let Some(start) = rm.combat.as_ref() else {
        return;
    };
    if line.units.len() < 2 {
        return;
    }
    let out = shorten(start, line, cfg);
    timing["fewest_steps"] = json!(py::round(out.ms, 1));
    let Some(plan) = advice.get("plan").and_then(Value::as_array).cloned() else {
        return;
    };
    // Each unit's first plan step.
    let mut at = Vec::with_capacity(line.units.len());
    let mut n = 0;
    for u in &line.units {
        at.push(n);
        n += u.steps;
    }
    let label = |j: usize| plan.get(at[j]).map_or(Value::Null, |s| s["label"].clone());
    let mut rules = advice
        .get("rules")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    rules.insert(
        "fewest_steps".into(),
        json!({
            "tried": out.tried.iter().map(|(j, v)| json!({
                "step": label(*j), "verdict": verdict_json(v),
            })).collect::<Vec<_>>(),
            "dropped": out.dropped.iter().map(|&j| label(j)).collect::<Vec<_>>(),
            "equal": out.equal,
            "stop": out.stop,
            "ms": py::round(out.ms, 1),
        }),
    );
    advice["rules"] = Value::Object(rules);
    if out.dropped.is_empty() {
        return;
    }
    let gone: Vec<usize> = out
        .dropped
        .iter()
        .flat_map(|&j| at[j]..at[j] + line.units[j].steps)
        .collect();
    let new_plan: Vec<Value> = plan
        .iter()
        .enumerate()
        .filter(|(i, _)| !gone.contains(i))
        .map(|(_, s)| s.clone())
        .collect();
    // In plan order, each with whether it was a tie.
    let mut rows: Vec<(usize, String, bool)> = out
        .dropped
        .iter()
        .zip(&out.equal)
        .map(|(&j, &e)| (j, py::str_of(&label(j)), e))
        .collect();
    rows.sort_unstable();
    let d = json!({
        "rule": "fewest_steps",
        "dropped": rows.iter().map(|r| r.1.clone()).collect::<Vec<_>>(),
        "equal": rows.iter().map(|r| r.2).collect::<Vec<_>>(),
        "line": new_plan.iter().map(|s| s["label"].clone()).collect::<Vec<_>>(),
    });
    advice["plan"] = Value::Array(new_plan);
    // A tie is a step that changes nothing; a better turn without it, a
    // step that does harm.
    let mut parts = Vec::new();
    for (tie, what) in [
        (true, "skip: {} (no effect)"),
        (false, "dropped: {} (worse)"),
    ] {
        let list: Vec<&str> = rows
            .iter()
            .filter(|r| r.2 == tie)
            .map(|r| r.1.as_str())
            .collect();
        if !list.is_empty() {
            parts.push(what.replace("{}", &list.join(", ")));
        }
    }
    mark(advice, d, &parts.join(" · "));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_subsets_go_smallest_first_and_leave_out_the_whole_set() {
        assert_eq!(
            subsets(2, 3),
            vec![vec![], vec![0], vec![1]],
            "the empty set, then one card"
        );
        assert_eq!(subsets(3, 3).len(), 7);
        assert_eq!(subsets(3, 3)[4], vec![0, 1]);
        assert_eq!(subsets(4, 3), vec![Vec::<usize>::new()]);
        assert!(subsets(0, 3).is_empty());
    }
}
