//! Draw first: move the turn plan's draw card earlier when the engine
//! proves the order does not matter.
//!
//! The plan ([`crate::backend::plan_line`]) stops after a card whose play
//! draws: the hand after it is unknown. So when the model's line for this
//! turn is `A → B → … → D` and D draws, D is the plan's last step, and
//! playing it earlier shows the drawn cards before the rest is committed.
//! That is only safe when the earlier D leaves the player able to play the
//! rest of the line exactly as the model meant it, to the same end:
//!
//! 1. D is moved one slot earlier (swapped with the step, or the play and
//!    its in-fight choice, right before it);
//! 2. **replication**: from the fight the plan starts on, the new order is
//!    played out and must be executable, and its end state must equal the
//!    model's order's, for every card D can draw. Each distinct card of
//!    the draw pile (and for an N-card draw each ordered sequence of N) is
//!    forced on top of the pile in both orders, the same physical cards in
//!    both;
//! 3. a swap that replicates is taken and the next one is tried; the first
//!    that does not stops the walk, untaken.
//!
//! No value head is read and no model is called: the check is the engine
//! stepping its own rules ([`check`]). A step the new order makes the
//! engine refuse (the card is gone, a choice is open, too little energy)
//! fails it, as does any difference in the end state: HP, block, energy,
//! powers with their amounts and order, the enemies (HP, block, powers,
//! moves), every pile and its order, the Fool's arrows and melodies, relic
//! counters, the cards themselves (cost changes, Stretch's attachment),
//! the turn's counters and the RNG cursors. It is derived `==` on the
//! whole [`CombatState`], so a field nobody listed here still counts.
//!
//! Two things are compared as sets, because the swap reorders them by
//! definition and no rule reads the order:
//!
//! * the play history (`card_play_log`, the event log's rows): the plays
//!   happened in another order;
//! * the discard pile and the last Attack/Skill played, unless something
//!   reads them ([`sts2_mcts::dominance::order_is_observable`]: History
//!   Course, Aggression, Thieving Hopper, the discard-order cards, Perfect
//!   Fit). The discard pile is then compared as the reshuffle sees it: C#
//!   `StableShuffle` (`Extensions/ListExtensions.cs`) sorts by id and
//!   upgrade before it shuffles, so only the order among cards of the same
//!   id and upgrade can reach the draw pile, and that is kept.
//!
//! And a few records are read as the rules read them (`canon`): powers
//! by holder in the holder's order, not by their arena ids (allocation
//! order); the per-play scratch the engine resets when a play starts
//! (`powered_hits_at_card_play_start` and its siblings, the Fool's
//! `attacked_card`); a melody's first-play sequence number as "played or
//! not" (every later play's number is past it); and in the event log, the
//! card an event is attributed to and a hit's blocked / unblocked split.
//!
//! Up to symmetry: when the exact comparison differs, the two end states
//! may still be the same fight up to which of several identical cards is
//! which (a random pick among them that fell on another one in the other
//! order): [`crate::symmetry::same_end`] relabels the card uids and compares
//! again, the hand as a multiset.
//!
//! A draw that would reshuffle (the draw pile holds fewer cards than D
//! draws) is not proven: the reshuffled pile holds the cards the line
//! already played in one order and not in the other. More than
//! [`MAX_OUTCOMES`] draw outcomes for one swap, or [`MAX_TOTAL_OUTCOMES`]
//! over the walk, are not proven either (a few ms at most: each outcome
//! is two engine replays of the line).

use std::time::Instant;

use sts2_core::CombatState;

use crate::replay::{
    self, canon, difference, force, kind_of, outcomes, pile_keys, power_view, same_rows, stacked,
};

/// The draw outcomes one swap checks at most; more is "not proven".
pub const MAX_OUTCOMES: usize = 256;
/// The draw outcomes the whole walk checks at most (the walk stops, the
/// swaps proven so far taken, when the next one would pass it).
pub const MAX_TOTAL_OUTCOMES: usize = 768;

pub use crate::replay::Taken;

/// A plan unit: a play or potion, with the picks of the choice it opened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unit {
    pub actions: Vec<Taken>,
    /// The plan steps it shows as (1, or 2 with a `choose` step).
    pub steps: usize,
    /// The cards the engine took off the draw pile's top while it
    /// resolved: drawn, or auto-played with no draw
    /// ([`crate::replay::TopMark`]).
    pub drew: u16,
}

/// The plan's line as engine moves, unit by unit.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Line {
    pub units: Vec<Unit>,
}

impl Line {
    /// A line of single moves played out from `start`, each unit with the
    /// cards it drew; `None` when a move does not replay.
    #[must_use]
    pub fn from_moves(start: &CombatState, moves: &[Taken]) -> Option<Self> {
        let mut st = start.clone();
        let mut units = Vec::with_capacity(moves.len());
        for &t in moves {
            let before = replay::TopMark::of(&st);
            replay::exec(&mut st, t).ok()?;
            units.push(Unit {
                actions: vec![t],
                steps: 1,
                drew: before.took_u16(&st),
            });
        }
        Some(Self { units })
    }

    /// The draw unit the rule may move: the last unit, when it drew and is
    /// a lone play or potion, and is not first already.
    #[must_use]
    pub fn draw_unit(&self) -> Option<usize> {
        let d = self.units.len().checked_sub(1)?;
        let u = &self.units[d];
        (d > 0
            && u.drew > 0
            && u.actions.len() == 1
            && !matches!(u.actions[0], Taken::Pick(_) | Taken::PickAt(_)))
        .then_some(d)
    }
}

/// What the check found.
#[derive(Clone, Debug, PartialEq)]
pub struct Verdict {
    /// The draw unit's index in the line.
    pub draw: usize,
    /// Slots D moved earlier (0: the model's order stands).
    pub moved_by: usize,
    /// Why the next swap was not taken (`None`: D reached the front).
    pub stop: Option<String>,
    /// The draw outcomes checked, over all swaps tried.
    pub outcomes: usize,
    pub ms: f64,
}

impl Verdict {
    /// The units in the new order (D moved `moved_by` slots earlier).
    #[must_use]
    pub fn order(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..=self.draw).collect();
        let d = order.remove(self.draw);
        order.insert(self.draw - self.moved_by, d);
        order
    }
}

/// `items` (one per plan step) in the order `verdict` gives the units, up
/// to and with the draw card: after it the hand is unknown, so the plan
/// stops there as before.
#[must_use]
pub fn reorder<T: Clone>(items: &[T], line: &Line, verdict: &Verdict) -> Vec<T> {
    let mut at = Vec::with_capacity(line.units.len());
    let mut i = 0;
    for u in &line.units {
        at.push(i..i + u.steps);
        i += u.steps;
    }
    let order = verdict.order();
    order[..=verdict.draw - verdict.moved_by]
        .iter()
        .flat_map(|&u| items[at[u].clone()].iter().cloned())
        .collect()
}

fn run(st: &mut CombatState, units: &[&Unit]) -> Result<(), String> {
    for u in units {
        replay::run(st, &u.actions)?;
    }
    Ok(())
}

/// The end states are the same, exactly or up to which identical card is
/// which ([`crate::symmetry::same_end`]: a random pick among identical
/// cards that fell on another of them in the other order).
fn same_end(a: &CombatState, b: &CombatState, relax: bool, rows: usize) -> Result<(), String> {
    same_end_exact(a, b, relax, rows).or_else(|e| {
        crate::symmetry::same_end(a, b, relax, rows)
            .then_some(())
            .ok_or(e)
    })
}

fn same_end_exact(
    a: &CombatState,
    b: &CombatState,
    relax: bool,
    rows: usize,
) -> Result<(), String> {
    let (ca, cb) = (canon(a, relax), canon(b, relax));
    if ca != cb {
        return Err(format!("different end: {}", difference(&ca, &cb)));
    }
    if power_view(a) != power_view(b) {
        if replay::debug() {
            eprintln!(
                "DRAW_FIRST powers\n  model {}\n  moved {}",
                power_view(a),
                power_view(b)
            );
        }
        return Err("different end: powers".into());
    }
    if !same_rows(a, b, rows) {
        if replay::debug() {
            let show = |s: &CombatState| -> Vec<String> {
                let r = s.combat_log.event_log.rows();
                r.get(rows..)
                    .unwrap_or_default()
                    .iter()
                    .map(|x| format!("{x:?}"))
                    .collect()
            };
            eprintln!(
                "DRAW_FIRST history\n  model {:?}\n  moved {:?}",
                show(a),
                show(b)
            );
        }
        return Err("different end: combat history".into());
    }
    Ok(())
}

/// Does D moved before unit `j` replicate the model's order, from `start`?
/// `Ok(outcomes checked)`, or why not.
fn replicates(
    start: &CombatState,
    line: &Line,
    d: usize,
    j: usize,
    cap: usize,
) -> Result<usize, String> {
    let units: Vec<&Unit> = line.units.iter().collect();
    let draw = units[d];
    let relax = !sts2_mcts::dominance::order_is_observable(start);
    let mut common = start.clone();
    run(&mut common, &units[..j]).map_err(|e| format!("the start does not replay: {e}"))?;
    // The model's order up to D, and the new order's start (D first).
    let mut model = common.clone();
    run(&mut model, &units[j..d]).map_err(|e| format!("the model's order does not replay: {e}"))?;
    let pile = pile_keys(&model);
    let n = usize::from(draw.drew);
    if pile.len() < n {
        return Err("the draw would reshuffle".into());
    }
    let Some(all) = outcomes(&pile, n, cap) else {
        return Err(format!("more than {cap} draw outcomes"));
    };
    let (kinds, _) = replay::kinds(&pile);
    let model_pile = kind_of(&kinds, pile.clone());
    let moved_pile = kind_of(&kinds, pile_keys(&common));
    let rows = start.combat_log.event_log.rows().len();
    let mut moved = vec![draw];
    moved.extend_from_slice(&units[j..d]);
    for seq in &all {
        let mut a = model.clone();
        force(
            &mut a,
            stacked(&model_pile, seq).ok_or("the model's pile lacks a card")?,
        );
        run(&mut a, &[draw]).map_err(|e| format!("the model's order does not replay: {e}"))?;
        let mut b = common.clone();
        let Some(top) = stacked(&moved_pile, seq) else {
            return Err("the drawn card is not in the pile then".into());
        };
        force(&mut b, top);
        run(&mut b, &moved).map_err(|e| format!("not executable: {e}"))?;
        same_end(&a, &b, relax, rows)?;
    }
    Ok(all.len())
}

/// The draw-first walk on the line the plan took from `start` (the fight
/// the plan starts on); `None` when the line has no draw unit to move.
#[must_use]
pub fn check(start: &CombatState, line: &Line) -> Option<Verdict> {
    let d = line.draw_unit()?;
    let t0 = Instant::now();
    let mut v = Verdict {
        draw: d,
        moved_by: 0,
        stop: None,
        outcomes: 0,
        ms: 0.0,
    };
    let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        for j in (0..d).rev() {
            let cap = MAX_OUTCOMES.min(MAX_TOTAL_OUTCOMES - v.outcomes);
            match replicates(start, line, d, j, cap) {
                Ok(n) => {
                    v.outcomes += n;
                    v.moved_by += 1;
                }
                Err(why) => {
                    v.stop = Some(why);
                    break;
                }
            }
        }
    }));
    if got.is_err() {
        v.moved_by = 0;
        v.stop = Some("the engine panicked".into());
    }
    v.ms = t0.elapsed().as_secs_f64() * 1000.0;
    Some(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sts2_core::CardUid;

    fn uid(n: u32) -> CardUid {
        CardUid::new(n).unwrap()
    }

    #[test]
    fn a_reorder_moves_the_draw_and_its_neighbours_choices_whole() {
        let play = |n| Taken::Play {
            uid: uid(n),
            target: None,
        };
        let unit = |actions: Vec<Taken>, drew| Unit {
            steps: actions.len(),
            actions,
            drew,
        };
        let line = Line {
            units: vec![
                unit(vec![play(1)], 0),
                unit(vec![play(2), Taken::Pick(Some(uid(9)))], 0),
                unit(vec![play(3)], 1),
            ],
        };
        assert_eq!(line.draw_unit(), Some(2));
        let steps = ["A", "B", "choose", "D"];
        let v = |moved_by| Verdict {
            draw: 2,
            moved_by,
            stop: None,
            outcomes: 0,
            ms: 0.0,
        };
        assert_eq!(reorder(&steps, &line, &v(1)), ["A", "D"]);
        assert_eq!(reorder(&steps, &line, &v(2)), ["D"]);
        assert_eq!(v(1).order(), [0, 2, 1]);
        // A draw that opened a choice is not moved.
        let mut chose = line.clone();
        chose.units[2].actions.push(Taken::Pick(None));
        assert_eq!(chose.draw_unit(), None);
    }
}
