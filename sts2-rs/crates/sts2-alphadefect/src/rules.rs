//! Policy rules 1 and 2 on the model's turn plan, each a proof by the
//! dominance check ([`crate::dominance`]): the advice changes only when the
//! engine shows the new line is at least as good in every outcome and
//! better in one.
//!
//! # Rule 1: lethal
//!
//! At a fight decision, [`search_lethal`] looks for a line of this turn
//! that ends the fight (every enemy dead, death triggers included) before
//! the turn ends:
//!
//! * moves: the plays of the cards in hand now, every target, the potions
//!   on the belt (the Potion-Shaped Rock too), and the picks of an
//!   in-fight choice a move opens (each option, and the confirm). Cards a
//!   move draws or makes are not played: the advice cannot name them;
//! * depth-first, on the rebuild's own world, with the plays of cards of
//!   one identity (the same id, upgrades and cost: [`replay::card_key`])
//!   at one target tried once per node, the engine's legal moves only
//!   (energy, targets), and a transposition set by `state_hash`: a
//!   position reached in another order is not searched again;
//! * caps: [`Cfg::lethal_nodes`] nodes; past [`Cfg::lethal_soft_ms`] it
//!   stops as soon as it holds a line that drinks no potion (the rock
//!   excepted), and at [`Cfg::lethal_hard_ms`] in any case;
//! * a line that draws or touches an in-turn RNG stream counts only when
//!   it wins in every world ([`dominance::wins_everywhere`]: each ordered
//!   draw by identity, the streams reseeded until the end states
//!   saturate).
//!
//! Among the lines found, one is kept that no other beats on what
//! outlives the fight ([`dominance::persistent_ge`]); among those it can
//! not tell apart: no potion (the rock excepted), then the higher HP, then
//! the most moves in common with the model's line from its start, then the
//! shorter.
//!
//! It is advised only when the model's own line does not already win this
//! turn and the dominance check proves it ([`dominance::dominates`], A the
//! model's line with its greedy continuation, B the lethal line): what
//! outlives the fight in B is at least A's after A's enemy turn, in every
//! outcome. A lethal line that drinks a potion (not the rock) is not a
//! superset of A's potions, so it is never advised over a line that keeps
//! it ([`LethalRec::potion_only`] counts those).
//!
//! ## Rule 1b: hold the model's own lethal line
//!
//! When the model's line already wins this turn, rule 1 advises nothing
//! and the model's move stands, but a value search run after the rules
//! (the AD search, the segment search) could still replace it, even with
//! the end of the turn (W1 seed 19, floor 9: the search ended the turn
//! with the elite at 1 HP and a one-card lethal in hand). The record then
//! holds the model's line ([`LethalRec::hold`]) when it wins in every
//! world (it draws and rolls nothing, or [`dominance::wins_everywhere`]),
//! and the search's other move replaces the model's only when
//! [`hold_against`] does not prove the held line dominant over it (A the
//! other move with the model's greedy continuation, or the end of the
//! turn; B the held line): the same proof rule 1 gives against the
//! model's own line. The hold never moves the model's pick; it only keeps
//! a value judgement from undoing a proven win.
//!
//! # Rule 2: reorder and retarget
//!
//! The model's line for the turn (the plan's moves, the draw-first order
//! when that rule moved the draw card; when the plan stops at a draw card
//! before the end of the turn, also up to [`MAX_TAIL`] moves the model
//! plays next in the rebuild's own world, of cards in hand now, none of
//! them drawing or rolling) is played in other orders and with other
//! targets (each targeted move at any living enemy):
//!
//! * the candidates in order of distance from the model's line (pairs of
//!   moves swapped, plus targets changed), at most [`Cfg::max_candidates`]
//!   (permutations of the first six units at most);
//! * one that does not replay, or ends the line in the very state the
//!   model's order does, is dropped, and of the ones that end alike the
//!   closest is kept;
//! * a screen: the check with the turn ended right after both lines (no
//!   model). When the model's line is the whole turn and draws and rolls
//!   nothing, its continuation is the end of the turn and the screen is
//!   the proof; else the survivors are checked with the model's greedy
//!   continuation for A and B copying it (a card B already played is
//!   skipped; a play at an enemy B killed is aimed where the model aims it
//!   on B's fight, `dominance`'s module doc);
//! * of the dominant candidates, the closest is taken unless another
//!   dominant one dominates it (checked as the screen is).
//!
//! ## Card swaps ([`Cfg::swap`])
//!
//! The same search also tries the line with one of its plays, card X,
//! replaced by a card Y in hand now that no unit plays:
//!
//! * Y costs no more than X, both priced by the engine
//!   (`hooks::effective_card_cost`: melodies, discounts, Snecko) in A's
//!   fight just before X's play; neither is an X-cost card, and Y is
//!   playable;
//! * Y has neither Retain nor Exhaust (Ethereal is allowed): X then stays
//!   in hand and goes to the discard pile at the end of the turn where Y
//!   went in A, so the piles hold the same cards in both lines;
//! * one Y per identity ([`replay::card_key`]); Y keeps X's target when it
//!   takes one there, else its first legal target;
//! * the swapped units are then permuted and retargeted as above (a swap
//!   counts 1 in the distance), at most [`Cfg::max_swap_candidates`], and
//!   screened and checked the same way, with a quota of their own. A swap
//!   is advised only when no plain reorder dominates the model's line, or
//!   when it dominates the reorder that does;
//! * the proof is the same strict dominance: a swap that costs block or
//!   energy the enemy turn shows, or moves a run-long counter (Pen Nib,
//!   Iron Club, Shuriken ...), is not dominant.
//!
//! # Budget
//!
//! One deadline, [`Cfg::budget_ms`] from the start, holds over both rules;
//! a check past it stops "budget" and the model's pick stands.

use std::time::{Duration, Instant};

use sts2_core::{Action, CardUid, CombatState, PotionKind, RelicKind};

use crate::dominance::{self, BContinuation, Continuation, Ctx, Opts, Verdict};
use crate::draw_first::{Line, Unit};
use crate::replay::{self, card_key, Taken};

/// Moves past the plan's draw card the reorder may take from the model's
/// own continuation.
pub const MAX_TAIL: usize = 3;
/// Units permuted at most (6! = 720).
pub const MAX_PERMUTED: usize = 6;

/// The rules' knobs.
#[derive(Clone, Debug)]
pub struct Cfg {
    pub lethal: bool,
    pub draw_first: bool,
    pub reorder: bool,
    /// The deadline over both rules, from their start.
    pub budget_ms: f64,
    pub lethal_nodes: usize,
    pub lethal_soft_ms: f64,
    pub lethal_hard_ms: f64,
    pub max_candidates: usize,
    /// Rule 2 also tries card swaps (module doc).
    pub swap: bool,
    /// Swap candidates at most.
    pub max_swap_candidates: usize,
    /// The next-turn lethal rule ([`crate::rule_next_lethal`]).
    pub next_lethal: bool,
    /// Compare energy always (the dominance check's option).
    pub energy_always: bool,
}

impl Default for Cfg {
    fn default() -> Self {
        Self {
            lethal: true,
            draw_first: true,
            reorder: true,
            budget_ms: 300.0,
            lethal_nodes: 6000,
            lethal_soft_ms: 20.0,
            lethal_hard_ms: 200.0,
            max_candidates: 720,
            swap: true,
            max_swap_candidates: 1440,
            next_lethal: true,
            energy_always: false,
        }
    }
}

fn ms_since(t0: Instant) -> f64 {
    t0.elapsed().as_secs_f64() * 1000.0
}

fn after(t0: Instant, ms: f64) -> Instant {
    t0 + Duration::from_secs_f64(ms.max(0.0) / 1000.0)
}

/// The moves of `units`, in order.
#[must_use]
pub fn flatten(units: &[Unit]) -> Vec<Taken> {
    units
        .iter()
        .flat_map(|u| u.actions.iter().copied())
        .collect()
}

fn won(st: &CombatState) -> bool {
    st.is_over && st.player_won
}

/// `moves` on a copy of `start`, stopping once the fight is won.
pub(crate) fn replayed(start: &CombatState, moves: &[Taken]) -> Option<CombatState> {
    let mut st = start.clone();
    for &t in moves {
        if won(&st) {
            break;
        }
        replay::exec(&mut st, t).ok()?;
    }
    Some(st)
}

// ─────────────────────────────── rule 1 ───────────────────────────────

/// A line that wins the fight in the rebuild's own world.
#[derive(Clone, Debug)]
pub struct Found {
    pub moves: Vec<Taken>,
    pub end: CombatState,
    /// Potions it drinks, the rock excepted while Petrified Toad is held.
    pub potions: usize,
    /// It throws the Potion-Shaped Rock.
    pub rock: bool,
}

/// What the lethal search found.
#[derive(Clone, Debug, Default)]
pub struct LethalSearch {
    pub found: Vec<Found>,
    pub nodes: usize,
    /// Every node was searched (no cap or time stop).
    pub complete: bool,
    pub ms: f64,
}

fn belt_kind(st: &CombatState, belt: u8) -> Option<PotionKind> {
    let j = replay::belt_index(st, belt)?;
    st.player.potions.get(usize::from(j)).copied()
}

/// The moves of the search at `st`: plays of `hand` cards (one per
/// identity and target), the choice's picks, then the potions.
fn moves_at(st: &CombatState, hand: &[CardUid]) -> Vec<Taken> {
    let mut plays = Vec::new();
    let mut picks = Vec::new();
    let mut potions = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for a in sts2_core::legal_actions(st) {
        match a {
            Action::PlayCard { hand_index, target } => {
                let Some(&uid) = st.player.hand.get(usize::from(hand_index)) else {
                    continue;
                };
                if !hand.contains(&uid) {
                    continue;
                }
                let key = format!("{}|{target:?}", card_key(st, uid));
                if seen.contains(&key) {
                    continue;
                }
                seen.push(key);
                plays.push(Taken::Play { uid, target });
            }
            Action::DrinkPotion {
                potion_slot,
                target,
            } => {
                let p = &st.player;
                let belt = if p.potion_slot_indices.len() == p.potions.len() {
                    p.potion_slot_indices.get(usize::from(potion_slot)).copied()
                } else {
                    Some(potion_slot)
                };
                let Some(belt) = belt else { continue };
                let key = format!("{:?}|{target:?}", belt_kind(st, belt));
                if seen.contains(&key) {
                    continue;
                }
                seen.push(key);
                potions.push(Taken::Potion { belt, target });
            }
            Action::ResolveChoice { selection } => {
                let t = match selection.as_slice() {
                    [] => Taken::Pick(None),
                    [i] => {
                        let o = st
                            .pending_choice
                            .as_ref()
                            .and_then(|pc| pc.options.get(usize::from(*i)));
                        match o.and_then(|o| o.card_uid) {
                            Some(u) => Taken::Pick(Some(u)),
                            None => Taken::PickAt(*i),
                        }
                    }
                    _ => continue,
                };
                picks.push(t);
            }
            _ => {}
        }
    }
    // The rock before the other potions: it is free.
    let rock = |t: &Taken| match t {
        Taken::Potion { belt, .. } => belt_kind(st, *belt) != Some(PotionKind::PotionShapedRock),
        _ => true,
    };
    potions.sort_by_key(rock);
    plays.extend(picks);
    plays.extend(potions);
    plays
}

/// The depth-first lethal search (module doc) from `start`, stopping at
/// `deadline` too.
#[must_use]
pub fn search_lethal(start: &CombatState, cfg: &Cfg, deadline: Instant) -> LethalSearch {
    search_lethal_among(start, &start.player.hand, cfg, deadline)
}

/// [`search_lethal`] with the plays restricted to the cards of `hand`
/// ([`crate::rule_next_lethal`]: the next turn's guaranteed cards).
#[must_use]
pub fn search_lethal_among(
    start: &CombatState,
    hand: &[CardUid],
    cfg: &Cfg,
    deadline: Instant,
) -> LethalSearch {
    let t0 = Instant::now();
    let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        search_inner(start, hand, cfg, deadline, t0)
    }));
    let mut out = got.unwrap_or_default();
    out.ms = ms_since(t0);
    out
}

fn search_inner(
    start: &CombatState,
    hand: &[CardUid],
    cfg: &Cfg,
    deadline: Instant,
    t0: Instant,
) -> LethalSearch {
    let mut out = LethalSearch::default();
    if start.is_over || start.pending_choice.is_some() {
        return out;
    }
    let toad = start.relics.owns(RelicKind::PetrifiedToad);
    let soft = after(t0, cfg.lethal_soft_ms).min(deadline);
    let hard = after(t0, cfg.lethal_hard_ms).min(deadline);
    let mut seen = std::collections::HashSet::new();
    // (state, line, potions, rock)
    let mut stack: Vec<(CombatState, Vec<Taken>, usize, bool)> =
        vec![(start.clone(), Vec::new(), 0, false)];
    let mut stopped = false;
    while let Some((st, line, potions, rock)) = stack.pop() {
        let now = Instant::now();
        let free = out.found.iter().any(|f| f.potions == 0);
        if out.nodes >= cfg.lethal_nodes || now > hard || (now > soft && free) {
            stopped = true;
            break;
        }
        let moves = moves_at(&st, hand);
        let mut children = Vec::new();
        for &t in &moves {
            out.nodes += 1;
            let mut child = st.clone();
            let mut p = potions;
            let mut r = rock;
            if let Taken::Potion { belt, .. } = t {
                if toad && belt_kind(&st, belt) == Some(PotionKind::PotionShapedRock) {
                    r = true;
                } else {
                    p += 1;
                }
            }
            if replay::exec(&mut child, t).is_err() {
                continue;
            }
            let mut l = line.clone();
            l.push(t);
            if child.is_over {
                if child.player_won {
                    out.found.push(Found {
                        moves: l,
                        end: child,
                        potions: p,
                        rock: r,
                    });
                }
                continue;
            }
            if !seen.insert(sts2_core::state_hash(&child)) {
                continue;
            }
            children.push((child, l, p, r));
        }
        // Pushed in reverse: the first move is searched first.
        stack.extend(children.into_iter().rev());
    }
    out.complete = !stopped;
    out
}

/// The lethal rule's record.
#[derive(Clone, Debug, Default)]
pub struct LethalRec {
    /// Lines found (in the rebuild's world).
    pub found: usize,
    pub nodes: usize,
    pub complete: bool,
    /// The line kept, and whether it is advised.
    pub line: Option<Vec<Taken>>,
    pub potions: usize,
    pub rock: bool,
    pub fired: bool,
    /// Why it is not advised (`None` when it is).
    pub skip: Option<String>,
    /// The dominance check's margin when advised.
    pub margin: Option<String>,
    /// Every line found drinks a potion (not the rock), and it is not
    /// advised for that.
    pub potion_only: bool,
    /// The model's own line wins this turn in every world (rule 1b,
    /// module doc): the line a value search's other move must beat
    /// ([`hold_against`]) before it replaces the model's move.
    pub hold: Option<Vec<Taken>>,
    pub search_ms: f64,
    pub ms: f64,
}

/// The moves `a` and `b` have in common from the start, by identity.
fn common_prefix(start: &CombatState, a: &[Taken], b: &[Taken]) -> usize {
    let key = |t: &Taken| match *t {
        Taken::Play { uid, target } => format!("{}|{target:?}", card_key(start, uid)),
        other => format!("{other:?}"),
    };
    a.iter()
        .zip(b)
        .take_while(|(x, y)| key(x) == key(y))
        .count()
}

/// `line`, which wins the fight from `start` in the rebuild's world (its
/// end `end`), wins it in every world: it draws and rolls nothing, or
/// [`dominance::wins_everywhere`] proves it (rule 1's own test).
fn certain_win(start: &CombatState, line: &[Taken], end: &CombatState, deadline: Instant) -> bool {
    if line.is_empty() || !won(end) {
        return false;
    }
    if replay::took_from_top(start, end) == 0 && !dominance::touches_rng(start, end) {
        return true;
    }
    let opts = Opts {
        deadline: Some(deadline),
        ..Opts::default()
    };
    dominance::wins_everywhere(start, line, &opts).is_ok()
}

/// Rule 1b (module doc): the held line `hold` (the model's own lethal
/// line, [`LethalRec::hold`]) against another move a value search would
/// play instead: `other` (`None`: end the turn now) with the model's
/// greedy continuation. `Ok(margin)` when the dominance check proves the
/// held line at least as good in every outcome and better in one; the
/// other move then does not replace the model's.
///
/// # Errors
///
/// Why it is not proven (the other move stands).
pub fn hold_against(
    ctx: &Ctx<'_>,
    hold: &[Taken],
    other: Option<Taken>,
    energy_always: bool,
    deadline: Instant,
) -> Result<String, String> {
    if hold.is_empty() {
        return Err("no held line".into());
    }
    let (a_line, a_continuation) = match other {
        Some(t) if hold.first() == Some(&t) => return Err("the same move".into()),
        Some(t) => (vec![t], Continuation::Model),
        None => (Vec::new(), Continuation::Moves(Vec::new())),
    };
    let opts = Opts {
        a_continuation,
        b_continuation: BContinuation::Moves(Vec::new()),
        deadline: Some(deadline),
        energy_always,
        ..Opts::default()
    };
    let c = dominance::dominates(ctx, &a_line, hold, &opts);
    match c.verdict {
        Verdict::Dominant { margin } => Ok(margin),
        Verdict::NotDominant { reason } | Verdict::NotProven { reason } => Err(reason),
    }
}

/// The lethal rule (module doc): `a_line` is the model's line, `exact`
/// says its continuation is the end of the turn in every world.
#[must_use]
pub fn lethal(
    ctx: &Ctx<'_>,
    a_line: &[Taken],
    exact: bool,
    cfg: &Cfg,
    deadline: Instant,
) -> LethalRec {
    let t0 = Instant::now();
    let mut rec = LethalRec::default();
    let start = ctx.start;
    let done = |mut rec: LethalRec| {
        rec.ms = ms_since(t0);
        rec
    };
    if let Some(end) = replayed(start, a_line).filter(won) {
        rec.skip = Some("the model's line wins".into());
        if certain_win(start, a_line, &end, deadline) {
            rec.hold = Some(a_line.to_vec());
        }
        return done(rec);
    }
    let search = search_lethal(start, cfg, deadline);
    rec.found = search.found.len();
    rec.nodes = search.nodes;
    rec.complete = search.complete;
    rec.search_ms = search.ms;
    if search.found.is_empty() {
        rec.skip = Some(if Instant::now() > deadline {
            dominance::BUDGET.into()
        } else {
            "no lethal line".into()
        });
        return done(rec);
    }
    let mut lines = search.found;
    let prefix = |f: &Found| common_prefix(start, &f.moves, a_line);
    lines.sort_by_key(|f| {
        (
            f.potions,
            std::cmp::Reverse(f.end.player.current_hp),
            std::cmp::Reverse(prefix(f)),
            f.moves.len(),
        )
    });
    // One that no other beats on what outlives the fight.
    let mut best = 0;
    for _ in 0..lines.len() {
        let next = (0..lines.len()).find(|&j| {
            j != best
                && dominance::persistent_ge(&lines[best].end, &lines[j].end)
                    .is_ok_and(|b| !b.is_empty())
        });
        match next {
            Some(j) => best = j,
            None => break,
        }
    }
    let first = lines.remove(best);
    lines.insert(0, first);
    rec.potion_only = lines.iter().all(|f| f.potions > 0);
    let opts = Opts {
        a_continuation: if exact {
            Continuation::Moves(Vec::new())
        } else {
            Continuation::Model
        },
        b_continuation: BContinuation::Moves(Vec::new()),
        deadline: Some(deadline),
        energy_always: cfg.energy_always,
        ..Opts::default()
    };
    let mut skip = None;
    for f in lines.iter().take(3) {
        if Instant::now() > deadline {
            skip = Some(dominance::BUDGET.to_string());
            break;
        }
        // A line that draws or rolls wins in every world, or is no lethal.
        let random =
            replay::took_from_top(start, &f.end) > 0 || dominance::touches_rng(start, &f.end);
        if random {
            let wopts = Opts {
                deadline: Some(deadline),
                ..Opts::default()
            };
            if let Err(why) = dominance::wins_everywhere(start, &f.moves, &wopts) {
                skip = Some(format!("not lethal in every world: {why}"));
                continue;
            }
        }
        rec.line = Some(f.moves.clone());
        rec.potions = f.potions;
        rec.rock = f.rock;
        let c = dominance::dominates(ctx, a_line, &f.moves, &opts);
        match c.verdict {
            Verdict::Dominant { margin } => {
                if c.stats.outcomes > 0 && c.stats.a_ends == c.stats.outcomes {
                    skip = Some("the model's line wins".into());
                    break;
                }
                rec.fired = true;
                rec.margin = Some(margin);
                skip = None;
                break;
            }
            Verdict::NotDominant { reason } | Verdict::NotProven { reason } => {
                let potion = f.potions > 0 && reason.contains("potion");
                let budget = reason == dominance::BUDGET;
                skip = Some(if potion {
                    format!("a potion: {reason}")
                } else {
                    reason
                });
                if budget {
                    break;
                }
            }
        }
    }
    if !rec.fired {
        rec.skip = skip.or_else(|| Some("no line kept".into()));
        if !rec
            .skip
            .as_deref()
            .is_some_and(|s| s.starts_with("a potion"))
        {
            rec.potion_only = false;
        }
    } else {
        rec.potion_only = false;
    }
    done(rec)
}

// ─────────────────────────────── rule 2 ───────────────────────────────

/// The reorder rule's record.
#[derive(Clone, Debug, Default)]
pub struct ReorderRec {
    /// Units permuted (the plan's and the tail's).
    pub units: usize,
    pub tail: usize,
    /// Candidates generated, left after the replay and the dedup, past
    /// the screen, and given the full check.
    pub candidates: usize,
    pub distinct: usize,
    pub screened: usize,
    pub checked: usize,
    pub dominant: usize,
    pub fired: bool,
    /// The new line, and its units in the combined list's indices.
    pub line: Option<Vec<Taken>>,
    pub order: Vec<usize>,
    pub retargets: usize,
    pub margin: Option<String>,
    /// Why none is advised (`None` when one is).
    pub stop: Option<String>,
    /// Swap candidates generated, and of the distinct ones, those past the
    /// screen ([`Cfg::swap`]).
    pub swap_candidates: usize,
    pub swap_screened: usize,
    /// The advised line swaps a card (`order` then indexes the swapped
    /// units: the combined list with `out`'s unit holding `in`'s play).
    pub swap: Option<Swap>,
    pub ms: f64,
}

/// A card swap: the play of `out` (unit `unit` of the combined list)
/// replaced by a play of `inn`, a card in hand the model's line leaves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Swap {
    pub unit: usize,
    pub out: CardUid,
    pub inn: CardUid,
}

/// A candidate: the units in this order, the targeted units' targets.
#[derive(Clone, Debug)]
pub(crate) struct Cand {
    pub(crate) order: Vec<usize>,
    pub(crate) targets: Vec<Option<u8>>,
    pub(crate) dist: usize,
    /// Targets changed from the units' own.
    pub(crate) retargets: usize,
    /// The swap its units carry (`None`: the model's units).
    pub(crate) swap: Option<Swap>,
}

fn permutations(n: usize) -> Vec<Vec<usize>> {
    fn walk(cur: &mut Vec<usize>, used: &mut [bool], out: &mut Vec<Vec<usize>>) {
        if cur.len() == used.len() {
            out.push(cur.clone());
            return;
        }
        for i in 0..used.len() {
            if !used[i] {
                used[i] = true;
                cur.push(i);
                walk(cur, used, out);
                cur.pop();
                used[i] = false;
            }
        }
    }
    let mut out = Vec::new();
    walk(&mut Vec::new(), &mut vec![false; n], &mut out);
    out
}

fn inversions(p: &[usize]) -> usize {
    let mut n = 0;
    for i in 0..p.len() {
        for j in i + 1..p.len() {
            if p[i] > p[j] {
                n += 1;
            }
        }
    }
    n
}

/// A unit's first move's target (a targeted play or potion).
fn target_of(u: &Unit) -> Option<Option<u8>> {
    match u.actions.first()? {
        Taken::Play { target, .. } | Taken::Potion { target, .. } => Some(*target),
        _ => None,
    }
}

fn with_target(u: &Unit, t: Option<u8>) -> Vec<Taken> {
    let mut a = u.actions.clone();
    if let Some(Taken::Play { target, .. } | Taken::Potion { target, .. }) = a.first_mut() {
        *target = t;
    }
    a
}

pub(crate) fn moves_of(units: &[Unit], c: &Cand) -> Vec<Taken> {
    c.order
        .iter()
        .flat_map(|&i| with_target(&units[i], c.targets[i]))
        .collect()
}

/// The candidates around the model's line (module doc), closest first;
/// `base`: the distance the units already carry (1 for a swap). The
/// model's own order and targets are left out when `base` is 0.
pub(crate) fn candidates(
    start: &CombatState,
    units: &[Unit],
    cap: usize,
    base: usize,
    swap: Option<Swap>,
) -> Vec<Cand> {
    let n = units.len().min(MAX_PERMUTED);
    let living: Vec<u8> = start
        .enemy_uids
        .iter()
        .enumerate()
        .filter(|(_, u)| {
            start
                .creatures
                .iter()
                .any(|c| c.id == u.0 && c.current_hp > 0)
        })
        .filter_map(|(i, _)| u8::try_from(i).ok())
        .collect();
    let orig: Vec<Option<u8>> = units.iter().map(|u| target_of(u).flatten()).collect();
    // The target choices of each unit: its own first, then every other
    // living enemy (for a targeted unit with more than one).
    let choices: Vec<Vec<Option<u8>>> = units
        .iter()
        .map(|u| match target_of(u) {
            Some(Some(t)) if living.len() > 1 => {
                let mut v = vec![Some(t)];
                v.extend(living.iter().filter(|&&x| x != t).map(|&x| Some(x)));
                v
            }
            _ => vec![target_of(u).flatten()],
        })
        .collect();
    let mut assigns: Vec<Vec<Option<u8>>> = vec![Vec::new()];
    for ch in &choices {
        let mut next = Vec::new();
        for a in &assigns {
            for &t in ch {
                let mut x = a.clone();
                x.push(t);
                next.push(x);
            }
        }
        assigns = next;
        if assigns.len() > 4096 {
            // Too many: at most one target changed.
            assigns = std::iter::once(orig.clone())
                .chain((0..units.len()).flat_map(|i| {
                    let orig = orig.clone();
                    choices[i].iter().skip(1).map(move |&t| {
                        let mut x = orig.clone();
                        x[i] = t;
                        x
                    })
                }))
                .collect();
            break;
        }
    }
    let mut out = Vec::new();
    for p in permutations(n) {
        let mut order = p.clone();
        order.extend(n..units.len());
        for a in &assigns {
            let changed = a.iter().zip(&orig).filter(|(x, y)| x != y).count();
            let dist = base + inversions(&p) + changed;
            if dist == 0 {
                continue;
            }
            out.push(Cand {
                order: order.clone(),
                targets: a.clone(),
                dist,
                retargets: changed,
                swap,
            });
        }
    }
    out.sort_by_key(|c| c.dist);
    out.truncate(cap);
    out
}

/// A card a swap may bring in: playable, not X-cost, neither Retain nor
/// Exhaust.
fn swappable_in(st: &CombatState, uid: CardUid) -> bool {
    use sts2_core::card_effects::{card_exhausts_inst, card_retain_inst, card_unplayable_inst};
    sts2_core::card_by_uid(&st.cards, uid).is_some_and(|c| {
        !c.is_x_cost()
            && c.base_cost() >= 0
            && !card_unplayable_inst(c)
            && !card_retain_inst(c)
            && !card_exhausts_inst(c)
    })
}

/// The swapped unit lists of `all` (module doc, card swaps): for each play
/// of the line, each identity of a hand card no unit plays that may come
/// in for it.
pub(crate) fn swaps(start: &CombatState, all: &[Unit]) -> Vec<(Swap, Vec<Unit>)> {
    let played: Vec<CardUid> = all
        .iter()
        .flat_map(|u| u.actions.iter())
        .filter_map(|t| match *t {
            Taken::Play { uid, .. } => Some(uid),
            _ => None,
        })
        .collect();
    let spare: Vec<CardUid> = start
        .player
        .hand
        .iter()
        .copied()
        .filter(|u| !played.contains(u) && swappable_in(start, *u))
        .collect();
    if spare.is_empty() {
        return Vec::new();
    }
    // Each spare card's legal targets at the start.
    let targets = |uid: CardUid| -> Vec<Option<u8>> {
        let mut v = Vec::new();
        for a in sts2_core::legal_actions(start) {
            if let Action::PlayCard { hand_index, target } = a {
                if start.player.hand.get(usize::from(hand_index)) == Some(&uid)
                    && !v.contains(&target)
                {
                    v.push(target);
                }
            }
        }
        v
    };
    let mut out = Vec::new();
    let mut st = start.clone();
    for (i, u) in all.iter().enumerate() {
        if let Some(&Taken::Play { uid: x, target: xt }) = u.actions.first() {
            let x_ok = sts2_core::card_by_uid(&st.cards, x).is_some_and(|c| !c.is_x_cost());
            if x_ok && st.player.hand.contains(&x) {
                let cx = sts2_core::hooks::effective_card_cost(&st, x);
                let mut seen: Vec<String> = Vec::new();
                for &y in &spare {
                    if !st.player.hand.contains(&y)
                        || sts2_core::hooks::effective_card_cost(&st, y) > cx
                    {
                        continue;
                    }
                    let key = card_key(start, y);
                    if seen.contains(&key) {
                        continue;
                    }
                    seen.push(key);
                    let ts = targets(y);
                    let Some(&first) = ts.first() else {
                        continue;
                    };
                    let target = if ts.contains(&xt) { xt } else { first };
                    let mut units = all.to_vec();
                    units[i] = Unit {
                        actions: vec![Taken::Play { uid: y, target }],
                        steps: 1,
                        drew: 0,
                    };
                    out.push((
                        Swap {
                            unit: i,
                            out: x,
                            inn: y,
                        },
                        units,
                    ));
                }
            }
        }
        for &t in &u.actions {
            if replay::exec(&mut st, t).is_err() {
                return out;
            }
        }
    }
    out
}

pub(crate) fn key_of(st: &CombatState) -> u64 {
    let relax = !sts2_mcts::dominance::order_is_observable(st);
    use std::hash::{Hash, Hasher};
    let c = replay::canon(st, relax);
    let mut h = std::collections::hash_map::DefaultHasher::new();
    sts2_core::state_hash(&c).hash(&mut h);
    replay::power_view(st).hash(&mut h);
    format!("{:?}", c.player.fool).hash(&mut h);
    h.finish()
}

/// The reorder rule (module doc). `units`: the model's line (draw-first
/// order); `tail`: the model's next moves after it in the rebuild's
/// world; `exact`: the line is the whole turn and draws and rolls nothing.
#[must_use]
pub fn reorder(
    ctx: &Ctx<'_>,
    units: &[Unit],
    tail: &[Taken],
    exact: bool,
    cfg: &Cfg,
    deadline: Instant,
) -> ReorderRec {
    let t0 = Instant::now();
    let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        reorder_inner(ctx, units, tail, exact, cfg, deadline)
    }));
    let mut rec = got.unwrap_or_else(|_| ReorderRec {
        stop: Some("the engine panicked".into()),
        ..ReorderRec::default()
    });
    rec.ms = ms_since(t0);
    rec
}

fn reorder_inner(
    ctx: &Ctx<'_>,
    units: &[Unit],
    tail: &[Taken],
    exact: bool,
    cfg: &Cfg,
    deadline: Instant,
) -> ReorderRec {
    let start = ctx.start;
    let mut all: Vec<Unit> = units.to_vec();
    all.extend(tail.iter().map(|&t| Unit {
        actions: vec![t],
        steps: 1,
        drew: 0,
    }));
    let mut rec = ReorderRec {
        units: all.len(),
        tail: tail.len(),
        ..ReorderRec::default()
    };
    let a_line = flatten(units);
    let a_full = flatten(&all);
    let Some(a_end) = replayed(start, &a_full) else {
        rec.stop = Some("the model's line does not replay".into());
        return rec;
    };
    let cands = candidates(start, &all, cfg.max_candidates, 0, None);
    rec.candidates = cands.len();
    // (candidate, its moves): the plain reorders, then the swaps.
    let mut gen: Vec<(Cand, Vec<Taken>)> = cands
        .into_iter()
        .map(|c| {
            let m = moves_of(&all, &c);
            (c, m)
        })
        .collect();
    if cfg.swap {
        let mut sw: Vec<(Cand, Vec<Taken>)> = Vec::new();
        for (s, su) in swaps(start, &all) {
            for c in candidates(start, &su, cfg.max_swap_candidates, 1, Some(s)) {
                let m = moves_of(&su, &c);
                sw.push((c, m));
            }
        }
        sw.sort_by_key(|(c, _)| c.dist);
        sw.truncate(cfg.max_swap_candidates);
        rec.swap_candidates = sw.len();
        gen.extend(sw);
    }
    if gen.is_empty() {
        rec.stop = Some("nothing to reorder".into());
        return rec;
    }
    let a_key = key_of(&a_end);
    let mut keys = vec![a_key];
    let mut distinct = Vec::new();
    for (c, moves) in gen {
        if Instant::now() > deadline {
            rec.stop = Some(dominance::BUDGET.into());
            return rec;
        }
        let Some(end) = replayed(start, &moves) else {
            continue;
        };
        let k = key_of(&end);
        if keys.contains(&k) {
            continue;
        }
        keys.push(k);
        distinct.push((c, moves));
    }
    rec.distinct = distinct.len();
    if distinct.is_empty() {
        rec.stop = Some("every order ends the same".into());
        return rec;
    }
    let bare = Ctx { start, model: None };
    let screen_opts = Opts {
        a_continuation: Continuation::Moves(Vec::new()),
        b_continuation: BContinuation::CopyA,
        deadline: Some(deadline),
        energy_always: cfg.energy_always,
        ..Opts::default()
    };
    let full_opts = Opts {
        a_continuation: Continuation::Model,
        ..screen_opts.clone()
    };
    let final_is_screen = exact && tail.is_empty();
    // Past the screen: up to 8 plain reorders, then up to 8 swaps.
    let mut passed: Vec<(Cand, Vec<Taken>, String)> = Vec::new();
    let mut stop = None;
    let (mut plain, mut swapped) = (0usize, 0usize);
    for (c, moves) in &distinct {
        let is_swap = c.swap.is_some();
        if (is_swap && swapped >= 8) || (!is_swap && plain >= 8) {
            if plain >= 8 && (swapped >= 8 || !cfg.swap) {
                break;
            }
            continue;
        }
        let s = dominance::dominates(&bare, &a_full, moves, &screen_opts);
        match s.verdict {
            Verdict::Dominant { margin } => {
                if is_swap {
                    swapped += 1;
                    rec.swap_screened += 1;
                } else {
                    plain += 1;
                }
                rec.screened += 1;
                passed.push((c.clone(), moves.clone(), margin));
            }
            Verdict::NotProven { reason } if reason == dominance::BUDGET => {
                stop = Some(reason);
                break;
            }
            _ => {}
        }
    }
    let mut dominant: Vec<(Cand, Vec<Taken>, String)> = Vec::new();
    if final_is_screen {
        dominant = passed.clone();
    } else {
        for (c, moves, _) in &passed {
            if Instant::now() > deadline {
                stop = Some(dominance::BUDGET.into());
                break;
            }
            rec.checked += 1;
            let v = dominance::dominates(ctx, &a_line, moves, &full_opts);
            match v.verdict {
                Verdict::Dominant { margin } => {
                    dominant.push((c.clone(), moves.clone(), margin));
                    break;
                }
                Verdict::NotProven { reason } if reason == dominance::BUDGET => {
                    stop = Some(reason);
                    break;
                }
                Verdict::NotDominant { reason } | Verdict::NotProven { reason } => {
                    stop = Some(reason);
                }
            }
        }
    }
    rec.dominant = dominant.len();
    let Some(mut best) = dominant.first().cloned() else {
        rec.stop = stop.or_else(|| Some("no order dominates".into()));
        return rec;
    };
    // One no other dominant candidate dominates (each checked as the screen).
    for (c, moves, margin) in passed.iter() {
        if Instant::now() > deadline {
            break;
        }
        if moves == &best.1 {
            continue;
        }
        let v = dominance::dominates(&bare, &best.1, moves, &screen_opts);
        if !v.verdict.is_dominant() {
            continue;
        }
        if !final_is_screen {
            let w = dominance::dominates(ctx, &a_line, moves, &full_opts);
            if !w.verdict.is_dominant() {
                continue;
            }
        }
        best = (c.clone(), moves.clone(), margin.clone());
    }
    rec.retargets = best.0.retargets;
    rec.fired = true;
    rec.swap = best.0.swap;
    rec.order = best.0.order.clone();
    rec.line = Some(best.1);
    rec.margin = Some(best.2);
    rec
}

/// The rules' outcome on one decision.
#[derive(Clone, Debug, Default)]
pub struct RulesOut {
    pub lethal: Option<LethalRec>,
    pub draw_first: Option<crate::draw_first::Verdict>,
    pub reorder: Option<ReorderRec>,
    /// The next-turn lethal rule's record ([`crate::rule_next_lethal`]).
    pub next_lethal: Option<crate::rule_next_lethal::NextLethalRec>,
    /// The units rule 2 permuted (the line's in draw-first order, then the
    /// tail's), for the plan.
    pub reorder_units: Vec<Unit>,
    /// The model's moves past its plan that rule 2 took (`reorder_units`'
    /// last ones).
    pub tail: usize,
    /// The plan's line is the whole turn (it ended the turn) and draws and
    /// rolls nothing.
    pub exact: bool,
    pub ms: f64,
}

impl RulesOut {
    /// The line a rule advises, and which.
    #[must_use]
    pub fn fired(&self) -> Option<(&'static str, &[Taken])> {
        if let Some(l) = self.lethal.as_ref().filter(|l| l.fired) {
            return l.line.as_deref().map(|m| ("lethal", m));
        }
        if let Some(r) = self.reorder.as_ref().filter(|r| r.fired) {
            return r.line.as_deref().map(|m| ("reorder", m));
        }
        if let Some(r) = self.next_lethal.as_ref().filter(|r| r.fired) {
            return r.line.as_deref().map(|m| ("next_turn_lethal", m));
        }
        None
    }
}

/// The rules in order on the model's plan line `line` from `ctx.start`
/// (`ended_turn`: the plan reached its end of turn): rule 1; unless it
/// fires, draw-first, then rule 2 on draw-first's order; unless it fires
/// and when rule 1 found no lethal line, the next-turn lethal rule on the
/// same units.
#[must_use]
pub fn run(ctx: &Ctx<'_>, line: &Line, ended_turn: bool, cfg: &Cfg) -> RulesOut {
    let t0 = Instant::now();
    let deadline = after(t0, cfg.budget_ms);
    let start = ctx.start;
    let mut out = RulesOut::default();
    let a_line = flatten(&line.units);
    let quiet = !line.units.is_empty()
        && line.units.iter().all(|u| u.drew == 0)
        && replayed(start, &a_line).is_some_and(|e| !dominance::touches_rng(start, &e));
    out.exact = ended_turn && quiet;
    if cfg.lethal && start.pending_choice.is_none() {
        let rec = lethal(ctx, &a_line, out.exact, cfg, deadline);
        let fired = rec.fired;
        out.lethal = Some(rec);
        if fired {
            out.ms = ms_since(t0);
            return out;
        }
    }
    let mut units = line.units.clone();
    if cfg.draw_first {
        if let Some(v) = crate::draw_first::check(start, line) {
            if v.moved_by > 0 {
                let order = v.order();
                units = order.iter().map(|&i| line.units[i].clone()).collect();
            }
            out.draw_first = Some(v);
        }
    }
    let rule2 = cfg.reorder || cfg.next_lethal;
    if rule2 && !units.is_empty() && start.pending_choice.is_none() {
        // The plan stopped at a draw card before the turn's end: the
        // model's next moves in the rebuild's world, of cards in hand now,
        // drawing and rolling nothing.
        let mut tail = Vec::new();
        let last_drew = line.units.last().is_some_and(|u| u.drew > 0);
        if !ended_turn && last_drew {
            if let Some(m) = ctx.model.as_ref() {
                let got = dominance::greedy_moves(m, &a_line, MAX_TAIL, Some(deadline))
                    .unwrap_or_else(|e| {
                        if replay::debug() {
                            eprintln!("RULES tail: {e}");
                        }
                        Vec::new()
                    });
                if replay::debug() {
                    eprintln!("RULES tail moves {got:?}");
                }
                if let Some(mut st) = replayed(start, &flatten(&units)) {
                    for t in got {
                        let in_hand = match t {
                            Taken::Play { uid, .. } => start.player.hand.contains(&uid),
                            Taken::Potion { .. } => true,
                            _ => false,
                        };
                        if !in_hand {
                            break;
                        }
                        let before = st.clone();
                        if replay::exec(&mut st, t).is_err()
                            || replay::took_from_top(&before, &st) > 0
                            || dominance::touches_rng(&before, &st)
                            || st.is_over
                            || st.pending_choice.is_some()
                        {
                            break;
                        }
                        tail.push(t);
                    }
                }
            }
        }
        let mut all = units.clone();
        all.extend(tail.iter().map(|&t| Unit {
            actions: vec![t],
            steps: 1,
            drew: 0,
        }));
        out.reorder_units = all;
        out.tail = tail.len();
        if cfg.reorder {
            out.reorder = Some(reorder(ctx, &units, &tail, out.exact, cfg, deadline));
        }
        let reordered = out.reorder.as_ref().is_some_and(|r| r.fired);
        let no_lethal = out.lethal.as_ref().is_none_or(|l| l.found == 0);
        if cfg.next_lethal && !reordered && no_lethal {
            out.next_lethal = Some(crate::rule_next_lethal::next_lethal(
                ctx, &units, &tail, out.exact, cfg, deadline,
            ));
        }
    }
    out.ms = ms_since(t0);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permutations_and_their_distance() {
        let p = permutations(3);
        assert_eq!(p.len(), 6);
        assert_eq!(inversions(&[0, 1, 2]), 0);
        assert_eq!(inversions(&[2, 1, 0]), 3);
        assert_eq!(permutations(6).len(), 720);
    }

    // ───────────────────── rule 1b: hold the model's lethal ─────────────────────

    use sts2_core::{cards::CardId as C, potions::PotionKind as K, CombatPhase, MonsterKind as M};

    fn scope() -> sts2_e2e::build::Scope {
        sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0)
    }

    fn card(id: C) -> sts2_core::cards::Card {
        let v = sts2_core::GameVersion::V0_114_0;
        let spec = sts2_content::cards::spec_index::spec_for_card_id(id).expect("spec");
        let spec = sts2_content::cards::v0111::spec_for(spec, v);
        let mut c = sts2_content::cards::status::card_from_spec(&spec);
        c.normalize_for_version(v);
        c
    }

    /// The Fool's starter deck against `roster` (an elite room), round 1's
    /// play phase, hand `hand`, no relics or potions.
    fn fool_vs(roster: &[(M, i32)], hand: &[C], energy: i32) -> CombatState {
        use sts2_content::monster_dispatch::MonsterSpawnArgs;
        sts2_advisor::serve::install_engine();
        let mut rs = sts2_core::RunState {
            current_hp: 40,
            max_hp: 80,
            rng: sts2_core::run_rng_set::RunRngSet::new(19),
            character_id: sts2_core::potions::CharacterId::Fool,
            game_version: sts2_core::GameVersion::V0_114_0,
            ..sts2_core::RunState::default()
        };
        sts2_content::run_callbacks::populate_starter_deck(
            &mut rs,
            sts2_core::potions::CharacterId::Fool,
        );
        let roster: Vec<_> = roster
            .iter()
            .map(|&(k, hp)| (k, MonsterSpawnArgs::None, hp))
            .collect();
        let mut s = sts2_content::run_bridge::enter_combat_from_roster(
            &rs,
            &roster,
            sts2_core::RoomType::Elite,
        );
        assert_eq!(s.phase, CombatPhase::PlayerPlayPhase);
        let old = std::mem::take(&mut s.player.hand);
        s.player.draw.extend(old);
        for &id in hand {
            sts2_core::card_effects::spawn_card_into_hand(&mut s, card(id));
        }
        s.relics.clear();
        s.player.potions.clear();
        s.player.potion_slot_indices.clear();
        s.player.energy = energy;
        sts2_core::fool::sync_shoot_slot(&mut s);
        sts2_core::fool::fool_mut(&mut s);
        s
    }

    fn set_enemy(s: &mut CombatState, i: usize, hp: i32, block: i32) {
        let id = s.enemy_uids[i].0;
        let e = s.creatures.iter_mut().find(|c| c.id == id).expect("enemy");
        e.current_hp = hp;
        e.block = block;
    }

    fn play_of(s: &CombatState, id: C, target: Option<u8>) -> Taken {
        let uid = s
            .player
            .hand
            .iter()
            .copied()
            .find(|&u| sts2_core::card_by_uid(&s.cards, u).is_some_and(|c| c.card_id == id))
            .expect("in hand");
        Taken::Play { uid, target }
    }

    fn far() -> Instant {
        Instant::now() + Duration::from_secs(20)
    }

    /// W1 seed 19, floor 9 (Phantasmal Gardeners, elite): the model's line
    /// already kills the last Gardener, so rule 1 advises nothing, and the
    /// AD search ended the turn instead with the Gardener at 1 HP. The
    /// record now holds the model's line, and the held kill is proven
    /// better than ending the turn.
    #[test]
    fn seed19_floor9_the_models_kill_is_held_against_the_end_of_turn() {
        let _s = scope();
        let mut s = fool_vs(
            &[(M::PhantasmalGardener, 28)],
            &[C::StrikeFool, C::DefendFool],
            1,
        );
        set_enemy(&mut s, 0, 1, 0);
        let strike = play_of(&s, C::StrikeFool, Some(0));
        let ctx = Ctx {
            start: &s,
            model: None,
        };
        let rec = lethal(&ctx, &[strike], true, &Cfg::default(), far());
        assert!(!rec.fired);
        assert_eq!(rec.skip.as_deref(), Some("the model's line wins"));
        let hold = rec.hold.expect("the model's certain kill is held");
        assert_eq!(hold, vec![strike]);
        // The search's end of turn does not replace it ...
        let margin = hold_against(&ctx, &hold, None, false, far()).expect("proven");
        assert!(margin.contains("fight won"), "{margin}");
        // ... and the model's own move is no other move.
        assert!(hold_against(&ctx, &hold, Some(strike), false, far()).is_err());
    }

    /// The Gardener's Skittish block (seed 19's 12 HP Gardener took a hit
    /// and blocked 7): the model's two-card kill through it is held, and a
    /// one-card kill is no strictly better (equal) line.
    #[test]
    fn a_multi_card_kill_through_skittish_is_held() {
        let _s = scope();
        let mut s = fool_vs(
            &[(M::PhantasmalGardener, 28)],
            &[C::StrikeFool, C::StrikeFool, C::DefendFool],
            2,
        );
        set_enemy(&mut s, 0, 7, 0);
        let first = play_of(&s, C::StrikeFool, Some(0));
        let mut after = s.clone();
        replay::exec(&mut after, first).expect("plays");
        if won(&after) {
            // One strike kills: the one-move line is the model's.
            return;
        }
        let second = after
            .player
            .hand
            .iter()
            .copied()
            .find(|&u| {
                sts2_core::card_by_uid(&after.cards, u).is_some_and(|c| c.card_id == C::StrikeFool)
            })
            .map(|uid| Taken::Play {
                uid,
                target: Some(0),
            })
            .expect("the second strike");
        let line = [first, second];
        let ctx = Ctx {
            start: &s,
            model: None,
        };
        let rec = lethal(&ctx, &line, true, &Cfg::default(), far());
        if replayed(&s, &line).is_some_and(|e| won(&e)) {
            assert_eq!(rec.hold.as_deref(), Some(&line[..]));
            assert!(hold_against(&ctx, &line, None, false, far()).is_ok());
        } else {
            assert!(rec.hold.is_none());
        }
    }

    /// A model line that does not win is never held (rule 1 proper decides).
    #[test]
    fn a_line_that_does_not_win_is_not_held() {
        let _s = scope();
        let mut s = fool_vs(
            &[(M::PhantasmalGardener, 28)],
            &[C::StrikeFool, C::DefendFool],
            1,
        );
        set_enemy(&mut s, 0, 1, 0);
        let defend = play_of(&s, C::DefendFool, None);
        let ctx = Ctx {
            start: &s,
            model: None,
        };
        let rec = lethal(&ctx, &[defend], true, &Cfg::default(), far());
        assert!(rec.hold.is_none());
        assert!(rec.fired, "{:?}", rec.skip);
        // No held line: nothing to check.
        assert!(hold_against(&ctx, &[], None, false, far()).is_err());
    }

    /// A search move that also wins but drinks a potion: the held line
    /// keeps the potion, so it is strictly better (potions).
    #[test]
    fn the_held_kill_beats_a_potion_kill() {
        let _s = scope();
        let mut s = fool_vs(&[(M::PhantasmalGardener, 28)], &[C::StrikeFool], 1);
        set_enemy(&mut s, 0, 1, 0);
        s.player.potions.push(K::FirePotion);
        let strike = play_of(&s, C::StrikeFool, Some(0));
        let potion = Taken::Potion {
            belt: 0,
            target: Some(0),
        };
        let mut p = s.clone();
        replay::exec(&mut p, potion).expect("drinks");
        assert!(won(&p), "the fire potion kills");
        let ctx = Ctx {
            start: &s,
            model: None,
        };
        let rec = lethal(&ctx, &[strike], true, &Cfg::default(), far());
        let hold = rec.hold.expect("held");
        // The potion kill ends the fight too: compared on what outlives it.
        let a_line = [potion];
        let opts = Opts {
            a_continuation: Continuation::Moves(Vec::new()),
            b_continuation: BContinuation::Moves(Vec::new()),
            deadline: Some(far()),
            ..Opts::default()
        };
        let c = dominance::dominates(&ctx, &a_line, &hold, &opts);
        assert!(
            matches!(c.verdict, Verdict::Dominant { .. }),
            "{:?}",
            c.verdict
        );
    }
}
