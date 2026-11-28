//! The next-turn lethal rule, the minimal version: when no line ends the
//! fight this turn, block instead of attacking if the kill comes next turn
//! either way.
//!
//! # The argument
//!
//! The model's line A attacks; a line B swaps one of A's Attacks for a
//! block card. The dominance check fails because B leaves an enemy with
//! more HP, and nothing else: B takes less of the enemy turn. If B then
//! kills at the start of its next turn, before the enemies act again, the
//! enemy's HP no longer matters: A cannot end the fight this turn (rule 1
//! found no lethal line, and A ending it in its own turn is "not
//! dominant"), so the fight ends next turn at the soonest in A as well, and
//! what is compared is what outlives the fight: B's after its kill against
//! A's after this turn's enemy turn (`dominance`'s fight-ending
//! comparison). Only B's next turn is searched.
//!
//! # When it is tried
//!
//! * rule 1 found no lethal line, and rule 2 did not fire;
//! * B is one of rule 2's card swaps ([`crate::rules`], same or lower
//!   cost) with an Attack out and a card that gains block in (the card's
//!   `GainsBlock`), in the swap's orders and targets;
//! * the strict check with the turn ended right after both lines fails on
//!   an enemy's HP alone ([`dominance::is_enemy_hp`], its own reason).
//!
//! The candidate is then checked as rule 2 checks a swap (the model's
//! continuation for A, copied by B), with [`dominance::Opts::next_lethal`]:
//! every outcome after the enemy turn whose checkpoint 2 fails on an
//! enemy's HP alone is proven by the next-turn kill, every other one is
//! compared as before.
//!
//! # The next-turn kill (one outcome)
//!
//! * B's HP after the enemy turn is strictly above A's.
//! * The next turn's start runs on the engine (draws, energy with Ice
//!   Cream and the like, the draw-count relics and powers, turn-start
//!   effects); it must roll nothing but a reshuffle, and change no living
//!   enemy. A fight with an enemy power that acts at the player's turn
//!   start ([`dominance::TURN_START_REACTORS`]) or Meat on the Bone is not
//!   proven.
//! * The guaranteed cards: those kept in hand, the draw pile when the start
//!   drew all of it, its pinned top cards drawn, the cards the start made.
//!   If any other card the start could have drawn is harmful
//!   ([`dominance::HARMFUL_DRAWS`], afflicted or Slither cards), or a
//!   power reads the drawn cards ([`dominance::DRAW_READERS`]), it is not
//!   proven. No draw is enumerated.
//! * Quick bounds: a sure card's single play that kills at the turn's
//!   energy is the proof's line; else when the sure cards are all Attacks
//!   (no rock to throw) and twice their best single plays fall short of
//!   the enemies' HP and block, it gives up.
//! * Else rule 1's search ([`crate::rules::search_lethal_among`]) over the
//!   sure cards: a kill that drinks no potion (the rock excepted) and draws
//!   and rolls nothing.
//! * The kill must leave every run-long relic counter as the turn's start
//!   had it (a kill that moves one is not proven), and then what outlives
//!   the fight is compared with A's (`dominance::persistent`, A still
//!   fighting), the player's HP strictly higher.
//!
//! Every failure leaves the model's line.

use std::time::Instant;

use sts2_core::cards::CardType;
use sts2_core::{CardUid, CombatState};

use crate::dominance::{self, BContinuation, Continuation, Ctx, NextLethal, Opts, Verdict};
use crate::draw_first::Unit;
use crate::replay::Taken;
use crate::rules::{self, Cfg, Swap};

/// Swap candidates at most (each swap's orders and targets, closest first).
pub const MAX_CANDIDATES: usize = 96;
/// Candidates given the screen, and the full check, at most.
pub const MAX_SCREENED: usize = 8;
pub const MAX_CHECKED: usize = 3;

/// The rule's record.
#[derive(Clone, Debug, Default)]
pub struct NextLethalRec {
    /// Attack-to-block swap candidates, the distinct ones, those whose
    /// screen failed on an enemy's HP alone, and those fully checked.
    pub candidates: usize,
    pub distinct: usize,
    pub enemy_hp: usize,
    pub checked: usize,
    pub fired: bool,
    pub line: Option<Vec<Taken>>,
    pub swap: Option<Swap>,
    pub order: Vec<usize>,
    pub margin: Option<String>,
    /// Why it is not advised (`None` when it is).
    pub stop: Option<String>,
    pub ms: f64,
}

/// An Attack out, a card that gains block in.
fn attack_to_block(st: &CombatState, s: &Swap) -> bool {
    let card = |u: CardUid| sts2_core::card_by_uid(&st.cards, u);
    card(s.out).is_some_and(|c| c.card_type == CardType::Attack)
        && card(s.inn).is_some_and(|c| c.gains_block_for(st.game_version))
}

/// The rule (module doc) on the units rule 2 takes: `units` the model's
/// line, `tail` the model's next moves, `exact` the line is the whole turn
/// and draws and rolls nothing.
#[must_use]
pub fn next_lethal(
    ctx: &Ctx<'_>,
    units: &[Unit],
    tail: &[Taken],
    exact: bool,
    cfg: &Cfg,
    deadline: Instant,
) -> NextLethalRec {
    let t0 = Instant::now();
    let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        inner(ctx, units, tail, exact, cfg, deadline)
    }));
    let mut rec = got.unwrap_or_else(|_| NextLethalRec {
        stop: Some("the engine panicked".into()),
        ..NextLethalRec::default()
    });
    rec.ms = t0.elapsed().as_secs_f64() * 1000.0;
    rec
}

fn inner(
    ctx: &Ctx<'_>,
    units: &[Unit],
    tail: &[Taken],
    exact: bool,
    cfg: &Cfg,
    deadline: Instant,
) -> NextLethalRec {
    let start = ctx.start;
    let mut rec = NextLethalRec::default();
    let mut all: Vec<Unit> = units.to_vec();
    all.extend(tail.iter().map(|&t| Unit {
        actions: vec![t],
        steps: 1,
        drew: 0,
    }));
    let a_line = rules::flatten(units);
    let a_full = rules::flatten(&all);
    let Some(a_end) = rules::replayed(start, &a_full) else {
        rec.stop = Some("the model's line does not replay".into());
        return rec;
    };
    let mut gen: Vec<(rules::Cand, Vec<Unit>)> = Vec::new();
    for (s, su) in rules::swaps(start, &all) {
        if !attack_to_block(start, &s) {
            continue;
        }
        for c in rules::candidates(start, &su, MAX_CANDIDATES, 1, Some(s)) {
            gen.push((c, su.clone()));
        }
    }
    gen.sort_by_key(|(c, _)| c.dist);
    gen.truncate(MAX_CANDIDATES);
    rec.candidates = gen.len();
    if gen.is_empty() {
        rec.stop = Some("no attack-to-block swap".into());
        return rec;
    }
    let mut keys = vec![rules::key_of(&a_end)];
    let mut distinct: Vec<(rules::Cand, Vec<Taken>)> = Vec::new();
    for (c, su) in gen {
        let moves = rules::moves_of(&su, &c);
        let Some(end) = rules::replayed(start, &moves) else {
            continue;
        };
        let k = rules::key_of(&end);
        if keys.contains(&k) {
            continue;
        }
        keys.push(k);
        distinct.push((c, moves));
    }
    rec.distinct = distinct.len();
    let bare = Ctx { start, model: None };
    let screen_opts = Opts {
        a_continuation: Continuation::Moves(Vec::new()),
        b_continuation: BContinuation::CopyA,
        deadline: Some(deadline),
        energy_always: cfg.energy_always,
        ..Opts::default()
    };
    let final_is_screen = exact && tail.is_empty();
    let nl = NextLethal {
        nodes: cfg.lethal_nodes,
        soft_ms: cfg.lethal_soft_ms,
        hard_ms: cfg.lethal_hard_ms,
    };
    let full_opts = Opts {
        a_continuation: if final_is_screen {
            Continuation::Moves(Vec::new())
        } else {
            Continuation::Model
        },
        next_lethal: Some(nl),
        ..screen_opts.clone()
    };
    let full_ctx = if final_is_screen { &bare } else { ctx };
    let mut stop = None;
    for (screened, (c, moves)) in distinct.iter().enumerate() {
        if Instant::now() > deadline {
            stop = Some(dominance::BUDGET.to_string());
            break;
        }
        if screened >= MAX_SCREENED || rec.checked >= MAX_CHECKED {
            break;
        }
        let s = dominance::dominates(&bare, &a_full, moves, &screen_opts);
        match s.verdict {
            Verdict::NotDominant { reason } if dominance::is_enemy_hp(&reason) => {}
            Verdict::NotProven { reason } if reason == dominance::BUDGET => {
                stop = Some(reason);
                break;
            }
            Verdict::Dominant { .. } => continue,
            Verdict::NotDominant { reason } | Verdict::NotProven { reason } => {
                stop.get_or_insert(format!("screen: {reason}"));
                continue;
            }
        }
        rec.enemy_hp += 1;
        rec.checked += 1;
        let v = dominance::dominates(full_ctx, &a_line, moves, &full_opts);
        match v.verdict {
            Verdict::Dominant { margin } if margin.contains("next-turn kill") => {
                rec.fired = true;
                rec.line = Some(moves.clone());
                rec.swap = c.swap;
                rec.order.clone_from(&c.order);
                rec.margin = Some(margin);
                return rec;
            }
            Verdict::Dominant { .. } => {
                stop = Some("dominant without the next-turn kill (rule 2's)".into());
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
    rec.stop = stop.or_else(|| Some("no swap fails on enemy HP alone".into()));
    rec
}
