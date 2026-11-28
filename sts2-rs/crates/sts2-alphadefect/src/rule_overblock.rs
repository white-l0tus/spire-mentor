//! Rule 5: replace a block card the turn does not need with an attack.
//!
//! When the model's move X is a card play that gains block (not an
//! Attack), and the block is not needed (ending the turn now, with the
//! block the player has, loses no HP in the enemy turn: the enemies do not
//! attack, or the block already covers it), each alternative Y of equal or
//! lower energy cost from the hand is tried in its place (Attacks first,
//! then anything; each by the model's probability; of identical copies,
//! one the model's continuation after X does not play), and Y is taken when
//! `dominates(A = [X], B = [Y])` holds: A with the model's greedy
//! continuation, B copying it ([`crate::dominance`], its defaults).
//!
//! The comparison runs through the enemy turn on the engine, so what the
//! block or the attack does there is accounted for without a rule of its
//! own: Thorns hitting back (`Powers/ThornsPower.cs`), Parrying Shield's
//! damage at ten block or more (`Relics/ParryingShield.cs`), Plating,
//! Barricade, an enemy that reacts to a hit (the dominance check's guard
//! says "not proven" there). An alternative the check does not prove
//! dominant is not taken; the first that is, is.
//!
//! The "not needed" test is a cheap gate, not the proof: the enemy turn
//! after ending the turn now, every stream reseeded (a few seeds), the
//! player's HP unchanged and the fight going on in every one.

use std::time::Instant;

use fool_alphadefect_adapter::Host;
use sts2_core::cards::CardType;
use sts2_core::run_manager::{RunAction, RunManager};
use sts2_core::{CombatState, StepResult};

use crate::dominance::{Ctx, Opts, Verdict};
use crate::model::Model;
use crate::replay::{self, card_key, Taken};
use crate::rule_veto::{full, move_at};

/// One alternative the rule checked.
#[derive(Clone, Debug)]
pub struct Tried {
    pub cand: usize,
    pub verdict: Verdict,
    pub ms: f64,
}

/// What the rule did.
#[derive(Clone, Debug, Default)]
pub struct OverOut {
    /// The gate held: X is a block card the turn does not need.
    pub gated: bool,
    /// Why the gate did not hold.
    pub skip: Option<String>,
    pub tried: Vec<Tried>,
    /// The alternative taken (`None`: none dominates).
    pub pick: Option<usize>,
    pub margin: Option<String>,
    pub stop: Option<String>,
    pub ms: f64,
}

/// The rule's knobs.
#[derive(Clone, Debug)]
pub struct Cfg {
    pub max_alts: usize,
    pub budget_ms: f64,
    /// Enemy-turn seeds of the gate.
    pub gate_seeds: u64,
    pub opts: Opts,
}

impl Default for Cfg {
    fn default() -> Self {
        Self {
            max_alts: 4,
            budget_ms: 500.0,
            gate_seeds: 4,
            opts: crate::rule_veto::rule_opts(),
        }
    }
}

/// Ending the turn now loses no HP (every stream reseeded, `seeds` times):
/// the enemies do not attack, or the block covers it.
#[must_use]
pub fn block_unneeded(st: &CombatState, seeds: u64) -> bool {
    let hp = |s: &CombatState| s.player.current_hp;
    (0..seeds).all(|e| {
        let mut s = st.clone();
        crate::dominance::reseed(&mut s, crate::dominance::mix(0x0B10_C4ED, e));
        for phase in 0..sts2_core::combat_loop::END_TURN_PHASE_COUNT - 1 {
            if !matches!(
                sts2_core::combat_loop::end_turn_phase(&mut s, phase),
                StepResult::Advanced
            ) || s.is_over
            {
                return false;
            }
        }
        hp(&s) >= hp(st)
    })
}

/// Energy a play spends, and the block it gains, on a copy of `st`.
fn play_effect(st: &CombatState, t: Taken) -> Option<(i32, i32)> {
    let mut s = st.clone();
    replay::exec(&mut s, t).ok()?;
    Some((
        st.player.energy - s.player.energy,
        s.player.block - st.player.block,
    ))
}

/// Rule 5 for host candidate `x` (the model's move) at `rm`.
#[must_use]
pub fn check(
    model: &Model,
    host: &Host,
    rm: &RunManager,
    probs: &[f64],
    x: usize,
    cfg: &Cfg,
) -> OverOut {
    let t0 = Instant::now();
    let mut out = OverOut::default();
    let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run(model, host, rm, probs, x, cfg, &mut out);
    }));
    if got.is_err() {
        out.pick = None;
        out.stop = Some("the engine panicked".into());
    }
    out.ms = t0.elapsed().as_secs_f64() * 1000.0;
    out
}

fn run(
    model: &Model,
    host: &Host,
    rm: &RunManager,
    probs: &[f64],
    x: usize,
    cfg: &Cfg,
    out: &mut OverOut,
) {
    let t0 = Instant::now();
    let Some(st) = rm
        .combat
        .as_ref()
        .filter(|c| !c.is_over && c.pending_choice.is_none())
    else {
        out.skip = Some("not at a play".into());
        return;
    };
    let Some(tx @ Taken::Play { uid: ux, .. }) = move_at(host, rm, x) else {
        out.skip = Some("not a card play".into());
        return;
    };
    let card = |u| sts2_core::card_by_uid(&st.cards, u);
    if card(ux).is_none_or(|c| c.card_type == CardType::Attack) {
        out.skip = Some("an attack".into());
        return;
    }
    let Some((cost_x, block_x)) = play_effect(st, tx) else {
        out.skip = Some("does not replay".into());
        return;
    };
    if block_x <= 0 {
        out.skip = Some("gains no block".into());
        return;
    }
    if !block_unneeded(st, cfg.gate_seeds) {
        out.skip = Some("the block is needed".into());
        return;
    }
    out.gated = true;
    // The alternatives: other cards of the hand, at most X's cost. Of
    // identical copies, one the model's continuation after X does not play:
    // B copies that continuation less the card B played first
    // (`dominance`'s `b_extra`), so a copy it plays would make B the
    // model's line without X, never better.
    let ctx = Ctx::with_model(model, host, rm);
    let opts = crate::rule_veto::with_deadline(&cfg.opts, t0, cfg.budget_ms);
    let later = crate::dominance::continuation_cards(&ctx, &[tx], &opts);
    let id_x = card_key(st, ux);
    let mut alts: Vec<(bool, f64, usize, String, bool)> = Vec::new();
    for (c, a) in host.actions().iter().enumerate() {
        let RunAction::PlayCard { .. } = a else {
            continue;
        };
        let Some(ty @ Taken::Play { uid, target }) = crate::backend::taken_of(rm, *a) else {
            continue;
        };
        let id = card_key(st, uid);
        if uid == ux || id == id_x {
            continue;
        }
        let key = format!("{id}{target:?}");
        let played_later = later.contains(&uid);
        if let Some(at) = alts.iter().position(|a| a.3 == key) {
            // A copy the continuation plays gives way to one it does not.
            if alts[at].4 && !played_later {
                alts[at].2 = c;
                alts[at].4 = false;
            }
            continue;
        }
        let Some((cost, _)) = play_effect(st, ty) else {
            continue;
        };
        if cost > cost_x {
            continue;
        }
        let attack = card(uid).is_some_and(|k| k.card_type == CardType::Attack);
        alts.push((
            attack,
            probs.get(c).copied().unwrap_or(0.0),
            c,
            key,
            played_later,
        ));
    }
    alts.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.total_cmp(&a.1)).then(a.2.cmp(&b.2)));
    for (_, _, c, _, _) in alts {
        if out.tried.len() >= cfg.max_alts {
            out.stop = Some("cap".into());
            break;
        }
        if t0.elapsed().as_secs_f64() * 1000.0 > cfg.budget_ms {
            out.stop = Some("budget".into());
            break;
        }
        let Some(ty) = move_at(host, rm, c) else {
            continue;
        };
        let t1 = Instant::now();
        let v = full(&ctx, &[tx], &[ty], &opts);
        let won = v.is_dominant();
        if let Verdict::Dominant { margin } = &v {
            out.margin = Some(margin.clone());
        }
        out.tried.push(Tried {
            cand: c,
            verdict: v,
            ms: t1.elapsed().as_secs_f64() * 1000.0,
        });
        if won {
            out.pick = Some(c);
            break;
        }
    }
}
