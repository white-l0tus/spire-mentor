//! The A/B baseline policy as one call: the model's greedy move, then the
//! dominance rules as `run_eval --rules all` runs them.
//!
//! At a fight turn with more than one candidate (no pending in-fight
//! choice, every candidate a core combat action):
//! 1. [`crate::backend::rules_pick`] with every rule on (lethal, reorder
//!    with swaps, next-turn lethal, draw-first);
//! 2. unless rule 1 or 2 fired or the move already changed, rules 3 and 5
//!    ([`crate::rules35::pick`]: veto, overblock).
//!
//! Everything else is the greedy move. This mirrors the decision chain of
//! `examples/run_eval.rs` in greedy mode with `--rules all`.

use fool_alphadefect_adapter::decision::Choice;
use fool_alphadefect_adapter::host::HostFrame;
use fool_alphadefect_adapter::run::RunChoice;
use fool_alphadefect_adapter::Host;
use sts2_core::run_manager::RunManager;

use crate::model::{Model, Output};

/// What [`pick`] chose and why.
pub struct Picked {
    /// The candidate index to step.
    pub act: usize,
    /// The model's greedy candidate.
    pub greedy: usize,
    /// The model's read of the frame (`None` with a single candidate).
    pub out: Option<Output>,
    /// A rule changed the move.
    pub ruled: bool,
}

/// Whether the frame is a fight turn the rules run on.
#[must_use]
pub fn fight_turn(f: &HostFrame, rm: &RunManager) -> bool {
    f.kind == "Combat"
        && rm
            .combat
            .as_ref()
            .is_some_and(|c| c.pending_choice.is_none())
        && f.choices
            .iter()
            .all(|c| matches!(c, RunChoice::Combat(Choice::Core(_))))
}

/// The rules configuration of `--rules all`.
#[must_use]
pub fn rules_cfg() -> crate::rules::Cfg {
    crate::rules::Cfg {
        lethal: true,
        reorder: true,
        swap: true,
        next_lethal: true,
        draw_first: true,
        ..crate::rules::Cfg::default()
    }
}

/// The greedy + rules move at `f` (the host's current frame).
///
/// # Errors
///
/// When the model fails.
pub fn pick(model: &Model, host: &Host, rm: &RunManager, f: &HostFrame) -> Result<Picked, String> {
    let nc = f.choices.len();
    if nc <= 1 {
        return Ok(Picked {
            act: 0,
            greedy: 0,
            out: None,
            ruled: false,
        });
    }
    let out = model.eval(&f.frame)?;
    let greedy = out.argmax();
    let mut act = greedy;
    if fight_turn(f, rm) {
        let mut fired = false;
        if let Some((p, r)) = crate::backend::rules_pick(model, host, rm, greedy, &rules_cfg()) {
            fired = r.lethal.as_ref().is_some_and(|l| l.fired)
                || r.reorder.as_ref().is_some_and(|x| x.fired)
                || r.next_lethal.as_ref().is_some_and(|x| x.fired);
            if let Some(p) = p {
                act = p;
            }
        }
        if act == greedy && !fired {
            let probs = out.probs();
            let (p, _) = crate::rules35::pick(
                model,
                host,
                rm,
                &probs,
                greedy,
                &crate::rules35::Cfg::default(),
            );
            if let Some(p) = p {
                act = p;
            }
        }
    }
    Ok(Picked {
        act,
        greedy,
        out: Some(out),
        ruled: act != greedy,
    })
}
