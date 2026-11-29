//! Segment search (`experiments/advisor/plan_segment_search.md`): the parts
//! that tie the engine's combat actions to the AlphaDefect host.
//!
//! The walk expands a segment with the engine's own `legal_actions` and
//! `apply` on a fight state. The move it settles on, and the lines its
//! leaves stand for, are played through the host: [`host_index`] finds an
//! engine action among the host's candidates (the host lists the actions
//! the reference game offers, reordered and filtered; an engine action it
//! does not list is not a move the player has), and [`replay`] plays a line
//! on copies of the host and run, giving the leaf's real decision frame
//! (the host's own per-run records included).

use fool_alphadefect_adapter::host::HostFrame;
use fool_alphadefect_adapter::obs::Globals;
use fool_alphadefect_adapter::Host;
use sts2_core::run_manager::{RunAction, RunManager};
use sts2_core::Action;

/// The run-level action the engine's combat action `a` is.
#[must_use]
pub fn run_action(a: &Action) -> Option<RunAction> {
    Some(match a {
        Action::PlayCard { hand_index, target } => RunAction::PlayCard {
            hand_idx: usize::from(*hand_index),
            target: target.map(u32::from),
        },
        Action::EndTurn => RunAction::EndTurn,
        Action::ResolveChoice { selection } => match selection.as_slice() {
            [] => RunAction::CombatResolveChoice { option: None },
            [i] => RunAction::CombatResolveChoice {
                option: Some(usize::from(*i)),
            },
            _ => return None,
        },
        Action::DrinkPotion {
            potion_slot,
            target,
        } => RunAction::DrinkPotion {
            potion_slot: usize::from(*potion_slot),
            target: target.map(u32::from),
        },
        Action::UsePotion { slot, target } => RunAction::DrinkPotion {
            potion_slot: usize::from(*slot),
            target: target.map(u32::from),
        },
        _ => return None,
    })
}

/// The index of `a` among the host's current candidates, if it is one.
#[must_use]
pub fn host_index(host: &Host, a: &Action) -> Option<usize> {
    let ra = run_action(a)?;
    host.actions().iter().position(|x| *x == ra)
}

/// `line` played from the host's current decision on copies of `host` and
/// `rm`: the copies after it and the frame they stand on. The encoder's
/// process-wide latches are put back as they were.
///
/// # Errors
///
/// A move of the line is not among the host's candidates where it comes, or
/// the host refuses it.
pub fn replay(
    host: &Host,
    rm: &RunManager,
    line: &[Action],
) -> Result<(Host, RunManager, Option<HostFrame>), String> {
    let g = Globals::save();
    let out = (|| {
        let mut h = host.clone();
        let mut r = rm.clone();
        let mut last = None;
        for (n, a) in line.iter().enumerate() {
            let i = host_index(&h, a)
                .ok_or_else(|| format!("move {n} ({a:?}) is not a host candidate"))?;
            h.step(&mut r, i)?;
            last = Some(h.observe(&mut r, true)?);
        }
        Ok((h, r, last))
    })();
    g.restore();
    out
}
