//! AlphaDefect's models of the Fool (game v0.114.0 and v0.115.0) and the
//! Silent (v0.115.0) as an Instinct brain for SimAdvisor
//! ([`backend::AlphaDefect`]), and the factory the AlphaDefect SimAdvisor
//! binary registers ([`factory`]).
//!
//! Not a workspace member: it links the AlphaDefect adapter, a separate
//! checkout at `../../../../fool-cloud/alphadefect-rv1/rust-adapter` (whose
//! own path dependencies are this checkout's engine crates). Build and check
//! it from this directory:
//!
//! ```text
//! cargo +1.99.1 build --release -j 8                # target/release/SimAdvisor
//! cargo +1.99.1 test --release -j 8                  # unit tests
//! cargo +1.99.1 run --release --example fidelity -- --start 2560 --count 16
//! ```
//!
//! The models are looked up under the data root, in `data/alphadefect/`
//! ([`seat::find`]): `fool_<version>.onnx` plays the Fool,
//! `silent_<version>.onnx` the Silent (`--alphadefect-model PATH` is used in
//! their place, for the character its name says). The binary is a drop-in
//! `SimAdvisor`: the same command line, plus the brain.
//!
//! The Silent is played by the policy alone: no combat rule and no search
//! unless the environment turns one on ([`seat::Seat::policy_only`]).
//!
//! A `<model>.calib.json` beside a model calibrates the run win chance and
//! expected floor it shows ([`surv_calib`]).
//!
//! The Fool's fight search: the AD search ([`ad_live`]) by default; with
//! `STS2_FIGHT_NET=PATH` (an `FNN1`/`FNN2`/`FNN3` fight net) the segment
//! search on that net in its place ([`seg_live`]: `STS2_SEG_MARGIN`,
//! `STS2_SEG_LCB_BETA`, `STS2_SEG_HP_WEIGHT`, `STS2_SEG_FRONT`, ...).

pub mod ad_live;
pub mod ad_opt;
pub mod ad_search;
pub mod ad_world;
pub mod aoti;
pub mod backend;
pub mod boundary_utility;
pub mod choice_order;
pub mod clear_floor;
pub mod dominance;
pub mod draw_first;
pub mod front;
pub mod live;
pub mod fight_nnue;
pub mod model;
pub mod ooc_search;
pub mod overrides;
pub mod policy;
pub mod potion_order;
#[cfg(unix)]
pub mod remote;
pub mod replay;
pub mod roster;
pub mod rule_next_lethal;
pub mod rule_noop_select;
pub mod rule_overblock;
pub mod rule_veto;
pub mod rules;
pub mod rules35;
pub mod seat;
pub mod seg_live;
pub mod segment;
pub mod snapshot;
pub mod surv_calib;
pub mod symmetry;
pub mod turn_context;
pub mod turn_history;

use std::path::Path;
use std::sync::Arc;

use sts2_advisor::instinct_advisor::ExternalBrain;
use sts2_advisor::serve::{LogLevel, Logger};

/// [`sim_advisor::ExternalFactory`]: the brain over the command line's model,
/// else the data root's; none (with a log line) when there is no file.
pub fn factory(
    root: &Path,
    explicit: Option<&Path>,
    log: &Logger,
) -> Option<Arc<dyn ExternalBrain>> {
    // The engine records each fight's history from its first event, as the
    // AlphaDefect host does (C# `CombatManager.History`).
    sts2_core::event_log::arm_new_combats(true);
    match backend::AlphaDefect::for_data_root(root, explicit) {
        Some(b) => {
            log(
                LogLevel::Info,
                "realgame_alphadefect",
                &format!("AlphaDefect brain: {b:?}"),
            );
            // The fight net's segment search (`STS2_FIGHT_NET`, off when
            // unset): loaded and logged once, here.
            seg_live::init(Some(root), Some(log));
            Some(Arc::new(b))
        }
        None => {
            let place = explicit.map_or_else(
                || {
                    format!(
                        "fool_*.onnx or silent_*.onnx in {}",
                        root.join(seat::MODEL_DIR).display()
                    )
                },
                |p| p.display().to_string(),
            );
            log(
                LogLevel::Warning,
                "realgame_alphadefect",
                &format!(
                    "no AlphaDefect model ({place}): the Fool from v0.114.0 on and the Silent \
                     on v0.115.0 get the search"
                ),
            );
            None
        }
    }
}
