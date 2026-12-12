//! AlphaDefect's Fool model (game v0.114.0; its version is
//! [`backend::MODEL_VERSION`]) as an Instinct brain for SimAdvisor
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
//! The model is looked up at [`backend::MODEL_RELPATH`]
//! (`data/alphadefect/fool_<version>.onnx`) under the data root
//! (`--alphadefect-model PATH` overrides). The binary is a drop-in
//! `SimAdvisor`: the same command line, plus the brain.
//!
//! Fight search: the AD search ([`ad_live`]) by default; with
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
pub mod seg_live;
pub mod segment;
pub mod snapshot;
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
            let path =
                explicit.map_or_else(|| root.join(backend::MODEL_RELPATH), Path::to_path_buf);
            log(
                LogLevel::Warning,
                "realgame_alphadefect",
                &format!(
                    "no AlphaDefect model at {}: the Fool on v0.114.0 gets the search",
                    path.display()
                ),
            );
            None
        }
    }
}
