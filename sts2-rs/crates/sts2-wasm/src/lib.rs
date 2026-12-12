//! In-browser run replay for sts2bench.com: replays an action tape on the
//! engine and returns a `SceneReplay v1` JSON document, or one fight of it as
//! `CombatReplay v1` (`README.md` has the action format and the schemas).

mod combat;
pub mod replay;
mod scene;
pub mod verify;

pub use scene::{CombatRewardSummary, PotionRewardEntry};

/// `run_eval`'s own telemetry, so `smith_cards` / `removed_cards` here mean
/// what they mean in the benchmark records.
#[path = "../../sts2-alphadefect/examples/run_eval/telemetry.rs"]
mod telemetry;

use wasm_bindgen::prelude::*;

/// Replay `actions_json` on the Ascension 10 run of `seed`.
///
/// `character`: `FOOL`, `IRONCLAD`, `SILENT`, `DEFECT`, `REGENT` or
/// `NECROBINDER`; `dread`: Dread mode instead of Standard. `actions_json`: a
/// JSON array with one entry per decision, a candidate index or an engine
/// action object (`README.md`). `game_version`: the build the tape was recorded
/// on, `v0.115.0` or `v0.114.0`; left out (`undefined`) it is `v0.114.0`, as
/// records without a `game_version` field are. Returns compact `SceneReplay v1` JSON;
/// failures are reported in its `status` / `error` fields.
///
/// An engine panic aborts the wasm instance (the call throws, and the module
/// has to be instantiated again).
#[wasm_bindgen]
pub fn replay_run_json(
    seed: &str,
    character: &str,
    dread: bool,
    actions_json: &str,
    game_version: Option<String>,
) -> String {
    #[cfg(target_arch = "wasm32")]
    console_error_panic_hook::set_once();
    replay::replay(seed, character, dread, actions_json, game_version.as_deref()).to_string()
}

/// Replay as [`replay_run_json`] does, up to the end of the fight on
/// `target_floor` (the scenes' `floor`), and return that fight turn by turn as
/// compact `CombatReplay v1` JSON. A floor without a fight, and any other
/// failure, is reported in its `error` field.
#[wasm_bindgen]
pub fn replay_combat_json(
    seed: &str,
    character: &str,
    dread: bool,
    actions_json: &str,
    target_floor: u32,
    game_version: Option<String>,
) -> String {
    #[cfg(target_arch = "wasm32")]
    console_error_panic_hook::set_once();
    let v = game_version.as_deref();
    replay::replay_combat(seed, character, dread, actions_json, target_floor, v).to_string()
}
