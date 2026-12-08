//! In-browser run replay for sts2bench.com: replays an action tape on the
//! engine and returns a `SceneReplay v1` JSON document (`README.md` has the
//! action format and the schema).

pub mod replay;
mod scene;
pub mod verify;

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
/// action object (`README.md`). Returns compact `SceneReplay v1` JSON;
/// failures are reported in its `status` / `error` fields.
///
/// An engine panic aborts the wasm instance (the call throws, and the module
/// has to be instantiated again).
#[wasm_bindgen]
pub fn replay_run_json(seed: &str, character: &str, dread: bool, actions_json: &str) -> String {
    #[cfg(target_arch = "wasm32")]
    console_error_panic_hook::set_once();
    replay::replay(seed, character, dread, actions_json).to_string()
}
