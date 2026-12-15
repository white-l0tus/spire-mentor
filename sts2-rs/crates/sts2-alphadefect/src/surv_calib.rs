//! Post-hoc calibration of the survival head's numbers, from a sidecar file
//! beside the model: `silent_v2600.onnx` reads `silent_v2600.calib.json`, or
//! the file `STS2_SURV_CALIB` names (every model's, then). With no file, or no
//! section for the run's game mode, every number goes out as the model gave
//! it.
//!
//! ```text
//! {"version": 1, "modes": {"dread": {
//!   "p_run":          {"combat": {"intercept", "logit_p_run", "f", "f2"}, "ooc": {..}},
//!   "expected_floor": {"clear_floor": 48.0,
//!                      "combat": {"intercept", "expected_floor", "ev", "logit_p_run", "floor"},
//!                      "ooc": {..}}}}}
//! ```
//!
//! `modes` is keyed by `run_state.game_mode` (absent: `standard`), with
//! `default` for a mode it does not name. `combat` is a decision inside a
//! fight, `ooc` every other. With `f = floor / 50`, `p` the win milestone:
//!
//! ```text
//! p_run          = sigmoid(intercept + a * logit(p) + b * f + c * f^2)
//! expected_floor = intercept + a * E + b * ev + c * logit(p) + d * floor
//!                  + q * (C - 49), clamped to [floor, max(C, floor)]
//! ```
//!
//! `logit` clips `p` to `[1e-6, 1 - 1e-6]`. `E` is the model's expected floor
//! with the clear bin counted as `clear_floor`, the decode the coefficients
//! were fitted on. A decision with no `ev` (a deck select out of a fight)
//! keeps the model's expected floor.
//!
//! `C` is the floor the run wins on ([`crate::clear_floor`]). The fits were
//! made on runs with `C = 49`, so elsewhere the won share `q` (the calibrated
//! `p_run`, else the floor distribution's) moves with it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::{json, Value};
use sts2_advisor::py;

use crate::model::{Output, SurvivalRead, SURV_CLEAR_FLOOR};

/// Names a calibration file to use in place of the one beside the model.
pub const ENV: &str = "STS2_SURV_CALIB";
/// The file format this build reads.
const VERSION: u32 = 1;

/// A calibration file.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct SurvCalibrator {
    version: u32,
    modes: BTreeMap<String, Mode>,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct Mode {
    p_run: Option<PRun>,
    expected_floor: Option<ExpectedFloor>,
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct PRun {
    combat: PRunFit,
    ooc: PRunFit,
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct PRunFit {
    intercept: f64,
    logit_p_run: f64,
    f: f64,
    f2: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExpectedFloor {
    /// The floor the clear bin counted as in the fitted `expected_floor`.
    clear_floor: f64,
    combat: EFloorFit,
    ooc: EFloorFit,
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct EFloorFit {
    intercept: f64,
    expected_floor: f64,
    ev: f64,
    logit_p_run: f64,
    floor: f64,
}

/// What a calibration reads of the decision beside the survival head.
#[derive(Clone, Copy, Debug)]
pub struct Position<'a> {
    /// The run's game mode ([`mode_of`]).
    pub mode: &'a str,
    /// Inside a fight.
    pub combat: bool,
    /// The run's floor (frame header 7).
    pub floor: i32,
    /// The floor the run wins on ([`crate::clear_floor`]).
    pub clear_floor: f64,
    /// The value head, `None` where the estimate shows no `ev`.
    pub ev: Option<f64>,
}

/// The numbers a file replaces; `None` keeps the model's.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Calibrated {
    pub p_run: Option<f64>,
    pub expected_floor: Option<f64>,
}

/// The game mode of the run behind `state`, as a calibration file keys it.
#[must_use]
pub fn mode_of(state: Option<&Value>) -> String {
    state
        .and_then(|s| s.get("run_state"))
        .and_then(|r| r.get("game_mode"))
        .and_then(Value::as_str)
        .map(|m| m.trim().to_lowercase())
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| "standard".into())
}

fn logit(p: f64) -> f64 {
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    (p / (1.0 - p)).ln()
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z.clamp(-35.0, 35.0)).exp())
}

/// The calibration file for the model at `model`: `env` (the value of
/// [`ENV`]) when it names one, else the file beside the model, if it exists.
#[must_use]
pub fn locate(model: &Path, env: Option<&std::ffi::OsStr>) -> Option<PathBuf> {
    match env.filter(|v| !v.is_empty()) {
        Some(named) => Some(PathBuf::from(named)),
        None => Some(model.with_extension("calib.json")).filter(|p| p.is_file()),
    }
}

impl SurvCalibrator {
    /// Read a calibration file's text.
    ///
    /// # Errors
    ///
    /// Not this format, or another version of it.
    pub fn parse(text: &str) -> Result<Self, String> {
        let c: Self = serde_json::from_str(text).map_err(|e| e.to_string())?;
        if c.version != VERSION {
            return Err(format!(
                "version {} (this build reads {VERSION})",
                c.version
            ));
        }
        Ok(c)
    }

    /// The calibration of the model at `model` ([`locate`]); `Ok(None)` when
    /// there is no file.
    ///
    /// # Errors
    ///
    /// The file does not read: the model's numbers then go out as they are.
    pub fn load_for(model: &Path) -> Result<Option<(Self, PathBuf)>, String> {
        let Some(path) = locate(model, std::env::var_os(ENV).as_deref()) else {
            return Ok(None);
        };
        std::fs::read_to_string(&path)
            .map_err(|e| e.to_string())
            .and_then(|text| Self::parse(&text))
            .map(|c| Some((c, path.clone())))
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The calibrated numbers of `surv` at `at`. `surv` is the floor-49
    /// decode ([`Output::survival`]), whatever `at.clear_floor` says.
    #[must_use]
    pub fn calibrate(&self, surv: &SurvivalRead, at: &Position<'_>) -> Calibrated {
        let Some(mode) = self
            .modes
            .get(at.mode)
            .or_else(|| self.modes.get("default"))
        else {
            return Calibrated::default();
        };
        let lp = logit(surv.milestones[3]);
        let floor = f64::from(at.floor);
        let clear = if at.clear_floor.is_finite() {
            at.clear_floor
        } else {
            SURV_CLEAR_FLOOR
        };
        let p_run = mode.p_run.map(|s| {
            let w = if at.combat { s.combat } else { s.ooc };
            let f = floor / 50.0;
            sigmoid(w.intercept + w.logit_p_run * lp + w.f * f + w.f2 * (f * f))
        });
        let expected_floor = mode.expected_floor.zip(at.ev).map(|(s, ev)| {
            let w = if at.combat { s.combat } else { s.ooc };
            let fitted = surv.expected_floor - (SURV_CLEAR_FLOOR - s.clear_floor) * surv.p_clear;
            let mut y = w.intercept
                + w.expected_floor * fitted
                + w.ev * ev
                + w.logit_p_run * lp
                + w.floor * floor;
            if clear != SURV_CLEAR_FLOOR {
                y += p_run.unwrap_or(surv.p_clear) * (clear - SURV_CLEAR_FLOOR);
            }
            y.clamp(floor, clear.max(floor))
        });
        Calibrated {
            p_run,
            expected_floor,
        }
    }

    /// Rewrite an estimate block built from `out`: a calibrated `p_run` (and
    /// `milestones.win`, the same number) with the model's kept as
    /// `p_run_raw`, a calibrated `expected_floor` with `expected_floor_raw`.
    /// `p_run_hazard` and the act milestones stay the model's.
    pub fn apply(
        &self,
        estimate: &mut Value,
        out: &Output,
        state: Option<&Value>,
        combat: bool,
        floor: i32,
        clear_floor: f64,
    ) {
        let (Some(surv), Some(e)) = (out.survival(), estimate.as_object_mut()) else {
            return;
        };
        let mode = mode_of(state);
        let ev = e
            .get("ev")
            .is_some_and(|x| !x.is_null())
            .then(|| f64::from(out.value));
        let got = self.calibrate(
            &surv,
            &Position {
                mode: &mode,
                combat,
                floor,
                clear_floor,
                ev,
            },
        );
        if let Some(p) = got.p_run {
            let p = json!(py::round(p, 4));
            e.insert("p_run_raw".into(), json!(py::round(surv.milestones[3], 4)));
            e.insert("p_run".into(), p.clone());
            if let Some(ms) = e.get_mut("milestones").and_then(Value::as_object_mut) {
                ms.insert("win".into(), p);
            }
        }
        if let Some(f) = got.expected_floor {
            let raw = out
                .survival_with_clear_floor(clear_floor)
                .map_or(surv.expected_floor, |s| s.expected_floor);
            e.insert("expected_floor_raw".into(), json!(py::round(raw, 1)));
            e.insert("expected_floor".into(), json!(py::round(f, 1)));
        }
    }
}

#[cfg(test)]
mod tests;
