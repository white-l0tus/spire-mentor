//! Track A (design §4.2): the kit's frame, read by the model as it came.
//!
//! The frame is the C# encoder's own, built from the game's objects, so the
//! policy, the value, the fight and the survival heads read the real
//! position; nothing here rebuilds anything. The estimate the HUD shows
//! (`v_pub`, `p_run`, `p_run_hazard`, `expected_floor`, `milestones`, `p_fight`) comes from
//! this read.

use std::time::Instant;

use fool_alphadefect_adapter::obs::Frame;
use serde_json::{json, Map, Value};

use super::contract::{KIND_CARD_SELECT, KIND_COMBAT};
use crate::clear_floor::clear_floor_of_board;
use crate::model::{Model, Output, SURV_CLEAR_FLOOR};

/// Something that reads a frame the way the model does: the model itself,
/// or a stand-in in tests.
pub trait Infer {
    /// The model's read of `f`.
    ///
    /// # Errors
    ///
    /// The backend failed.
    fn infer(&self, f: &Frame) -> Result<Output, String>;
}

impl Infer for Model {
    fn infer(&self, f: &Frame) -> Result<Output, String> {
        self.eval(f)
    }
}

/// Track A's read of the frame.
#[derive(Debug, Clone)]
pub struct TrackA {
    /// The model's output, excluded candidates' logits at -inf.
    pub out: Output,
    /// The policy over the candidates.
    pub probs: Vec<f64>,
    /// The greedy candidate.
    pub best: usize,
    pub ms: f64,
}

/// Read `frame` with `infer`; the candidates in `exclude` (the mod could
/// not execute them) take no probability.
///
/// # Errors
///
/// The model failed, answered for another number of candidates, or every
/// candidate is excluded.
pub fn read(infer: &dyn Infer, frame: &Frame, exclude: &[usize]) -> Result<TrackA, String> {
    let t0 = Instant::now();
    let mut out = infer.infer(frame)?;
    let n = frame.num_cands();
    if out.logits.len() != n {
        return Err(format!("the model scored {} of {n} candidates", out.logits.len()));
    }
    for &c in exclude {
        if let Some(x) = out.logits.get_mut(c) {
            *x = f32::NEG_INFINITY;
        }
    }
    let top = out.logits.iter().copied().filter(|x| x.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    let best = out
        .logits
        .iter()
        .position(|&x| x.is_finite() && f64::from(top) - f64::from(x) <= 1e-4)
        .ok_or("no candidate is left to choose")?;
    let probs = out.probs();
    Ok(TrackA {
        out,
        probs,
        best,
        ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// `out` with its per-candidate rows in another order: row `i` of the
/// result is row `order[i]` of `out` (track A's read laid over the Rust
/// engine's candidates, `order` from the bijection).
#[must_use]
pub fn reordered(out: &Output, order: &[usize]) -> Output {
    let mut o = out.clone();
    o.logits = order.iter().map(|&c| out.logits[c]).collect();
    if out.fh.len() == out.logits.len() {
        o.fh = order.iter().map(|&c| out.fh[c]).collect();
    }
    o
}

fn r4(x: f64) -> Value {
    json!((x * 1e4).round() / 1e4)
}

/// The estimate block from track A's read. `board` (the request's own
/// fields, when it sent them) adds the HP the fraction is of and says which
/// floor the run wins on ([`clear_floor_of_board`]). `fight`:
/// the frame stands in a fight (header 11).
///
/// The value head reads an out-of-fight deck select on its own scale (the
/// reference host's frames there read -2 to -14 between screens at +2 to
/// +3), so there `ev` is left empty rather than misleading, as the old
/// screen path does; `v_pub` keeps the raw read.
#[must_use]
pub fn estimate(out: &Output, kind: i64, fight: bool, board: Option<&Value>) -> Value {
    let mut e = Map::new();
    let v = f64::from(out.value);
    e.insert("v_pub".into(), r4(v));
    if kind == KIND_CARD_SELECT && !fight {
        e.insert("ev".into(), Value::Null);
    } else {
        e.insert("ev".into(), r4(v));
    }
    let clear_floor = board.map_or(SURV_CLEAR_FLOOR, clear_floor_of_board);
    match out.survival_with_clear_floor(clear_floor) {
        Some(s) => {
            e.insert("p_run".into(), r4(s.milestones[3]));
            e.insert("p_run_hazard".into(), r4(s.p_clear));
            e.insert("expected_floor".into(), json!((s.expected_floor * 10.0).round() / 10.0));
            e.insert(
                "milestones".into(),
                json!({
                    "act1_boss": r4(s.milestones[0]), "act2_boss": r4(s.milestones[1]),
                    "act3_boss1": r4(s.milestones[2]), "win": r4(s.milestones[3]),
                }),
            );
        }
        None => {
            e.insert("p_run".into(), Value::Null);
            e.insert("p_run_hazard".into(), Value::Null);
        }
    }
    let run = board.and_then(|b| b.get("run_state"));
    let int = |k: &str| run.and_then(|r| r.get(k)).and_then(|x| x.as_i64().or_else(|| x.as_str()?.parse().ok()));
    if let Some(hp) = int("hp") {
        e.insert("hp_now".into(), json!(hp));
    }
    if kind == KIND_COMBAT {
        e.insert("p_fight".into(), r4(out.p_fight()));
        let frac = f64::from(out.aux[1]);
        e.insert("hp_loss_frac".into(), r4(frac));
        if let Some(max_hp) = int("max_hp").filter(|&m| m > 0) {
            e.insert("hp_loss_mean".into(), json!((frac * max_hp as f64 * 10.0).round() / 10.0));
        }
    } else {
        e.insert("p_fight".into(), Value::Null);
    }
    Value::Object(e)
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) struct Fixed(pub Output);

    impl Infer for Fixed {
        fn infer(&self, _: &Frame) -> Result<Output, String> {
            Ok(self.0.clone())
        }
    }

    fn out(logits: &[f32]) -> Output {
        Output {
            logits: logits.to_vec(),
            value: 2.5,
            aux: [2.0, 0.1],
            fh: logits.iter().map(|&x| [x, 0.0, 0.0, 0.0, 0.0]).collect(),
            surv: None,
        }
    }

    fn frame(n: usize) -> Frame {
        let mut f = Frame::default();
        for _ in 0..n {
            f.cand(1, -1, -1, 0, [0.0; fool_alphadefect_adapter::obs::CAND_FEATS]);
        }
        f
    }

    #[test]
    fn the_greedy_candidate_skips_the_excluded() {
        let a = read(&Fixed(out(&[0.1, 3.0, 1.0])), &frame(3), &[]).unwrap();
        assert_eq!(a.best, 1);
        let a = read(&Fixed(out(&[0.1, 3.0, 1.0])), &frame(3), &[1]).unwrap();
        assert_eq!(a.best, 2);
        assert_eq!(a.probs[1], 0.0);
        assert!((a.probs.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!(read(&Fixed(out(&[0.1])), &frame(1), &[0]).is_err());
        assert!(read(&Fixed(out(&[0.1, 0.2])), &frame(3), &[]).is_err());
    }

    #[test]
    fn a_reorder_moves_the_logits_and_forecasts_together() {
        let o = reordered(&out(&[0.0, 1.0, 2.0]), &[2, 0, 1]);
        assert_eq!(o.logits, vec![2.0, 0.0, 1.0]);
        assert_eq!(o.fh[0][0], 2.0);
    }

    #[test]
    fn the_estimate_has_the_fight_only_in_a_fight() {
        let board = json!({"run_state": {"hp": 40, "max_hp": "80"}});
        let e = estimate(&out(&[0.0]), KIND_COMBAT, true, Some(&board));
        assert_eq!(e["hp_now"], json!(40));
        assert_eq!(e["hp_loss_mean"], json!(8.0));
        assert!(e["p_fight"].as_f64().unwrap() > 0.8);
        assert!(e["p_run"].is_null());
        let e = estimate(&out(&[0.0]), 11, false, None);
        assert!(e["p_fight"].is_null() && e.get("hp_now").is_none());
        assert_eq!(e["ev"], json!(2.5));
        let e = estimate(&out(&[0.0]), KIND_CARD_SELECT, false, None);
        assert!(e["ev"].is_null() && e["v_pub"] == json!(2.5));
        let e = estimate(&out(&[0.0]), KIND_CARD_SELECT, true, None);
        assert_eq!(e["ev"], json!(2.5));
    }
}
