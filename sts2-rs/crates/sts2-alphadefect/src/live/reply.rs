//! The v6 answer (design §4.3.1, appendix A): drafted from track A's read
//! and track B's outcome in candidate numbers and UIDs only, then sent only
//! once the contract checked it ([`send`] takes a [`Checked`]).

use serde_json::{json, Map, Value};

use super::contract::{self, Checked, KIND_COMBAT};
use super::instinct::TrackA;
use super::wire::{FrameReq, ADVICE_VERSION};

/// Track B's part of the answer, already in candidate numbers.
#[derive(Debug, Clone, Default)]
pub struct BPart {
    /// `ok`, `skipped` or `off`.
    pub status: &'static str,
    pub why: Option<String>,
    /// The final move, when track B ran and its move keyed onto a handle.
    pub best: Option<usize>,
    /// The turn's steps after the first (v6 plan steps: UIDs or names).
    pub rest: Vec<Value>,
    /// Records (positions stripped), the note, the timings, the gate.
    pub records: Map<String, Value>,
    pub note: Option<String>,
    pub timing: Value,
    pub gate: Value,
}

fn r4(x: f64) -> Value {
    json!((x * 1e4).round() / 1e4)
}

/// The option rows: every candidate the model scored, likeliest first.
fn options(a: &TrackA, req: &FrameReq, kind: i64) -> Vec<Value> {
    let mut order: Vec<usize> = (0..a.probs.len()).filter(|&c| a.out.logits[c].is_finite()).collect();
    order.sort_by(|&x, &y| a.probs[y].total_cmp(&a.probs[x]));
    let value = f64::from(a.out.value);
    order
        .iter()
        .enumerate()
        .map(|(rank, &c)| {
            let mut o = Map::new();
            o.insert("cand".into(), json!(c));
            o.insert("prob".into(), r4(a.probs[c]));
            o.insert("rank".into(), json!(rank));
            if let Some(l) = req.labels.get(c) {
                o.insert("label".into(), json!(l));
            }
            if kind == KIND_COMBAT {
                if let Some(fh) = a.out.fh.get(c) {
                    let dv = f64::from(fh[0]);
                    o.insert("dv".into(), r4(dv));
                    o.insert("ev".into(), r4(value + dv));
                    o.insert("d_hp".into(), json!((f64::from(fh[1]) * 100.0).round() / 100.0));
                }
            }
            Value::Object(o)
        })
        .collect()
}

/// The unchecked v6 answer.
#[must_use]
pub fn draft(
    model: &str,
    note_tag: &str,
    req: &FrameReq,
    a: &TrackA,
    estimate: Value,
    b: &BPart,
    ms: f64,
) -> Value {
    let best = b.best.unwrap_or(a.best);
    let mut plan = vec![json!({"cand": best})];
    if b.best.is_some() {
        plan.extend(b.rest.iter().cloned());
    }
    let mut track_b = json!({"status": b.status, "changed": b.best.is_some_and(|c| c != a.best)});
    if let Some(w) = &b.why {
        track_b["why"] = json!(w);
    }
    if !b.gate.is_null() {
        track_b["gate"] = b.gate.clone();
    }
    if let Some(n) = &b.note {
        track_b["note"] = json!(n);
    }
    let p = a.probs.get(best).copied().unwrap_or(0.0);
    let mut note = format!("{note_tag} · direct frame · {:.0}% · {:.0} ms", p * 100.0, a.ms);
    // Only a fight turn has a track B to speak of; elsewhere its skip is the
    // design (advice.track_b says so), not news for the note.
    match b.status {
        "ok" if b.best.is_some_and(|c| c != a.best) => note.push_str(" · track B changed the move"),
        _ if req.kind != KIND_COMBAT => {}
        "ok" => {}
        s => note.push_str(&format!(" · track B {s}: {}", b.why.as_deref().unwrap_or("?"))),
    }
    let mut advice = json!({
        "v": ADVICE_VERSION,
        "stage": "final",
        "brain": "instinct",
        "model": model,
        "best": {"cand": best},
        "options": options(a, req, req.kind),
        "plan": plan,
        "estimate": estimate,
        "track_a": {"best": a.best, "prob": r4(a.probs.get(a.best).copied().unwrap_or(0.0))},
        "track_b": track_b,
        "note": note,
        "timing_ms": {"model": (a.ms * 10.0).round() / 10.0, "track_b": b.timing, "total": (ms * 10.0).round() / 10.0},
    });
    if let Some(l) = req.labels.get(best) {
        advice["best"]["label"] = json!(l);
    }
    for (k, v) in &b.records {
        advice[k.as_str()] = v.clone();
    }
    advice
}

/// The answer as it leaves.
#[must_use]
pub fn send(checked: Checked) -> Value {
    let mut v = checked.into_value();
    // A checked answer has nothing to strip; this only keeps the invariant
    // visible at the exit.
    debug_assert_eq!(contract::strip_positions(&mut v.clone()), 0);
    v["v"] = json!(ADVICE_VERSION);
    v
}
