//! The annotation lane (design §4.6, §8 `W2-4`): what the old screen path
//! computed beside its pick (each option's value one decision ahead, the
//! map's route preview), shown on a frame answer as display only.
//!
//! The old path reads the run the advisor rebuilds from the mod's board,
//! not the game's objects, so its numbers are only as good as the rebuild.
//! They are shown only when the rebuild's own frame of this decision is the
//! kit's frame ([`screen_gate`]); otherwise the fields stay empty: an empty
//! cell is better than a wrong one that misleads (bug 1). Nothing here
//! touches `best`, `prob` or `estimate`: [`attach`] goes through
//! [`Checked::with_display`], which drops any addition that would.
//!
//! ```text
//! lane::answer (track A [+ B]) ─▶ Checked ─▶ attach(annotation) ─▶ reply::send
//!                                                ▲
//!   old screen path on the rebuild ─▶ Outcome ─▶ annotate (gate vs the kit frame)
//! ```
//!
//! The answer is complete before the old path runs; a failure, a panic or
//! a refusal of the old path only empties the annotation (`status` and
//! `why` say why). In a fight (a card select there) the lane is off: the
//! old path's in-fight replay is what the frame lane replaces.

use fool_alphadefect_adapter::obs::{Frame, CAND_FEATS, CAND_INTS, TOK_INTS};
use serde_json::{json, Map, Value};

use super::contract::{self, Checked};
use super::frame_codec::H_KIND;
use super::gate::{self, FrameDiff};

/// Display fields per candidate the lane may add to an option row.
pub const OPTION_FIELDS: [&str; 3] = ["dv", "ev", "ev_at"];

/// What the old screen path made of the decision, on the rebuild.
#[derive(Default)]
pub struct Rebuild {
    /// The rebuild's frame of this decision (its candidates in its order).
    pub frame: Frame,
    /// The model's value at that frame.
    pub value: f32,
    /// Per rebuild candidate: the value at the next decision and that
    /// decision's display name (`None` per candidate it could not play
    /// through; `None` whole when the lookahead is off).
    pub next: Option<Vec<Option<(f32, String)>>>,
    /// The map's route preview from the old path's pick (display rows).
    pub path: Option<Value>,
    /// The route preview's one-line note.
    pub path_note: Option<String>,
    /// Why the old path's own answer failed, when it did after reading the
    /// frame (its per-candidate values still stand on the read).
    pub path_why: Option<String>,
    pub ms: f64,
}

impl std::fmt::Debug for Rebuild {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Rebuild")
            .field("cands", &self.frame.num_cands())
            .field("value", &self.value)
            .field("next", &self.next)
            .field("path", &self.path.is_some())
            .field("path_why", &self.path_why)
            .field("ms", &self.ms)
            .finish()
    }
}

/// The old path's run, as the backend reports it.
#[derive(Debug)]
pub enum Outcome {
    /// Not run (`why`): switched off, or a decision in a fight.
    Off(String),
    /// The old path failed before it read the decision (`why`).
    Failed(String),
    /// The old path read the decision on the rebuild.
    Read(Box<Rebuild>),
}

/// The annotation as it goes on the answer.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Annotation {
    /// `ok`, `skipped` (the gate set it aside), `failed` or `off`.
    pub status: &'static str,
    pub why: Option<String>,
    /// The gate's record (`G-A`): pass or the first difference, the frame diff.
    pub gate: Value,
    /// Per kit candidate: the display fields for its option row.
    pub options: Vec<(usize, Map<String, Value>)>,
    pub path: Option<Value>,
    pub note: Option<String>,
    pub ms: f64,
}

/// A record's identity (kind, vocabulary id, zone), `None` for no record.
fn record(f: &Frame, t: i32) -> Option<[i32; 3]> {
    let t = usize::try_from(t).ok()?;
    let at = (f.tok_base + t) * TOK_INTS;
    f.ti.get(at..at + 3).map(|r| [r[0], r[1], r[2]])
}

/// `G-A`, the annotation's equivalence gate: the rebuild's frame of the
/// decision is the kit's, candidate for candidate (the same action, key,
/// features, and objects A and B naming the same records), over the same
/// records. Token features may still differ (recorded; `G-B3`'s thresholds
/// come with Wave 3). On a pass, rebuild candidate `i` is kit candidate `i`.
///
/// # Errors
///
/// The first difference, with the frame diff.
pub fn screen_gate(rebuild: &Frame, kit: &Frame) -> Result<FrameDiff, (String, FrameDiff)> {
    let d = gate::frame_diff(rebuild, kit, None);
    let fail = |why: String, d: FrameDiff| Err((why, d));
    if rebuild.header[H_KIND] != kit.header[H_KIND] {
        return fail(format!("kind {} vs {}", rebuild.header[H_KIND], kit.header[H_KIND]), d);
    }
    if d.cands.0 != d.cands.1 {
        return fail(format!("{} vs {} candidates", d.cands.0, d.cands.1), d);
    }
    for c in 0..d.cands.1 {
        let r = &rebuild.ci[(rebuild.cand_base + c) * CAND_INTS..][..CAND_INTS];
        let k = &kit.ci[(kit.cand_base + c) * CAND_INTS..][..CAND_INTS];
        if r[0] != k[0] || r[3] != k[3] {
            return fail(format!("candidate {c}: action {} key {} vs action {} key {}", r[0], r[3], k[0], k[3]), d);
        }
        if record(rebuild, r[1]) != record(kit, k[1]) || record(rebuild, r[2]) != record(kit, k[2]) {
            return fail(format!("candidate {c}: its objects are other records"), d);
        }
        let rf = &rebuild.cf[(rebuild.cand_base + c) * CAND_FEATS..][..CAND_FEATS];
        let kf = &kit.cf[(kit.cand_base + c) * CAND_FEATS..][..CAND_FEATS];
        if rf.iter().zip(kf).any(|(a, b)| a.to_bits() != b.to_bits()) {
            return fail(format!("candidate {c}: its features differ"), d);
        }
    }
    if !d.same_records {
        return fail("the frames hold other records".into(), d);
    }
    Ok(d)
}

fn r4(x: f64) -> Value {
    json!((x * 1e4).round() / 1e4)
}

/// The annotation of the old path's `outcome` against the kit's frame `kit`.
#[must_use]
pub fn annotate(outcome: Outcome, kit: &Frame) -> Annotation {
    let rb = match outcome {
        Outcome::Off(why) => return Annotation { status: "off", why: Some(why), ..Annotation::default() },
        Outcome::Failed(why) => {
            return Annotation { status: "failed", why: Some(why), ..Annotation::default() };
        }
        Outcome::Read(rb) => rb,
    };
    let diff = match screen_gate(&rb.frame, kit) {
        Ok(d) => d,
        Err((why, d)) => {
            return Annotation {
                status: "skipped",
                why: Some(format!("G-A: {why}")),
                gate: json!({"pass": false, "why": why, "diff": d.to_value()}),
                ms: rb.ms,
                ..Annotation::default()
            };
        }
    };
    let here = f64::from(rb.value);
    let mut options = Vec::new();
    for (c, v) in rb.next.iter().flatten().enumerate() {
        let Some((next, at)) = v else { continue };
        let next = f64::from(*next);
        if !next.is_finite() || !here.is_finite() {
            continue;
        }
        let mut m = Map::new();
        m.insert("ev".into(), r4(next));
        m.insert("dv".into(), r4(next - here));
        m.insert("ev_at".into(), json!(at));
        options.push((c, m));
    }
    let path = rb.path.map(|mut p| {
        contract::strip_positions(&mut p);
        p
    });
    Annotation {
        status: "ok",
        why: rb.path_why,
        gate: json!({"pass": true, "tok_diff": diff.tok_cells, "diff": diff.to_value()}),
        options,
        path,
        note: rb.path_note.filter(|n| !n.is_empty()),
        ms: rb.ms,
    }
}

/// `ann` on the checked answer `checked`: the `annotate` record, and on an
/// `ok` the option rows' display fields (where track A left them empty), the
/// map's `path` and its note. Display only ([`Checked::with_display`]): an
/// addition that would change anything the contract checked is dropped and
/// the record says so.
#[must_use]
pub fn attach(checked: Checked, ann: &Annotation) -> Checked {
    let record = |ann: &Annotation, shown: usize| {
        let mut r = json!({"status": ann.status, "timing_ms": (ann.ms * 10.0).round() / 10.0});
        if let Some(w) = &ann.why {
            r["why"] = json!(w);
        }
        if !ann.gate.is_null() {
            r["gate"] = ann.gate.clone();
        }
        if ann.status == "ok" {
            r["options"] = json!(shown);
        }
        r
    };
    let (checked, stood) = checked.with_display(|v| {
        let mut shown = 0;
        if ann.status == "ok" {
            if let Some(rows) = v.get_mut("options").and_then(Value::as_array_mut) {
                for row in rows.iter_mut() {
                    let Some(c) = row["cand"].as_u64().and_then(|c| usize::try_from(c).ok()) else {
                        continue;
                    };
                    let Some((_, add)) = ann.options.iter().find(|(k, _)| *k == c) else {
                        continue;
                    };
                    let Some(o) = row.as_object_mut() else { continue };
                    if OPTION_FIELDS.iter().any(|k| o.contains_key(*k)) {
                        continue;
                    }
                    o.extend(add.iter().map(|(k, x)| (k.clone(), x.clone())));
                    shown += 1;
                }
            }
            if let Some(p) = &ann.path {
                v["path"] = p.clone();
            }
            if let (Some(n), Some(note)) = (&ann.note, v.get("note").and_then(Value::as_str)) {
                v["note"] = json!(format!("{note}{n}"));
            }
        }
        v["annotate"] = record(ann, shown);
    });
    if stood {
        return checked;
    }
    let refused = Annotation {
        status: "failed",
        why: Some("the annotation would have changed the checked answer".into()),
        ..Annotation::default()
    };
    checked.with_display(|v| v["annotate"] = record(&refused, 0)).0
}

#[cfg(test)]
mod tests {
    use super::*;
    use fool_alphadefect_adapter::obs::{Tok, Zone};

    fn frame(cands: &[(i32, f32)]) -> Frame {
        let mut f = Frame::default();
        f.header[H_KIND] = 11;
        for (t, id) in [(Tok::Global, 3), (Tok::MapNode, 40), (Tok::MapNode, 41)] {
            f.begin();
            f.emit(t, id, Zone::None, -1, 0);
        }
        for (i, &(act, x)) in cands.iter().enumerate() {
            let mut feats = [0.0; CAND_FEATS];
            feats[0] = x;
            f.cand(act, i32::try_from(i % 2).unwrap() + 1, -1, 0, feats);
        }
        f
    }

    #[test]
    fn the_gate_pairs_candidates_by_position_and_refuses_any_difference() {
        let a = frame(&[(15, 0.0), (15, 1.0)]);
        assert!(screen_gate(&a, &a).is_ok());
        let fewer = frame(&[(15, 0.0)]);
        assert!(screen_gate(&fewer, &a).unwrap_err().0.contains("candidates"));
        let feat = frame(&[(15, 0.0), (15, 2.0)]);
        assert!(screen_gate(&feat, &a).unwrap_err().0.contains("features"));
        let act = frame(&[(15, 0.0), (3, 1.0)]);
        assert!(screen_gate(&act, &a).unwrap_err().0.contains("action"));
        let mut kind = super::super::frame_codec::copy(&a);
        kind.header[H_KIND] = 6;
        assert!(screen_gate(&kind, &a).unwrap_err().0.contains("kind"));
    }

    #[test]
    fn values_ahead_show_only_through_the_gate() {
        let kit = frame(&[(15, 0.0), (15, 1.0)]);
        let rb = || Rebuild {
            frame: super::super::frame_codec::copy(&kit),
            value: 2.0,
            next: Some(vec![Some((2.5, "map".into())), None]),
            path: Some(json!([{"col": 3, "row": 4, "index": 0}])),
            path_note: Some(" · route".into()),
            ..Rebuild::default()
        };
        let a = annotate(Outcome::Read(Box::new(rb())), &kit);
        assert_eq!(a.status, "ok");
        assert_eq!(a.options.len(), 1);
        assert_eq!(a.options[0].1["dv"], json!(0.5));
        assert_eq!(a.path, Some(json!([{"col": 3, "row": 4}])), "positions stripped");
        let other = frame(&[(15, 0.0), (15, 9.0)]);
        let a = annotate(Outcome::Read(Box::new(rb())), &other);
        assert_eq!(a.status, "skipped");
        assert!(a.options.is_empty() && a.path.is_none());
        assert_eq!(annotate(Outcome::Failed("x".into()), &kit).status, "failed");
    }
}
