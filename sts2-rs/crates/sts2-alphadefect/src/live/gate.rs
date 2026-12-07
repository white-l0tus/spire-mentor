//! The root equivalence gate (design §4.4.3), Wave 1's part: the candidate
//! bijection `G-B1` decides whether track B runs, and the frame difference
//! between the Rust root and the C# frame is measured and recorded only
//! (`G-B2` / `G-B3` thresholds come with Wave 3).
//!
//! The difference is the lane's standing live parity meter: every fight turn
//! compares the frame the rebuild encodes with the one the game's own
//! objects encode, by (token kind, column).

use std::collections::{BTreeMap, HashMap};

use fool_alphadefect_adapter::obs::{Frame, CAND_FEATS, CAND_INTS, HEADER_INTS, TOK_FEATS, TOK_INTS};
use serde_json::{json, Value};

use super::sync::ActionKey;

/// Why the rebuild's candidates are not the frame's (`G-B1` failed).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GateFail {
    /// An engine candidate has no key (the board does not name its objects).
    NoKey { cand: usize, why: String },
    /// Two engine candidates share a key.
    EngineTwin(ActionKey),
    /// Two handles share a key.
    FrameTwin(ActionKey),
    /// The two sides' key sets differ.
    Sets { engine_only: Vec<ActionKey>, frame_only: Vec<ActionKey> },
}

impl GateFail {
    /// A short machine reason (`advice.track_b.why`).
    #[must_use]
    pub fn reason(&self) -> &'static str {
        match self {
            Self::NoKey { .. } => "unkeyed_move",
            Self::EngineTwin(_) => "engine_twin",
            Self::FrameTwin(_) => "frame_twin",
            Self::Sets { .. } => "cand_sets_differ",
        }
    }

    #[must_use]
    pub fn to_value(&self) -> Value {
        let keys = |ks: &[ActionKey]| ks.iter().map(ActionKey::to_value).collect::<Vec<_>>();
        match self {
            Self::NoKey { cand, why } => json!({"why": self.reason(), "engine_cand": cand, "detail": why}),
            Self::EngineTwin(k) | Self::FrameTwin(k) => json!({"why": self.reason(), "key": k.to_value()}),
            Self::Sets { engine_only, frame_only } => json!({
                "why": self.reason(), "engine_only": keys(engine_only), "frame_only": keys(frame_only),
            }),
        }
    }
}

/// `G-B1`: the engine's candidates (keyed, in engine order) one to one with
/// the frame's handles (keyed, in candidate order). On success, entry `i`
/// is the frame candidate of engine candidate `i`.
///
/// # Errors
///
/// The two sides do not pair off one to one ([`GateFail`]).
pub fn bijection(
    engine: &[Result<ActionKey, String>],
    frame: &[ActionKey],
) -> Result<Vec<usize>, GateFail> {
    let mut at: HashMap<ActionKey, usize> = HashMap::with_capacity(frame.len());
    for (c, k) in frame.iter().enumerate() {
        if at.insert(*k, c).is_some() {
            return Err(GateFail::FrameTwin(*k));
        }
    }
    let mut keys = Vec::with_capacity(engine.len());
    for (i, k) in engine.iter().enumerate() {
        match k {
            Ok(k) => keys.push(*k),
            Err(why) => return Err(GateFail::NoKey { cand: i, why: why.clone() }),
        }
    }
    let mut taken = vec![false; frame.len()];
    let mut order = Vec::with_capacity(keys.len());
    let mut engine_only = Vec::new();
    for k in &keys {
        match at.get(k) {
            Some(&c) if taken[c] => return Err(GateFail::EngineTwin(*k)),
            Some(&c) => {
                taken[c] = true;
                order.push(c);
            }
            None => engine_only.push(*k),
        }
    }
    let frame_only: Vec<ActionKey> =
        frame.iter().zip(&taken).filter(|(_, t)| !**t).map(|(k, _)| *k).collect();
    if !engine_only.is_empty() || !frame_only.is_empty() {
        return Err(GateFail::Sets { engine_only, frame_only });
    }
    Ok(order)
}

/// How the Rust root frame differs from the C# frame.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FrameDiff {
    /// Header indices that differ.
    pub header: Vec<usize>,
    /// (Rust, C#) token and candidate counts.
    pub tokens: (usize, usize),
    pub cands: (usize, usize),
    /// Token cells that differ, position by position over the shorter list.
    pub tok_cells: usize,
    /// Candidate cells that differ, candidates paired by the bijection
    /// (position by position without one).
    pub cand_cells: usize,
    /// Differing cells by (token kind, column): `i0..i4` ints, `f0..` features.
    pub by_col: BTreeMap<(i32, String), usize>,
    /// The two frames hold the same (kind, vocab id, zone) records, in any order.
    pub same_records: bool,
}

impl FrameDiff {
    /// No difference at all.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.header.is_empty()
            && self.tokens.0 == self.tokens.1
            && self.cands.0 == self.cands.1
            && self.tok_cells == 0
            && self.cand_cells == 0
    }

    /// The record kept on the answer (the top 12 columns).
    #[must_use]
    pub fn to_value(&self) -> Value {
        let mut cols: Vec<(&(i32, String), &usize)> = self.by_col.iter().collect();
        cols.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        json!({
            "zero": self.is_zero(),
            "header": self.header,
            "tokens": [self.tokens.0, self.tokens.1],
            "cands": [self.cands.0, self.cands.1],
            "tok_cells": self.tok_cells,
            "cand_cells": self.cand_cells,
            "same_records": self.same_records,
            "top": cols.iter().take(12).map(|((k, c), n)| json!([k, c, n])).collect::<Vec<_>>(),
        })
    }
}

fn differs(a: f32, b: f32) -> bool {
    a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan())
}

/// The difference of `rust` (the rebuild's root) from `cs` (the kit's);
/// `order` is the bijection (engine candidate -> frame candidate) when there
/// is one.
#[must_use]
pub fn frame_diff(rust: &Frame, cs: &Frame, order: Option<&[usize]>) -> FrameDiff {
    let mut d = FrameDiff {
        header: (0..HEADER_INTS).filter(|&i| rust.header[i] != cs.header[i]).collect(),
        tokens: (rust.num_tokens(), cs.num_tokens()),
        cands: (rust.num_cands(), cs.num_cands()),
        ..FrameDiff::default()
    };
    let (rt, ct) = (rust.tok_base, cs.tok_base);
    for t in 0..d.tokens.0.min(d.tokens.1) {
        let ri = &rust.ti[(rt + t) * TOK_INTS..(rt + t + 1) * TOK_INTS];
        let ci = &cs.ti[(ct + t) * TOK_INTS..(ct + t + 1) * TOK_INTS];
        let kind = ci[0];
        for c in 0..TOK_INTS {
            if ri[c] != ci[c] {
                d.tok_cells += 1;
                *d.by_col.entry((kind, format!("i{c}"))).or_default() += 1;
            }
        }
        let rf = &rust.tf[(rt + t) * TOK_FEATS..(rt + t + 1) * TOK_FEATS];
        let cf = &cs.tf[(ct + t) * TOK_FEATS..(ct + t + 1) * TOK_FEATS];
        for c in 0..TOK_FEATS {
            if differs(rf[c], cf[c]) {
                d.tok_cells += 1;
                *d.by_col.entry((kind, format!("f{c}"))).or_default() += 1;
            }
        }
    }
    let pairs: Vec<(usize, usize)> = match order {
        Some(o) if o.len() == d.cands.0 => o.iter().enumerate().map(|(i, &c)| (i, c)).collect(),
        _ => (0..d.cands.0.min(d.cands.1)).map(|i| (i, i)).collect(),
    };
    let (rc, cc) = (rust.cand_base, cs.cand_base);
    for (i, j) in pairs {
        let ri = &rust.ci[(rc + i) * CAND_INTS..(rc + i + 1) * CAND_INTS];
        let ci = &cs.ci[(cc + j) * CAND_INTS..(cc + j + 1) * CAND_INTS];
        d.cand_cells += ri.iter().zip(ci).filter(|(a, b)| a != b).count();
        let rf = &rust.cf[(rc + i) * CAND_FEATS..(rc + i + 1) * CAND_FEATS];
        let cf = &cs.cf[(cc + j) * CAND_FEATS..(cc + j + 1) * CAND_FEATS];
        for c in 0..CAND_FEATS {
            if differs(rf[c], cf[c]) {
                d.cand_cells += 1;
                *d.by_col.entry((-1, format!("c{c}"))).or_default() += 1;
            }
        }
    }
    let records = |f: &Frame, base: usize| {
        let mut r: Vec<[i32; 3]> = f.ti[base * TOK_INTS..]
            .chunks_exact(TOK_INTS)
            .map(|x| [x[0], x[1], x[2]])
            .collect();
        r.sort_unstable();
        r
    };
    d.same_records = records(rust, rt) == records(cs, ct);
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    fn k(kind: i32, card: Option<u32>, tgt: Option<u32>) -> ActionKey {
        ActionKey { kind, card, tgt, slot: None }
    }

    #[test]
    fn the_bijection_pairs_hand_permutations() {
        let frame = [k(2, Some(4), Some(1)), k(2, Some(7), None), k(1, None, None)];
        let engine = [Ok(k(1, None, None)), Ok(k(2, Some(7), None)), Ok(k(2, Some(4), Some(1)))];
        assert_eq!(bijection(&engine, &frame).unwrap(), vec![2, 1, 0]);
    }

    #[test]
    fn the_bijection_refuses_what_does_not_pair() {
        let frame = [k(2, Some(4), Some(1)), k(1, None, None)];
        let gone = [Ok(k(2, Some(4), Some(2))), Ok(k(1, None, None))];
        assert_eq!(bijection(&gone, &frame).unwrap_err().reason(), "cand_sets_differ");
        let twin = [Ok(k(1, None, None)), Ok(k(1, None, None))];
        assert_eq!(bijection(&twin, &frame).unwrap_err().reason(), "engine_twin");
        let short = [Ok(k(1, None, None))];
        assert_eq!(bijection(&short, &frame).unwrap_err().reason(), "cand_sets_differ");
        let unkeyed = [Err("name only".to_string()), Ok(k(1, None, None))];
        assert_eq!(bijection(&unkeyed, &frame).unwrap_err().reason(), "unkeyed_move");
        let frame_twin = [k(1, None, None), k(1, None, None)];
        assert_eq!(bijection(&twin, &frame_twin).unwrap_err().reason(), "frame_twin");
    }

    #[test]
    fn a_frame_differs_from_itself_nowhere() {
        let f = super::super::frame_codec::tests_support::sample();
        let d = frame_diff(&f, &f, None);
        assert!(d.is_zero() && d.same_records);
        let mut g = super::super::frame_codec::tests_support::sample();
        g.tf[3] += 1.0;
        let d = frame_diff(&g, &f, None);
        assert_eq!((d.tok_cells, d.is_zero()), (1, false));
        assert_eq!(d.by_col.get(&(1, "f3".to_string())), Some(&1));
    }
}
