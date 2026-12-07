//! Track B on the frame lane (design §4.4): the rules and the AD search on
//! the Rust rebuild of the fight, allowed to change track A's move only
//! when the rebuild's candidates are the frame's, one to one (`G-B1`), and
//! always reading track A's policy at the root.
//!
//! The rebuild itself (board -> wire -> `build_state`, the rules, the
//! search) is the advisor's existing, tested code; [`Runner`] is the seam
//! the backend fills. What this module owns is the decision around it: when
//! track B may run, what its answer becomes in candidate numbers, and the
//! hidden-information twin (`I-HID`, §4.4.5) a rule's changed move must
//! survive.

use fool_alphadefect_adapter::obs::Frame;
use serde_json::{Map, Value};

use super::instinct::TrackA;
use super::sync::{ActionKey, EntityMap};
use super::wire::Handle;

/// What the runner sees of the frame's root.
pub struct Root<'a> {
    /// The kit's frame (the gate measures the rebuild's root against it).
    pub frame: &'a Frame,
    pub handles: &'a [Handle],
    /// The handles as keys ([`EntityMap::key_of_handle`]), candidate order.
    pub keys: &'a [ActionKey],
    pub map: &'a EntityMap,
    /// Track A's read: its policy is the root prior.
    pub track_a: &'a TrackA,
}

/// Track B's line, in the board's positions (the rebuild's numbering, its
/// targets already turned back to the board's).
#[derive(Debug, Clone, Default)]
pub struct Line {
    /// The move it recommends (`{"action": "play", "card_index", ...}`).
    pub best: Value,
    /// The turn's steps, the first being `best`.
    pub plan: Vec<Value>,
    /// A rule (not the search) moved the pick off the model's.
    pub by_rule: bool,
    /// `dominance`, `reordered`, `rules`, `search`, `draw_first`, as the
    /// advisor writes them (positions are stripped before they leave).
    pub records: Map<String, Value>,
    /// The rebuild's advice note.
    pub note: Option<String>,
    pub timing: Value,
    /// The gate's record: the bijection and the frame difference.
    pub gate: Value,
}

/// What track B made of the turn.
#[derive(Debug, Clone)]
pub enum TrackB {
    /// Not run, by configuration (`why`).
    Off(String),
    /// Run and set aside (`why`): track A's move stands.
    Skipped { why: String, gate: Value },
    /// Run, and its line passed the gate.
    Ran(Line),
}

/// The backend's track B.
pub trait Runner {
    /// Rebuild `board`'s fight, check `G-B1` against `root`'s keys, and run
    /// the rules and the search with `root.track_a`'s policy at the root.
    /// `twin`: `board` is the hidden-information twin (`I-HID`), whose run
    /// must leave no trace in the advisor's state.
    fn run(&mut self, root: &Root<'_>, board: &Value, twin: bool) -> TrackB;
}

/// The frame candidate `key` names: `Some` when exactly one handle has it.
#[must_use]
pub fn cand_of(keys: &[ActionKey], key: &ActionKey) -> Option<usize> {
    let mut hits = keys.iter().enumerate().filter(|(_, k)| *k == key).map(|(c, _)| c);
    let first = hits.next()?;
    hits.next().is_none().then_some(first)
}

/// `state` with its draw pile in another order (seeded by `seed`): the
/// hidden-information twin a rule's verdict must not change on (`I-HID`).
/// The board sends the pile in its true order; a verdict that depends on it
/// read what the player cannot see.
#[must_use]
pub fn twin_board(state: &Value, seed: u32) -> Value {
    let mut out = state.clone();
    let Some(cards) = out.pointer_mut("/draw_pile/cards").and_then(Value::as_array_mut) else {
        return out;
    };
    // Fisher-Yates on a xorshift stream; a different order whenever the pile
    // has two distinguishable cards (a rotation when the shuffle lands on the
    // identity).
    let before: Vec<Value> = cards.clone();
    let mut x = u64::from(seed) | 1;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for i in (1..cards.len()).rev() {
        let j = usize::try_from(next() % (i as u64 + 1)).unwrap_or(0);
        cards.swap(i, j);
    }
    if *cards == before && cards.len() > 1 {
        cards.rotate_left(1);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_key_names_a_candidate_only_once() {
        let k = |c| ActionKey { kind: 2, card: Some(c), tgt: None, slot: None };
        assert_eq!(cand_of(&[k(1), k(2)], &k(2)), Some(1));
        assert_eq!(cand_of(&[k(1), k(1)], &k(1)), None);
        assert_eq!(cand_of(&[k(1)], &k(3)), None);
    }

    #[test]
    fn the_twin_reorders_the_draw_pile_only() {
        let b = json!({"hand": [1], "draw_pile": {"cards": [{"id": "A"}, {"id": "B"}, {"id": "C"}], "count": 3}});
        let t = twin_board(&b, 7);
        assert_eq!(t["hand"], b["hand"]);
        assert_ne!(t["draw_pile"]["cards"], b["draw_pile"]["cards"]);
        let mut ids: Vec<String> = t["draw_pile"]["cards"].as_array().unwrap().iter()
            .map(|c| c["id"].as_str().unwrap().to_string()).collect();
        ids.sort();
        assert_eq!(ids, ["A", "B", "C"]);
        assert_eq!(twin_board(&b, 7), t);
    }
}
