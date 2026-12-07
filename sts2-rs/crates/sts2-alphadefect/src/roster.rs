//! The enemy roster's two numberings.
//!
//! The engine fight numbers its enemies by slot (`CombatState::enemy_uids`):
//! a dead enemy keeps its slot, and a move aims at a slot
//! (`RunAction::PlayCard { target }`). The mod's board (`state.enemies`)
//! can leave a dead enemy out (the game takes the creature off the combat),
//! and a move it plays aims at the board's index. A fight the advisor's
//! mirror carried from an earlier board keeps the dead slot, so after a
//! kill the two numberings part: The Lost and Forgotten with The Lost dead
//! is two slots in the engine and one enemy on the board.
//!
//! [`Roster`] holds the slot -> board index map of a fight whose numberings
//! part. The advisor reads such a fight on the board re-listed in slot
//! order ([`Roster::engine_board`]), so every label it writes names the
//! slot's enemy, and turns every `target_index` of its answer back into
//! the board's index last ([`Roster::retarget`]).

use serde_json::{json, Value};
use sts2_advisor::py::{self, get, truthy};
use sts2_core::CombatState;

/// The slot -> board index map of a fight whose board left enemies out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Roster {
    /// Per engine slot, the board's index of its enemy; `None` for a slot
    /// the board left out.
    to_board: Vec<Option<usize>>,
}

/// An id as both sides spell it (`THE_FORGOTTEN`, `TheForgotten`,
/// `MONSTER.THE_FORGOTTEN`).
fn norm(s: &str) -> String {
    s.rsplit('.')
        .next()
        .unwrap_or(s)
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// A board enemy is alive (as `sts2_workbench::enemy_labels` counts it).
fn board_alive(e: &Value) -> bool {
    !(e.get("is_alive") == Some(&Value::Bool(false))
        || truthy(get(e, "is_dead"))
        || truthy(get(e, "is_escaped"))
        || get(e, "hp").as_i64().is_some_and(|hp| hp <= 0))
}

impl Roster {
    /// The map of `st`'s slots onto `board` (the board's `enemies`): each
    /// board enemy, in order, on the next slot as alive as it is and of its
    /// kind (or, when the kinds do not line up, only as alive). `None` when
    /// the board lists as many enemies as the fight has slots (the two
    /// number alike, as a fight built from this board does), lists more,
    /// or does not line up with the slots.
    #[must_use]
    pub fn of(st: &CombatState, board: &[Value]) -> Option<Self> {
        let n = st.enemy_uids.len();
        if board.len() >= n {
            return None;
        }
        let slots: Vec<(bool, Vec<String>)> = st
            .enemy_uids
            .iter()
            .map(|u| {
                st.creatures.iter().find(|c| c.id == u.0).map_or_else(
                    || (false, Vec::new()),
                    |c| {
                        let mut kinds = vec![norm(c.monster_id.0)];
                        if let Some(k) = c.species {
                            kinds.push(norm(k.python_name()));
                        }
                        (c.current_hp > 0, kinds)
                    },
                )
            })
            .collect();
        let align = |by_kind: bool| -> Option<Vec<Option<usize>>> {
            let mut out = vec![None; n];
            let mut i = 0;
            for (j, e) in board.iter().enumerate() {
                let alive = board_alive(e);
                let kind = ["id", "kind"]
                    .iter()
                    .map(|k| norm(&py::str_of(get(e, k))))
                    .find(|k| !k.is_empty() && k != "null");
                loop {
                    let (slot_alive, kinds) = slots.get(i)?;
                    i += 1;
                    let same_kind =
                        !by_kind || kind.as_ref().is_none_or(|k| kinds.contains(k));
                    if *slot_alive == alive && same_kind {
                        out[i - 1] = Some(j);
                        break;
                    }
                }
            }
            Some(out)
        };
        align(true)
            .or_else(|| align(false))
            .map(|to_board| Self { to_board })
    }

    /// The board's index of the enemy in `slot`.
    #[must_use]
    pub fn board_index(&self, slot: usize) -> Option<usize> {
        self.to_board.get(slot).copied().flatten()
    }

    /// The slot of the board's enemy `index`.
    #[must_use]
    pub fn slot(&self, index: usize) -> Option<usize> {
        self.to_board.iter().position(|&j| j == Some(index))
    }

    /// `state` (the mod's board) with its `enemies` re-listed in `st`'s slot
    /// order: each slot's board enemy, and for a slot the board left out a
    /// dead stand-in named by the engine's creature (no label counts it,
    /// no move aims at it).
    #[must_use]
    pub fn engine_board(&self, state: &Value, st: &CombatState) -> Value {
        let board = py::list(state, "enemies");
        let enemies: Vec<Value> = self
            .to_board
            .iter()
            .enumerate()
            .map(|(slot, j)| {
                if let Some(e) = j.and_then(|j| board.get(j)) {
                    return e.clone();
                }
                let c = st
                    .enemy_uids
                    .get(slot)
                    .and_then(|u| st.creatures.iter().find(|c| c.id == u.0));
                let id = c.map_or("", |c| c.monster_id.0);
                json!({"id": id, "name": id, "hp": 0,
                       "max_hp": c.map_or(0, |c| c.max_hp), "block": 0,
                       "is_alive": false, "is_dead": true,
                       "powers": [], "intents": []})
            })
            .collect();
        let mut out = state.clone();
        if let Some(o) = out.as_object_mut() {
            o.insert("enemies".into(), Value::Array(enemies));
        }
        out
    }

    /// Every `target_index` in `v` (an answer, at any depth) from an engine
    /// slot to the board's index. A slot the board left out stays as it is.
    pub fn retarget(&self, v: &mut Value) {
        match v {
            Value::Object(m) => {
                for (k, x) in m.iter_mut() {
                    if k == "target_index" {
                        let to = x
                            .as_u64()
                            .and_then(|t| usize::try_from(t).ok())
                            .and_then(|t| self.board_index(t));
                        if let Some(j) = to {
                            *x = json!(j);
                        }
                    } else {
                        self.retarget(x);
                    }
                }
            }
            Value::Array(a) => {
                for x in a {
                    self.retarget(x);
                }
            }
            _ => {}
        }
    }
}
