//! Track B's synchronisation (design §4.4.2): the request's board, rebuilt
//! into a Rust fight as the advisor always has, and the [`EntityMap`] that
//! names the board's objects by the game's own UIDs.
//!
//! The rebuild numbers things by position: a move is "the board's hand card
//! `card_index` at the board's enemy `target_index`", a potion its belt
//! slot. The frame's handles name the same objects by UID: the card's
//! `NetCombatCardDb` id (board `hand[].uid`), the creature's `CombatId`
//! (board `enemies[].combat_id`). An [`ActionKey`] is a move in UID terms;
//! the board's positions turn into one through the map, the frame's
//! handles directly, and the two sides meet there.

use std::collections::HashSet;

use serde_json::{json, Value};

use super::contract::{ACT_DISCARD_POTION, ACT_END_TURN, ACT_PLAY_CARD, ACT_USE_POTION};
use super::wire::Handle;

/// A move in UID terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ActionKey {
    /// `ActionKind`.
    pub kind: i32,
    pub card: Option<u32>,
    /// An enemy's `CombatId`; `None` for no target or the player.
    pub tgt: Option<u32>,
    pub slot: Option<u32>,
}

impl ActionKey {
    #[must_use]
    pub fn to_value(&self) -> Value {
        Handle { k: self.kind, card: self.card, tgt: self.tgt, slot: self.slot }.to_value()
    }
}

/// Why the board does not map onto UIDs (track B is skipped).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SyncError {
    /// A board object without its UID.
    Missing(String),
    /// Two board objects with one UID.
    Duplicate(String),
    /// The decision is not a fight turn: its handles name no UIDs.
    NotAFight,
}

impl std::fmt::Display for SyncError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing(w) => write!(f, "uid_missing: {w}"),
            Self::Duplicate(w) => write!(f, "uid_duplicate: {w}"),
            Self::NotAFight => write!(f, "not_a_fight_turn"),
        }
    }
}

/// The board's objects by position, named by UID.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EntityMap {
    /// Board `hand[i]` -> its card UID.
    pub hand: Vec<u32>,
    /// Board `enemies[j]` -> its creature UID (`combat_id`).
    pub enemies: Vec<u32>,
    /// The player's creature UID when the board names it.
    pub player: Option<u32>,
    /// The belt slots that hold a potion.
    pub potions: Vec<u32>,
}

fn uid(v: &Value, key: &str) -> Option<u32> {
    let x = v.get(key)?;
    x.as_u64()
        .or_else(|| x.as_str().and_then(|s| s.parse().ok()))
        .and_then(|n| u32::try_from(n).ok())
}

impl EntityMap {
    /// The map of a `combat_action` board.
    ///
    /// # Errors
    ///
    /// A hand card or enemy without its UID, or two with one.
    pub fn of_board(state: &Value) -> Result<Self, SyncError> {
        let list = |k: &str| state.get(k).and_then(Value::as_array).cloned().unwrap_or_default();
        let mut m = Self::default();
        for (i, c) in list("hand").iter().enumerate() {
            m.hand
                .push(uid(c, "uid").ok_or_else(|| SyncError::Missing(format!("hand[{i}] has no uid")))?);
        }
        for (j, e) in list("enemies").iter().enumerate() {
            m.enemies.push(
                uid(e, "combat_id")
                    .ok_or_else(|| SyncError::Missing(format!("enemies[{j}] has no combat_id")))?,
            );
        }
        m.player = state.get("player").and_then(|p| uid(p, "combat_id"));
        for p in list("potions") {
            let empty = p.get("empty").and_then(Value::as_bool).unwrap_or(false);
            if !empty {
                if let Some(s) = uid(&p, "slot") {
                    m.potions.push(s);
                }
            }
        }
        for (what, xs) in [("hand card", &m.hand), ("enemy", &m.enemies), ("potion slot", &m.potions)] {
            let mut seen = HashSet::new();
            if let Some(d) = xs.iter().find(|x| !seen.insert(**x)) {
                return Err(SyncError::Duplicate(format!("two {what}s share uid {d}")));
            }
        }
        Ok(m)
    }

    fn is_enemy(&self, u: u32) -> bool {
        self.enemies.contains(&u)
    }

    /// A frame handle as a key: a potion's target that is no enemy (the
    /// player drinking it) is no target, as the rebuild writes it.
    #[must_use]
    pub fn key_of_handle(&self, h: &Handle) -> ActionKey {
        let tgt = match h.k {
            ACT_USE_POTION | ACT_DISCARD_POTION => h.tgt.filter(|&t| self.is_enemy(t)),
            _ => h.tgt,
        };
        ActionKey { kind: h.k, card: h.card, tgt, slot: h.slot }
    }

    /// A move in the board's positions (`{"action": "play", "card_index",
    /// "target_index"}`, `{"action": "potion", "slot", "target_index"}`,
    /// `{"action": "end_turn"}`; targets already in the board's numbering)
    /// as a key.
    ///
    /// # Errors
    ///
    /// A move the board's objects do not name (a card known by name only,
    /// an ally target, an index past the board's lists).
    pub fn key_of_move(&self, mv: &Value) -> Result<ActionKey, String> {
        let int = |k: &str| mv.get(k).filter(|x| !x.is_null()).map(|x| x.as_u64().ok_or(format!("{k} = {x}")));
        let tgt = match int("target_index").transpose()? {
            None => None,
            Some(j) => Some(
                *usize::try_from(j)
                    .ok()
                    .and_then(|j| self.enemies.get(j))
                    .ok_or_else(|| format!("target_index {j} past the board's {} enemies", self.enemies.len()))?,
            ),
        };
        if mv.get("ally_index").is_some_and(|x| !x.is_null()) {
            return Err("an ally target".into());
        }
        match mv.get("action").and_then(Value::as_str) {
            Some("end_turn") => Ok(ActionKey { kind: ACT_END_TURN, card: None, tgt: None, slot: None }),
            Some("play") => {
                let Some(i) = int("card_index").transpose()? else {
                    return Err("a card known by name only".into());
                };
                let card = *usize::try_from(i)
                    .ok()
                    .and_then(|i| self.hand.get(i))
                    .ok_or_else(|| format!("card_index {i} past the board's {} cards", self.hand.len()))?;
                Ok(ActionKey { kind: ACT_PLAY_CARD, card: Some(card), tgt, slot: None })
            }
            Some("potion" | "drink_potion") => {
                let slot = int("slot").transpose()?.ok_or("a potion with no slot")?;
                let slot = u32::try_from(slot).map_err(|_| format!("slot {slot}"))?;
                Ok(ActionKey { kind: ACT_USE_POTION, card: None, tgt, slot: Some(slot) })
            }
            other => Err(format!("a {other:?} move")),
        }
    }

    /// A later plan step (board positions) as the v6 plan writes it: UIDs,
    /// or the card's name when the step plays a card the board does not
    /// hold (one generated along the line).
    #[must_use]
    pub fn plan_step(&self, step: &Value) -> Option<Value> {
        let label = step.get("label").cloned();
        let mut out = match self.key_of_move(step) {
            Ok(k) => k.to_value(),
            Err(_) => {
                let name = step.get("card_name").and_then(Value::as_str)?;
                let mut v = json!({"k": ACT_PLAY_CARD, "card_id": name});
                if let Some(j) = step.get("target_index").and_then(Value::as_u64) {
                    v["tgt"] = json!(*self.enemies.get(usize::try_from(j).ok()?)?);
                }
                v
            }
        };
        if let Some(l) = label {
            out["label"] = l;
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn board() -> Value {
        json!({
            "hand": [{"id": "STRIKE_FOOL", "uid": 9}, {"id": "DEFEND_FOOL", "uid": 2}],
            "enemies": [{"id": "THE_LOST", "combat_id": 1, "hp": 0, "is_alive": false},
                        {"id": "THE_FORGOTTEN", "combat_id": 2, "hp": 40}],
            "potions": [{"slot": 0, "id": "ENTROPIC_BREW"}, {"slot": 1, "empty": true}],
        })
    }

    #[test]
    fn the_board_names_its_objects_by_uid() {
        let m = EntityMap::of_board(&board()).unwrap();
        assert_eq!((m.hand.clone(), m.enemies.clone(), m.potions.clone()), (vec![9, 2], vec![1, 2], vec![0]));
        let k = m.key_of_move(&json!({"action": "play", "card_index": 0, "target_index": 1})).unwrap();
        assert_eq!(k, ActionKey { kind: 2, card: Some(9), tgt: Some(2), slot: None });
        let k = m.key_of_move(&json!({"action": "potion", "slot": 0})).unwrap();
        assert_eq!(k, m.key_of_handle(&Handle { k: 3, card: None, tgt: Some(0), slot: Some(0) }));
        assert!(m.key_of_move(&json!({"action": "play", "card_name": "Joy"})).is_err());
        assert!(m.key_of_move(&json!({"action": "play", "card_index": 5})).is_err());
    }

    #[test]
    fn a_board_without_uids_or_with_twins_does_not_map() {
        let mut b = board();
        b["hand"][1]["uid"] = Value::Null;
        assert!(matches!(EntityMap::of_board(&b), Err(SyncError::Missing(_))));
        let mut b = board();
        b["hand"][1]["uid"] = json!(9);
        assert!(matches!(EntityMap::of_board(&b), Err(SyncError::Duplicate(_))));
    }

    #[test]
    fn a_plan_step_names_uids_or_the_card() {
        let m = EntityMap::of_board(&board()).unwrap();
        let s = m.plan_step(&json!({"action": "play", "card_index": 1, "label": "Defend"})).unwrap();
        assert_eq!(s, json!({"k": 2, "card": 2, "label": "Defend"}));
        let s = m.plan_step(&json!({"action": "play", "card_name": "Joy", "target_index": 1})).unwrap();
        assert_eq!(s, json!({"k": 2, "card_id": "Joy", "tgt": 2}));
    }
}
