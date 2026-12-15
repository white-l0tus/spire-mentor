//! The floor a won run ends on, which the survival head's clear bin counts
//! as ([`crate::model::Output::survival_with_clear_floor`]).
//!
//! Floors are the game's `TotalFloor`, the number frame header 7 carries:
//! each act is its Ancient, its rooms and its boss (the boss row plus one),
//! and the last act of an A10 run adds the second boss. A standard A10 or
//! Dread run ends on 17 + 16 + 16 = 49. It ends on 48 below A10, on 46 in
//! co-op (one room fewer an act), on 51 with Golden Compass (Act 2 becomes
//! the 16-room golden path) and on 24 in Blitz.

use serde_json::Value;
use sts2_core::runstate::RunState;
use sts2_core::{GameMode, RelicId};

use crate::model::SURV_CLEAR_FLOOR;

/// Rooms of Acts 1 to 3 (`ActModel.BaseNumberOfRooms`); co-op builds one
/// fewer.
const ROOMS: [i64; 3] = [15, 14, 13];
/// Rooms of the golden path (`GoldenPathActMap`); co-op drops one.
const GOLDEN_ROOMS: i64 = 16;
/// Rooms of a Blitz act (`BlitzActMap.pointTypes`).
const BLITZ_ROOMS: i64 = 6;
/// The act Golden Compass is picked up in: only Tezcatara, an Act 2 Ancient,
/// offers it.
const COMPASS_ACT: i64 = 2;

/// The floor `rs` ends on if it wins: the floor it stands on plus every one
/// ahead, read off its own maps (`map_length` is the boss row).
///
/// Not for a run rebuilt from a screen ([`clear_floor_of_board`]).
#[must_use]
pub fn clear_floor_of(rs: &RunState) -> f64 {
    let act = usize::from(rs.act_index.max(1));
    let last = if rs.acts.is_empty() {
        ROOMS.len()
    } else {
        rs.acts.len()
    }
    .max(act);
    // The boss row of an act whose map is not built.
    let unbuilt = |a: usize| {
        if rs.game_mode.is_blitz() {
            BLITZ_ROOMS + 1
        } else {
            let rooms = rs.acts.get(a - 1).map(|c| i64::from(c.num_rooms));
            rooms.unwrap_or_else(|| ROOMS[a.min(ROOMS.len()) - 1]) + 1
        }
    };
    let map = rs.current_act_map.as_ref();
    let boss_row = map.map_or_else(|| unbuilt(act), |m| i64::from(m.map_length));
    let second =
        act == last && (rs.has_double_boss || map.is_some_and(|m| m.second_boss.is_some()));
    // The row the run stands on: 0 at the act's entrance.
    let row = rs
        .visited_map_coords
        .iter()
        .map(|c| i64::from(c.row))
        .max()
        .unwrap_or(0);
    let here = (boss_row + i64::from(second) - row).max(0);
    let later: i64 = (act + 1..=last)
        .map(|a| unbuilt(a) + 1 + i64::from(rs.has_double_boss && a == last))
        .sum();
    (i64::from(rs.game_floor()) + here + later) as f64
}

fn int(v: Option<&Value>) -> Option<i64> {
    v.and_then(|x| x.as_i64().or_else(|| x.as_str()?.trim().parse().ok()))
}

fn holds_golden_compass(run: &Value) -> bool {
    run.get("relics")
        .and_then(Value::as_array)
        .is_some_and(|relics| {
            relics.iter().any(|r| {
                let id = r.get("id").unwrap_or(r).as_str().unwrap_or("");
                let id = id.strip_prefix("RELIC.").unwrap_or(id);
                sts2_content::names::relic_id_from_str_any_build(id) == Some(RelicId::GoldenCompass)
            })
        })
}

/// Whether `map` (a request's, by `nodes` or `rows`) is one path up the
/// middle column, as the golden path is.
fn single_path(map: &Value) -> bool {
    let list = |k: &str| map.get(k).and_then(Value::as_array).into_iter().flatten();
    let cols: Vec<Option<i64>> = list("nodes")
        .chain(list("rows").filter_map(Value::as_array).flatten())
        .map(|n| int(n.get("col")))
        .collect();
    cols.len() > 2 && cols.iter().all(|&c| c == Some(3))
}

/// [`clear_floor_of`] for a live request, from the fields the mod sends:
/// `run_state` (`ascension`, `game_mode`, `relics`), `player_count`, `act`,
/// and the act `map` where the request has one. A run rebuilt from the
/// request cannot say: a fight request carries no map, and the rebuild lays
/// Golden Compass's act out as a standard one.
///
/// With no `run_state` it is a standard A10 run's 49, and a field left out is
/// read as such a run's.
#[must_use]
pub fn clear_floor_of_board(board: &Value) -> f64 {
    let Some(run) = board.get("run_state").filter(|r| r.is_object()) else {
        return SURV_CLEAR_FLOOR;
    };
    let mode = run
        .get("game_mode")
        .and_then(Value::as_str)
        .and_then(GameMode::parse);
    if mode.is_some_and(GameMode::is_blitz) {
        return (ROOMS.len() as i64 * (BLITZ_ROOMS + 2)) as f64;
    }
    let short = i64::from(sts2_advisor::graft::is_coop(board));
    let double = int(run.get("ascension")).is_none_or(|a| a >= 10);
    let act = int(board.get("act")).filter(|a| (1..=ROOMS.len() as i64).contains(a));
    let map = board.get("map").filter(|m| m.is_object());
    // The act on screen has its own boss row, whatever laid it out.
    let shown = act.zip(map.and_then(|m| int(m.get("boss")?.get("row")).filter(|&r| r > 0)));
    let golden = holds_golden_compass(run).then(|| match act {
        Some(a) if a < COMPASS_ACT || map.is_some_and(single_path) => a,
        _ => COMPASS_ACT,
    });
    let floors: i64 = (1..)
        .zip(ROOMS)
        .map(|(a, rooms)| {
            let boss_row = match shown {
                Some((on, row)) if on == a => row,
                _ => {
                    let rooms = if golden == Some(a) {
                        GOLDEN_ROOMS
                    } else {
                        rooms
                    };
                    rooms - short + 1
                }
            };
            boss_row + 1
        })
        .sum();
    (floors + i64::from(double)) as f64
}

#[cfg(test)]
mod tests;
