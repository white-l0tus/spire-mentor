//! The run graft: the live run behind a mod message rebuilt as an engine
//! `RunManager` (GH #1426; was `realgame_instinct.graft_run`).
//!
//! The same steps, in the same load-bearing order, as the workbench's state
//! import (`Game::start_imported`: place on the map, empty the deck, relics,
//! deck, potions, HP/gold, RNG cursors last), on a run built the way the
//! Instinct student's campaign builds its own (`mode="agent"`, interactive
//! potion swap on: `sts2_e2e::env::new_run_at`), so the engine offers exactly
//! the decisions the student was trained on.

use serde_json::{json, Value};
use sts2_core::map::{ActMap, MapCoord, MapPointType};
use sts2_core::run_manager::RunManager;
use sts2_core::runstate::engine_total_floor;
use sts2_core::{GameMode, GameVersion, RelicId};
use sts2_wire::run_builder::{build_run, RunOptions};
use sts2_workbench::game::map_disagreements;
use sts2_workbench::state_import::{run_snapshot, RunSnapshot};

use crate::i18n::{tr, trf};
use crate::py;

/// The act whose map the Spoils Map quest card replaces (`SpoilsActIndex =
/// 1`, 0-based, `SpoilsMap.cs:47-50`).
pub const SPOILS_MAP_ACT: i64 = 2;

/// The act Golden Compass is picked up in, and so lays out as the golden
/// path: only Tezcatara, an Act 2 Ancient, offers it.
pub const GOLDEN_COMPASS_ACT: i64 = 2;

/// The note when a co-op run stands on the nearest node of a map that is
/// not the screen's.
pub const COOP_MAP_APPROX: &str = "co-op: placed on the nearest node of a map that differs";

/// Why a graft failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraftError {
    /// No run to rebuild, or the engine refuses it: the message is
    /// player-facing (`InstinctUnavailable`).
    Unavailable(String),
    /// A malformed message the Python graft let escape as `ValueError`.
    Value(String),
}

type Result<T> = std::result::Result<T, GraftError>;

/// The seed a seedless rebuild is built from. Nothing the student reads comes
/// from it: the act map and its bosses are the screen's, and no RNG cursor is
/// restored (a referee keeps its dice).
pub const SEEDLESS_SEED: &str = "SEEDLESS";

/// Does the message ask for a rebuild without the run's seed? A Spire Bench
/// observation has none: the run is rebuilt from what a player sees
/// (`"seedless": true`, with the act map), never from the dice.
pub fn seedless(state: &Value) -> bool {
    state.get("seedless").and_then(Value::as_bool) == Some(true)
}

fn point_type(name: &str) -> Option<MapPointType> {
    Some(match name {
        "Unknown" => MapPointType::Unknown,
        "Monster" => MapPointType::Monster,
        "Elite" => MapPointType::Elite,
        "Boss" => MapPointType::Boss,
        "Shop" => MapPointType::Shop,
        "RestSite" => MapPointType::RestSite,
        "Treasure" => MapPointType::Treasure,
        "Ancient" => MapPointType::Ancient,
        _ => return None,
    })
}

fn xy(v: &Value) -> Option<(i32, i32)> {
    let c = i32::try_from(v.get("col")?.as_i64()?).ok()?;
    let r = i32::try_from(v.get("row")?.as_i64()?).ok()?;
    Some((c, r))
}

/// The act map a screen shows (the mod's flat `nodes`, or headless `rows`, of
/// nodes with `type` and `children`; `boss`; and on an A10 final act the
/// second boss node, as `second_boss` or a Boss node above the boss) as an
/// engine `ActMap`,
/// laid out the way the generator lays its own: the start node at (3, 0),
/// typed `Ancient`, leading to every node of row 1; the boss on the row
/// after the last room row.
///
/// # Errors
///
/// A node or edge the screen's map does not describe.
pub fn import_act_map(fm: &Value) -> std::result::Result<ActMap, String> {
    let (bc, br) = xy(py::get(fm, "boss")).ok_or("the map has no boss node")?;
    let mut map = ActMap::new(br - 1);
    let start = map.get_or_create(3, 0);
    map.point_mut(start).point_type = MapPointType::Ancient;
    map.start = Some(start);
    let boss = map.get_or_create(bc, br);
    map.point_mut(boss).point_type = MapPointType::Boss;
    map.boss = Some(boss);
    let nodes: Vec<&Value> = if py::list(fm, "nodes").is_empty() {
        py::list(fm, "rows").iter().flat_map(py::as_list).collect()
    } else {
        py::list(fm, "nodes").iter().collect()
    };
    for n in &nodes {
        let (c, r) = xy(n).ok_or("a map node has no coordinate")?;
        let ty = py::get(n, "type").as_str().unwrap_or("");
        let ty = point_type(ty).ok_or_else(|| format!("unknown map node type {ty:?}"))?;
        let i = map.get_or_create(c, r);
        map.point_mut(i).point_type = ty;
    }
    // The A10 second boss: its own key, or a Boss node above the boss.
    let second = xy(py::get(fm, "second_boss"))
        .or_else(|| nodes.iter().filter_map(|n| xy(n)).find(|&(_, r)| r > br));
    if let Some((sc, sr)) = second {
        let i = map.get_or_create(sc, sr);
        map.point_mut(i).point_type = MapPointType::Boss;
        map.second_boss = Some(i);
    }
    for n in &nodes {
        let (c, r) = xy(n).ok_or("a map node has no coordinate")?;
        let from = map.get_or_create(c, r);
        if r == 1 {
            map.add_child(start, from);
        }
        for child in py::list(n, "children") {
            let (cc, cr) = xy(child).ok_or("a map edge has no coordinate")?;
            if map.get_point(MapCoord::new(cc, cr)).is_none() {
                return Err(format!(
                    "({c}, {r}) leads to ({cc}, {cr}), which is not on the map"
                ));
            }
            let to = map.get_or_create(cc, cr);
            map.add_child(from, to);
        }
    }
    if let Some(sb) = map.second_boss {
        if !map.children_idx_of(boss).contains(&sb) {
            map.add_child(boss, sb);
        }
    }
    Ok(map)
}

/// The engine's own `&'static` id of a boss encounter the screen names.
pub(crate) fn boss_encounter(id: &Value) -> Result<Option<&'static str>> {
    let Some(id) = id.as_str().filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    sts2_core::run_room_gen::all_boss_encounter_ids()
        .into_iter()
        .find(|b| *b == id)
        .map(Some)
        .ok_or_else(|| {
            unavailable(trf(
                "the engine knows no boss encounter {id}",
                &[("id", &format!("{id:?}"))],
            ))
        })
}

/// Put the screen's act map on `rm` (advanced to `act`), with the bosses the
/// screen names. A second boss the screen does not name yet stays unnamed:
/// the student is not shown what the player cannot see.
fn install_screen_map(rm: &mut RunManager, act: i64, state: &Value) -> Result<()> {
    let fm = py::get(state, "map");
    if !py::truthy(fm) || (py::list(fm, "rows").is_empty() && py::list(fm, "nodes").is_empty()) {
        return Err(unavailable(tr(
            "a rebuild without the seed needs the act map",
        )));
    }
    let _ = enter_act(rm, act);
    let map = import_act_map(fm)
        .map_err(|e| unavailable(trf("the act map cannot be read ({e})", &[("e", &e)])))?;
    let boss = boss_encounter(py::get(py::get(fm, "boss"), "id"))?;
    let second = boss_encounter(py::get(py::get(fm, "second_boss"), "id"))?;
    let idx = usize::try_from(act - 1)
        .map_err(|_| unavailable(trf("act {act} is out of range", &[("act", &act)])))?;
    let rooms = rm.run_state.generated_rooms.get_mut(idx).ok_or_else(|| {
        unavailable(trf(
            "the engine has no rooms for act {act}",
            &[("act", &act)],
        ))
    })?;
    if let Some(b) = boss {
        rooms.boss_id = b;
    }
    rooms.second_boss_id = second;
    rm.run_state.current_act_map = Some(map);
    Ok(())
}

fn unavailable(msg: impl Into<String>) -> GraftError {
    GraftError::Unavailable(msg.into())
}

/// A multiplayer run (`player_count` > 1): AI partners, Steam co-op.
#[must_use]
pub fn is_coop(state: &Value) -> bool {
    let n = py::get(state, "player_count");
    let n = if py::truthy(n) { n } else { &Value::Null };
    match n {
        Value::Null => false,
        Value::Bool(b) => i64::from(*b) > 1,
        Value::Number(x) => x
            .as_i64()
            .or_else(|| x.as_f64().map(|f| f as i64))
            .is_some_and(|v| v > 1),
        Value::String(s) => s.trim().parse::<i64>().is_ok_and(|v| v > 1),
        _ => false,
    }
}

/// Whether `run_state.relics` (the mod's objects, or bare ids) holds Golden
/// Compass.
fn holds_golden_compass(run: &Value) -> bool {
    py::list(run, "relics").iter().any(|r| {
        let id = r.get("id").unwrap_or(r).as_str().unwrap_or("");
        let id = id.strip_prefix("RELIC.").unwrap_or(id);
        sts2_content::names::relic_id_from_str_any_build(id) == Some(RelicId::GoldenCompass)
    })
}

/// Whether the request's act map (`nodes`, or headless `rows`) is one path up
/// the middle column, as the golden path is. `None` when it shows no node.
fn single_path(state: &Value) -> Option<bool> {
    let map = py::get(state, "map");
    let cols: Vec<Option<i64>> = py::list(map, "nodes")
        .iter()
        .chain(py::list(map, "rows").iter().flat_map(py::as_list))
        .map(|n| n.get("col").and_then(Value::as_i64))
        .collect();
    (!cols.is_empty()).then(|| cols.len() > 2 && cols.iter().all(|&c| c == Some(3)))
}

/// The act that is the golden path on the run behind `state`, when it holds
/// Golden Compass (C# `GoldenCompass.GoldenPathAct`). The mod sends no such
/// number (the relic shows no counter), so the screen's map says it: the act
/// on screen when the map is one path, [`GOLDEN_COMPASS_ACT`] when a later
/// act's map forks, and no act when the map of Act 2 or earlier forks. A
/// request without a map (a fight's) is read as picked up in Act 2.
#[must_use]
pub fn golden_path_act(state: &Value) -> Option<i64> {
    if !holds_golden_compass(py::get(state, "run_state")) {
        return None;
    }
    let act = py::get(state, "act");
    let Some(act) = act
        .as_i64()
        .or_else(|| act.as_str()?.trim().parse().ok())
        .filter(|&a| a >= 1)
    else {
        return Some(GOLDEN_COMPASS_ACT);
    };
    match single_path(state) {
        Some(true) => Some(act),
        Some(false) => (act > GOLDEN_COMPASS_ACT).then_some(GOLDEN_COMPASS_ACT),
        None => Some(act.min(GOLDEN_COMPASS_ACT)),
    }
}

/// `_room_kind`: `monster` / `elite` / `boss`, `monster` for anything else.
fn room_kind(src: &Value) -> &'static str {
    let raw = py::get(src, "room_type");
    let raw = if py::truthy(raw) {
        py::str_of(raw).to_lowercase()
    } else {
        String::new()
    };
    match raw.as_str() {
        "elite" => "elite",
        "boss" => "boss",
        _ => "monster",
    }
}

/// The room the mod says the player stands in (`current_room`, the game's
/// `RoomType` name), in the engine's `set_room_type` spelling. `None` when
/// the message has none, or names one a map node cannot be (`Map`,
/// `Unassigned`).
#[must_use]
pub fn live_room(state: &Value) -> Option<&'static str> {
    match state.get("current_room").and_then(Value::as_str)? {
        "Monster" => Some("monster"),
        "Elite" => Some("elite"),
        "Boss" => Some("boss"),
        "Event" => Some("event"),
        "Shop" => Some("shop"),
        "RestSite" => Some("rest_site"),
        "Treasure" => Some("treasure"),
        _ => None,
    }
}

/// The fight's room kind, if the request has one.
fn graft_room(state: &Value) -> Option<&'static str> {
    [state, py::get(state, "combat")]
        .into_iter()
        .find(|src| src.is_object() && py::truthy(py::get(src, "room_type")))
        .map(room_kind)
}

/// `realgame_instinct_screens.card_spec`: a wire Card as a graft card spec.
#[must_use]
pub fn card_spec(card: &Value) -> Value {
    let level = match py::get(card, "upgrade_level") {
        Value::Null => json!(i64::from(py::truthy(py::get(card, "upgraded")))),
        v => v.clone(),
    };
    let level = if py::truthy(&level) {
        py::int_of(&level)
    } else {
        0
    };
    let mut spec = json!({"id": py::get(card, "id"), "upgraded": level});
    let ench = py::get(card, "enchantment");
    if py::truthy(ench) {
        let amount = py::get(card, "enchantment_amount");
        let amount = if py::truthy(amount) {
            py::int_of(amount)
        } else {
            1
        };
        spec["enchantment"] = ench.clone();
        spec["enchantment_amount"] = json!(amount);
    }
    // Mad Science's per-card type and rider (Tinker Time's picks).
    let rider = py::get(card, "tinker_time_rider");
    if py::truthy(rider) {
        spec["tinker_time_rider"] = rider.clone();
        spec["type"] = py::get(card, "type").clone();
    }
    spec
}

fn coord(c: i64, r: i64) -> MapCoord {
    MapCoord::new(c as i32, r as i32)
}

fn place_on_map(
    rm: &mut RunManager,
    act: i64,
    col: i64,
    row: i64,
    visited: Vec<MapCoord>,
    act_floor: i64,
    total: i64,
) -> std::result::Result<(), String> {
    let act =
        u8::try_from(act).map_err(|_| format!("debug_place_on_map: act {act} out of range"))?;
    rm.debug_place_on_map(
        act,
        coord(col, row),
        visited,
        act_floor as i32,
        total as i32,
    )
    .map_err(|e| format!("debug_place_on_map: {e}"))
}

/// Advance `rm` to `act` and return the engine's map of it:
/// `debug_place_on_map` walks the acts (generating each map off its own map
/// RNG) before it checks the node, so an off-map coordinate advances the
/// run and is then refused.
fn enter_act(rm: &mut RunManager, act: i64) -> Value {
    let _ = place_on_map(rm, act, -1, -1, Vec::new(), 0, 0);
    let fm = sts2_wire::emit::run_manager::full_map(rm);
    if py::truthy(&fm) {
        fm
    } else {
        json!({})
    }
}

/// `int(d.get(k) or default)`.
fn int_or(d: &Value, key: &str, default: i64) -> i64 {
    let v = py::get(d, key);
    if py::truthy(v) {
        py::int_of(v)
    } else {
        default
    }
}

/// Place `rm` on the engine-map node of `act` nearest `(col, row)`.
fn place_nearest(
    rm: &mut RunManager,
    act: i64,
    col: i64,
    row: i64,
    total_floor: i64,
) -> Result<()> {
    // The failed placement already advanced the run to `act` and generated
    // its map, so the engine's own act map is readable here.
    let full = sts2_wire::emit::run_manager::full_map(rm);
    let mut nodes: Vec<(i64, i64)> = py::list(&full, "rows")
        .iter()
        .flat_map(py::as_list)
        .map(|n| (py::int_of(py::get(n, "col")), py::int_of(py::get(n, "row"))))
        .collect();
    nodes.sort_by_key(|&(c, r)| ((r - row).abs(), (c - col).abs()));
    for (c, r) in nodes {
        if place_on_map(rm, act, c, r, Vec::new(), r + 1, total_floor).is_ok() {
            return Ok(());
        }
    }
    Err(unavailable(tr(
        "no node of the engine's map takes this co-op position",
    )))
}

/// Node types a map-less graft prefers for a room kind, best first.
fn room_node_types(room: Option<&str>) -> &'static [&'static str] {
    match room {
        Some("monster") => &["Monster", "Unknown"],
        Some("elite") => &["Elite", "Unknown"],
        _ => &[],
    }
}

/// Place `rm` on a node of `act` in the row the game `floor` stands on,
/// of the room's kind when the row has one. Returns the act-local row.
fn place_by_floor(rm: &mut RunManager, act: i64, floor: i64, room: Option<&str>) -> Result<i64> {
    let total = engine_total_floor(floor, act);
    let mut before = 0;
    let mut fm = json!({});
    for a in 1..=act {
        fm = enter_act(rm, a);
        if a < act {
            before += int_or(
                py::get(&fm, "boss"),
                "row",
                py::list(&fm, "rows").len() as i64,
            );
        }
    }
    let mut row = (total - before).max(0);
    let boss = py::get(&fm, "boss").clone();
    let boss_row = int_or(&boss, "row", py::list(&fm, "rows").len() as i64);
    let second = py::get(&fm, "second_boss").clone();
    if room == Some("boss") || row >= boss_row {
        let pt = if row > boss_row && !py::get(&second, "row").is_null() {
            &second
        } else {
            &boss
        };
        if !py::get(pt, "row").is_null() {
            let r = py::int_of(py::get(pt, "row"));
            place_on_map(
                rm,
                act,
                py::int_of(py::get(pt, "col")),
                r,
                Vec::new(),
                r + 1,
                total,
            )
            .map_err(GraftError::Value)?;
            return Ok(r);
        }
        row = boss_row - 1;
    }
    let prefer = room_node_types(room);
    let mut nodes: Vec<&Value> = py::list(&fm, "rows")
        .iter()
        .flat_map(py::as_list)
        .filter(|n| {
            let r = n.get("row").map_or(-1, py::int_of);
            r == row
        })
        .collect();
    nodes.sort_by_key(|n| {
        py::get(n, "type")
            .as_str()
            .and_then(|t| prefer.iter().position(|p| *p == t))
            .unwrap_or(prefer.len())
    });
    let picks: Vec<i64> = nodes
        .iter()
        .map(|n| py::int_of(py::get(n, "col")))
        .collect();
    for col in picks {
        if place_on_map(rm, act, col, row, Vec::new(), row + 1, total).is_ok() {
            return Ok(row);
        }
    }
    Err(unavailable(trf(
        "no node of act {act}'s map stands on floor {floor}",
        &[("act", &act), ("floor", &floor)],
    )))
}

/// The [`RunOptions::game_mode`] of the run behind `state` on build
/// `version`: Dread when the mod's `run_state.game_mode` names it on a build
/// that has the mode, else `None` (standard: an absent or null field, and
/// every other mode). Every run rebuilt from a screen takes it: the mode and
/// the act's dominion are what a model reads of a Dread run between fights
/// too, not only what a fight board brings in.
pub(crate) fn run_game_mode(state: &Value, version: &str) -> Option<&'static str> {
    let mode = GameMode::parse(py::get(py::get(state, "run_state"), "game_mode").as_str()?)?;
    let build: GameVersion = version.parse().ok()?;
    (mode.is_dread() && build >= mode.min_game_version()).then(|| mode.as_str())
}

fn new_run(snap: &RunSnapshot, state: &Value, version: &str, spoils: bool) -> Result<RunManager> {
    // A seedless rebuild cannot roll the act-1 variant from the seed: the
    // screen names it (`act1`).
    let act1 = if seedless(state) {
        state.get("act1").and_then(Value::as_str).unwrap_or("roll")
    } else {
        "roll"
    };
    let (mut rm, _) = build_run(&RunOptions {
        game_version: Some(version),
        string_seed: Some(&snap.seed),
        character: &snap.character,
        ascension_level: snap.ascension,
        neow_start: false,
        mode: Some("agent"),
        interactive_potion_swap: true,
        act1,
        game_mode: run_game_mode(state, version),
        ..RunOptions::default()
    })
    .map_err(|e| {
        unavailable(trf(
            "the engine cannot rebuild this run ({e})",
            &[("e", &e)],
        ))
    })?;
    // Golden Compass replaces its act's map as the act is built
    // (`GoldenCompass.ModifyGeneratedMap`), and the relics are restored only
    // after placement: hold it first, with its `GoldenPathAct`, or the act is
    // built as a standard map and the screen's node is not on it.
    if let Some(act) = golden_path_act(state).and_then(|a| i32::try_from(a).ok()) {
        let rs = &mut rm.run_state;
        if !rs.relics.contains(&RelicId::GoldenCompass) {
            rs.relics.push(RelicId::GoldenCompass);
        }
        rs.relic_counters.insert(RelicId::GoldenCompass, act);
        if act == i32::from(rs.act_index) {
            rs.generate_map();
        }
    }
    if is_coop(state) {
        // The game builds co-op act maps one room shorter, from the same map
        // RNG (`ActModel.GetNumberOfRooms(isMultiplayer)`): the engine then
        // builds exactly the screen's map (19 of 19 recorded co-op acts).
        rm.debug_use_coop_maps()
            .map_err(|e| GraftError::Value(format!("debug_use_coop_maps: {e}")))?;
    }
    if spoils {
        // The Spoils Map quest card swaps act 2's map for the hourglass one
        // as the act is built (`SpoilsMap.ModifyGeneratedMap`), and the deck
        // is restored only after placement: put the card in first, or act 2
        // is built as a standard map.
        sts2_wire::graft::set_master_deck(&mut rm, &json!([{"id": "SPOILS_MAP", "upgraded": 0}]))
            .map_err(GraftError::Value)?;
    }
    Ok(rm)
}

/// A `?` node stands in the room it turned out to be (GH #1646). Placement
/// types the room from the map node, so a resolved `?` read as `unknown`,
/// while the run the student was trained on stands in the event, fight,
/// shop or treasure the `?` rolled (`current_room.room_type`, RUNCTX
/// `X_ROOM`). The mod names that room (`current_room`); a typed node is
/// left as its own room.
fn resolve_question_mark(rm: &mut RunManager, state: &Value) -> Result<()> {
    let on_question_mark = rm
        .run_state
        .current_room
        .is_some_and(|r| r.room_type == sts2_core::runstate::RoomType::Unknown);
    if let (true, Some(room)) = (on_question_mark, live_room(state)) {
        sts2_wire::graft::set_room_type(rm, room).map_err(GraftError::Value)?;
    }
    Ok(())
}

/// Rebuild the live run behind `state` (a mod message) as an engine
/// `RunManager` on game build `version`.
///
/// Returns `(rm, notes)`: the run, parked in `map_choice` at the player's
/// node, and what could not be restored.
///
/// # Errors
///
/// [`GraftError::Unavailable`]: no run to rebuild, or the engine refuses it.
#[allow(clippy::too_many_lines)]
pub fn graft_run(state: &Value, version: &str) -> Result<(RunManager, Vec<String>)> {
    let mut notes: Vec<String> = Vec::new();
    let Value::Object(msg) = state else {
        return Err(unavailable(tr(
            "no run to rebuild (the message is not a dict)",
        )));
    };
    let seedless = seedless(state);
    let mut owned;
    let msg = if seedless {
        owned = msg.clone();
        // `seedless_seed`: another placeholder, when the caller looks for dice
        // that roll what the screen shows (an event's rolled options).
        let placeholder = msg
            .get("seedless_seed")
            .and_then(Value::as_str)
            .unwrap_or(SEEDLESS_SEED)
            .to_owned();
        owned.insert("seed".into(), Value::String(placeholder));
        owned.remove("rng");
        &owned
    } else {
        msg
    };
    let snap = run_snapshot(msg, &mut notes)
        .map_err(|e| unavailable(trf("no run to rebuild ({why})", &[("why", &e.0)])))?;
    if seedless {
        // Expected, not a loss: a referee keeps its dice.
        notes.retain(|n| !n.starts_with("No RNG cursors"));
    }
    let deck = py::list(py::get(state, "run_state"), "master_deck");
    let spoils_quest = deck.iter().any(|c| {
        c.is_object() && {
            let id = py::get(c, "id");
            let id = if py::truthy(id) {
                py::str_of(id)
            } else {
                String::new()
            };
            id.to_uppercase().ends_with("SPOILS_MAP")
        }
    });
    let visited: Vec<MapCoord> = snap
        .visited()
        .into_iter()
        .map(|(c, r)| coord(i64::from(c), i64::from(r)))
        .collect();
    let total_floor = engine_total_floor(snap.floor, snap.act);

    let mut rm = new_run(&snap, state, version, spoils_quest)?;
    if seedless {
        install_screen_map(&mut rm, snap.act, state)?;
    }
    if let Some((_, 0)) = snap.coord() {
        // The act's start node (the Ancient): the engine's run stands at the
        // act entrance there, not on the node (GH #1654).
        let act = u8::try_from(snap.act)
            .map_err(|_| GraftError::Value(format!("act {} out of range", snap.act)))?;
        rm.debug_park_at_act_entrance(act, total_floor as i32)
            .map_err(|e| unavailable(trf("the map does not match this run ({e})", &[("e", &e)])))?;
        // The run's first map opens in Neow's room, and the run the student
        // was trained on is still in that event room (no node) there; a
        // later act's entrance stands in none (GH #1646).
        // The game's room there is `Map` once the map opens (GH #1664), so
        // only a room the map cannot name (`live_room`) keeps it out.
        if act == 1 && live_room(state).is_none_or(|r| r == "event") {
            sts2_wire::graft::set_room_type(&mut rm, "event").map_err(GraftError::Value)?;
        }
    } else if let Some((col, row)) = snap.coord() {
        let (col, row) = (i64::from(col), i64::from(row));
        let place = |rm: &mut RunManager| {
            place_on_map(
                rm,
                snap.act,
                col,
                row,
                visited.clone(),
                row + 1,
                total_floor,
            )
        };
        let placed: std::result::Result<(), String> = match place(&mut rm).and_then(|()| {
            if !spoils_quest
                && snap.act == SPOILS_MAP_ACT
                && !map_disagreements(&rm, &snap).is_empty()
            {
                Err("act 2's standard map is not the screen's".to_string())
            } else {
                Ok(())
            }
        }) {
            Ok(()) => Ok(()),
            Err(first) if seedless || spoils_quest || snap.act != SPOILS_MAP_ACT => Err(first),
            Err(first) => {
                // The quest is done (the card left the deck) but its act
                // keeps the hourglass map: rebuild with the card for the
                // map, and keep that only if it is the screen's.
                let mut spoils_rm = new_run(&snap, state, version, true)?;
                match place(&mut spoils_rm) {
                    Err(e) => Err(e),
                    Ok(()) if !map_disagreements(&spoils_rm, &snap).is_empty() => Err(first),
                    Ok(()) => {
                        rm = spoils_rm;
                        Ok(())
                    }
                }
            }
        };
        match placed {
            Ok(()) => {
                notes.extend(map_disagreements(&rm, &snap));
                resolve_question_mark(&mut rm, state)?;
            }
            Err(e) if !is_coop(state) => {
                return Err(unavailable(trf(
                    "the map does not match this run ({e})",
                    &[("e", &e)],
                )));
            }
            Err(_) => {
                // Co-op, and the co-op map still differs: stand on the
                // nearest node of the engine's map in the same act, so act,
                // floor and the room's place in the act stay right.
                place_nearest(&mut rm, snap.act, col, row, total_floor)?;
                notes.push(COOP_MAP_APPROX.into());
            }
        }
    } else {
        // Fight requests carry no map graph (GH #1212): place by the
        // screen's act and floor, or the student reads every fight as the
        // first room of the run.
        let row = place_by_floor(&mut rm, snap.act, snap.floor, graft_room(state))?;
        notes.push(format!("no map position: placed by floor on row {row}"));
    }

    // Deck emptied BEFORE the relics (on-obtain upgrades must not chew on
    // it), then set whole -- ids, upgrades AND enchantments -- with no hook
    // firing.
    rm.run_state.master_deck.clear();
    // The relics are set whole too. Their pickup hooks still run (relic
    // state, counters), but some rewrite the relic list itself, which the live
    // list already shows: Touch of Orobas refines the first starter-rarity
    // relic (a held Divine Destiny became Circlet; the fresh run's own
    // starter, left in place, became a second Divine Destiny). So the list is
    // put back to the live one, in its order, after the hooks.
    rm.run_state.relics.clear();
    // The map is the screen's, placed above. A pickup hook that lays out a
    // map (Golden Compass's `GoldenPathAct` is the act it is picked up in)
    // would roll it again, for the act the screen stands in.
    let placed_map = rm.run_state.current_act_map.clone();
    for relic in &snap.relics {
        sts2_wire::graft::force_add_relic(&mut rm, relic).map_err(GraftError::Value)?;
    }
    let live: Vec<_> = snap
        .relics
        .iter()
        .filter_map(|r| {
            sts2_content::names::relic_id_from_str_any_build(r.strip_prefix("RELIC.").unwrap_or(r))
        })
        .collect();
    rm.run_state
        .relic_counters
        .retain(|id, _| live.contains(id));
    // The counters the board shows (Book of Five Rings' cards toward its
    // heal), in the engine's terms. Left at the pickup value, the rebuilt run
    // fired them at other times than the game's. Taken only where the engine
    // value shows back as the same number; Toy Box and Pocketwatch keep more
    // than they show.
    for (name, shown) in &snap.relic_counters {
        let Some(id) = sts2_content::names::relic_id_from_str_any_build(name) else {
            continue;
        };
        if matches!(name.as_str(), "TOY_BOX" | "POCKETWATCH") {
            continue;
        }
        // Winged Boots show the uses left of their three; the engine counts
        // the uses.
        if name == "WINGED_BOOTS" {
            if let Ok(left @ 0..=3) = i32::try_from(*shown) {
                rm.run_state.relic_counters.insert(id, 3 - left);
            }
            continue;
        }
        let engine = sts2_e2e::snapshot::engine_counter(name, *shown).unwrap_or(*shown);
        if sts2_e2e::snapshot::display_counter(name, engine) != Some(*shown) {
            continue;
        }
        if let Ok(v) = i32::try_from(engine) {
            rm.run_state.relic_counters.insert(id, v);
        }
    }
    // What a relic's used-up mark and status say and no number shows: a spent
    // Lizard Tail saves nobody again, and the encoder reads it as spent.
    for (name, engine) in &snap.relic_states {
        if let Some(id) = sts2_content::names::relic_id_from_str_any_build(name) {
            rm.run_state.relic_counters.insert(id, *engine);
        }
    }
    // Obtaining a relic takes it out of the relic pools (C# `RelicCmd.Obtain`):
    // left in, a relic the run gives away comes back on the next pull
    // (Ranwid's relic trade, GH #1760).
    for &id in &live {
        rm.run_state.remove_relic_from_grab_bags(id);
    }
    rm.run_state.relics = live;
    rm.run_state.current_act_map = placed_map;
    // Golden Compass's `GoldenPathAct`: its pickup hook above took the act
    // the screen stands in.
    match golden_path_act(state).and_then(|a| i32::try_from(a).ok()) {
        Some(act) => {
            rm.run_state
                .relic_counters
                .insert(RelicId::GoldenCompass, act);
        }
        None => {
            rm.run_state.relic_counters.remove(&RelicId::GoldenCompass);
        }
    }
    // The pickup hooks queue the choices the live run already made (Lead
    // Paperweight's choose screen): left queued, the first one surfaces in
    // place of the next real screen (GH #1183).
    rm.debug_clear_pending_choices();
    let specs: Vec<Value> = deck
        .iter()
        .filter(|c| c.is_object())
        .map(card_spec)
        .collect();
    let missing = sts2_wire::graft::set_master_deck(&mut rm, &Value::Array(specs))
        .map_err(GraftError::Value)?;
    if !missing.is_empty() {
        notes.push(format!("deck cards not built: {}", missing.join(", ")));
    }
    sts2_wire::graft::set_potion_state(&mut rm, &snap.potions, &[]).map_err(GraftError::Value)?;
    // The belt the screen shows (`potion_slot_count`, else one entry per
    // slot, empty ones included). A pickup hook above may have grown it:
    // Large Capsule obtains two relics off the rebuilt run's own pulls, a
    // Potion Belt among them on some seeds (GH #1848).
    let slots = if snap.potion_slots > 0 {
        snap.potion_slots
    } else {
        py::list(py::get(state, "run_state"), "potions").len() as i64
    };
    if let Ok(slots) = i32::try_from(slots) {
        if slots > 0 {
            rm.run_state.max_potion_slots = slots;
        }
    }
    let clamp = |v: i64| i32::try_from(v).unwrap_or(if v < 0 { i32::MIN } else { i32::MAX });
    rm.debug_set_player(
        Some(clamp(snap.hp)),
        Some(clamp(snap.max_hp)),
        Some(clamp(snap.gold)),
    );
    if let Some(rng) = &snap.rng {
        let counters: std::result::Result<Vec<(String, u32)>, String> = rng
            .counters
            .iter()
            .map(|(k, v)| {
                u32::try_from(*v)
                    .map(|v| (k.clone(), v))
                    .map_err(|_| format!("cursor {k:?} = {v} is out of range"))
            })
            .collect();
        match counters.and_then(|c| sts2_wire::graft::set_rng_counters(&mut rm, rng.run_seed, &c)) {
            Err(e) => notes.push(format!("RNG cursors not restored ({e})")),
            Ok(ignored) => {
                let run_level: Vec<String> = ignored
                    .into_iter()
                    .filter(|n| !n.starts_with("combat_"))
                    .collect();
                if !run_level.is_empty() {
                    notes.push(format!("RNG streams not carried: {}", run_level.join(", ")));
                }
            }
        }
    }
    Ok((rm, notes))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn floors_and_card_specs_read_like_python() {
        assert_eq!(engine_total_floor(17, 1), 16);
        assert_eq!(engine_total_floor(18, 2), 16);
        assert_eq!(engine_total_floor(0, 0), 0);
        assert_eq!(
            card_spec(&json!({"id": "BASH", "upgraded": true})),
            json!({"id": "BASH", "upgraded": 1})
        );
        assert_eq!(
            card_spec(&json!({"id": "X", "upgrade_level": 2, "enchantment": "SHARP"})),
            json!({"id": "X", "upgraded": 2, "enchantment": "SHARP", "enchantment_amount": 1})
        );
        assert!(is_coop(&json!({"player_count": 2})));
        assert!(!is_coop(&json!({"player_count": "x"})));
        assert_eq!(
            graft_room(&json!({"combat": {"room_type": "Elite"}})),
            Some("elite")
        );
    }

    #[test]
    fn a_message_without_a_run_is_unavailable() {
        let e = graft_run(&json!({"type": "advice_request"}), "v0.111.0").unwrap_err();
        assert!(matches!(e, GraftError::Unavailable(m) if m.starts_with("no run to rebuild")));
    }

    /// A screen between fights, as the mod sends it on a run in `mode`
    /// (`None`: the field left out), standing in `act` with `deck`.
    fn mode_message(mode: Option<Value>, act: i64, deck: &[&str]) -> Value {
        let mut msg = json!({
            "type": "advice_request",
            "advice_for": "card_reward",
            "seed": "DREADTEST",
            "act": act,
            "floor": (act - 1) * 17 + 2,
            "run_state": {"character": "SILENT", "ascension": 10, "hp": 56, "max_hp": 70,
                          "master_deck": deck.iter().map(|id| json!({"id": id})).collect::<Vec<_>>()}
        });
        if let Some(mode) = mode {
            msg["run_state"]["game_mode"] = mode;
        }
        msg
    }

    /// `run_state.game_mode` is the rebuilt run's between fights too: a
    /// model reads a Dread run's act dominion on every screen.
    #[test]
    fn a_dread_message_rebuilds_a_dread_run() {
        for act in 1..=3 {
            let msg = mode_message(Some(json!("dread")), act, &["ASCENDERS_BANE"]);
            let (rm, _) = graft_run(&msg, "v0.115.0").expect("graft");
            assert_eq!(rm.run_state.game_mode, GameMode::Dread, "act {act}");
            assert_eq!(i64::from(rm.run_state.act_index), act);
            let rooms = &rm.run_state.generated_rooms[usize::from(rm.run_state.act_index) - 1];
            let boss = rooms.second_boss_id.unwrap_or(rooms.boss_id);
            let dominion = sts2_core::Dominion::for_boss(boss);
            assert!(dominion.is_some(), "act {act}: {boss}");
            assert_eq!(rm.run_state.act_dominion(), dominion, "act {act}");
            // The deck is the screen's: none of the banes a Dread run takes
            // on the way to its act is left beside them.
            assert_eq!(rm.run_state.master_deck.len(), 1, "act {act}");
        }
    }

    #[test]
    fn a_message_without_dread_rebuilds_a_standard_run() {
        let modes = [
            None,
            Some(Value::Null),
            Some(json!("standard")),
            Some(json!("daily")),
            Some(json!("blitz")),
        ];
        for mode in modes {
            let msg = mode_message(mode.clone(), 1, &[]);
            let (rm, _) = graft_run(&msg, "v0.115.0").expect("graft");
            assert_eq!(rm.run_state.game_mode, GameMode::Standard, "{mode:?}");
            assert_eq!(rm.run_state.act_dominion(), None, "{mode:?}");
        }
        // A build from before the mode still rebuilds the run.
        let msg = mode_message(Some(json!("dread")), 1, &[]);
        let (rm, _) = graft_run(&msg, "v0.111.0").expect("graft");
        assert_eq!(rm.run_state.game_mode, GameMode::Standard);
    }

    #[test]
    fn live_fool_reward_rebuilds_on_the_fool_build() {
        let state = json!({
            "type": "advice_request",
            "advice_for": "card_reward",
            "seed": "FOOLTEST",
            "act": 1,
            "floor": 1,
            "run_state": {"character": "FOOL", "ascension": 10, "hp": 60, "max_hp": 77}
        });
        let (rm, _) = graft_run(&state, "v0.113.0").expect("rebuild the live Fool run");
        assert_eq!(
            rm.run_state.character_id,
            sts2_core::potions::CharacterId::Fool
        );
    }

    /// A run's act map as the agent sends it: the mod's map (flat `nodes`
    /// without the start, `current`, `visited`, `boss`) with the boss ids the
    /// screen shows.
    pub(crate) fn screen_map(rm: &RunManager) -> Value {
        let fm = sts2_wire::emit::run_manager::full_map(rm);
        let nodes: Vec<Value> = py::list(&fm, "rows")
            .iter()
            .flat_map(py::as_list)
            .filter(|n| n["row"] != json!(0))
            .map(|n| json!({"col": n["col"], "row": n["row"], "type": n["type"], "children": n["children"]}))
            .collect();
        json!({
            "nodes": nodes,
            "current": fm["current_coord"],
            "visited": [],
            "boss": fm["boss"],
            "second_boss": fm["second_boss"],
        })
    }

    pub(crate) fn reference_run(act: i64) -> RunManager {
        let (mut rm, _) = build_run(&RunOptions {
            game_version: Some("v0.111.0"),
            string_seed: Some("REFERENCE"),
            character: "Ironclad",
            ascension_level: 10,
            neow_start: false,
            mode: Some("agent"),
            interactive_potion_swap: true,
            act1: "underdocks",
            ..RunOptions::default()
        })
        .expect("reference run");
        let _ = enter_act(&mut rm, act);
        rm
    }

    pub(crate) fn seedless_message(fm: &Value, act: i64) -> Value {
        let mut fm = fm.clone();
        let first = py::list(&fm, "nodes")
            .iter()
            .find(|n| n["row"] == json!(1))
            .expect("a row-1 node")
            .clone();
        fm["current"] = json!({"col": first["col"], "row": first["row"]});
        json!({
            "seedless": true,
            "act1": "underdocks",
            "act": act,
            "floor": 1,
            "map": fm,
            "run_state": {
                "character": "IRONCLAD", "ascension": 10,
                "hp": 60, "max_hp": 80, "gold": 99,
                "master_deck": [{"id": "BASH", "upgraded": 0}],
                "relics": [{"id": "BURNING_BLOOD"}], "potions": [],
            },
        })
    }

    fn rows_of(fm: &Value) -> Value {
        let mut v: Vec<String> = py::list(fm, "nodes")
            .iter()
            .map(ToString::to_string)
            .collect();
        v.sort();
        json!(v)
    }

    /// GH #1848: the rebuilt belt is the screen's, whatever the relics'
    /// pickup hooks did. Large Capsule obtains two relics off the rebuilt
    /// run's pulls, on some placeholder seeds a Potion Belt (+2 slots).
    #[test]
    fn a_rebuild_keeps_the_screens_belt_size() {
        // The relics' pickup effects are content callbacks.
        sts2_e2e::env::ensure_engine_installed();
        let reference = screen_map(&reference_run(1));
        let mut msg = seedless_message(&reference, 1);
        msg["run_state"]["relics"] = json!([{"id": "BURNING_BLOOD"}, {"id": "LARGE_CAPSULE"}]);
        msg["run_state"]["potions"] =
            json!([{"slot": 0, "empty": true, "id": null}, {"slot": 1, "empty": true, "id": null}]);
        for n in 1..=300 {
            msg["seedless_seed"] = json!(format!("{SEEDLESS_SEED}-v{n}"));
            let (rm, _) = graft_run(&msg, "v0.111.0").expect("graft");
            assert_eq!(rm.run_state.max_potion_slots, 2, "placeholder v{n}");
        }
    }

    #[test]
    fn a_seedless_rebuild_stands_on_the_screens_map_with_its_boss() {
        // Another seed's map: nothing of it can come from the placeholder.
        let reference = screen_map(&reference_run(1));
        let (rm, notes) = graft_run(&seedless_message(&reference, 1), "v0.111.0").expect("graft");
        let rebuilt = screen_map(&rm);
        assert_eq!(rows_of(&rebuilt), rows_of(&reference), "notes: {notes:?}");
        assert_eq!(rebuilt["boss"]["id"], reference["boss"]["id"]);
        assert_eq!(
            rebuilt["current"],
            seedless_message(&reference, 1)["map"]["current"]
        );
        assert!(notes.is_empty(), "{notes:?}");
    }

    /// GH #1654: on an act's start node (the Ancient, row 0) the game has
    /// not entered the act's map yet, and the run the student was trained on
    /// stands at the act entrance there: no node, act floor 0, nothing
    /// visited. Placed ON the start node at act floor 1 instead, the student
    /// read an act's first map choice differently (81% vs 11% for the same
    /// column on one seed).
    #[test]
    fn on_an_acts_start_node_the_rebuild_stands_at_the_act_entrance() {
        for act in 1..=3 {
            let reference = reference_run(act);
            let start = sts2_wire::emit::run_manager::full_map(&reference)["rows"][0][0].clone();
            let mut msg = seedless_message(&screen_map(&reference), act);
            msg["map"]["current"] = json!({"col": start["col"], "row": 0});
            msg["map"]["visited"] = json!([]);
            // The game counts the Ancient as a floor; the engine does not.
            let game_floor = i64::from(reference.run_state.total_floor) + act;
            msg["floor"] = json!(game_floor);
            let (rm, notes) = graft_run(&msg, "v0.111.0").expect("graft");
            let r = &rm.run_state;
            assert_eq!(i64::from(r.act_index), act, "{notes:?}");
            assert_eq!(r.act_floor, 0, "act {act}");
            assert_eq!(r.total_floor, reference.run_state.total_floor, "act {act}");
            assert!(
                r.visited_map_coords.is_empty(),
                "act {act}: {:?}",
                r.visited_map_coords
            );
            assert!(
                r.current_room.as_ref().and_then(|x| x.map_coord).is_none(),
                "act {act}: {:?}",
                r.current_room
            );
            assert_eq!(
                rm.phase(),
                sts2_core::run_manager::Phase::MapChoice,
                "act {act}"
            );
            assert_eq!(rows_of(&screen_map(&rm)), rows_of(&msg["map"]), "act {act}");
        }
    }

    /// Golden Compass lays out only the act it was picked up in (its
    /// `GoldenPathAct`) as one path. The rebuild runs each relic's pickup
    /// hook, and that hook took the act the screen stands in, so an act-3
    /// screen got a golden path and the student no map choice at all
    /// (Spire Bench seed 170000008: "Instinct sees 1 paths, the map shows
    /// 2" on every act-3 map).
    #[test]
    fn golden_compass_leaves_a_later_acts_map_as_the_screen_shows() {
        sts2_content::relics::dispatch::install_default_registry();
        let reference = screen_map(&reference_run(3));
        let mut msg = seedless_message(&reference, 3);
        msg["run_state"]["relics"] = json!([{"id": "BURNING_BLOOD"}, {"id": "GOLDEN_COMPASS"}]);
        let (rm, notes) = graft_run(&msg, "v0.111.0").expect("graft");
        assert_eq!(
            rows_of(&screen_map(&rm)),
            rows_of(&reference),
            "notes: {notes:?}"
        );
        let mut later = rm.run_state.clone();
        later.generate_map();
        let regen = later.current_act_map.as_ref().expect("map");
        assert!(
            regen.points.len() > 18,
            "act 3 is not the golden-path act: {} points",
            regen.points.len()
        );
    }

    const COMPASS_SEED: &str = "REFERENCE";

    /// A Silent A10 v0.115.0 run at `act`'s entrance. With `compass`, it took
    /// Golden Compass at Act 2's, as Tezcatara hands it over.
    fn run_at(act: i64, players: u8, compass: bool) -> RunManager {
        sts2_e2e::env::ensure_engine_installed();
        let (mut rm, _) = build_run(&RunOptions {
            game_version: Some("v0.115.0"),
            string_seed: Some(COMPASS_SEED),
            character: "Silent",
            ascension_level: 10,
            neow_start: false,
            mode: Some("agent"),
            interactive_potion_swap: true,
            act1: "roll",
            ..RunOptions::default()
        })
        .expect("reference run");
        if players > 1 {
            rm.debug_use_coop_maps().expect("co-op maps");
        }
        let mut behind = 0;
        for a in 2..=act {
            behind += rm
                .run_state
                .current_act_map
                .as_ref()
                .expect("map")
                .map_length;
            rm.debug_park_at_act_entrance(a as u8, behind).expect("act");
            if a == GOLDEN_COMPASS_ACT && compass {
                sts2_wire::graft::force_add_relic(&mut rm, "GOLDEN_COMPASS").expect("compass");
            }
        }
        rm
    }

    /// `entrance` moved to every row of its act's map, the start and both
    /// bosses included, along one path: `(row, run)`.
    fn every_row(entrance: &RunManager) -> Vec<(i32, RunManager)> {
        let map = entrance.run_state.current_act_map.clone().expect("map");
        let mut path = Vec::new();
        let mut at = map.start.expect("a start");
        while let Some(&next) = map.children_idx_of(at).first() {
            path.push(map.point(next).coord);
            at = next;
        }
        let act = entrance.run_state.act_index;
        let behind = entrance.run_state.total_floor;
        let mut rows = vec![(0, entrance.clone())];
        for (i, &c) in path.iter().enumerate() {
            let mut rm = entrance.clone();
            rm.debug_place_on_map(act, c, path[..i].to_vec(), c.row, behind + c.row)
                .expect("a row");
            rows.push((c.row, rm));
        }
        rows
    }

    /// The run-level request the mod sends from where `rm` stands.
    fn compass_request(rm: &RunManager, players: u8) -> Value {
        let rs = &rm.run_state;
        let mut map = screen_map(rm);
        let at = rs.current_room.and_then(|r| r.map_coord);
        map["current"] = at.map_or(
            json!({"col": 3, "row": 0}),
            |c| json!({"col": c.col, "row": c.row}),
        );
        map["visited"] = rs
            .visited_map_coords
            .iter()
            .map(|c| json!({"col": c.col, "row": c.row}))
            .collect();
        let relics: Vec<Value> = rs
            .relics
            .iter()
            .map(|r| json!({"id": r.to_python_name(), "counter": null}))
            .collect();
        json!({
            "type": "advice_request",
            "advice_for": "card_reward",
            "seed": COMPASS_SEED,
            "act": rs.act_index,
            "floor": rs.total_floor + i32::from(rs.act_index),
            "player_count": players,
            "map": map,
            "run_state": {
                "character": "SILENT", "ascension": 10, "hp": 56, "max_hp": 70,
                "relics": relics,
                "master_deck": [{"id": "STRIKE_SILENT"}],
            },
        })
    }

    /// The rebuild of `msg` stands where `native` does, on its map, and
    /// builds that map again.
    fn assert_rebuilt(msg: &Value, native: &RunManager, exact_node: bool, at: &str) {
        let (rm, notes) = graft_run(msg, "v0.115.0").unwrap_or_else(|e| panic!("{at}: {e:?}"));
        assert!(
            !notes.iter().any(|n| n.contains("map differs")
                || n.contains("not on")
                || n.contains("nearest node")),
            "{at}: {notes:?}"
        );
        let (got, want) = (&rm.run_state, &native.run_state);
        let (map, native_map) = (screen_map(&rm), screen_map(native));
        assert_eq!(rows_of(&map), rows_of(&native_map), "{at}");
        assert_eq!(map["boss"]["row"], native_map["boss"]["row"], "{at}");
        assert_eq!(map["second_boss"], native_map["second_boss"], "{at}");
        assert_eq!(got.act_index, want.act_index, "{at}");
        assert_eq!(got.total_floor, want.total_floor, "{at}");
        let here = |r: &sts2_core::runstate::RunState| r.current_room.and_then(|x| x.map_coord);
        if exact_node {
            assert_eq!(here(got), here(want), "{at}");
        } else {
            assert_eq!(here(got).map(|c| c.row), here(want).map(|c| c.row), "{at}");
        }
        assert_eq!(
            got.relic_counters.get(&RelicId::GoldenCompass),
            want.relic_counters.get(&RelicId::GoldenCompass),
            "{at}"
        );
        assert_eq!(rm.phase(), sts2_core::run_manager::Phase::MapChoice, "{at}");
        // A map built again from the rebuilt run is the same act's: the
        // golden path on Act 2 alone.
        let regenerated = |r: &sts2_core::runstate::RunState| {
            let mut r = r.clone();
            r.generate_map();
            r.current_act_map.expect("map").points.len()
        };
        let golden = |r: &sts2_core::runstate::RunState| {
            r.relics.contains(&RelicId::GoldenCompass) && i64::from(r.act_index) == 2
        };
        assert_eq!(golden(got), golden(want), "{at}");
        if golden(want) {
            assert_eq!(regenerated(got), map_len(&rm), "{at}");
        } else {
            assert!(regenerated(got) > 18, "{at}");
        }
    }

    fn map_len(rm: &RunManager) -> usize {
        rm.run_state
            .current_act_map
            .as_ref()
            .expect("map")
            .points
            .len()
    }

    /// Every row of an act's map, on the screens that carry it and on a fight
    /// request, which carries none.
    fn assert_act_rebuilds(act: i64, players: u8, compass: bool, boss_row: i32) {
        let entrance = run_at(act, players, compass);
        let map = entrance.run_state.current_act_map.as_ref().expect("map");
        assert_eq!(map.map_length, boss_row, "act {act}, {players} players");
        let rows = every_row(&entrance);
        let last = boss_row + i32::from(map.second_boss.is_some());
        assert_eq!(
            rows.iter().map(|r| r.0).collect::<Vec<_>>(),
            (0..=last).collect::<Vec<_>>()
        );
        for (row, native) in rows {
            let at = format!("act {act} row {row}, {players} players, compass {compass}");
            let mut msg = compass_request(&native, players);
            assert_rebuilt(&msg, &native, true, &at);
            // A fight carries no map: it is placed by its floor.
            if row > 0 {
                msg.as_object_mut().expect("msg").remove("map");
                if row >= boss_row {
                    msg["room_type"] = json!("Boss");
                }
                assert_rebuilt(&msg, &native, row >= boss_row, &format!("{at}, no map"));
            }
        }
    }

    /// Golden Compass makes Act 2 the 16-room golden path, which a standard
    /// Act 2 map (14 rooms) has no row 15, 16 or boss row 17 of.
    #[test]
    fn a_golden_compass_act_2_is_rebuilt_on_the_golden_path() {
        assert_act_rebuilds(2, 1, true, 17);
    }

    /// The game builds the golden path one room shorter in co-op.
    #[test]
    fn a_coop_golden_path_is_one_room_shorter() {
        assert_act_rebuilds(2, 2, true, 16);
    }

    /// Act 3 keeps its own map with Golden Compass held, and runs two floors
    /// late.
    #[test]
    fn a_golden_compass_leaves_act_3_standard_at_every_row() {
        assert_act_rebuilds(3, 1, true, 14);
        assert_act_rebuilds(3, 2, true, 13);
    }

    #[test]
    fn a_standard_act_2_is_rebuilt_as_before() {
        assert_act_rebuilds(2, 1, false, 15);
    }

    /// The Spoils Map card's hourglass map is built before relics change it,
    /// so the golden path wins (`RunState.IterateHookListeners`: cards first).
    #[test]
    fn a_golden_compass_act_2_beats_the_spoils_map() {
        for (row, native) in every_row(&run_at(2, 1, true)) {
            let mut msg = compass_request(&native, 1);
            msg["run_state"]["master_deck"] = json!([{"id": "SPOILS_MAP"}]);
            assert_rebuilt(&msg, &native, true, &format!("spoils, row {row}"));
        }
    }

    #[test]
    fn a_seedless_golden_compass_rebuild_stands_on_the_golden_path() {
        for act in [2, 3] {
            for (row, native) in every_row(&run_at(act, 1, true)) {
                let mut msg = compass_request(&native, 1);
                msg["seedless"] = json!(true);
                msg["act1"] = json!("underdocks");
                let (rm, notes) = graft_run(&msg, "v0.115.0").expect("graft");
                let at = format!("act {act} row {row}: {notes:?}");
                assert_eq!(
                    rows_of(&screen_map(&rm)),
                    rows_of(&screen_map(&native)),
                    "{at}"
                );
                assert_eq!(
                    rm.run_state.total_floor, native.run_state.total_floor,
                    "{at}"
                );
                assert_eq!(
                    rm.run_state.relic_counters.get(&RelicId::GoldenCompass),
                    Some(&2),
                    "{at}"
                );
            }
        }
    }

    #[test]
    fn the_golden_path_act_is_read_off_the_screens_map() {
        let held = json!([{"id": "RELIC.GOLDEN_COMPASS"}]);
        let path: Vec<Value> = (1..=16).map(|r| json!({"col": 3, "row": r})).collect();
        let forked = vec![json!({"col": 1, "row": 1}), json!({"col": 3, "row": 1})];
        for (act, nodes, want) in [
            (2, Some(&path), Some(2)),
            (3, Some(&path), Some(3)),
            (3, Some(&forked), Some(2)),
            (2, Some(&forked), None),
            (1, Some(&forked), None),
            (1, None, Some(1)),
            (2, None, Some(2)),
            (3, None, Some(2)),
        ] {
            let mut msg = json!({"act": act, "run_state": {"relics": held}});
            if let Some(nodes) = nodes {
                msg["map"] = json!({"nodes": nodes});
                assert_eq!(golden_path_act(&msg), want, "{msg}");
                // Headless `rows`.
                msg["map"] = json!({"rows": [nodes]});
            }
            assert_eq!(golden_path_act(&msg), want, "{msg}");
        }
        // A map that could not be read is no map.
        let unread = json!({"act": 3, "map": {"error": "x"}, "run_state": {"relics": held}});
        assert_eq!(golden_path_act(&unread), Some(2));
        assert_eq!(golden_path_act(&json!({"act": 2, "run_state": {}})), None);
        assert_eq!(
            golden_path_act(&json!({"run_state": {"relics": ["GOLDEN_COMPASS"]}})),
            Some(2)
        );
    }

    #[test]
    fn the_second_boss_is_named_only_when_the_screen_names_it() {
        let reference = screen_map(&reference_run(3));
        assert!(
            reference["second_boss"]["id"].is_string(),
            "A10 act 3 has a second boss"
        );
        let mut hidden = reference.clone();
        hidden["second_boss"]
            .as_object_mut()
            .expect("node")
            .remove("id");
        let (rm, _) = graft_run(&seedless_message(&hidden, 3), "v0.111.0").expect("graft");
        let rebuilt = screen_map(&rm);
        assert_eq!(
            rebuilt["second_boss"]["row"],
            reference["second_boss"]["row"]
        );
        assert!(
            rebuilt["second_boss"].get("id").is_none(),
            "{}",
            rebuilt["second_boss"]
        );
        let (rm, _) = graft_run(&seedless_message(&reference, 3), "v0.111.0").expect("graft");
        assert_eq!(
            screen_map(&rm)["second_boss"]["id"],
            reference["second_boss"]["id"]
        );
    }

    /// GH #1646: a `?` node is the room it turned out to be. The native run
    /// stands in that room (`current_room.room_type`, the student's RUNCTX
    /// `X_ROOM`); the map only says `Unknown`, the mod's `current_room` (the
    /// game's `RoomType`) says what it became.
    #[test]
    fn a_question_mark_node_is_the_room_it_turned_out_to_be() {
        use sts2_core::runstate::RoomType;
        let reference = screen_map(&reference_run(1));
        let node = |ty: &str| {
            py::list(&reference, "nodes")
                .iter()
                .find(|n| n["type"] == json!(ty))
                .unwrap_or_else(|| panic!("a {ty} node"))
                .clone()
        };
        let room_at = |n: &Value, live: Option<&str>| {
            let mut msg = seedless_message(&reference, 1);
            msg["map"]["current"] = json!({"col": n["col"], "row": n["row"]});
            msg["floor"] = json!(py::int_of(&n["row"]) + 1);
            if let Some(live) = live {
                msg["current_room"] = json!(live);
            }
            let (rm, notes) = graft_run(&msg, "v0.111.0").expect("graft");
            let room = rm.run_state.current_room.expect("a room");
            assert_eq!(
                room.map_coord,
                Some(coord(py::int_of(&n["col"]), py::int_of(&n["row"]))),
                "{notes:?}"
            );
            room.room_type
        };
        let unknown = node("Unknown");
        assert_eq!(room_at(&unknown, Some("Event")), RoomType::Event);
        assert_eq!(room_at(&unknown, Some("Monster")), RoomType::Monster);
        assert_eq!(room_at(&unknown, Some("Treasure")), RoomType::Treasure);
        assert_eq!(room_at(&unknown, Some("Shop")), RoomType::Shop);
        // No live room (a mod before the field), or none the map can be in.
        assert_eq!(room_at(&unknown, None), RoomType::Unknown);
        assert_eq!(room_at(&unknown, Some("Map")), RoomType::Unknown);
        // A typed node is its own room whatever the message says.
        assert_eq!(room_at(&node("Monster"), Some("Event")), RoomType::Monster);
    }

    /// GH #1646: the first map of the run opens in Neow's room. The run the
    /// student was trained on is still in that event room there (no map
    /// node); the game too (`current_room` "Event"). The later acts'
    /// entrances stand in no room in the engine, whatever the game names.
    #[test]
    fn the_first_map_of_the_run_stands_in_neows_room() {
        use sts2_core::runstate::RoomType;
        for act in 1..=2 {
            let reference = reference_run(act);
            let start = sts2_wire::emit::run_manager::full_map(&reference)["rows"][0][0].clone();
            let mut msg = seedless_message(&screen_map(&reference), act);
            msg["map"]["current"] = json!({"col": start["col"], "row": 0});
            msg["map"]["visited"] = json!([]);
            msg["floor"] = json!(i64::from(reference.run_state.total_floor) + act);
            msg["current_room"] = json!("Event");
            let (rm, _) = graft_run(&msg, "v0.111.0").expect("graft");
            let room = rm.run_state.current_room;
            if act == 1 {
                let room = room.expect("Neow's room");
                assert_eq!((room.room_type, room.map_coord), (RoomType::Event, None));
            } else {
                assert!(room.is_none(), "act {act}: {room:?}");
            }
        }
    }

    /// GH #1664: once the map opens, the game's room is `Map`, not Neow's
    /// `Event`; the run the student was trained on is still in Neow's room.
    #[test]
    fn the_first_map_stands_in_neows_room_while_the_game_names_the_map() {
        use sts2_core::runstate::RoomType;
        let reference = reference_run(1);
        let start = sts2_wire::emit::run_manager::full_map(&reference)["rows"][0][0].clone();
        let mut msg = seedless_message(&screen_map(&reference), 1);
        msg["map"]["current"] = json!({"col": start["col"], "row": 0});
        msg["map"]["visited"] = json!([]);
        msg["floor"] = json!(i64::from(reference.run_state.total_floor) + 1);
        msg["current_room"] = json!("Map");
        let (rm, _) = graft_run(&msg, "v0.111.0").expect("graft");
        let room = rm.run_state.current_room.expect("Neow's room");
        assert_eq!((room.room_type, room.map_coord), (RoomType::Event, None));
    }

    /// GH #1646: a relic only a later build has (v0.111.0's Dowsing Rod,
    /// v0.113.0's Wuppy) is held by the rebuilt run. The relic names
    /// resolved against the v0.107.1 universe only, so the graft dropped it
    /// ("this engine does not model") and the student read one relic token
    /// fewer than the native run for the rest of the run.
    #[test]
    fn a_relic_of_a_later_build_survives_the_graft() {
        for (version, relic) in [("v0.111.0", "DOWSING_ROD"), ("v0.113.0", "WUPPY")] {
            let mut msg = seedless_message(&screen_map(&reference_run(1)), 1);
            msg["run_state"]["relics"] = json!([{"id": "BURNING_BLOOD"}, {"id": relic}]);
            let (rm, notes) = graft_run(&msg, version).expect("graft");
            let held: Vec<&str> = rm
                .run_state
                .relics
                .iter()
                .map(|r| r.to_python_name())
                .collect();
            assert_eq!(held, ["BURNING_BLOOD", relic], "{version}: {notes:?}");
            assert!(
                !notes.iter().any(|n| n.contains("does not model")),
                "{notes:?}"
            );
        }
    }

    /// A relic's counter the board shows is the rebuilt run's: Book of Five
    /// Rings at 4 heals on the next card added, as the game's does (Spire
    /// Bench seed 170000009: Grave of the Forgotten's Decay was the fifth
    /// card). A relic the board shows no counter for keeps its pickup value.
    #[test]
    fn a_relic_counter_the_board_shows_carries_over() {
        use sts2_core::RelicId;
        let mut msg = seedless_message(&screen_map(&reference_run(1)), 1);
        msg["run_state"]["relics"] = json!([
            {"id": "BURNING_BLOOD"},
            {"id": "BOOK_OF_FIVE_RINGS", "counter": 4},
            {"id": "SWORD_OF_STONE", "counter": 2},
        ]);
        let (rm, notes) = graft_run(&msg, "v0.111.0").expect("graft");
        let c = &rm.run_state.relic_counters;
        assert_eq!(c.get(&RelicId::BookOfFiveRings), Some(&4), "{notes:?}");
        // The game counts Sword of Stone's elites up, the engine down.
        assert_eq!(c.get(&RelicId::SwordOfStone), Some(&3), "{notes:?}");
    }

    /// A relic's used-up mark and status are the rebuilt run's: a spent
    /// Lizard Tail shows no number, so without them the run was rebuilt with
    /// one that would still revive.
    #[test]
    fn a_used_up_relic_is_rebuilt_spent() {
        use sts2_core::RelicId;
        sts2_content::relics::dispatch::install_default_registry();
        let counters = |relics: serde_json::Value| {
            let mut msg = seedless_message(&screen_map(&reference_run(1)), 1);
            msg["run_state"]["relics"] = relics;
            let (rm, _) = graft_run(&msg, "v0.111.0").expect("graft");
            rm.run_state.relic_counters.clone()
        };
        let c = counters(json!([
            {"id": "LIZARD_TAIL", "is_used_up": true, "status": "Disabled"},
            {"id": "BONE_TEA", "is_used_up": true, "status": "Disabled"},
            {"id": "WINGED_BOOTS", "is_used_up": true, "status": "Disabled"},
            {"id": "MAW_BANK", "is_used_up": true, "status": "Disabled"},
            {"id": "LAVA_ROCK", "is_used_up": false, "status": "Disabled"},
            {"id": "VENERABLE_TEA_SET", "is_used_up": false, "status": "Active"},
        ]));
        assert_eq!(c.get(&RelicId::LizardTail), Some(&1));
        assert_eq!(c.get(&RelicId::BoneTea), Some(&0));
        assert_eq!(c.get(&RelicId::WingedBoots), Some(&3));
        assert_eq!(c.get(&RelicId::MawBank), Some(&1));
        assert_eq!(c.get(&RelicId::LavaRock), Some(&1));
        assert_eq!(c.get(&RelicId::VenerableTeaSet), Some(&1));
        // An older mod sends the status alone, or neither.
        let c = counters(json!([{"id": "LIZARD_TAIL", "status": "Disabled"}]));
        assert_eq!(c.get(&RelicId::LizardTail), Some(&1));
        for fresh in [
            json!([{"id": "LIZARD_TAIL"}, {"id": "WINGED_BOOTS", "counter": 3}]),
            json!([{"id": "LIZARD_TAIL", "is_used_up": false, "status": "Normal"},
                   {"id": "WINGED_BOOTS", "counter": 2, "is_used_up": false, "status": "Normal"}]),
        ] {
            let used = i32::from(fresh[1]["counter"] == 2);
            let c = counters(fresh);
            assert_eq!(c.get(&RelicId::LizardTail).copied().unwrap_or(0), 0);
            assert_eq!(c.get(&RelicId::WingedBoots), Some(&used));
        }
    }

    /// GH #1760: a held relic is out of the rebuilt run's relic pools.
    #[test]
    fn a_held_relic_is_out_of_the_relic_pools() {
        use sts2_core::RelicId;
        let mut msg = seedless_message(&screen_map(&reference_run(1)), 1);
        msg["run_state"]["relics"] = json!([{"id": "BURNING_BLOOD"}, {"id": "BAG_OF_PREPARATION"}]);
        let (rm, _) = graft_run(&msg, "v0.111.0").expect("graft");
        let rs = &rm.run_state;
        let pooled = rs.relic_grab_bag.contains(&RelicId::BagOfPreparation)
            || rs
                .relic_grab_bag_by_rarity
                .values()
                .any(|b| b.contains(&RelicId::BagOfPreparation));
        assert!(!pooled, "a held relic stays pooled");
    }

    #[test]
    fn a_seedless_rebuild_needs_the_map() {
        let mut msg = seedless_message(&screen_map(&reference_run(1)), 1);
        msg.as_object_mut().expect("msg").remove("map");
        let e = graft_run(&msg, "v0.111.0").unwrap_err();
        assert!(matches!(e, GraftError::Unavailable(m) if m.contains("act map")));
    }
}
