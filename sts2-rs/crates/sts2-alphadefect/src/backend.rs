//! [`AlphaDefect`]: AlphaDefect's models as an Instinct brain
//! ([`ExternalBrain`]): the Fool on game v0.114.0 and v0.115.0, the Silent
//! on v0.115.0, each by the model of its character ([`crate::seat`]).
//!
//! Each request rebuilds the run behind the screen (`graft::graft_run`, on
//! the rules of the build the game reports), turns on the AlphaDefect host's engine flags
//! ([`fool_alphadefect_adapter::configure`]), and lets the run's
//! [`Host`] advance and encode the decision exactly as in AlphaDefect's
//! training runs. The model's policy over the host's candidates is a
//! [`Pick`] whose classes are the candidates' run actions, so Instinct's own
//! screen handlers (`instinct_screens`) and fight mapping
//! (`combat_advice::instinct_combat_advice`) put it on the mod's buttons.
//!
//! The run's host and the encoder's per-run latches are kept across the
//! requests of one run (reset on a new run, a rewind or a new build), so
//! latches that span decisions behave as in a run the host played itself,
//! as far as the rebuilt run allows.

use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use fool_alphadefect_adapter::{configure, Host};
use serde_json::{json, Map, Value};
use sts2_advisor::graft::{self, GraftError};
use sts2_advisor::i18n::{tr, trf};
use sts2_advisor::instinct::{self, combat_form, Pick};
use sts2_advisor::instinct_advisor::{
    screen_event, Context, ExternalBrain, InstinctError,
};
use sts2_advisor::instinct_screens::{self as screens, CardKey, Evaluator};
use sts2_advisor::py::{self, get, truthy};
use sts2_advisor::search::RecommendConfig;
use sts2_core::run_manager::{RunAction, RunManager};
use sts2_core::GameVersion;

use crate::clear_floor::clear_floor_of_board;
use crate::live::frame_codec::H_FLOOR;
use crate::model::{Model, Output};
use crate::roster::Roster;
use crate::seat::{self, ModelFile, Seat};
use crate::surv_calib::SurvCalibrator;

/// The Fool's model's version: the one place its swap changes (the file
/// looked for first follows it).
macro_rules! model_version {
    () => {
        "v4_v5000"
    };
}
/// The Fool's model's version label (`v36500`).
pub const MODEL_VERSION: &str = model_version!();
/// The model reads the route summary on its frames (the map's routes from
/// each reachable node, `Tok::RouteSummary`): `run10_v4a`, behind
/// `v4_v5000`, was trained with `route_summary: true`, and so was the
/// Silent's `v2600`. Follows the models.
pub const MODEL_ROUTE_SUMMARY: bool = true;
/// The Fool's model, relative to the data root.
pub const MODEL_RELPATH: &str = concat!("data/alphadefect/fool_", model_version!(), ".onnx");
/// That model's name on the wire (`advice.model`, [`ModelFile::wire_name`]).
pub const MODEL_NAME: &str = concat!("alphadefect-fool-", model_version!());
/// The Instinct note prefix the shared screen shaping writes.
const INSTINCT_TAG: &str = "Instinct (e2e net, no search)";

/// The model, loaded on first use.
#[derive(Debug, Default)]
struct Slot {
    loaded: bool,
    model: Option<Arc<Model>>,
    error: Option<String>,
    /// The model's calibration file ([`crate::surv_calib`]), read with it.
    calib: Option<Arc<SurvCalibrator>>,
}

/// The run being advised: its host and the screens' bookkeeping.
#[derive(Clone)]
struct RunTrack {
    /// `(seed, character)` of the run.
    key: Option<(Value, String)>,
    host: Host,
    /// The host has encoded a decision of this run.
    observed: bool,
    last_room: Option<String>,
    last_screen: Option<String>,
    shop_removal: Option<CardKey>,
    event_track: Option<Value>,
    /// The room each floor of the run turned out to be, as the requests
    /// showed it: `floor -> (room type, encounter id)`.
    rooms: std::collections::BTreeMap<i64, (String, Option<String>, i64)>,
    /// The last act map a request carried: `(act, map, floor of row 0)`.
    map: Option<(i64, Value, i64)>,
    /// A shop's card removal screen was asked: `(floor, deck size, gold)` then.
    removal_screen: Option<(i64, usize, i64)>,
    /// The fight as the last `combat_action` read it: an in-fight select
    /// replays the move that opened it from here.
    fight: Option<FightSnap>,
    /// The picks the brain planned for the open in-fight select, for the
    /// mod's asks after a pick (`selected_count`).
    select_plan: Option<SelectPlan>,
    /// The run's last estimate, for an answer with no read of its own whose
    /// position does not read either ([`AlphaDefect::unread_estimate`]).
    estimate: Option<Value>,
}

impl Default for RunTrack {
    fn default() -> Self {
        Self {
            key: None,
            host: advisor_host(fool_alphadefect_adapter::obs::ObsState::default()),
            observed: false,
            last_room: None,
            last_screen: None,
            shop_removal: None,
            event_track: None,
            rooms: std::collections::BTreeMap::new(),
            map: None,
            removal_screen: None,
            fight: None,
            select_plan: None,
            estimate: None,
        }
    }
}

/// The advised run's host: no history, its encoder latches continuing from
/// `carry` (reset for a new run, [`Host::for_live`]) and encoding as the
/// model was trained ([`MODEL_ROUTE_SUMMARY`]). Every host the advisor
/// reads with (the lookahead's, a search's, a replayed select's) is a copy
/// of this one.
fn advisor_host(carry: fool_alphadefect_adapter::obs::ObsState) -> Host {
    Host::for_live(
        carry,
        fool_alphadefect_adapter::LiveKit {
            route_summary: MODEL_ROUTE_SUMMARY,
        },
    )
}

/// The fight a `combat_action` read: the grafted run as the host observed
/// it, the host (with the encoder's latches then), and the mod's board.
#[derive(Clone)]
struct FightSnap {
    rm: RunManager,
    host: Host,
    floor: i64,
    board: Value,
}

/// The cards the brain picked on an in-fight select, in pick order.
#[derive(Clone, Debug)]
struct SelectPlan {
    floor: i64,
    /// The select's source and round, and the cards it offered: how an ask
    /// after a pick that names no count is told from a new select
    /// ([`SelectPlan::already_taken`]).
    source: Option<String>,
    round: Option<i64>,
    offered: Vec<Ident>,
    picks: Vec<Ident>,
    head: String,
    /// The estimate of the select's first read: the later picks of the same
    /// set read nothing again.
    estimate: Value,
}

impl SelectPlan {
    /// How many of the planned picks the select `state` shows as taken
    /// although it names no count: the mod sends `selected_count` only once
    /// the selection may stop, so a "discard 2" hand select comes again
    /// after its first pick as a plain select with one card fewer. The same
    /// source in the same round, offering the planned select's cards less the
    /// first picks of the plan, with a pick of it still to go; 0 otherwise.
    fn already_taken(&self, state: &Value, want: &[Ident], floor: i64) -> usize {
        let k = self.offered.len().saturating_sub(want.len());
        if k == 0
            || k >= self.picks.len()
            || self.floor != floor
            || self.source != select_source(state)
            || self.round != get(get(state, "combat"), "round").as_i64()
        {
            return 0;
        }
        let mut left = self.offered.clone();
        for p in &self.picks[..k] {
            let Some(at) = left.iter().position(|o| o == p) else {
                return 0;
            };
            left.remove(at);
        }
        let same = want.iter().all(|w| {
            left.iter()
                .position(|o| o == w)
                .map(|at| left.remove(at))
                .is_some()
        });
        if same {
            k
        } else {
            0
        }
    }
}

/// `(floor, deck size, gold)` of a request.
fn shop_mark(state: &Value) -> (i64, usize, i64) {
    let run = get(state, "run_state");
    (
        get(state, "floor").as_i64().unwrap_or(-1),
        py::list(run, "master_deck").len(),
        get(run, "gold").as_i64().unwrap_or(-1),
    )
}

/// What the rebuild cannot read off the screen and the requests restore:
/// this act's fight counts (the encounter cursors, header 18-22 and the
/// encounter-pool records) and the `?` room odds.
#[derive(Debug, Clone, Default)]
pub struct History {
    pub normal: u32,
    pub elite: u32,
    /// The belt slot of each held potion, in belt order (the graft packs
    /// them; the encoder reads each potion's slot).
    pub potion_slots: Option<Vec<u8>>,
    pub odds: Option<sts2_core::unknown_room_odds::UnknownMapPointOdds>,
    /// Toy Box's wax relics and the melted ones, as the board's relics show
    /// them (`is_wax`, `is_melted`): the graft does not carry them, and the
    /// encoder reads both on every relic record.
    pub wax: Option<(
        std::collections::BTreeSet<sts2_core::RelicId>,
        std::collections::BTreeSet<sts2_core::RelicId>,
    )>,
}

impl History {
    /// Put this history on a rebuilt run.
    pub fn apply(&self, rm: &mut RunManager) {
        rm.run_state.monster_combats_this_act = self.normal;
        rm.run_state.elite_combats_this_act = self.elite;
        if let Some(slots) = self
            .potion_slots
            .as_ref()
            .filter(|s| s.len() == rm.run_state.potions.len())
        {
            rm.run_state.potion_slot_indices.clone_from(slots);
        }
        if let (Some(slots), Some(c)) = (self.potion_slots.as_ref(), rm.combat.as_mut()) {
            if slots.len() == c.player.potions.len() {
                c.player.potion_slot_indices = slots.iter().copied().collect();
            }
        }
        if let Some(o) = &self.odds {
            rm.run_state.unknown_map_point_odds = o.clone();
        }
        if let Some((wax, melted)) = &self.wax {
            rm.run_state.wax_relics.clone_from(wax);
            rm.run_state.melted_relics.clone_from(melted);
        }
    }
}

/// The board's wax and melted relics (`run_state.relics[].is_wax` /
/// `is_melted`); `None` when the board names no relics.
fn wax_relics(
    state: &Value,
) -> Option<(
    std::collections::BTreeSet<sts2_core::RelicId>,
    std::collections::BTreeSet<sts2_core::RelicId>,
)> {
    let relics = get(get(state, "run_state"), "relics").as_array()?;
    let mut wax = std::collections::BTreeSet::new();
    let mut melted = std::collections::BTreeSet::new();
    for r in relics {
        let id = py::str_of(get(r, "id"));
        let Some(rid) = sts2_content::names::relic_id_from_str_any_build(
            id.strip_prefix("RELIC.").unwrap_or(&id),
        ) else {
            continue;
        };
        if truthy(get(r, "is_wax")) {
            wax.insert(rid);
        }
        if truthy(get(r, "is_melted")) {
            melted.insert(rid);
        }
    }
    Some((wax, melted))
}

/// The belt slots of the held potions the board shows (`run_state.potions`,
/// one entry per slot, empty ones included).
fn potion_slots(state: &Value) -> Option<Vec<u8>> {
    let belt = get(get(state, "run_state"), "potions").as_array()?;
    belt.iter()
        .enumerate()
        .filter(|(_, p)| !truthy(get(p, "empty")) && truthy(get(p, "id")))
        .map(|(i, p)| u8::try_from(get(p, "slot").as_u64().unwrap_or(i as u64)).ok())
        .collect()
}

fn map_xy(v: &Value) -> Option<(i64, i64)> {
    Some((get(v, "col").as_i64()?, get(v, "row").as_i64()?))
}

fn room_of(name: &str) -> Option<sts2_core::runstate::RoomType> {
    use sts2_core::runstate::RoomType as R;
    Some(match name.to_ascii_lowercase().as_str() {
        "monster" => R::Monster,
        "elite" => R::Elite,
        "boss" => R::Boss,
        "event" => R::Event,
        "shop" => R::Shop,
        "treasure" => R::Treasure,
        "restsite" | "rest_site" => R::RestSite,
        _ => return None,
    })
}

impl RunTrack {
    /// Note what this request shows of the run's past: the room it stands
    /// in, and the act map.
    fn note_request(&mut self, state: &Value, advice_for: &str) {
        let floor = get(state, "floor").as_i64().unwrap_or(-1);
        let act = get(state, "act").as_i64().unwrap_or(1);
        let encounter = [state, get(state, "combat")]
            .into_iter()
            .find_map(|s| get(s, "encounter_id").as_str().map(str::to_string));
        let room = if advice_for == "combat_action" {
            get(state, "room_type")
                .as_str()
                .or(get(state, "current_room").as_str())
        } else {
            get(state, "current_room").as_str()
        };
        if let Some(room) = room.filter(|r| room_of(r).is_some()) {
            let fight_room = matches!(room, "Monster" | "Elite" | "Boss");
            let e = self
                .rooms
                .entry(floor)
                .or_insert_with(|| (room.to_string(), None, act));
            // A fight in an event room counts as the fight's room.
            if fight_room || e.0 != "Monster" {
                e.0 = room.to_string();
            }
            if encounter.is_some() {
                e.1.clone_from(&encounter);
            }
        }
        let map = get(state, "map");
        if let Some((_, row)) = map_xy(get(map, "current")) {
            if row > 0 {
                self.map = Some((act, map.clone(), floor - row));
            }
        }
    }

    /// This act's history as far as the requests showed it.
    fn history(&self, state: &Value) -> History {
        use sts2_core::runstate::RoomType as R;
        let act = get(state, "act").as_i64().unwrap_or(1);
        let floor = get(state, "floor").as_i64().unwrap_or(0);
        let mut h = History {
            potion_slots: potion_slots(state),
            wax: wax_relics(state),
            ..History::default()
        };
        let Some((_, map, offset)) = self.map.as_ref().filter(|m| m.0 == act) else {
            // No map of this act yet (its first rooms): count the fights seen.
            for (room, enc, a) in self.rooms.values() {
                let event_fight = enc
                    .as_deref()
                    .is_some_and(|e| e.ends_with("_EVENT_ENCOUNTER"));
                if *a == act && !event_fight {
                    match room.as_str() {
                        "Monster" => h.normal += 1,
                        "Elite" => h.elite += 1,
                        _ => {}
                    }
                }
            }
            return h;
        };
        let node_type = |c: i64, r: i64| -> Option<&str> {
            py::list(map, "nodes")
                .iter()
                .chain(py::list(map, "rows").iter().flat_map(py::as_list))
                .find(|n| map_xy(n) == Some((c, r)))
                .and_then(|n| get(n, "type").as_str())
        };
        // Every room of this act entered so far: the map's visited nodes,
        // and the floors the requests stood on since the map was seen.
        let mut rows: std::collections::BTreeMap<i64, Option<String>> =
            std::collections::BTreeMap::new();
        for v in py::list(map, "visited") {
            if let Some((c, r)) = map_xy(v) {
                rows.insert(r, node_type(c, r).map(str::to_string));
            }
        }
        if let Some((c, r)) = map_xy(get(map, "current")) {
            rows.insert(r, node_type(c, r).map(str::to_string));
        }
        for f in (*offset + 1)..=floor {
            rows.entry(f - offset).or_insert(None);
        }
        let mut odds = sts2_core::unknown_room_odds::UnknownMapPointOdds::new();
        let base = sts2_core::unknown_room_odds::UnknownMapPointOdds::new();
        for (&row, ty) in &rows {
            let seen = self.rooms.get(&(row + offset));
            let event_fight = seen
                .and_then(|s| s.1.as_deref())
                .is_some_and(|e| e.ends_with("_EVENT_ENCOUNTER"));
            let resolved = seen.and_then(|s| room_of(&s.0));
            let ty = ty.as_deref().or_else(|| seen.map(|s| s.0.as_str()));
            match ty {
                Some("Monster") => h.normal += 1,
                Some("Elite") => h.elite += 1,
                Some("Unknown") => {
                    let got = resolved.unwrap_or(R::Event);
                    match got {
                        R::Monster if !event_fight => h.normal += 1,
                        R::Elite => h.elite += 1,
                        _ => {}
                    }
                    let got = if event_fight { R::Event } else { got };
                    for (rt, b) in &base.current {
                        if *rt == R::Elite {
                            continue;
                        }
                        let cur = odds.current.get(rt).copied().unwrap_or(*b);
                        odds.current
                            .insert(*rt, if *rt == got { *b } else { cur + b });
                    }
                }
                _ => {}
            }
        }
        h.odds = Some(odds);
        h
    }
}

impl RunTrack {
    /// The frames of this run's hosts are of `model`'s observation format, and
    /// carry the tactical block when it reads it (the latches keep both over
    /// restarts, and every copy of the host takes them).
    fn arm(&mut self, model: &Model) {
        let obs = self.host.obs_state_mut();
        obs.set_format(model.obs_format().ver);
        obs.set_tactical(model.tactical().ver);
    }

    /// Keep the fight a `combat_action` just read (its host and latches as
    /// the read left them), for an in-fight select that follows.
    fn snap_fight(&mut self, rm: &RunManager, state: &Value) {
        self.fight = Some(FightSnap {
            rm: rm.clone(),
            host: self.host.clone(),
            floor: get(state, "floor").as_i64().unwrap_or(-1),
            board: state.clone(),
        });
        self.select_plan = None;
    }

    /// Start over: a fresh host, its encoder latches reset for a new run
    /// (the won-combat count carries over, as across the reference host's
    /// resets).
    fn restart(&mut self, key: Option<(Value, String)>) {
        let carry = std::mem::take(&mut self.host).into_obs_state();
        *self = Self {
            key,
            host: advisor_host(carry),
            ..Self::default()
        };
    }
}

/// One model file, loaded on first use.
struct Entry {
    file: ModelFile,
    slot: Mutex<Slot>,
    /// The frame lane for the model (opened on first use from the manifest
    /// beside it; `Err` when there is none or the lane cannot serve it).
    lane: std::sync::OnceLock<Result<crate::live::Lane, String>>,
}

impl Entry {
    fn new(file: ModelFile) -> Self {
        Self {
            file,
            slot: Mutex::new(Slot::default()),
            lane: std::sync::OnceLock::new(),
        }
    }

    /// The model, loading it on first use.
    fn model(&self, log: &mut Vec<(&'static str, String)>) -> Result<Arc<Model>, String> {
        let mut s = lock(&self.slot);
        if !s.loaded {
            s.loaded = true;
            let t0 = Instant::now();
            match Model::load_preferred(&self.file.path) {
                Ok((m, note)) => {
                    if let Some(note) = note {
                        log.push(("warning", format!("alphadefect: {note}")));
                    }
                    log.push((
                        "info",
                        format!(
                            "alphadefect: loaded {} on {} ({:.1}s)",
                            self.file.path.display(),
                            m.backend(),
                            t0.elapsed().as_secs_f64()
                        ),
                    ));
                    s.model = Some(Arc::new(m));
                    match SurvCalibrator::load_for(&self.file.path) {
                        Ok(Some((c, path))) => {
                            log.push((
                                "info",
                                format!("alphadefect: survival calibration {}", path.display()),
                            ));
                            s.calib = Some(Arc::new(c));
                        }
                        Ok(None) => {}
                        Err(e) => log.push((
                            "warning",
                            format!("alphadefect: survival calibration not used: {e}"),
                        )),
                    }
                }
                Err(e) => {
                    let error = trf("AlphaDefect model failed to load: {e}", &[("e", &e)]);
                    log.push(("warning", format!("alphadefect: {error}")));
                    s.error = Some(error);
                }
            }
        }
        s.model
            .clone()
            .ok_or_else(|| s.error.clone().unwrap_or_default())
    }

    /// The calibration read with the model, if any.
    fn calib(&self) -> Option<Arc<SurvCalibrator>> {
        lock(&self.slot).calib.clone()
    }

    /// The frame lane, opened on first use from the manifest beside the
    /// model. The kit's frame has no tactical block, so a model that reads
    /// one is answered from the rebuild.
    fn lane(&self) -> Result<&crate::live::Lane, &str> {
        self.lane
            .get_or_init(|| {
                let lane = crate::live::Lane::open(&self.file.path)?;
                if self.model(&mut Vec::new())?.tactical_calc() {
                    return Err(
                        "the model reads the tactical block, which the kit's frame lacks".into(),
                    );
                }
                Ok(lane.with_calibrator(self.calib()))
            })
            .as_ref()
            .map_err(String::as_str)
    }
}

/// Who answers a request: the run's model, its character and its build.
struct Serving<'a> {
    entry: &'a Entry,
    model: Arc<Model>,
    calib: Option<Arc<SurvCalibrator>>,
    seat: Seat,
    build: GameVersion,
    /// The note's brain tag.
    note_tag: String,
}

impl<'a> Serving<'a> {
    fn new(entry: &'a Entry, model: Arc<Model>, state: &Value) -> Self {
        let seat = Seat::of(state).unwrap_or(Seat::Fool);
        let how = if seat::pure_policy(seat, &process_env) {
            "policy only"
        } else {
            "no search"
        };
        Self {
            entry,
            model,
            calib: entry.calib(),
            seat,
            build: seat.build_of(state),
            note_tag: format!("AlphaDefect {} ({how})", entry.file.version),
        }
    }

    /// The run behind `state`, rebuilt on its own build.
    fn graft(&self, state: &Value) -> Result<RunManager, GraftError> {
        graft_on(self.build, state)
    }
}

/// The run behind `state`, rebuilt on `build`'s rules.
fn graft_on(build: GameVersion, state: &Value) -> Result<RunManager, GraftError> {
    graft::graft_run(state, build.as_str()).map(|(rm, _notes)| rm)
}

/// AlphaDefect's models as an Instinct brain.
pub struct AlphaDefect {
    /// The models, at most one for a character (never empty).
    models: Vec<Entry>,
    /// Per-option lookahead on the screens (one step, then the value head).
    lookahead: bool,
    run: Mutex<RunTrack>,
    /// The last request's first read and pick (diagnostics, the fidelity check).
    last: Mutex<Option<(Pick, Read)>>,
    /// Record the candidates' [`candidate_key`]s on each read.
    keyed: bool,
}

impl std::fmt::Debug for AlphaDefect {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlphaDefect")
            .field(
                "models",
                &self.models.iter().map(|e| &e.file.path).collect::<Vec<_>>(),
            )
            .field("lookahead", &self.lookahead)
            .finish_non_exhaustive()
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn unavailable(m: impl Into<String>) -> InstinctError {
    InstinctError::Unavailable(m.into())
}

/// The decision type the shared note names, from the host's decision kind.
fn decision_type(kind: &str) -> String {
    match kind {
        "Combat" => "COMBAT_TURN".into(),
        "CardReward" => "CARD_REWARD".into(),
        "RestSite" => "REST".into(),
        other => {
            let mut out = String::new();
            for (i, ch) in other.chars().enumerate() {
                if ch.is_ascii_uppercase() && i > 0 {
                    out.push('_');
                }
                out.push(ch.to_ascii_uppercase());
            }
            out
        }
    }
}

/// A position a screen handler expects that the host's decision cannot be.
///
/// `choose_screen`: the rebuilt run stands at a run effect's choose-a-card
/// screen (`RunManager::card_offer_choose_screen`: Brain Leech's Share
/// Knowledge grid, Lead Paperweight, Hefty Tablet). The shared handlers open
/// it as the engine's card offer from the screen's own cards and expect a
/// CARD_REWARD; the AlphaDefect host shows it as the `CardSelect` the
/// reference host's `FromSimpleGridForRewards` / `FromChooseACardScreen`
/// select is, the frame the model was trained on. That is this screen, not
/// a mismatch.
fn kind_mismatch(expect: &[&str], kind: &str, choose_screen: bool) -> bool {
    if choose_screen && kind == "CardSelect" && expect.first() == Some(&"CARD_REWARD") {
        return false;
    }
    let want = |k: &str| match k {
        "CARD_REWARD" => Some("CardReward"),
        "MAP" => Some("Map"),
        "REST" => Some("RestSite"),
        "SHOP" => Some("Shop"),
        _ => None,
    };
    match expect.first().and_then(|e| want(e)) {
        Some(k) => kind != k,
        None => false,
    }
}

/// What the first evaluation of a request read, beside its pick.
#[derive(Debug, Clone)]
pub struct Read {
    pub out: Output,
    /// The host's decision kind.
    pub kind: String,
    /// Per candidate: the value head at the next decision, and its kind (screens).
    pub next_value: Option<Vec<Option<(f32, String)>>>,
    pub ms_model: f64,
    pub ms_lookahead: f64,
    /// The encoded frame's arrays (diagnostics).
    pub frame: FrameCopy,
    /// Per candidate, what it does in the rebuilt run ([`candidate_key`]);
    /// empty unless the brain was asked for them ([`AlphaDefect::with_keys`]).
    pub keys: Vec<Value>,
}

/// A deck card's identity: id, upgrades, enchantment.
fn deck_card_key(c: &sts2_core::cards::Card) -> Value {
    json!([
        c.card_id.to_python_name(),
        i64::from(u8::from(c.upgraded)) + i64::from(c.extra_upgrades),
        sts2_wire::emit::run_manager::card_enchantment(&c.enchantments)
            .map(|(id, n)| json!([id, n])),
    ])
}

/// What candidate `a` does at `rm`, in terms two runs that index their
/// options differently share: a shop buy names its ware, a deck pick the
/// card it takes or adds; anything else is the action itself. The fidelity
/// check compares the brain's rebuilt candidates with the reference's
/// through it.
#[must_use]
pub fn candidate_key(rm: &RunManager, a: &RunAction) -> Value {
    if let Some(k) = choice_key(rm, a) {
        return k;
    }
    let v = sts2_wire::emit::run_action_to_value(a);
    let action = py::str_of(get(&v, "action"));
    let idx = get(&v, "idx").as_u64().map(|i| i as usize);
    if let (Some(inv), Some(i)) = (rm.shop_inventory(), idx) {
        let cards: Vec<_> = inv.cards.iter().chain(&inv.colorless_cards).collect();
        match action.as_str() {
            "shop_buy_card" => {
                if let Some(c) = cards.get(i).and_then(|e| e.card.as_ref()) {
                    return json!({"buy_card": deck_card_key(c)});
                }
            }
            "shop_buy_relic" => {
                if let Some(r) = inv.relics.get(i).and_then(|e| e.relic_id) {
                    return json!({"buy_relic": r.to_python_name()});
                }
            }
            "shop_buy_potion" => {
                if let Some(k) = inv.potions.get(i).and_then(|e| e.potion_kind) {
                    return json!({"buy_potion": k.python_name()});
                }
            }
            _ => {}
        }
    }
    if action == "pick_boss_relic" {
        if let Some(r) = idx.and_then(|i| rm.boss_relic_options().get(i)) {
            return json!({"relic": r.to_python_name()});
        }
    }
    if action == "grant_deck_card" {
        if let Some(c) = idx.and_then(|i| {
            rm.run_state
                .pending_card_grants
                .first()
                .and_then(|g| g.options.get(i))
        }) {
            return json!({"grant": deck_card_key(c)});
        }
        return v;
    }
    // The shop's removal takes its card at once in the engine (the host
    // shows one opener on the shop, then the deck).
    let deck_pick =
        action.ends_with("_deck_card") || action == "smith_card" || action == "shop_remove_card";
    if deck_pick {
        let before: Vec<Value> = rm.run_state.master_deck.iter().map(deck_card_key).collect();
        let mut probe = rm.clone();
        let _ = probe.take_action(*a);
        let mut after: Vec<Value> = probe
            .run_state
            .master_deck
            .iter()
            .map(deck_card_key)
            .collect();
        let mut gone = Vec::new();
        for k in before {
            match after.iter().position(|x| *x == k) {
                Some(i) => {
                    after.remove(i);
                }
                None => gone.push(k),
            }
        }
        if let [g] = gone.as_slice() {
            return json!({"deck_gone": g, "verb": action});
        }
        if let [n] = after.as_slice() {
            return json!({"deck_new": n, "verb": action});
        }
        // A grant's pick waits on the grid until it closes.
        if let Some(g) = probe.run_state.pending_card_grants.first() {
            if let Some(c) = g.picked.last() {
                return json!({"deck_new": deck_card_key(c), "verb": action});
            }
        }
    }
    v
}

/// A copy of an encoded frame's arrays.
#[derive(Debug, Clone, Default)]
pub struct FrameCopy {
    pub header: Vec<i32>,
    pub ti: Vec<i32>,
    pub tf: Vec<f32>,
    pub ci: Vec<i32>,
    pub cf: Vec<f32>,
}

impl FrameCopy {
    #[must_use]
    pub fn of(f: &fool_alphadefect_adapter::obs::Frame) -> Self {
        Self {
            header: f.header.to_vec(),
            ti: f.ti.clone(),
            tf: f.tf.clone(),
            ci: f.ci.clone(),
            cf: f.cf.clone(),
        }
    }
}

/// The model behind a screen handler ([`Evaluator`]), on the run's host.
pub struct AdEvaluator<'a> {
    pub model: &'a Model,
    pub host: &'a mut Host,
    /// A decision was taken since the host's last frame.
    pub stepped: bool,
    pub lookahead: bool,
    /// The first evaluation's read.
    pub first: Option<Read>,
    /// The host after the first evaluation: later ones (a route's hops)
    /// run on copies of it.
    after_first: Option<Host>,
    /// The candidates' actions of the first evaluation.
    pub actions: Vec<RunAction>,
    /// The first evaluation's pick.
    pub pick: Option<Pick>,
    /// The past the rebuild restores on every run it evaluates.
    pub history: History,
    /// The request's `alphadefect` block (the first evaluation only: it
    /// describes the request's own position).
    pub block: Option<crate::overrides::Block>,
    /// Record each candidate's [`candidate_key`] on the first read.
    pub keyed: bool,
    /// The first read's reader in place of the model on the rebuilt frame
    /// (the frame lane's track B: the kit frame's read, laid over the
    /// rebuild's candidates). An error from it fails the evaluation.
    pub root: Option<Box<RootReader<'a>>>,
}

/// The frame lane's root reader on a fight ([`AlphaDefect::combat_with`]):
/// the host, its root frame, the board in slot order, the wire, the roster.
pub type LaneRoot<'a> = dyn FnMut(
        &Host,
        &fool_alphadefect_adapter::obs::Frame,
        &Value,
        &Value,
        Option<&Roster>,
    ) -> Result<Output, String>
    + 'a;

/// A reader of the rebuild's root ([`AdEvaluator::root`]): given the host
/// (its candidates) and the frame it encoded, the output to read it with.
pub type RootReader<'a> = dyn FnMut(&Host, &fool_alphadefect_adapter::obs::Frame) -> Result<Output, String> + 'a;

impl<'a> AdEvaluator<'a> {
    #[must_use]
    pub fn new(model: &'a Model, host: &'a mut Host, stepped: bool, lookahead: bool) -> Self {
        Self {
            model,
            host,
            stepped,
            lookahead,
            first: None,
            after_first: None,
            actions: Vec::new(),
            pick: None,
            history: History::default(),
            block: None,
            keyed: false,
            root: None,
        }
    }

    /// The model's pick at `rm` read on the copy `host`, which is dropped:
    /// nothing of the request's own read or the run's host moves.
    fn read_aside(
        &self,
        mut host: Host,
        stepped: bool,
        rm: &mut RunManager,
    ) -> Result<Pick, String> {
        let t0 = Instant::now();
        let f = host.observe(rm, stepped)?;
        let out = self.model.eval(&f.frame)?;
        pick_of(&host, &f.kind, &out, t0.elapsed().as_secs_f64() * 1000.0)
    }
}

/// The model's pick over the host's candidates at `rm`.
fn pick_of(host: &Host, kind: &str, out: &Output, ms: f64) -> Result<Pick, String> {
    let actions = host.actions();
    if actions.len() != out.logits.len() {
        return Err(trf(
            "AlphaDefect cannot read this position ({why})",
            &[("why", &"its candidates are not engine actions")],
        ));
    }
    let combat = kind == "Combat";
    let classes: Vec<Value> = actions
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let v = sts2_wire::emit::run_action_to_value(a);
            let v = if combat { combat_form(&v) } else { v };
            json!({"class": i, "actions": [v]})
        })
        .collect();
    Ok(Pick {
        decision: json!({
            "decision_type": decision_type(kind),
            "is_combat": combat,
            "classes": classes,
        }),
        probs: out.probs(),
        best: out.argmax(),
        ms,
        extra: Vec::new(),
    })
}

/// Out-of-fight deck selects the lookahead plays through (greedily): the
/// value head reads them on another scale than the screens around them.
const MAX_SELECT_STEPS: usize = 8;

/// The value head at the next decision after candidate `i`, and that
/// decision's kind (the run cloned, the host's and the encoder's state put
/// back after). An out-of-fight deck select it opens (Smith's upgrade, a
/// removal) is played through with the model's greedy picks first.
fn next_value(model: &Model, host: &Host, rm: &RunManager, i: usize) -> Option<(f32, String)> {
    let mut h = host.clone();
    let mut sim = rm.clone();
    let got = std::panic::catch_unwind(AssertUnwindSafe(|| -> Result<(f32, String), String> {
        h.step(&mut sim, i)?;
        let mut steps = 0;
        loop {
            let f = h.observe(&mut sim, true)?;
            if f.choices.is_empty() {
                // The run is over: nothing more to collect.
                return Ok((0.0, "GameOver".into()));
            }
            let out = model.eval(&f.frame)?;
            let select =
                f.kind == "CardSelect" && sim.phase() != sts2_core::run_manager::Phase::Combat;
            if !select || steps >= MAX_SELECT_STEPS {
                return Ok((out.value, f.kind));
            }
            h.step(&mut sim, out.argmax())?;
            steps += 1;
        }
    }));
    got.ok().and_then(Result::ok)
}

impl Evaluator for AdEvaluator<'_> {
    fn full_stock(&self) -> bool {
        // The host encodes the whole shopfront (unaffordable wares as locked
        // records), as the AlphaDefect model saw it in training.
        true
    }

    /// A route's hop stands on a floor the run has not reached. Where the
    /// screen had one way on and read nothing (a corridor), the hop is the
    /// evaluator's first call, and must not become the request's read: its
    /// estimate would be a later floor's, and the run's host would go on
    /// from there.
    fn evaluate_ahead(&mut self, rm: &mut RunManager, expect: &[&str]) -> Result<Pick, String> {
        if self.after_first.is_some() {
            return self.evaluate(rm, expect);
        }
        configure(rm);
        self.history.apply(rm);
        self.read_aside(self.host.clone(), self.stepped, rm)
    }

    fn evaluate(&mut self, rm: &mut RunManager, expect: &[&str]) -> Result<Pick, String> {
        let t0 = Instant::now();
        configure(rm);
        self.history.apply(rm);
        if let Some(after) = &self.after_first {
            // A later position of the same request (a route hop): read on a
            // copy, leaving the run's host and latches as the first left them.
            return self.read_aside(after.clone(), true, rm);
        }
        if let Some(b) = &self.block {
            b.apply_run(rm, self.host.obs_state_mut());
        }
        let mut f = self.host.observe(rm, self.stepped)?;
        if let Some(b) = &self.block {
            b.apply_frame(&mut f.frame);
        }
        if kind_mismatch(expect, &f.kind, rm.card_offer_choose_screen()) {
            return Err(trf(
                "the rebuilt run stands at {dtype}, not this screen",
                &[("dtype", &decision_type(&f.kind))],
            ));
        }
        let out = match self.root.take() {
            Some(mut read) => read(self.host, &f.frame)?,
            None => self.model.eval(&f.frame)?,
        };
        let ms_model = t0.elapsed().as_secs_f64() * 1000.0;
        let mut pick = pick_of(self.host, &f.kind, &out, ms_model)?;
        self.after_first = Some(self.host.clone());
        self.actions = self.host.actions().to_vec();
        let t1 = Instant::now();
        let next: Option<Vec<Option<(f32, String)>>> =
            (self.lookahead && f.kind != "Combat" && out.logits.len() > 1).then(|| {
                (0..out.logits.len())
                    .map(|i| next_value(self.model, self.host, rm, i))
                    .collect()
            });
        if let Some(next) = &next {
            let here = f64::from(out.value);
            pick.extra = next
                .iter()
                .map(|v| {
                    let mut m = Map::new();
                    if let Some((v, kind)) = v {
                        m.insert("ev".into(), r4(f64::from(*v)));
                        m.insert("dv".into(), r4(f64::from(*v) - here));
                        m.insert("ev_at".into(), json!(decision_type(kind)));
                    }
                    m
                })
                .collect();
        }
        let keys = if self.keyed {
            self.actions.iter().map(|a| candidate_key(rm, a)).collect()
        } else {
            Vec::new()
        };
        self.first = Some(Read {
            keys,
            frame: FrameCopy::of(&f.frame),
            out,
            kind: f.kind,
            next_value: next,
            ms_model,
            ms_lookahead: t1.elapsed().as_secs_f64() * 1000.0,
        });
        self.pick = Some(pick.clone());
        Ok(pick)
    }
}

/// Round to 4 places for the wire.
fn r4(x: f64) -> Value {
    json!(py::round(x, 4))
}

/// The class each option row stands for: the rows carry the class's rank
/// in the policy (`pick_rank`, combat), or its action (screens).
fn rank_order(probs: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
    order
}

/// The estimate block: the value head, optional v4 survival head (run win
/// probability by the win milestone, `p_run`, and by the floor distribution,
/// `p_run_hazard`; expected final floor, milestone probabilities), and in a
/// fight the combat head. `calib` then calibrates the run's numbers
/// ([`SurvCalibrator::apply`]).
fn estimate(read: &Read, state: &Value, in_fight: bool, calib: Option<&SurvCalibrator>) -> Value {
    let mut e = Map::new();
    let clear_floor = clear_floor_of_board(state);
    if let Some(surv) = read.out.survival_with_clear_floor(clear_floor) {
        e.insert("p_run".into(), r4(surv.milestones[3]));
        e.insert("p_run_hazard".into(), r4(surv.p_clear));
        e.insert(
            "expected_floor".into(),
            json!(py::round(surv.expected_floor, 1)),
        );
        e.insert(
            "milestones".into(),
            json!({
                "act1_boss": py::round(surv.milestones[0], 4),
                "act2_boss": py::round(surv.milestones[1], 4),
                "act3_boss1": py::round(surv.milestones[2], 4),
                "win": py::round(surv.milestones[3], 4),
            }),
        );
    } else {
        // v3 models have no survival head: left null rather than invented.
        e.insert("p_run".into(), Value::Null);
        e.insert("p_run_hazard".into(), Value::Null);
    }
    // The value head reads an out-of-fight deck select on its own scale (the
    // reference host's frames there read -2 to -14 between screens at +2 to
    // +3): no expected value there, rather than a misleading one (`v_pub`
    // keeps the raw read, as on the frame lane).
    e.insert("v_pub".into(), r4(f64::from(read.out.value)));
    if !in_fight && read.kind == "CardSelect" {
        e.insert("ev".into(), Value::Null);
    } else {
        e.insert("ev".into(), r4(f64::from(read.out.value)));
    }
    let hp_now = py::int_of(get(get(state, "run_state"), "hp"));
    e.insert("hp_now".into(), json!(hp_now));
    if in_fight {
        e.insert("p_fight".into(), r4(read.out.p_fight()));
        let max_hp = py::int_of(get(get(state, "run_state"), "max_hp")).max(1);
        let frac = f64::from(read.out.aux[1]);
        e.insert("hp_loss_frac".into(), r4(frac));
        e.insert(
            "hp_loss_mean".into(),
            json!(py::round(frac * max_hp as f64, 1)),
        );
    } else {
        // The combat head is trained in fights only.
        e.insert("p_fight".into(), Value::Null);
        e.insert("hp_loss_mean".into(), Value::Null);
    }
    e.insert("hp_loss".into(), Value::Null);
    let mut e = Value::Object(e);
    if let Some(c) = calib {
        let floor = read.frame.header[H_FLOOR];
        c.apply(&mut e, &read.out, Some(state), in_fight, floor, clear_floor);
    }
    e
}

/// Tag an Instinct-shaped answer as this model's, with the position's
/// `estimate`.
fn tag(s: &Serving<'_>, mut advice: Value, estimate: Option<Value>) -> Value {
    let note_tag = s.note_tag.as_str();
    if let Some(note) = advice.get("note").and_then(Value::as_str) {
        let note = match note.strip_prefix(INSTINCT_TAG) {
            Some(rest) => format!("{note_tag}{rest}"),
            None if note.starts_with(note_tag) => note.to_string(),
            None => format!("{note} · {note_tag}"),
        };
        advice["note"] = json!(note);
    }
    advice["brain"] = json!("instinct");
    advice["model"] = json!(s.entry.file.wire_name(s.seat));
    if let Some(e) = estimate {
        advice["estimate"] = e;
    }
    advice
}

impl AlphaDefect {
    /// The brain over the model at `path` (loaded on first use).
    #[must_use]
    pub fn new(path: PathBuf) -> Self {
        Self::over(vec![ModelFile::new(path)])
    }

    /// The brain over `files` (at least one), each answering the character
    /// it plays.
    fn over(files: Vec<ModelFile>) -> Self {
        Self {
            models: files.into_iter().map(Entry::new).collect(),
            lookahead: std::env::var("STS2_ALPHADEFECT_LOOKAHEAD").map_or(true, |v| v != "0"),
            run: Mutex::new(RunTrack::default()),
            last: Mutex::new(None),
            keyed: false,
        }
    }

    /// Record each read's [`candidate_key`]s (the fidelity check).
    #[must_use]
    pub fn with_keys(mut self, on: bool) -> Self {
        self.keyed = on;
        self
    }

    /// Turn the per-option screen lookahead on or off.
    #[must_use]
    pub fn with_lookahead(mut self, on: bool) -> Self {
        self.lookahead = on;
        self
    }

    /// The brain for a SimAdvisor: the command line's model, else each
    /// character's under the data root ([`seat::find`]); `None` when there
    /// is no file.
    #[must_use]
    pub fn for_data_root(root: &Path, explicit: Option<&Path>) -> Option<Self> {
        let files = seat::find(root, explicit);
        (!files.is_empty()).then(|| Self::over(files))
    }

    /// The first model (a brain over one file's: its model), loading it on
    /// first use.
    ///
    /// # Errors
    ///
    /// Why it did not load.
    pub fn model(&self, log: &mut Vec<(&'static str, String)>) -> Result<Arc<Model>, String> {
        self.models[0].model(log)
    }

    /// The model file that plays `seat`.
    fn entry_of(&self, seat: Seat) -> Option<&Entry> {
        self.models.iter().find(|e| e.file.plays(seat))
    }

    /// Who answers `state` (a state no model [`plays`](ExternalBrain::plays)
    /// is read by the first one, as the diagnostics ask).
    fn serving(
        &self,
        state: &Value,
        log: &mut Vec<(&'static str, String)>,
    ) -> Result<Serving<'_>, String> {
        let entry = Seat::of(state)
            .and_then(|s| self.entry_of(s))
            .unwrap_or(&self.models[0]);
        Ok(Serving::new(entry, entry.model(log)?, state))
    }

    /// The run's track, fresh when `state` is another run's.
    fn track_for<'a>(t: &'a mut RunTrack, state: &Value) -> &'a mut RunTrack {
        let key = (
            get(state, "seed").clone(),
            py::str_of(get(get(state, "run_state"), "character")).to_lowercase(),
        );
        if t.key.as_ref() != Some(&key) {
            t.restart(Some(key));
        }
        t
    }

    fn dispatch(
        &self,
        s: &Serving<'_>,
        t: &mut RunTrack,
        state: &Value,
        advice_for: &str,
        ctx: Context<'_>,
    ) -> Result<Value, InstinctError> {
        self.dispatch_keep(s, t, state, advice_for, ctx, &mut None)
    }

    /// [`Self::dispatch`], leaving the screen path's first read in `keep`
    /// (the frame lane's annotation: the rebuild's frame of the decision and
    /// each candidate's value ahead), even when the screen's answer fails
    /// after the read.
    fn dispatch_keep(
        &self,
        s: &Serving<'_>,
        t: &mut RunTrack,
        state: &Value,
        advice_for: &str,
        ctx: Context<'_>,
        keep: &mut Option<Read>,
    ) -> Result<Value, InstinctError> {
        let (model, version) = (&*s.model, s.build.as_str());
        match advice_for {
            "combat_action" => return self.combat(s, t, state, ctx),
            "card_select" if !get(state, "combat").is_null() => {
                return self.fight_select(s, t, state, None);
            }
            "card_reward" if sts2_advisor::screen_advice::is_fight_offer(state) => {
                // A card generated into the fight (a card potion's offer):
                // the in-fight select it is.
                let select = sts2_advisor::screen_advice::fight_offer_as_select(state);
                return self.fight_select(s, t, &select, None);
            }
            "treasure" => {
                let offered: Vec<&Value> = py::list(state, "options")
                    .iter()
                    .filter(|o| {
                        o.is_object()
                            && o.as_object()
                                .and_then(|m| m.get("enabled"))
                                .is_none_or(truthy)
                    })
                    .collect();
                if let [only] = offered.as_slice() {
                    let mut advice = instinct::lone_option(only);
                    advice["note"] = json!(format!("{} · the chest's one relic", s.note_tag));
                    let estimate = Self::unread_estimate(s, t, state);
                    return Ok(tag(s, advice, estimate));
                }
                return Err(unavailable(tr(
                    "the chest relic is taken, not chosen, in AlphaDefect's game",
                )));
            }
            _ => {}
        }
        let patched;
        let state = if advice_for == "map_select" {
            // The session's cached act graph, when the message omits it.
            patched = ctx
                .session
                .and_then(|session| sts2_advisor::session::apply_session_context(state, session))
                .and_then(|map| {
                    let mut out = state.as_object()?.clone();
                    out.insert("map".into(), map);
                    Some(Value::Object(out))
                });
            patched.as_ref().unwrap_or(state)
        } else {
            state
        };
        let stepped = t.observed;
        let last_room = t.last_room.clone();
        let last_screen = t.last_screen.clone();
        let shop_removal = t.shop_removal.clone();
        let track_in = t.event_track.clone();
        let history = t.history(state);
        match advice_for {
            // The removal screen opened off the shop.
            "card_select"
                if last_screen.as_deref() == Some("shop")
                    && get(state, "prompt_key").as_str() == Some("TO_REMOVE") =>
            {
                t.removal_screen = Some(shop_mark(state));
            }
            // Back in the shop with the deck and gold as they were: the
            // removal was closed unused, and the reference host offers it no
            // more until a purchase (which moves the gold).
            "shop" => {
                let cancelled = t.removal_screen == Some(shop_mark(state));
                if !cancelled {
                    t.removal_screen = None;
                }
                t.host.set_removal_cancelled(cancelled);
            }
            _ => t.removal_screen = None,
        }
        let mut ev = AdEvaluator::new(model, &mut t.host, stepped, self.lookahead);
        ev.history = history;
        ev.block = crate::overrides::Block::of(state);
        ev.keyed = self.keyed;
        let out: Result<Value, GraftError> = match advice_for {
            "card_reward" => screens::card_reward(&mut ev, state, version, last_room.as_deref()),
            "card_bundle" => screens::card_bundle(&mut ev, state, version),
            "rest_site" => screens::rest_site(&mut ev, state, version),
            "map_select" => screens::map(&mut ev, state, version),
            "boss_relic" => screens::boss_relic(&mut ev, state, version),
            "potion_swap" => screens::potion_swap(&mut ev, state, version, ctx.names),
            "card_select" => {
                let mut with_event = with_selected_cards(state);
                if let (Some(id), Some(obj)) = (
                    screen_event(last_screen.as_deref(), track_in.as_ref(), state),
                    with_event.as_object_mut(),
                ) {
                    obj.entry("event_id").or_insert(id);
                }
                screens::deck_select(
                    &mut ev,
                    &with_event,
                    version,
                    last_screen.as_deref(),
                    shop_removal.as_ref(),
                )
            }
            "event" => {
                let (out, track) = screens::event(&mut ev, state, version, track_in.as_ref());
                if !matches!(out, Err(GraftError::Value(_))) {
                    t_set_track(&mut t.event_track, track);
                }
                out
            }
            "shop" => screens::shop(&mut ev, state, version, ctx.names).map(|(advice, removal)| {
                t.shop_removal = removal;
                advice
            }),
            other => {
                return Err(unavailable(trf(
                    "AlphaDefect does not read {surface} yet",
                    &[("surface", &other.replace('_', " "))],
                )))
            }
        };
        let read = ev.first.take();
        keep.clone_from(&read);
        if let (Some(r), Some(p)) = (&read, ev.pick.take()) {
            *lock(&self.last) = Some((p, r.clone()));
        }
        drop(ev);
        if read.is_some() {
            t.observed = true;
        }
        let advice = out?;
        // A screen answered without the model (one button, a remembered
        // pick): the estimate is the position's all the same.
        let est = match &read {
            Some(r) => Some(estimate(r, state, false, s.calib.as_deref())),
            None => Self::unread_estimate(s, t, state),
        };
        if est.is_some() {
            t.estimate.clone_from(&est);
        }
        let mut advice = tag(s, advice, est);
        if let Some(read) = &read {
            annotate_screen(&mut advice, read);
        }
        Ok(advice)
    }

    /// A `combat_action` board.
    fn combat(
        &self,
        s: &Serving<'_>,
        t: &mut RunTrack,
        state: &Value,
        ctx: Context<'_>,
    ) -> Result<Value, InstinctError> {
        self.combat_with(s, t, state, ctx, None)
    }

    /// [`Self::combat`], the root read by `root` when given (the frame
    /// lane's track B, [`crate::live::tactics`]): it gets the rebuild's
    /// host and root frame, the board re-listed in the engine's slot order,
    /// the wire and the slot -> board roster, and answers the output the
    /// rules and the search start from.
    fn combat_with(
        &self,
        s: &Serving<'_>,
        t: &mut RunTrack,
        state: &Value,
        ctx: Context<'_>,
        root: Option<&mut LaneRoot<'_>>,
    ) -> Result<Value, InstinctError> {
        use sts2_advisor::instinct_combat::{combat_fight_remapped, enter_live_combat, room_kind};
        let model = &*s.model;
        let mut rm = s.graft(state)?;
        configure(&mut rm);
        let default_cfg = RecommendConfig::default();
        let cfg = ctx.cfg.unwrap_or(&default_cfg);
        let (mut fight, wire, _remap) = combat_fight_remapped(state, cfg, ctx.mirror)
            .map_err(|e| InstinctError::Failed("ValueError".into(), e.to_string()))?;
        restore_pets(&mut fight, state);
        crate::turn_history::seed(&mut fight, state);
        let room = room_kind(state);
        enter_live_combat(&mut rm, fight, state, room);
        let (pick, read) = match root {
            None => self.read_fight(s, t, state, &mut rm, room, None)?,
            Some(root) => {
                let roster = rm
                    .combat
                    .as_ref()
                    .and_then(|c| Roster::of(c, py::list(state, "enemies")));
                let slotted = roster
                    .as_ref()
                    .zip(rm.combat.as_ref())
                    .map(|(r, c)| r.engine_board(state, c));
                let slotted = slotted.as_ref().unwrap_or(state);
                let mut read_root = |host: &Host, frame: &fool_alphadefect_adapter::obs::Frame| {
                    root(host, frame, slotted, &wire, roster.as_ref())
                };
                self.read_fight(s, t, state, &mut rm, room, Some(&mut read_root))?
            }
        };
        t.snap_fight(&rm, state);
        // The board can leave a dead enemy out where the fight keeps its
        // slot (a mirror's carried fight): the answer is worked out on the
        // board in slot order, so a move's `target_index` is its engine
        // slot and every label names that slot's enemy, and its targets go
        // back to the board's numbering last.
        let roster = rm
            .combat
            .as_ref()
            .and_then(|c| Roster::of(c, py::list(state, "enemies")));
        let slotted = roster
            .as_ref()
            .zip(rm.combat.as_ref())
            .map(|(r, c)| r.engine_board(state, c));
        let state = slotted.as_ref().unwrap_or(state);
        let advice = sts2_advisor::combat_advice::instinct_combat_advice(&pick, state, &wire)
            .map_err(unavailable)?;
        let est = estimate(&read, state, true, s.calib.as_deref());
        t.estimate = Some(est.clone());
        let mut advice = tag(s, advice, Some(est));
        annotate_combat(&mut advice, &read, &pick.probs);
        let best = get(&advice, "best").clone();
        let mut timing = json!({"model": py::round(read.ms_model, 1)});
        let mut model_line = None;
        let mut hold = None;
        let rules = live_rules_cfg_for(s.seat, &process_env);
        match plan_rollout(model, &t.host, &rm, state, &wire, pick.best, &best) {
            // No rule to run: the model's own plan.
            Ok(out) if !out.steps.is_empty() && !rules.any() => {
                advice["plan"] = Value::Array(out.steps);
                model_line = Some(out.line);
            }
            Ok(out) if !out.steps.is_empty() => {
                let (plan, held) = apply_rules(
                    &mut advice,
                    &mut timing,
                    model,
                    &t.host,
                    &rm,
                    state,
                    &wire,
                    &out,
                    &rules,
                );
                hold = held;
                advice["plan"] = Value::Array(plan);
                // The line stands for the plan while no rule changed it.
                let changed = advice.get("dominance").is_some_and(|d| !d.is_null())
                    || advice.get("reordered").is_some_and(|d| !d.is_null());
                if !changed {
                    model_line = Some(out.line);
                }
            }
            _ => {}
        }
        // Rules 3 and 5 (veto, overblock) after the rules before them.
        let rebuilt = crate::rules35::apply(
            &mut advice,
            &mut timing,
            model,
            &t.host,
            &rm,
            state,
            &wire,
            &pick,
            ctx.names,
        );
        // Fewest actions on the plan shown: the picks and the steps that
        // change nothing.
        if let Some(line) = rebuilt.as_ref().or(model_line.as_ref()) {
            crate::rule_noop_select::apply_plan(
                &mut advice,
                &mut timing,
                model,
                &t.host,
                &rm,
                line,
            );
        }
        // Search last. With a fight net (`STS2_FIGHT_NET`) the segment
        // search stands in for the AD search, as in `run_eval --fight-net`
        // (the two never run together); without one, the AD search on a
        // Boss or Elite decision no rule settled. The fight nets are the
        // Fool's: a character played by its policy alone takes none.
        if crate::seg_live::enabled() && !s.seat.policy_only() {
            crate::seg_live::apply(
                &mut advice,
                &mut timing,
                model,
                &t.host,
                &rm,
                state,
                &wire,
                &read,
                room,
                ctx.names,
            );
        } else {
            crate::ad_live::apply(
                &mut advice,
                &mut timing,
                model,
                s.seat,
                &t.host,
                &rm,
                state,
                &wire,
                &read,
                room,
                ctx.names,
                hold.as_deref(),
            );
        }
        advice["timing_ms"] = timing;
        if let Some(r) = &roster {
            r.retarget(&mut advice);
        }
        Ok(advice)
    }
}

impl AlphaDefect {
    /// The model on the grafted run `rm`, standing in its fight.
    fn read_fight(
        &self,
        s: &Serving<'_>,
        t: &mut RunTrack,
        state: &Value,
        rm: &mut RunManager,
        room: sts2_core::runstate::RoomType,
        root: Option<&mut RootReader<'_>>,
    ) -> Result<(Pick, Read), InstinctError> {
        t.last_room = Some(
            match room {
                sts2_core::runstate::RoomType::Elite => "elite",
                sts2_core::runstate::RoomType::Boss => "boss",
                _ => "monster",
            }
            .into(),
        );
        let stepped = t.observed;
        let history = t.history(state);
        let mut ev = AdEvaluator::new(&s.model, &mut t.host, stepped, false);
        ev.history = history;
        ev.block = crate::overrides::Block::of(state);
        ev.keyed = self.keyed;
        ev.root = root.map(|r| Box::new(r) as Box<RootReader<'_>>);
        let pick = ev.evaluate(rm, &[]).map_err(unavailable)?;
        t.observed = true;
        let read = ev.first.take().expect("the first evaluation reads");
        *lock(&self.last) = Some((pick.clone(), read.clone()));
        if read.kind != "Combat" {
            return Err(unavailable(trf(
                "the rebuilt run stands at {dtype}, not this screen",
                &[("dtype", &decision_type(&read.kind))],
            )));
        }
        Ok((pick, read))
    }

    /// The estimate of an answer given without reading its screen: the model
    /// on the run as it is rebuilt there (it stands on the map at the
    /// player's node; `read_at` names that decision), on a copy of the host.
    /// The run's last estimate (`read_at` null) when the rebuild does not
    /// read; `None` with neither.
    fn unread_estimate(s: &Serving<'_>, t: &RunTrack, state: &Value) -> Option<Value> {
        let got = std::panic::catch_unwind(AssertUnwindSafe(|| -> Option<Value> {
            let mut rm = s.graft(state).ok()?;
            configure(&mut rm);
            let mut host = t.host.clone();
            let mut ev = AdEvaluator::new(&s.model, &mut host, t.observed, false);
            ev.history = t.history(state);
            ev.block = crate::overrides::Block::of(state);
            ev.evaluate(&mut rm, &[]).ok()?;
            let read = ev.first.take()?;
            let mut e = estimate(&read, state, false, s.calib.as_deref());
            e["read_at"] = json!(decision_type(&read.kind));
            Some(e)
        }));
        got.ok().flatten().or_else(|| {
            let mut e = t.estimate.clone()?;
            e["read_at"] = Value::Null;
            e["hp_now"] = json!(py::int_of(get(get(state, "run_state"), "hp")));
            Some(e)
        })
    }

    /// Note a decision the brain was not asked about (the fidelity check
    /// feeds every decision's envelope, as the mod asks on every screen).
    pub fn note_request(&self, state: &Value, advice_for: &str) {
        let mut guard = lock(&self.run);
        Self::track_for(&mut guard, state).note_request(state, advice_for);
    }

    /// The last request's first read and pick.
    #[must_use]
    pub fn last(&self) -> Option<(Pick, Read)> {
        lock(&self.last).clone()
    }

    /// The turn plan's engine trace ([`plan_line`]) from the fight the last
    /// fight read stood on, its pick first (the fidelity check follows the
    /// reference run along it). The fight's board is named by its engine
    /// state: the hand in engine order, the belt's held potions.
    #[must_use]
    pub fn last_plan_trace(&self) -> Option<Vec<Value>> {
        let model = self.model(&mut Vec::new()).ok()?;
        let (pick, read) = self.last()?;
        if read.kind != "Combat" {
            return None;
        }
        let t = lock(&self.run);
        let snap = t.fight.as_ref()?;
        let st = snap.rm.combat.as_ref()?;
        let (wire, state) = engine_board(st);
        let first = snap.host.actions().get(pick.best).copied()?;
        let best = sts2_advisor::turn_plan::PlanWalk::new(&wire, &state)
            .to_step(&combat_form(&sts2_wire::emit::run_action_to_value(&first)))?;
        plan_line(
            &model, &snap.host, &snap.rm, &state, &wire, pick.best, &best,
        )
        .ok()
        .map(|(_, trace)| trace)
    }

    /// The fight the last fight read stood on: the grafted run and the host
    /// as it observed it (the dominance check's debug entry,
    /// [`crate::dominance::Ctx::with_model`]). The encoder's latches are the
    /// process's own: call it right after the read.
    #[must_use]
    pub fn last_fight(&self) -> Option<(RunManager, Host)> {
        let t = lock(&self.run);
        let snap = t.fight.as_ref()?;
        Some((snap.rm.clone(), snap.host.clone()))
    }

    /// Forget the last read (before a request whose read is wanted).
    pub fn clear_last(&self) {
        *lock(&self.last) = None;
    }

    /// A fight read with the fight given as an engine state instead of the
    /// mod's board (the fidelity check): `state` carries the run.
    ///
    /// # Errors
    ///
    /// As [`ExternalBrain::advise`].
    pub fn read_fight_state(
        &self,
        state: &Value,
        mut fight: sts2_core::CombatState,
        log: &mut Vec<(&'static str, String)>,
    ) -> Result<(Pick, Read), InstinctError> {
        restore_pets(&mut fight, state);
        crate::turn_history::seed(&mut fight, state);
        let s = self.serving(state, log).map_err(unavailable)?;
        let _tables = sts2_e2e::build::Scope::enter(s.build);
        let mut guard = lock(&self.run);
        let t = Self::track_for(&mut guard, state);
        t.note_request(state, "combat_action");
        t.arm(&s.model);
        let mut rm = s.graft(state)?;
        configure(&mut rm);
        let room = sts2_advisor::instinct_combat::room_kind(state);
        sts2_advisor::instinct_combat::enter_live_combat(&mut rm, fight, state, room);
        let out = self.read_fight(&s, t, state, &mut rm, room, None);
        if out.is_ok() {
            t.snap_fight(&rm, state);
        }
        t.last_screen = Some("combat_action".into());
        out
    }
}

/// A fight's board named by its engine state, for a plan walk with no mod
/// board behind it: the wire's hand map is the identity over the hand in
/// engine order, the board's belt the held potions. `(wire, state)`.
#[must_use]
pub fn engine_board(st: &sts2_core::CombatState) -> (Value, Value) {
    let hand: Vec<Value> = st
        .player
        .hand
        .iter()
        .map(|&u| {
            json!({"id": sts2_core::card_by_uid(&st.cards, u)
                .map_or("?", |c| c.card_id.to_python_name())})
        })
        .collect();
    let wire = json!({"deck": {"hand": (0..hand.len()).map(|i| json!({"stable_idx": i})).collect::<Vec<_>>()}});
    let potions: Vec<Value> = st
        .player
        .potions
        .iter()
        .enumerate()
        .map(|(j, k)| {
            let slot = st
                .player
                .potion_slot_indices
                .get(j)
                .map_or(j, |&s| usize::from(s));
            json!({"slot": slot, "id": k.python_name()})
        })
        .collect();
    let enemies: Vec<Value> = st.enemy_uids.iter().map(|_| json!({})).collect();
    let state = json!({"hand": hand, "potions": potions, "enemies": enemies});
    (wire, state)
}

/// The draw-first rule on the host's own run (`examples/run_eval`'s
/// `--draw-first`): the model's greedy plan from candidate `first` at
/// `rm`, and the check on it. `Some((pick, verdict))` when the plan has a
/// draw card to move; `pick` is the host candidate of the draw card when
/// it reached the front.
#[must_use]
pub fn draw_first_pick(
    model: &Model,
    host: &Host,
    rm: &RunManager,
    first: usize,
) -> Option<(Option<usize>, crate::draw_first::Verdict)> {
    use crate::draw_first::Taken;
    let st = rm.combat.as_ref()?;
    let (wire, state) = engine_board(st);
    let a = host.actions().get(first).copied()?;
    let best = sts2_advisor::turn_plan::PlanWalk::new(&wire, &state)
        .to_step(&combat_form(&sts2_wire::emit::run_action_to_value(&a)))?;
    let out = plan_rollout(model, host, rm, &state, &wire, first, &best).ok()?;
    let v = crate::draw_first::check(st, &out.line)?;
    if v.moved_by < v.draw {
        return Some((None, v));
    }
    let want = out.line.units[v.draw].actions[0];
    let pick = host
        .actions()
        .iter()
        .position(|&a| taken_of(rm, a) == Some(want))
        .filter(|_| !matches!(want, Taken::Pick(_)));
    Some((pick, v))
}

/// Pael's Legion's pet, from the board's `pets` (`PAELS_LEGION`): the fight
/// the wire rebuilds has no such creature, while the game (and the encoder:
/// an ally record after the player's) has it from the fight's start. Put on
/// `fight` as the board shows it, unless the fight already holds one.
pub fn restore_pets(fight: &mut sts2_core::CombatState, state: &Value) {
    use sts2_core::MonsterKind;
    for p in py::list(state, "pets") {
        if sts2_advisor::instinct_screens::norm_id(get(p, "id")) != "PAELSLEGION" {
            continue;
        }
        if fight
            .creatures
            .iter()
            .any(|c| c.species == Some(MonsterKind::PaelsLegion))
        {
            continue;
        }
        let num = |k: &str, d: i64| get(p, k).as_i64().unwrap_or(d);
        let max_hp = i32::try_from(num("max_hp", 9999)).unwrap_or(9999).max(1);
        let alive = get(p, "is_alive").as_bool().unwrap_or(true);
        let hp = if alive {
            i32::try_from(num("hp", i64::from(max_hp))).unwrap_or(max_hp)
        } else {
            0
        };
        let block = i32::try_from(num("block", 0)).unwrap_or(0);
        let ids: std::collections::BTreeSet<u32> =
            fight.creatures.iter().map(|c| c.id.get()).collect();
        let uid = fight.summon_pet(MonsterKind::PaelsLegion, max_hp);
        if ids.contains(&uid.0.get()) {
            // The arena's next id is taken (a sparse arena): leave the
            // fight as the wire built it rather than alias a creature.
            fight.creatures.pop();
            continue;
        }
        if let Some(c) = fight.creatures.iter_mut().find(|c| c.id == uid.0) {
            c.current_hp = hp.clamp(0, max_hp);
            c.block = block.max(0);
        }
    }
}

/// A pick-N grid asked again after a pick (`selected_count`): the mod lists
/// the cards still to pick (`cards`) and those taken (`selected_cards`); the
/// deck screen replays the taken ones first (`picked_indices`), so the
/// rebuilt grid stands where the game's does (its picked count, its lowered
/// minimum).
fn with_selected_cards(state: &Value) -> Value {
    let mut out = state.clone();
    let taken = py::list(state, "selected_cards");
    if taken.is_empty() || state.get("picked_indices").is_some() {
        return out;
    }
    let mut cards: Vec<Value> = taken
        .iter()
        .map(|c| {
            let mut c = c.clone();
            // Not a button: the answer never names it.
            c["index"] = json!(-1);
            c
        })
        .collect();
    cards.extend(py::list(state, "cards").iter().cloned());
    out["cards"] = Value::Array(cards);
    out["picked_indices"] = json!((0..taken.len()).collect::<Vec<_>>());
    out
}

fn t_set_track(slot: &mut Option<Value>, track: Option<Value>) {
    *slot = track;
}

/// Per-option `ev` / `dv` on a fight's rows: the value head plus the
/// candidate's predicted value change over the next ~12 steps (`fh[0]`).
fn annotate_combat(advice: &mut Value, read: &Read, probs: &[f64]) {
    let order = rank_order(probs);
    let value = f64::from(read.out.value);
    if let Some(options) = advice.get_mut("options").and_then(Value::as_array_mut) {
        for o in options.iter_mut() {
            let Some(rank) = get(o, "pick_rank").as_u64() else {
                continue;
            };
            let Some(&ci) = order.get(rank as usize) else {
                continue;
            };
            let Some(fh) = read.out.fh.get(ci) else {
                continue;
            };
            let dv = f64::from(fh[0]);
            o["dv"] = r4(dv);
            o["ev"] = r4(value + dv);
            o["d_hp"] = json!(py::round(f64::from(fh[1]), 2));
        }
    }
}

/// The timings on a screen's advice (the per-option `ev` / `dv` ride on the
/// pick's classes, [`Pick::extra`]).
fn annotate_screen(advice: &mut Value, read: &Read) {
    let mut timing = Map::new();
    timing.insert("model".into(), json!(py::round(read.ms_model, 1)));
    if read.next_value.is_some() {
        timing.insert("lookahead".into(), json!(py::round(read.ms_lookahead, 1)));
    }
    advice["timing_ms"] = Value::Object(timing);
}

/// A card's identity on a select: its id, and whether it is upgraded.
pub type Ident = (sts2_core::cards::CardId, bool);

/// The identity of option `o` of the fight's open choice (a card the
/// option holds reads its own upgrade).
fn option_ident(st: &sts2_core::CombatState, o: &sts2_core::ChoiceOption) -> Ident {
    let card = o
        .card_uid
        .and_then(|u| sts2_core::card_by_uid(&st.cards, u));
    card.map_or((o.card_id, o.upgraded), |c| {
        (c.card_id, c.upgraded || c.extra_upgrades > 0)
    })
}

/// The identity of a mod card (`id`, `upgrade_level` / `upgraded`).
fn mod_ident(c: &Value) -> Option<Ident> {
    let id = py::str_of(get(c, "id"));
    let id = sts2_content::names::card_id_from_str(id.rsplit('.').next().unwrap_or(&id))?;
    let up = py::int_of(get(c, "upgrade_level")) > 0 || truthy(get(c, "upgraded"));
    Some((id, up))
}

/// What candidate `a` picks on the fight's open choice: the option's card
/// identity, or `"confirm"`; `None` for anything else.
#[must_use]
pub fn choice_key(rm: &RunManager, a: &RunAction) -> Option<Value> {
    let RunAction::CombatResolveChoice { option } = a else {
        return None;
    };
    let Some(i) = option else {
        return Some(json!("confirm"));
    };
    let st = rm.combat.as_ref()?;
    let o = st.pending_choice.as_ref()?.options.get(*i)?;
    let (id, up) = option_ident(st, o);
    Some(json!({"choose": [id.to_python_name(), up]}))
}

/// The open choice's options are cards the fight already holds (a hand or
/// pile select): its outcome does not hang on a roll the rebuild cannot
/// know, so a plan may go through it.
fn choice_is_certain(st: &sts2_core::CombatState) -> bool {
    let Some(pc) = st.pending_choice.as_ref() else {
        return false;
    };
    let p = &st.player;
    !pc.options.is_empty()
        && pc.options.iter().all(|o| {
            o.card_uid.is_some_and(|u| {
                p.hand.contains(&u)
                    || p.draw.contains(&u)
                    || p.discard.contains(&u)
                    || p.exhaust.contains(&u)
            })
        })
}

/// A plan step's name for a card outside the hand: the mod board's own name
/// for a card of that identity in its piles, else the id.
fn pile_card_label(state: &Value, ident: Ident) -> String {
    for pile in ["draw_pile", "discard_pile", "exhaust_pile"] {
        let p = get(state, pile);
        let cards = if p.is_array() { p } else { get(p, "cards") };
        for c in py::as_list(cards) {
            if mod_ident(c) == Some(ident) && truthy(get(c, "name")) {
                return py::str_of(get(c, "name"));
            }
        }
    }
    ident.0.to_python_name().to_string()
}

/// The model's greedy picks through the choice `sim` stands on (the host has
/// not observed it yet): the option indices picked, in order, or `None`
/// when the host offers something other than the choice's picks.
///
/// With `only` (the picks already taken of the choice) the picks end with
/// that choice; without, they go on through any choice the last pick opened.
fn greedy_choice(
    model: &Model,
    h: &mut Host,
    sim: &mut RunManager,
    taken: &mut Vec<crate::draw_first::Taken>,
    only: Option<usize>,
) -> Result<Option<Vec<usize>>, String> {
    let mut picked = Vec::new();
    for _ in 0..MAX_CHOICE_PICKS {
        let f = h.observe(sim, true)?;
        if f.kind != "CardSelect" {
            return Ok(None);
        }
        let i = model.eval(&f.frame)?.argmax();
        let Some(&a) = h.actions().get(i) else {
            return Ok(None);
        };
        let RunAction::CombatResolveChoice { option } = a else {
            return Ok(None);
        };
        let uid = option.and_then(|o| {
            sim.combat
                .as_ref()?
                .pending_choice
                .as_ref()?
                .options
                .get(o)?
                .card_uid
        });
        if option.is_some() && uid.is_none() {
            return Ok(None);
        }
        taken.push(crate::draw_first::Taken::Pick(uid));
        h.step(sim, i)?;
        if let Some(o) = option {
            picked.push(o);
        }
        if option.is_none()
            || !choice_open(sim)
            || only.is_some_and(|n| opened_another(sim, n + picked.len()))
        {
            return Ok(Some(picked));
        }
    }
    Ok(None)
}

/// The fight stands on an open choice.
fn choice_open(rm: &RunManager) -> bool {
    rm.combat
        .as_ref()
        .is_some_and(|c| !c.is_over && c.pending_choice.is_some())
}

/// The open choice is another than the one `picks` picks were taken of: a
/// choice still being picked through holds them ([`PendingChoice::picked`]),
/// the one its last pick opened holds none.
///
/// [`PendingChoice::picked`]: sts2_core::PendingChoice::picked
fn opened_another(rm: &RunManager, picks: usize) -> bool {
    rm.combat
        .as_ref()
        .filter(|c| !c.is_over)
        .and_then(|c| c.pending_choice.as_ref())
        .is_some_and(|p| p.picked.len() < picks)
}

/// The fight's board as the plan walk compares it (`get_state`), on an
/// open choice too: the bridge form of a fight on a choice is the choice.
fn board_view(st: &sts2_core::CombatState) -> Value {
    if st.pending_choice.is_none() {
        return sts2_core::parity::combat_state_to_bridge_state(st);
    }
    let mut c = st.clone();
    c.pending_choice = None;
    sts2_core::parity::combat_state_to_bridge_state(&c)
}

/// A select's picks at most (a hand of 10, and its confirm).
const MAX_CHOICE_PICKS: usize = 12;

/// An environment lookup: [`process_env`] live, a table in tests.
pub type Env<'a> = &'a dyn Fn(&str) -> Option<String>;

/// The process environment ([`std::env::var`]).
#[must_use]
pub fn process_env(key: &str) -> Option<String> {
    std::env::var(key).ok()
}

/// A rule's switch: `on` is `Some(true)`, `off` `Some(false)`,
/// anything else (unset too) `None`.
#[must_use]
pub fn switch(env: Env<'_>, key: &str) -> Option<bool> {
    match env(key).as_deref() {
        Some("on") => Some(true),
        Some("off") => Some(false),
        _ => None,
    }
}

/// The rules' knobs in the live (real-game) advisor: rule 2 alone, the
/// reorder with its card swaps, and the 300 ms budget.
///
/// Every other rule is opt-in: `STS2_RULES=all` turns every rule on, as
/// `run_eval --rules all` runs them (rules 1, 2 with swaps, next-turn
/// lethal and draw-first here, and veto, overblock and the fewest-actions
/// pass in [`crate::rules35::Cfg::live`] and
/// [`crate::rule_noop_select::Cfg::live`]). `STS2_RULES_LETHAL`,
/// `STS2_RULES_DRAW_FIRST`, `STS2_RULES_NEXT_LETHAL` and
/// `STS2_RULES_REORDER` (rule 2) set to `on` or `off` turn one rule on or
/// off, `STS2_RULES_SWAP=off` rule 2's card swaps.
/// `STS2_RULES=off` turns every rule off, whatever else is set.
/// `STS2_RULES_BUDGET_MS` sets the budget.
#[must_use]
pub fn live_rules_cfg() -> crate::rules::Cfg {
    live_rules_cfg_from(&process_env)
}

/// [`live_rules_cfg`] under the environment `env`.
#[must_use]
pub fn live_rules_cfg_from(env: Env<'_>) -> crate::rules::Cfg {
    live_rules_cfg_for(Seat::Fool, env)
}

/// [`live_rules_cfg_from`] for `seat`: a character played by its policy
/// alone ([`Seat::policy_only`], the Silent) starts with every rule off, rule
/// 2 too, and each is turned on as above, rule 2 by `STS2_RULES_REORDER=on`
/// (without its swaps) or `STS2_RULES_SWAP=on` (with them).
#[must_use]
pub fn live_rules_cfg_for(seat: Seat, env: Env<'_>) -> crate::rules::Cfg {
    let all = env("STS2_RULES").as_deref() == Some("all");
    let rule2 = all || !seat.policy_only();
    let mut cfg = crate::rules::Cfg {
        lethal: all,
        draw_first: all,
        reorder: rule2,
        swap: rule2,
        next_lethal: all,
        ..crate::rules::Cfg::default()
    };
    if let Some(ms) = env("STS2_RULES_BUDGET_MS").and_then(|v| v.parse::<f64>().ok()) {
        cfg.budget_ms = ms;
    }
    if let Some(on) = switch(env, "STS2_RULES_LETHAL") {
        cfg.lethal = on;
    }
    if let Some(on) = switch(env, "STS2_RULES_DRAW_FIRST") {
        cfg.draw_first = on;
    }
    if let Some(on) = switch(env, "STS2_RULES_NEXT_LETHAL") {
        cfg.next_lethal = on;
    }
    if let Some(on) = switch(env, "STS2_RULES_SWAP") {
        cfg.swap = on;
        cfg.reorder |= on;
    }
    if let Some(on) = switch(env, "STS2_RULES_REORDER") {
        cfg.reorder = on;
    }
    if env("STS2_RULES").as_deref() == Some("off") {
        cfg.lethal = false;
        cfg.draw_first = false;
        cfg.reorder = false;
        cfg.next_lethal = false;
    }
    cfg
}

/// The plan's line reached its end of turn.
fn ends_turn(steps: &[Value]) -> bool {
    steps
        .last()
        .is_some_and(|s| get(s, "action").as_str() == Some("end_turn"))
}

/// A rule's line as plan steps on the request's hand: each play names its
/// card by the card's place in the hand now (every card a rule plays is in
/// hand now), each potion its belt slot, an in-fight choice's picks one
/// `choose` step. `until_draw`: stop after the first move that draws (the
/// hand after it is unknown). `None` when a move cannot be named.
fn rule_steps(
    st: &sts2_core::CombatState,
    wire: &Value,
    state: &Value,
    moves: &[crate::replay::Taken],
    until_draw: bool,
) -> Option<(Vec<Value>, bool)> {
    use crate::replay::Taken;
    use sts2_advisor::turn_plan::step_label;
    let hand_map: Vec<Option<i64>> = py::list(get(wire, "deck"), "hand")
        .iter()
        .map(|c| get(c, "stable_idx").as_i64())
        .collect();
    let potion_map: Vec<i64> = py::list(state, "potions")
        .iter()
        .filter(|p| p.is_object() && !truthy(get(p, "empty")))
        .filter_map(|p| get(p, "slot").as_i64())
        .collect();
    let mod_card = |uid| {
        let ei = st.player.hand.iter().position(|&u| u == uid)?;
        (*hand_map.get(ei)?).map(|m| (ei, m))
    };
    let mut steps: Vec<Value> = Vec::new();
    let mut sim = st.clone();
    let mut cut = false;
    let mut i = 0;
    while i < moves.len() {
        let t = moves[i];
        let top0 = crate::replay::TopMark::of(&sim);
        let mut step = serde_json::Map::new();
        match t {
            Taken::Play { uid, target } => {
                let (_, m) = mod_card(uid)?;
                step.insert("action".into(), "play".into());
                step.insert("card_index".into(), m.into());
                if let Some(e) = target {
                    step.insert("target_index".into(), i64::from(e).into());
                }
            }
            Taken::Potion { belt, target } => {
                let j = crate::replay::belt_index(&sim, belt)?;
                let slot = *potion_map.get(usize::from(j))?;
                step.insert("action".into(), "potion".into());
                step.insert("slot".into(), slot.into());
                if let Some(e) = target {
                    step.insert("target_index".into(), i64::from(e).into());
                }
            }
            Taken::Pick(_) | Taken::PickAt(_) => return None,
        }
        let mut step = Value::Object(step);
        let label = step_label(state, &step);
        step["label"] = json!(label);
        // The potion map shifts as potions are drunk (dense slots).
        crate::replay::exec(&mut sim, t).ok()?;
        steps.push(step);
        i += 1;
        // The picks of the choice it opened: one `choose` step.
        let mut cards = Vec::new();
        let mut chose = false;
        while i < moves.len() && matches!(moves[i], Taken::Pick(_) | Taken::PickAt(_)) {
            chose = true;
            let pc = sim.pending_choice.clone()?;
            match moves[i] {
                Taken::Pick(Some(uid)) => {
                    let o = pc.options.iter().find(|o| o.card_uid == Some(uid))?;
                    let ident = option_ident(&sim, o);
                    let mut c = serde_json::Map::new();
                    let label = match mod_card(uid) {
                        Some((_, m)) => {
                            c.insert("card_index".into(), m.into());
                            py::list(state, "hand")
                                .get(usize::try_from(m).ok()?)
                                .map(|h| py::str_of(get(h, "name")))
                                .filter(|n| !n.is_empty())
                                .unwrap_or_else(|| pile_card_label(state, ident))
                        }
                        None => pile_card_label(state, ident),
                    };
                    c.insert("label".into(), label.into());
                    cards.push(Value::Object(c));
                }
                Taken::PickAt(k) => {
                    let o = pc.options.get(usize::from(k))?;
                    let ident = option_ident(&sim, o);
                    cards.push(json!({"label": pile_card_label(state, ident)}));
                }
                _ => {}
            }
            crate::replay::exec(&mut sim, moves[i]).ok()?;
            i += 1;
        }
        if chose {
            let mut c = json!({"action": "choose", "cards": cards});
            c["label"] = json!(step_label(state, &c));
            steps.push(c);
        }
        if until_draw && top0.took(&sim) > 0 && i < moves.len() {
            cut = true;
            break;
        }
        if sim.is_over {
            break;
        }
    }
    Some((steps, cut))
}

/// `first` (a plan step) becomes `best`: its option gets the crown, every
/// option keeps the model's probability.
fn crown(advice: &mut Value, first: &Value) {
    use sts2_advisor::turn_plan::same_move;
    let Some(options) = advice.get_mut("options").and_then(Value::as_array_mut) else {
        return;
    };
    let Some(at) = options.iter().position(|o| same_move(first, o)) else {
        return;
    };
    for (i, o) in options.iter_mut().enumerate() {
        o["is_best"] = json!(i == at);
    }
    let mut b = serde_json::Map::new();
    for k in ["action", "card_index", "target_index", "ally_index", "slot"] {
        if let Some(x) = first.get(k).filter(|x| !x.is_null()) {
            b.insert(k.into(), x.clone());
        }
    }
    b.insert("label".into(), get(first, "label").clone());
    advice["best"] = Value::Object(b);
}

fn add_note(advice: &mut Value, note: &str) {
    if let Some(n) = advice.get("note").and_then(Value::as_str) {
        advice["note"] = json!(format!("{n} · {note}"));
    }
}

fn labels(steps: &[Value]) -> Vec<Value> {
    steps.iter().map(|s| get(s, "label").clone()).collect()
}

/// The lethal rule's record (`advice.rules.lethal`).
fn lethal_record(r: &crate::rules::LethalRec) -> Value {
    json!({
        "found": r.found, "nodes": r.nodes, "complete": r.complete,
        "fired": r.fired, "skip": r.skip, "potions": r.potions, "rock": r.rock,
        "potion_only": r.potion_only, "margin": r.margin, "hold": r.hold.is_some(),
        "search_ms": py::round(r.search_ms, 1), "ms": py::round(r.ms, 1),
    })
}

/// The reorder rule's record (`advice.rules.reorder`).
fn reorder_record(r: &crate::rules::ReorderRec) -> Value {
    json!({
        "units": r.units, "tail": r.tail, "candidates": r.candidates,
        "distinct": r.distinct, "screened": r.screened, "checked": r.checked,
        "dominant": r.dominant, "fired": r.fired, "retargets": r.retargets,
        "stop": r.stop, "margin": r.margin, "ms": py::round(r.ms, 1),
        "swap_candidates": r.swap_candidates, "swap_screened": r.swap_screened,
        "swapped": r.swap.is_some(),
    })
}

/// The next-turn lethal rule's record (`advice.rules.next_lethal`).
fn next_lethal_record(r: &crate::rule_next_lethal::NextLethalRec) -> Value {
    json!({
        "candidates": r.candidates, "distinct": r.distinct, "enemy_hp": r.enemy_hp,
        "checked": r.checked, "fired": r.fired, "stop": r.stop, "margin": r.margin,
        "ms": py::round(r.ms, 1),
    })
}

/// The request's name of hand card `uid` (the engine's hand mapped to the
/// request's by `stable_idx`), else its engine id.
fn hand_card_label(
    st: &sts2_core::CombatState,
    wire: &Value,
    state: &Value,
    uid: sts2_core::CardUid,
) -> Value {
    let name = st
        .player
        .hand
        .iter()
        .position(|&u| u == uid)
        .and_then(|ei| py::list(get(wire, "deck"), "hand").get(ei).cloned())
        .and_then(|c| get(&c, "stable_idx").as_i64())
        .and_then(|m| usize::try_from(m).ok())
        .and_then(|m| py::list(state, "hand").get(m).cloned())
        .map(|h| py::str_of(get(&h, "name")))
        .filter(|n| !n.is_empty());
    match name {
        Some(n) => json!(n),
        None => {
            json!(sts2_core::card_by_uid(&st.cards, uid).map_or("?", |c| c.card_id.to_python_name()))
        }
    }
}

/// Rules 1 and 2 and draw-first on the model's plan ([`crate::rules`]):
/// the plan to show, and on `advice` the records, the timings, and when a
/// rule fires its `best`, `dominance` and note.
#[allow(clippy::too_many_arguments)]
fn apply_rules(
    advice: &mut Value,
    timing: &mut Value,
    model: &Model,
    host: &Host,
    rm: &RunManager,
    state: &Value,
    wire: &Value,
    out: &PlanOut,
    cfg: &crate::rules::Cfg,
) -> (Vec<Value>, Option<Vec<crate::draw_first::Taken>>) {
    let Some(st) = rm.combat.as_ref() else {
        return (out.steps.clone(), None);
    };
    let ended = ends_turn(&out.steps);
    let ctx = crate::dominance::Ctx::with_model(model, host, rm);
    let r = crate::rules::run(&ctx, &out.line, ended, cfg);
    let mut rules = serde_json::Map::new();
    if let Some(l) = &r.lethal {
        timing["lethal"] = json!(py::round(l.ms, 1));
        rules.insert("lethal".into(), lethal_record(l));
    }
    let mut plan = out.steps.clone();
    if let Some(v) = &r.draw_first {
        timing["draw_first"] = json!(py::round(v.ms, 1));
        if v.moved_by > 0 {
            plan = crate::draw_first::reorder(&out.steps, &out.line, v);
            mark_draw_first(advice, &plan, v);
        }
        advice["draw_first"] = draw_first_record(&plan, v);
    }
    if let Some(x) = &r.reorder {
        timing["reorder"] = json!(py::round(x.ms, 1));
        rules.insert("reorder".into(), reorder_record(x));
    }
    if let Some(x) = &r.next_lethal {
        timing["next_lethal"] = json!(py::round(x.ms, 1));
        rules.insert("next_lethal".into(), next_lethal_record(x));
    }
    timing["rules"] = json!(py::round(r.ms, 1));
    if let Some((rule, moves)) = r.fired() {
        let lethal = rule == "lethal";
        if let Some((mut steps, cut)) = rule_steps(st, wire, state, moves, !lethal) {
            if !lethal && !cut && ended && r.tail == 0 && r.exact {
                let mut e = json!({"action": "end_turn"});
                e["label"] = json!(sts2_advisor::turn_plan::step_label(state, &e));
                steps.push(e);
            }
            if let Some(first) = steps.first() {
                crown(advice, first);
                let mut d = json!({"rule": rule, "line": labels(&steps)});
                if lethal {
                    let l = r.lethal.as_ref().expect("fired");
                    d["margin"] = json!(l.margin);
                    d["potions"] = json!(l.potions);
                    d["rock"] = json!(l.rock);
                    add_note(advice, tr("lethal: ends the fight this turn"));
                } else if rule == "next_turn_lethal" {
                    let x = r.next_lethal.as_ref().expect("fired");
                    d["margin"] = json!(x.margin);
                    d["order"] = json!(x.order);
                    if let Some(s) = x.swap {
                        d["swap"] = json!({
                            "out": hand_card_label(st, wire, state, s.out),
                            "in": hand_card_label(st, wire, state, s.inn),
                        });
                    }
                    add_note(
                        advice,
                        tr("next-turn kill either way: block instead (proven no worse)"),
                    );
                } else {
                    let x = r.reorder.as_ref().expect("fired");
                    d["margin"] = json!(x.margin);
                    d["retargets"] = json!(x.retargets);
                    d["order"] = json!(x.order);
                    if let Some(s) = x.swap {
                        d["swap"] = json!({
                            "out": hand_card_label(st, wire, state, s.out),
                            "in": hand_card_label(st, wire, state, s.inn),
                        });
                        add_note(advice, tr("card swapped (proven no worse)"));
                    } else {
                        add_note(advice, tr("order improved (proven no worse)"));
                    }
                }
                advice["dominance"] = d;
                plan = steps;
            }
        }
    }
    if !rules.is_empty() {
        advice["rules"] = Value::Object(rules);
    }
    (plan, r.lethal.and_then(|l| l.hold))
}

/// The rules on the host's own run (`examples/run_eval`'s `--lethal` /
/// `--reorder`): the model's greedy plan from candidate `first` at `rm`,
/// and [`crate::rules::run`] on it. The host candidate of the fired
/// rule's first move (`None` when no rule fired or it maps to none).
#[must_use]
pub fn rules_pick(
    model: &Model,
    host: &Host,
    rm: &RunManager,
    first: usize,
    cfg: &crate::rules::Cfg,
) -> Option<(Option<usize>, crate::rules::RulesOut)> {
    let st = rm.combat.as_ref()?;
    let (wire, state) = engine_board(st);
    let a = host.actions().get(first).copied()?;
    let best = sts2_advisor::turn_plan::PlanWalk::new(&wire, &state)
        .to_step(&combat_form(&sts2_wire::emit::run_action_to_value(&a)))?;
    let out = plan_rollout(model, host, rm, &state, &wire, first, &best).ok()?;
    let ctx = crate::dominance::Ctx::with_model(model, host, rm);
    let r = crate::rules::run(&ctx, &out.line, ends_turn(&out.steps), cfg);
    let want = match r.fired() {
        Some((_, moves)) => moves.first().copied(),
        None => r
            .draw_first
            .as_ref()
            .filter(|v| v.moved_by == v.draw && v.moved_by > 0)
            .map(|v| out.line.units[v.draw].actions[0]),
    };
    let pick = want.and_then(|w| {
        host.actions()
            .iter()
            .position(|&a| taken_of(rm, a) == Some(w))
    });
    Some((pick, r))
}

/// Rule 1b ([`crate::rules::hold_against`]) on the host's own run: the
/// lethal rule's held line `hold` at this decision against host candidate
/// `pick`, a move a value search prefers to the model's. `Ok(margin)`
/// when the held line is proven better: the model's move stands.
///
/// # Errors
///
/// Why it is not proven (the search's move stands).
pub fn hold_pick(
    model: &Model,
    host: &Host,
    rm: &RunManager,
    hold: &[crate::draw_first::Taken],
    pick: usize,
    budget_ms: f64,
) -> Result<String, String> {
    let a = host
        .actions()
        .get(pick)
        .copied()
        .ok_or_else(|| "no such candidate".to_string())?;
    let other = match a {
        RunAction::EndTurn => None,
        _ => Some(taken_of(rm, a).ok_or_else(|| "the move is no play or potion".to_string())?),
    };
    let ctx = crate::dominance::Ctx::with_model(model, host, rm);
    let deadline = Instant::now() + std::time::Duration::from_secs_f64(budget_ms.max(0.0) / 1000.0);
    crate::rules::hold_against(&ctx, hold, other, false, deadline)
}

/// The draw-first check's record on the advice (`advice.draw_first`): the
/// draw card, how far it moved, and why it stopped there.
fn draw_first_record(plan: &[Value], v: &crate::draw_first::Verdict) -> Value {
    let card = plan
        .iter()
        .filter(|s| get(s, "action").as_str() != Some("choose"))
        .nth(v.draw - v.moved_by)
        .map_or(Value::Null, |s| get(s, "label").clone());
    json!({
        "card": card,
        "moved_by": v.moved_by,
        "stop": v.stop,
        "outcomes": v.outcomes,
        "ms": py::round(v.ms, 1),
    })
}

/// The plan's draw card moved `v.moved_by` slots earlier: `advice.reordered`,
/// the note, and when it reached the front, `best` (the option it is gets
/// the crown; every option keeps the model's probability).
fn mark_draw_first(advice: &mut Value, plan: &[Value], v: &crate::draw_first::Verdict) {
    let Some(first) = plan.first() else {
        return;
    };
    let card = draw_first_record(plan, v)["card"].clone();
    if v.moved_by == v.draw {
        crown(advice, first);
    }
    advice["reordered"] = json!({"card": card, "moved_by": v.moved_by});
    add_note(advice, tr("draw first (order proven not to matter)"));
}

/// A plan rollout: its steps, their engine trace, and the line as engine
/// moves ([`crate::draw_first::Line`], one unit per play or potion and
/// the choice it opened; empty when the steps fell back to `best` alone).
pub struct PlanOut {
    pub steps: Vec<Value>,
    pub trace: Vec<Value>,
    pub line: crate::draw_first::Line,
}

/// [`combat_plan`], and per step what it does in the engine (the fidelity
/// check follows the reference run along it): a move's combat-form action,
/// a choice's picks (`{"choose": [option keys]}`, as [`choice_key`]).
///
/// A move that opens an in-fight choice of cards the fight holds (a hand
/// or pile select) is followed by the model's picks on the host's own
/// select frames, as one `choose` step, and the line goes on when the hand
/// after the choice is still certain ([`PlanWalk::advance_choice`]). A
/// choice among generated cards (a roll the rebuild cannot know) ends the
/// plan after the move that opened it.
///
/// # Errors
///
/// The host cannot encode a position on the line, or the model fails.
pub fn plan_line(
    model: &Model,
    host: &Host,
    rm: &RunManager,
    state: &Value,
    wire: &Value,
    first: usize,
    best: &Value,
) -> Result<(Vec<Value>, Vec<Value>), String> {
    plan_rollout(model, host, rm, state, wire, first, best).map(|o| (o.steps, o.trace))
}

/// What host candidate `a` does, named by its card or belt slot, at `rm`.
pub(crate) fn taken_of(rm: &RunManager, a: RunAction) -> Option<crate::draw_first::Taken> {
    use crate::draw_first::Taken;
    let st = rm.combat.as_ref()?;
    let t8 = |t: Option<u32>| t.map(u8::try_from).transpose().ok();
    match a {
        RunAction::PlayCard { hand_idx, target } => {
            let uid = *st.player.hand.get(hand_idx)?;
            // The run loop aims an untargeted single-enemy card at the
            // first living enemy (`do_combat_play_card`).
            let target = match target {
                Some(t) => Some(u8::try_from(t).ok()?),
                None => {
                    let card = sts2_core::card_by_uid(&st.cards, uid)?;
                    if card.target_type == sts2_core::cards::TargetType::Enemy {
                        let i = st.enemy_uids.iter().position(|u| {
                            st.creatures
                                .iter()
                                .find(|c| c.id == u.0)
                                .is_some_and(|c| c.current_hp > 0)
                        })?;
                        Some(u8::try_from(i).ok()?)
                    } else {
                        None
                    }
                }
            };
            Some(Taken::Play { uid, target })
        }
        RunAction::DrinkPotion {
            potion_slot,
            target,
        } => {
            let belt = st
                .player
                .potion_slot_indices
                .get(potion_slot)
                .copied()
                .filter(|_| st.player.potion_slot_indices.len() == st.player.potions.len())
                .or_else(|| u8::try_from(potion_slot).ok())?;
            Some(Taken::Potion {
                belt,
                target: t8(target)?,
            })
        }
        _ => None,
    }
}

/// The draw pile of `rm`'s fight as it is now ([`crate::replay::TopMark`]).
fn top_mark(rm: &RunManager) -> Option<crate::replay::TopMark> {
    rm.combat.as_ref().map(crate::replay::TopMark::of)
}

/// The cards `rm`'s fight took off the draw pile's top since `mark`: drawn,
/// or auto-played with no draw.
fn drawn_since(mark: Option<&crate::replay::TopMark>, rm: &RunManager) -> u16 {
    match (mark, rm.combat.as_ref()) {
        (Some(m), Some(c)) => m.took_u16(c),
        _ => 0,
    }
}

/// [`plan_line`] with the line's engine moves ([`PlanOut`]).
///
/// # Errors
///
/// As [`plan_line`].
#[allow(clippy::too_many_lines)]
pub fn plan_rollout(
    model: &Model,
    host: &Host,
    rm: &RunManager,
    state: &Value,
    wire: &Value,
    first: usize,
    best: &Value,
) -> Result<PlanOut, String> {
    plan_rollout_forced(model, host, rm, state, wire, first, best, &[])
}

/// [`plan_rollout`] whose moves after `first` follow `forced` (a segment
/// search's line, [`crate::seg_live`]) while each is a candidate where it
/// comes, then the model's greedy moves. An in-fight choice the plan opens
/// is the model's pick, and ends the forced moves. `forced` empty is
/// [`plan_rollout`].
///
/// # Errors
///
/// The model failed.
#[allow(clippy::too_many_arguments)]
pub fn plan_rollout_forced(
    model: &Model,
    host: &Host,
    rm: &RunManager,
    state: &Value,
    wire: &Value,
    first: usize,
    best: &Value,
    forced: &[crate::segment::Move],
) -> Result<PlanOut, String> {
    use crate::draw_first::{Line, Unit};
    use sts2_advisor::turn_plan::{first_step, same_move, PlanWalk, MAX_PLAN_STEPS};
    use sts2_core::parity::combat_state_to_bridge_state;
    let empty = |steps: Vec<Value>| PlanOut {
        steps,
        trace: Vec::new(),
        line: Line::default(),
    };
    if !best.is_object() {
        return Ok(empty(Vec::new()));
    }
    let lone = first_step(best, state);
    let alone = || lone.clone().into_iter().collect::<Vec<_>>();
    let got = std::panic::catch_unwind(AssertUnwindSafe(|| -> Result<PlanOut, String> {
        let mut walk = PlanWalk::new(wire, state);
        let mut trace = Vec::new();
        let mut line = Line::default();
        let mut sim = rm.clone();
        let mut h = host.clone();
        let mut choice = first;
        let mut forced = forced.iter();
        for ply in 0..MAX_PLAN_STEPS {
            let Some(a) = h.actions().get(choice).cloned() else {
                break;
            };
            let action = combat_form(&sts2_wire::emit::run_action_to_value(&a));
            let Some(step) = walk.to_step(&action) else {
                break;
            };
            if ply == 0 && !same_move(&step, best) {
                break;
            }
            walk.push(step);
            trace.push(action.clone());
            if walk.done || a == RunAction::EndTurn {
                break;
            }
            let before = sim
                .combat
                .as_ref()
                .map_or_else(|| json!({}), combat_state_to_bridge_state);
            let taken = taken_of(&sim, a);
            let top0 = top_mark(&sim);
            let prev = sim.combat.clone();
            if h.step(&mut sim, choice).is_err() {
                walk.steps.pop();
                trace.pop();
                break;
            }
            // The unit stands for the step only while every move of it is
            // named (a unit the check could not replay is no unit).
            let mut unit = taken.map(|t| Unit {
                actions: vec![t],
                steps: 1,
                drew: drawn_since(top0.as_ref(), &sim),
            });
            let Some(after) = sim.combat.as_ref().filter(|s| !s.is_over) else {
                line.units.extend(unit);
                break;
            };
            let after_state = board_view(after);
            if after.pending_choice.is_none() {
                let walk0 = walk.clone();
                walk.advance(&action, &before, &after_state, None);
                if walk.done {
                    // A random outcome that does not matter (Punch of Joy's
                    // pick among identical Sadness): the walk goes on.
                    let sym = (&walk0, &action, &before, &after_state, state);
                    if let Some(w) =
                        crate::symmetry::continue_walk(sym, prev.as_ref(), taken, after)
                    {
                        walk = w;
                    }
                }
                line.units.extend(unit.take());
            } else if choice_is_certain(after) {
                // The move itself, as any other; then its choice.
                walk.advance(&action, &before, &after_state, None);
                if walk.done {
                    line.units.extend(unit);
                    break;
                }
                let open = after.clone();
                let pc = open.pending_choice.clone().expect("an open choice");
                let mut picks_taken = Vec::new();
                let top1 = top_mark(&sim);
                // The model picks the choice: the forced line ends here.
                forced = [].iter();
                let Some(picks) = greedy_choice(model, &mut h, &mut sim, &mut picks_taken, None)?
                else {
                    break;
                };
                let mut named = Vec::new();
                let mut keys = Vec::new();
                let mut from_hand = Vec::new();
                for &o in &picks {
                    let Some(opt) = pc.options.get(o) else {
                        break;
                    };
                    let ident = option_ident(&open, opt);
                    keys.push(json!({"choose": [ident.0.to_python_name(), ident.1]}));
                    let hand = opt
                        .card_uid
                        .and_then(|u| open.player.hand.iter().position(|&x| x == u));
                    if let Some(ei) = hand {
                        from_hand.push(ei);
                    }
                    let label = if hand.is_some() {
                        String::new()
                    } else {
                        pile_card_label(state, ident)
                    };
                    named.push((hand, label));
                }
                if keys.is_empty() && !picks.is_empty() {
                    break;
                }
                let Some(step) = walk.choice_step(&named) else {
                    break;
                };
                walk.push(step);
                trace.push(json!({"choose": keys}));
                if let Some(u) = unit.as_mut() {
                    u.actions.extend(picks_taken);
                    u.steps = 2;
                    u.drew = u.drew.saturating_add(drawn_since(top1.as_ref(), &sim));
                }
                line.units.extend(unit);
                if walk.done {
                    break;
                }
                let Some(now) = sim
                    .combat
                    .as_ref()
                    .filter(|s| !s.is_over && s.pending_choice.is_none())
                else {
                    break;
                };
                walk.advance_choice(&board_view(&open), &board_view(now), &from_hand);
            } else {
                // A roll the rebuild cannot know: the move is the last
                // certain step.
                line.units.extend(unit);
                break;
            }
            if walk.done {
                break;
            }
            let f = h.observe(&mut sim, true)?;
            if f.kind != "Combat" {
                break;
            }
            choice = match forced
                .next()
                .and_then(|m| crate::segment::host_move(&h, &sim, m))
            {
                Some(i) => i,
                None => {
                    forced = [].iter();
                    model.eval(&f.frame)?.argmax()
                }
            };
        }
        if walk.steps.is_empty() {
            return Ok(empty(alone()));
        }
        // The line names every step, or the check has nothing to go on.
        let named: usize = line.units.iter().map(|u| u.steps).sum();
        let shown = walk
            .steps
            .iter()
            .filter(|s| get(s, "action").as_str() != Some("end_turn"))
            .count();
        if named != shown || walk.steps.len() > named + 1 {
            line = Line::default();
        }
        Ok(PlanOut {
            steps: walk.steps,
            trace,
            line,
        })
    }));
    got.unwrap_or_else(|_| Err("the plan's rollout panicked".into()))
}

/// The engine option -> mod card position map of the open choice in `st`,
/// matching each option to the next unused offered card of its identity;
/// `None` unless the two sides offer the same cards. A choice among
/// generated cards (no option holds a card of the fight) takes the mod's
/// offered cards in place of the rebuild's roll.
fn match_options(st: &mut sts2_core::CombatState, want: &[Ident]) -> Option<Vec<usize>> {
    let pc = st.pending_choice.as_ref()?;
    if pc.options.len() != want.len() || !pc.picked.is_empty() {
        return None;
    }
    if pc.options.iter().all(|o| o.card_uid.is_none()) {
        let pc = st.pending_choice.as_mut()?;
        for (o, &(id, up)) in pc.options.iter_mut().zip(want) {
            o.card_id = id;
            o.upgraded = up;
        }
        return Some((0..want.len()).collect());
    }
    let mut used = vec![false; want.len()];
    let mut out = Vec::with_capacity(want.len());
    for o in &pc.options {
        let k = option_ident(st, o);
        let j = (0..want.len()).find(|&j| !used[j] && want[j] == k)?;
        used[j] = true;
        out.push(j);
    }
    Some(out)
}

/// The id a select's `source_model` and an opener share (`TOUCH_OF_INSANITY`,
/// `TouchOfInsanity`).
fn source_norm(s: &str) -> String {
    s.chars()
        .filter(char::is_ascii_alphanumeric)
        .collect::<String>()
        .to_uppercase()
}

/// The select's `source_model`, [`source_norm`]ed; `None` when the mod
/// names none. Only a string names one: the Knowledge Demon's curse screen
/// comes with `source_model: null`, which Python's `str` (`py::str_of`)
/// would read as the source `NONE` and match no move of the board.
fn select_source(state: &Value) -> Option<String> {
    let s = source_norm(get(state, "source_model").as_str()?);
    (!s.is_empty() && s != "NULL" && s != "NONE").then_some(s)
}

/// [`Opened::opener`] of a choice the enemies' turn opened.
const END_TURN_OPENER: &str = "end_turn";

/// One of the fight's enemies is the select's `source_model`
/// ([`source_norm`]ed): a monster's move on the enemies' turn opened it.
fn enemy_named(st: &sts2_core::CombatState, source: &str) -> bool {
    st.enemy_uids
        .iter()
        .filter_map(|u| st.creatures.iter().find(|c| c.id == u.0))
        .any(|c| {
            source_norm(c.monster_id.0) == source
                || c.species.is_some_and(|k| source_norm(k.python_name()) == source)
        })
}

/// A move of the last board that opened the mod's select, replayed.
struct Opened {
    host: Host,
    rm: RunManager,
    /// Engine option -> position in the request's `cards`.
    map: Vec<usize>,
    /// What opened it (`card:ID` / `potion:ID`, `hook:ID`, `end_turn`).
    opener: String,
    /// The board the opener was replayed from (the host as it observed it)
    /// and the opener as a move: what the fewest-actions check starts from
    /// ([`crate::rule_noop_select`]). `None` for a turn hook's choice.
    from: Option<(Host, RunManager, crate::draw_first::Taken)>,
}

impl AlphaDefect {
    /// An in-fight `card_select` (a hand select, a pile grid, a generated
    /// offer): the move that opened it is replayed from the fight's last
    /// board ([`RunTrack::snap_fight`]) on the host, which stands on the
    /// engine's own choice as AlphaDefect saw such choices in training; the
    /// model picks greedily through it and the picks are mapped onto the
    /// offered cards. A pick-N select asked again after a pick continues
    /// the planned set.
    fn fight_select(
        &self,
        s: &Serving<'_>,
        t: &mut RunTrack,
        state: &Value,
        fight: Option<sts2_core::CombatState>,
    ) -> Result<Value, InstinctError> {
        use sts2_advisor::advisor_mirror::{confirm_selection_answer, selected_count};
        let model = &*s.model;
        let t0 = Instant::now();
        let cards: Vec<Value> = py::list(state, "cards").to_vec();
        let floor = get(state, "floor").as_i64().unwrap_or(-1);
        let want: Option<Vec<Ident>> = cards.iter().map(mod_ident).collect();
        let told = usize::try_from(selected_count(state)).unwrap_or(0);
        let taken = match (told, &t.select_plan, &want) {
            (0, Some(plan), Some(want)) => plan.already_taken(state, want, floor),
            _ => told,
        };
        if taken > 0 {
            let Some(plan) = t.select_plan.clone().filter(|p| p.floor == floor) else {
                return Err(unavailable(tr(
                    "AlphaDefect did not plan this select's earlier picks",
                )));
            };
            let next = plan.picks.iter().skip(taken).find_map(|want| {
                cards
                    .iter()
                    .position(|c| mod_ident(c).as_ref() == Some(want))
            });
            let mut advice = match next {
                Some(j) => {
                    let labels: Vec<String> = cards.iter().map(card_label).collect();
                    let rows: Vec<Value> = cards
                        .iter()
                        .enumerate()
                        .map(|(i, c)| {
                            json!({"action": "choose", "index": c.get("index").cloned().unwrap_or(json!(i)),
                                   "label": labels[i], "is_best": i == j})
                        })
                        .collect();
                    json!({"note": trf("{head} · pick {k} of {total}", &[
                                ("head", &plan.head), ("k", &(taken + 1)), ("total", &plan.picks.len())]),
                           "options": rows,
                           "best": {"action": "choose",
                                    "index": cards[j].get("index").cloned().unwrap_or(json!(j)),
                                    "label": labels[j]}})
                }
                None => confirm_selection_answer(state),
            };
            advice = tag(s, advice, Some(plan.estimate));
            return Ok(advice);
        }
        let want = want
            .ok_or_else(|| unavailable(tr("an offered card AlphaDefect's engine does not know")))?;
        let opened = self.open_select(s.build, t, state, &want, floor, fight)?;
        let Opened {
            mut host,
            mut rm,
            map,
            opener,
            from,
        } = opened;
        // The choice's frame, as the host encodes it (the step counters move:
        // the opener was a decision of the run).
        // The block describes the game at the choice (its fight counts).
        let block = crate::overrides::Block::of(state);
        if let Some(b) = &block {
            b.apply_run(&mut rm, host.obs_state_mut());
        }
        let mut f = host.observe(&mut rm, true).map_err(unavailable)?;
        if let Some(b) = &block {
            b.apply_frame(&mut f.frame);
        }
        if f.kind != "CardSelect" {
            return Err(unavailable(trf(
                "the rebuilt run stands at {dtype}, not this screen",
                &[("dtype", &decision_type(&f.kind))],
            )));
        }
        let out = model.eval(&f.frame).map_err(unavailable)?;
        let ms_model = t0.elapsed().as_secs_f64() * 1000.0;
        let pick = pick_of(&host, &f.kind, &out, ms_model).map_err(unavailable)?;
        let actions = host.actions().to_vec();
        let keys = if self.keyed {
            actions
                .iter()
                .map(|a| choice_key(&rm, a).unwrap_or_else(|| candidate_key(&rm, a)))
                .collect()
        } else {
            Vec::new()
        };
        let read = Read {
            keys,
            frame: FrameCopy::of(&f.frame),
            out: out.clone(),
            kind: f.kind.clone(),
            next_value: None,
            ms_model,
            ms_lookahead: 0.0,
        };
        let after_first = host.clone();
        // The rest of the set: the model's greedy picks on the host.
        let first_action = actions[out.argmax()];
        let mut picks: Vec<usize> = Vec::new();
        // The picks as moves, when the model's set is whole.
        let mut taken: Option<Vec<crate::draw_first::Taken>> = None;
        if let RunAction::CombatResolveChoice { option: Some(o) } = first_action {
            picks.push(o);
            let uid = rm
                .combat
                .as_ref()
                .and_then(|c| c.pending_choice.as_ref()?.options.get(o)?.card_uid);
            let mut moves = vec![crate::draw_first::Taken::Pick(uid)];
            let mut h = host.clone();
            let mut sim = rm.clone();
            let stepped = h.step(&mut sim, out.argmax()).is_ok();
            if stepped && opened_another(&sim, 1) {
                // The pick closed this select and opened the next one (a
                // discarded Sly card's own): that one is asked by itself.
            } else if stepped && choice_open(&sim) {
                if let Ok(Some(more)) =
                    greedy_choice(model, &mut h, &mut sim, &mut moves, Some(picks.len()))
                {
                    picks.extend(more);
                    taken = Some(moves);
                }
            } else {
                taken = Some(moves);
            }
            if uid.is_none() {
                taken = None;
            }
        }
        // Fewest actions: the smallest part of the set (none first) whose
        // turn is equal to the model's, from the board the opener was
        // replayed from.
        let mut noop = None;
        if let (Some(moves), Some((h0, rm0, opener_move))) = (&taken, &from) {
            if let Some(cfg) = crate::rule_noop_select::Cfg::live() {
                let ctx = crate::dominance::Ctx::with_model(model, h0, rm0);
                let mut unit = vec![*opener_move];
                unit.extend(moves.iter().copied());
                noop = Some(crate::rule_noop_select::check(&ctx, &[], &unit, &cfg));
            }
        }
        let uid_of = |o: usize| {
            rm.combat
                .as_ref()
                .and_then(|c| c.pending_choice.as_ref()?.options.get(o)?.card_uid)
        };
        if let Some(keep) = noop.as_ref().and_then(|n| n.keep.as_ref()) {
            picks.retain(|&o| uid_of(o).is_some_and(|u| keep.contains(&u)));
        }
        // The run's host and latches stand on the choice, as after a frame
        // the run encoded.
        t.host = after_first;
        t.observed = true;
        let picked: Vec<usize> = picks.iter().filter_map(|&o| map.get(o).copied()).collect();
        let probs = &pick.probs;
        let labels: Vec<String> = cards.iter().map(card_label).collect();
        let value = f64::from(out.value);
        let mut rows: Vec<Value> = Vec::new();
        for (j, c) in cards.iter().enumerate() {
            let cands: Vec<usize> = actions
                .iter()
                .enumerate()
                .filter(|(_, a)| {
                    matches!(a, RunAction::CombatResolveChoice { option: Some(o) } if map.get(*o) == Some(&j))
                })
                .map(|(i, _)| i)
                .collect();
            let p: f64 = cands.iter().map(|&i| probs[i]).sum();
            let mut row = json!({"action": "choose",
                                 "index": c.get("index").cloned().unwrap_or(json!(j)),
                                 "label": labels[j], "is_best": picked.contains(&j),
                                 "prob": py::round(p, 4), "visit_share": py::round(p, 4)});
            if let Some(fh) = cands.first().and_then(|&i| out.fh.get(i)) {
                row["dv"] = r4(f64::from(fh[0]));
                row["ev"] = r4(value + f64::from(fh[0]));
            }
            rows.push(row);
        }
        if let Some(i) = actions
            .iter()
            .position(|a| *a == RunAction::CombatResolveChoice { option: None })
        {
            let p = probs[i];
            rows.push(json!({"action": "skip", "label": tr("select none"),
                             "is_best": picked.is_empty(),
                             "prob": py::round(p, 4), "visit_share": py::round(p, 4)}));
        }
        rows.sort_by(|a, b| {
            let p = |r: &Value| r["prob"].as_f64().unwrap_or(0.0);
            p(b).total_cmp(&p(a))
        });
        let best = match picked.first() {
            Some(&j) => json!({"action": "choose",
                               "index": cards[j].get("index").cloned().unwrap_or(json!(j)),
                               "label": labels[j]}),
            None => json!({"action": "skip", "label": tr("select none")}),
        };
        let top = picked
            .first()
            .and_then(|&j| rows.iter().find(|r| r["label"] == json!(labels[j])))
            .and_then(|r| r["prob"].as_f64())
            .unwrap_or_else(|| probs.get(out.argmax()).copied().unwrap_or(0.0));
        let head = format!("{} · {}", s.note_tag, tr("in-fight select"));
        let mut timing_noop = None;
        let mut noop_fired = None;
        let mut note = format!(
            "{head} · {:.0}% · {:.0} ms",
            100.0 * top,
            t0.elapsed().as_secs_f64() * 1000.0
        );
        if picked.len() > 1 {
            let set: Vec<&str> = picked.iter().map(|&j| labels[j].as_str()).collect();
            note.push_str(" · ");
            note.push_str(&trf("picks {cards}", &[("cards", &set.join(" + "))]));
        }
        if let Some(n) = &noop {
            let name = |u: sts2_core::CardUid| {
                (0..map.len())
                    .find(|&o| uid_of(o) == Some(u))
                    .and_then(|o| map.get(o))
                    .map_or_else(String::new, |&j| labels[j].clone())
            };
            let rec = crate::rule_noop_select::record(n, &name);
            timing_noop = Some((rec, n.ms));
            if let Some(keep) = &n.keep {
                let kept: Vec<String> = keep.iter().map(|&u| name(u)).collect();
                let dropped: Vec<String> = n.dropped().iter().map(|&u| name(u)).collect();
                let (d, tail) = crate::rule_noop_select::fired(n, &kept, &dropped);
                noop_fired = Some(d);
                note.push_str(" · ");
                note.push_str(&tail);
            }
        }
        let mut advice = json!({"note": note, "options": rows, "best": best,
                                "opened_by": opener});
        let est = estimate(&read, state, true, s.calib.as_deref());
        t.estimate = Some(est.clone());
        advice = tag(s, advice, Some(est.clone()));
        advice["timing_ms"] = json!({"model": py::round(ms_model, 1)});
        if let Some((rec, ms)) = timing_noop {
            advice["timing_ms"]["noop_select"] = json!(py::round(ms, 1));
            advice["rules"] = json!({"noop_select": rec});
        }
        if let Some(d) = noop_fired {
            advice["dominance"] = d;
        }
        t.select_plan = Some(SelectPlan {
            floor,
            source: select_source(state),
            round: get(get(state, "combat"), "round").as_i64(),
            offered: want.clone(),
            picks: picked.iter().map(|&j| want[j]).collect(),
            head,
            estimate: est,
        });
        *lock(&self.last) = Some((pick, read));
        Ok(advice)
    }

    /// The choice of the select offering `want`, open on the engine: a
    /// hook's rebuilt ([`Self::inject_select`]), any other replayed from the
    /// fight's last board ([`Self::replay_select`]), by the select's source
    /// ([`select_source`]). A choice no replay stands on is rebuilt on the
    /// select's own board ([`Self::rebuild_select`]): the opener drew first,
    /// and the replay drew other cards than the game; another select's pick
    /// opened it (a discarded Sly card's own); no board of the fight was read
    /// before it.
    fn open_select(
        &self,
        build: GameVersion,
        t: &mut RunTrack,
        state: &Value,
        want: &[Ident],
        floor: i64,
        fight: Option<sts2_core::CombatState>,
    ) -> Result<Opened, InstinctError> {
        let source = select_source(state);
        match source.as_deref().and_then(hook_choice) {
            // A hook opened it: no move to replay; the fight as the select
            // shows it, on the hook's choice.
            Some(hook) => Self::inject_select(build, t, state, want, &hook, fight),
            None => Self::replay_select(t, state, want, source.as_deref(), floor).or_else(|why| {
                Self::rebuild_select(build, t, state, want, fight).map_err(|e| match e {
                    // The replay's reason, when the rebuild has none to add.
                    None => why,
                    Some(e) => e,
                })
            }),
        }
    }

    /// The select replayed from the fight's last board ([`Self::replay_opener`]).
    fn replay_select(
        t: &RunTrack,
        state: &Value,
        want: &[Ident],
        source: Option<&str>,
        floor: i64,
    ) -> Result<Opened, InstinctError> {
        let Some(snap) = t.fight.as_ref().filter(|s| s.floor == floor) else {
            return Err(unavailable(tr(
                "AlphaDefect has no board of this fight to replay the choice from",
            )));
        };
        let embedded = get(state, "combat");
        if let (Some(a), Some(b)) = (
            get(embedded, "round").as_i64(),
            get(&snap.board, "round").as_i64(),
        ) {
            if a != b {
                return Err(unavailable(tr(
                    "the choice opened on another turn than the fight's last board",
                )));
            }
        }
        // The board's index of the opener's target, as the fight's slot.
        let roster = snap
            .rm
            .combat
            .as_ref()
            .and_then(|c| Roster::of(c, py::list(&snap.board, "enemies")));
        let source_target = get(state, "source_target_index").as_u64().map(|j| {
            roster
                .as_ref()
                .zip(usize::try_from(j).ok())
                .and_then(|(r, j)| r.slot(j))
                .and_then(|i| u64::try_from(i).ok())
                .unwrap_or(j)
        });
        Self::replay_opener(snap, want, source, source_target, embedded)
    }

    /// A select a hook opened (Toasty Mittens', Tyranny's exhaust, Tools of
    /// the Trade's discard, Gambling Chip's mulligan, Entropy's transform,
    /// Choices Paradox' and Toolbox' generated cards, Stratagem's and
    /// Foregone Conclusion's draw-pile picks): the select's own fight
    /// ([`Self::select_fight`]) with the hook's choice open over the offered
    /// cards.
    fn inject_select(
        build: GameVersion,
        t: &RunTrack,
        state: &Value,
        want: &[Ident],
        hook: &HookChoice,
        fight: Option<sts2_core::CombatState>,
    ) -> Result<Opened, InstinctError> {
        let mut rm = Self::select_fight(build, t, state, fight)?;
        let Some(map) = rm
            .combat
            .as_mut()
            .and_then(|c| open_choice(c, state, want, &hook.template(), hook.pile))
        else {
            return Err(unavailable(match hook.pile {
                Some(sts2_core::cards::PileKind::Draw) => {
                    tr("the offered cards are not in the fight's draw pile")
                }
                _ => tr("the offered cards are not in the fight's hand"),
            }));
        };
        Ok(Opened {
            host: t.host.clone(),
            rm,
            map,
            opener: format!("hook:{:?}", hook.kind),
            from: None,
        })
    }

    /// The run on the fight as the select's embedded board shows it (or
    /// `fight`, the fidelity check's engine state), rebuilt as a fight
    /// request is, with no choice open.
    fn select_fight(
        build: GameVersion,
        t: &RunTrack,
        state: &Value,
        fight: Option<sts2_core::CombatState>,
    ) -> Result<RunManager, InstinctError> {
        use sts2_advisor::instinct_combat::{combat_fight_remapped, enter_live_combat, room_kind};
        let mut board = get(state, "combat").clone();
        if let Some(b) = board.as_object_mut() {
            for k in ["run_state", "seed", "act", "floor", "game_version"] {
                if let Some(v) = state.get(k) {
                    b.entry(k).or_insert_with(|| v.clone());
                }
            }
        }
        let mut rm = graft_on(build, state)?;
        configure(&mut rm);
        let mut fight = match fight {
            Some(f) => f,
            None => {
                let cfg = RecommendConfig::default();
                combat_fight_remapped(&board, &cfg, None)
                    .map_err(|e| unavailable(e.to_string()))?
                    .0
            }
        };
        restore_pets(&mut fight, &board);
        crate::turn_history::seed(&mut fight, state);
        let floor = get(state, "floor").as_i64().unwrap_or(-1);
        if let Some(last) = t.fight.as_ref().filter(|s| s.floor == floor) {
            if let Some(before) = last.rm.combat.as_ref() {
                carry_fired(&mut fight, before);
            }
        }
        fight.pending_choice = None;
        let room = room_kind(&board);
        enter_live_combat(&mut rm, fight, &board, room);
        t.history(state).apply(&mut rm);
        Ok(rm)
    }

    /// The select on its own board: its fight rebuilt
    /// ([`Self::select_fight`]) with the choice its source opens, over the
    /// offered cards. Which choice that is the engine says: the source is
    /// used on a copy of the fight, and the choice it parks on is put on the
    /// rebuilt one ([`probe_source`]). A select that names no source is the
    /// card's on top of the play pile, else the one held hook's that offers
    /// so many cards.
    ///
    /// `Err(None)`: nothing the request names opens a choice here.
    fn rebuild_select(
        build: GameVersion,
        t: &RunTrack,
        state: &Value,
        want: &[Ident],
        fight: Option<sts2_core::CombatState>,
    ) -> Result<Opened, Option<InstinctError>> {
        if fight.is_none() && !get(get(state, "combat"), "player").is_object() {
            return Err(None);
        }
        let mut rm = Self::select_fight(build, t, state, fight).map_err(Some)?;
        let c = rm.combat.as_mut().ok_or(None)?;
        let named = get(state, "source_model")
            .as_str()
            .filter(|_| select_source(state).is_some());
        let source = match named {
            Some(raw) => SelectSource::named(raw, get(state, "source_kind").as_str()),
            None => c
                .player
                .play
                .last()
                .and_then(|&u| sts2_core::card_by_uid(&c.cards, u))
                .map(|k| SelectSource::Card(k.card_id)),
        };
        let (opener, map) = match source {
            Some(source) => {
                let upgraded = get(state, "source_upgraded").as_bool().unwrap_or(false);
                let probed = std::panic::catch_unwind(AssertUnwindSafe(|| {
                    probe_source(c, source, upgraded)
                }))
                .ok()
                .flatten()
                .ok_or(None)?;
                c.pending_potion_hook_resume = probed.potion;
                let pile = probed.choice.options.first().and_then(|o| o.source_pile);
                let generated = probed.choice.options.iter().all(|o| o.card_uid.is_none());
                let map = open_choice(
                    c,
                    state,
                    want,
                    &probed.choice,
                    if generated { None } else { pile },
                )
                .ok_or(None)?;
                (source.opener(), map)
            }
            None if named.is_none() => {
                // Combat start: no card is in play and no source is named.
                let mut held = held_hooks(c)
                    .into_iter()
                    .filter(|h| h.offers.is_some_and(|n| n == want.len()));
                let (Some(hook), None) = (held.next(), held.next()) else {
                    return Err(None);
                };
                let map = open_choice(c, state, want, &hook.template(), hook.pile).ok_or(None)?;
                (format!("hook:{:?}", hook.kind), map)
            }
            None => return Err(None),
        };
        Ok(Opened {
            host: t.host.clone(),
            rm,
            map,
            opener,
            from: None,
        })
    }

    /// An in-fight `card_select` with the fight given as an engine state
    /// (the fidelity check): `fight` stands in for the select's embedded
    /// board where the select is a turn hook's, rebuilt rather than replayed.
    ///
    /// # Errors
    ///
    /// As [`ExternalBrain::advise`].
    pub fn advise_fight_select(
        &self,
        state: &Value,
        fight: Option<sts2_core::CombatState>,
        log: &mut Vec<(&'static str, String)>,
    ) -> Result<Value, InstinctError> {
        let s = self.serving(state, log).map_err(unavailable)?;
        let _tables = sts2_e2e::build::Scope::enter(s.build);
        let mut guard = lock(&self.run);
        let t = Self::track_for(&mut guard, state);
        t.note_request(state, "card_select");
        t.arm(&s.model);
        let out = self.fight_select(&s, t, state, fight);
        t.last_screen = Some("card_select".into());
        out
    }

    /// The move of `snap`'s board that opens the select offering `want`:
    /// each play and potion the host offers there (those `source` names,
    /// at `target`, when the mod names them), and its end of turn (a
    /// monster's move on the enemies' turn: no source, or the monster's),
    /// replayed on a copy; the one
    /// whose engine choice offers the same cards. Several different moves
    /// that open the same choice are a guess, not an answer.
    fn replay_opener(
        snap: &FightSnap,
        want: &[Ident],
        source: Option<&str>,
        target: Option<u64>,
        embedded: &Value,
    ) -> Result<Opened, InstinctError> {
        // The living enemies' HP the select's own board shows: which target
        // the opener hit, when the mod names none (the fewest-actions check
        // plays the turn on from it).
        let shown_hp: Option<Vec<i64>> =
            embedded.get("enemies").and_then(Value::as_array).map(|es| {
                let mut v: Vec<i64> = es
                    .iter()
                    .filter_map(|e| get(e, "hp").as_i64())
                    .filter(|&h| h > 0)
                    .collect();
                v.sort_unstable();
                v
            });
        let hp_of = |rm: &RunManager| -> Option<Vec<i64>> {
            let c = rm.combat.as_ref()?;
            let mut v: Vec<i64> = c
                .enemy_uids
                .iter()
                .filter_map(|u| c.creatures.iter().find(|x| x.id == u.0))
                .map(|x| i64::from(x.current_hp))
                .filter(|&h| h > 0)
                .collect();
            v.sort_unstable();
            Some(v)
        };
        let Some(st) = snap.rm.combat.as_ref() else {
            return Err(unavailable(tr(
                "AlphaDefect has no board of this fight to replay the choice from",
            )));
        };
        let mut found: Vec<Opened> = Vec::new();
        // The mod's target first (its index may frame the roster otherwise
        // than the engine's): the first replay of an opener stands for it.
        let aimed_at = |a: &RunAction| match *a {
            RunAction::PlayCard {
                target: Some(t), ..
            }
            | RunAction::DrinkPotion {
                target: Some(t), ..
            } => Some(u64::from(t)),
            _ => None,
        };
        let mut order: Vec<usize> = (0..snap.host.actions().len()).collect();
        order.sort_by_key(|&i| target.is_some() && aimed_at(&snap.host.actions()[i]) != target);
        for i in order {
            let a = &snap.host.actions()[i];
            let opener = match *a {
                RunAction::PlayCard { hand_idx, .. } => {
                    let Some(c) = st
                        .player
                        .hand
                        .get(hand_idx)
                        .and_then(|&u| sts2_core::card_by_uid(&st.cards, u))
                    else {
                        continue;
                    };
                    format!("card:{}", c.card_id.to_python_name())
                }
                RunAction::DrinkPotion { potion_slot, .. } => {
                    let Some(k) = st.player.potions.get(potion_slot) else {
                        continue;
                    };
                    format!("potion:{}", k.python_name())
                }
                // The enemies' turn after it: a monster's move opens the
                // choice there (the Knowledge Demon's Curse of Knowledge,
                // a choose-a-card screen the mod sends with no source).
                RunAction::EndTurn => END_TURN_OPENER.to_string(),
                _ => continue,
            };
            let id = opener.split(':').nth(1).unwrap_or("");
            let named = match source {
                None => true,
                Some(s) if *a == RunAction::EndTurn => enemy_named(st, s),
                Some(s) => source_norm(id) == s,
            };
            if !named {
                continue;
            }
            let mut host = snap.host.clone();
            let mut rm = snap.rm.clone();
            let stepped = std::panic::catch_unwind(AssertUnwindSafe(|| host.step(&mut rm, i)));
            if !matches!(stepped, Ok(Ok(()))) {
                continue;
            }
            let Some(map) = rm
                .combat
                .as_mut()
                .filter(|c| !c.is_over)
                .and_then(|c| match_options(c, want))
            else {
                continue;
            };
            // The fewest-actions check plays a turn's moves; the enemies'
            // turn is none of them.
            let from = (*a != RunAction::EndTurn)
                .then(|| taken_of(&snap.rm, *a))
                .flatten()
                .map(|t| (snap.host.clone(), snap.rm.clone(), t));
            if let Some(at) = found.iter().position(|f| f.opener == opener) {
                // Another target of the same opener: it stands in when only
                // it leaves the enemies as the select shows them.
                let fits = |r: &RunManager| shown_hp.is_some() && hp_of(r) == shown_hp;
                if !fits(&found[at].rm) && fits(&rm) {
                    found[at] = Opened {
                        host,
                        rm,
                        map,
                        opener,
                        from,
                    };
                }
                continue;
            }
            found.push(Opened {
                host,
                rm,
                map,
                opener,
                from,
            });
        }
        match found.len() {
            0 => Err(unavailable(tr(
                "no move of the fight's last board opens this choice",
            ))),
            1 => Ok(found.pop().expect("one")),
            _ => Err(unavailable(tr(
                "several moves of the fight's last board open this choice",
            ))),
        }
    }
}

/// The once-a-fight relics `before` (the same fight, earlier) had fired,
/// fired on `fight` too: the board shows no sign of it (Permafrost,
/// Centennial Puzzle, Vambrace), and a fired one stays so until the fight is
/// over. The engine keeps it in the counter's first bit.
fn carry_fired(fight: &mut sts2_core::CombatState, before: &sts2_core::CombatState) {
    let fired = |r: &sts2_core::Relic, round: i32| {
        let key = format!("RELIC.{}", r.kind.python_name());
        fool_alphadefect_adapter::obs::relics::status(&key, r.counter, round, true).2
    };
    let round = i32::from(before.turn_number());
    for i in 0..fight.relics.len() {
        let r = fight.relics[i];
        let was = before.relics.iter().find(|b| b.kind == r.kind);
        if !fired(&r, round) && was.is_some_and(|b| fired(b, round)) {
            fight.relics[i].counter |= 1;
        }
    }
}

/// A choice a hook opens, not a move of the player.
struct HookChoice {
    kind: sts2_core::ChoiceKind,
    origin: sts2_core::ChoiceOrigin,
    /// The pile the offered cards are in; `None`: generated ones.
    pile: Option<sts2_core::cards::PileKind>,
    /// How many cards a generated offer holds.
    offers: Option<usize>,
}

impl HookChoice {
    /// The choice with nothing offered yet ([`open_choice`]).
    fn template(&self) -> sts2_core::PendingChoice {
        sts2_core::PendingChoice {
            kind: self.kind,
            origin: self.origin,
            options: Vec::new(),
            min_select: 1,
            max_select: 1,
            can_skip: false,
            post_effect: None,
            picked: smallvec::SmallVec::new(),
        }
    }
}

/// The choice a hook opens, by the select's `source_model`
/// ([`source_norm`]ed): the selects the engine's turn-start and shuffle
/// hooks park (`card_select::TURN_START_*_SOURCES`), with the origin the
/// engine's own hook states for it (the C# command and prompt of that hook).
fn hook_choice(source: &str) -> Option<HookChoice> {
    use sts2_core::cards::PileKind;
    use sts2_core::{
        ChoiceKind as K, ChoiceOrigin as O, PowerKind, PromptKey, RelicKind, SelectMode,
    };
    let hook = |kind, origin, pile, offers| HookChoice {
        kind,
        origin,
        pile,
        offers,
    };
    let hand = |kind, origin| hook(kind, origin, Some(PileKind::Hand), None);
    let draw = |kind, origin| hook(kind, origin, Some(PileKind::Draw), None);
    Some(match source {
        "TOASTYMITTENS" => hand(
            K::ExhaustFromHand,
            O::relic(
                RelicKind::ToastyMittens,
                SelectMode::FromHand,
                PromptKey::ToExhaust,
            ),
        ),
        "TYRANNY" | "TYRANNYPOWER" => hand(
            K::ExhaustFromHand,
            O::power(
                PowerKind::Tyranny,
                SelectMode::FromHand,
                PromptKey::ToExhaust,
            ),
        ),
        "TOOLSOFTHETRADE" | "TOOLSOFTHETRADEPOWER" => hand(
            K::DiscardFromHand,
            O::power(
                PowerKind::ToolsOfTheTrade,
                SelectMode::FromHandForDiscard,
                PromptKey::ToDiscard,
            ),
        ),
        "GAMBLINGCHIP" => hand(
            K::DiscardFromHandAndDraw,
            O::relic(
                RelicKind::GamblingChip,
                SelectMode::FromHandForDiscard,
                PromptKey::Own,
            ),
        ),
        "ENTROPY" | "ENTROPYPOWER" => hand(
            K::EntropyTransformInHand,
            O::power(
                PowerKind::Entropy,
                SelectMode::FromHand,
                PromptKey::ToTransform,
            ),
        ),
        "STRATAGEM" | "STRATAGEMPOWER" => draw(
            K::AddFromDrawToHand,
            O::power(
                PowerKind::Stratagem,
                SelectMode::FromCombatPile,
                PromptKey::Own,
            ),
        ),
        "FOREGONECONCLUSION" | "FOREGONECONCLUSIONPOWER" => draw(
            K::ForegoneConclusionFromDraw,
            O::power(
                PowerKind::ForegoneConclusion,
                SelectMode::FromCombatPile,
                PromptKey::Own,
            ),
        ),
        "CHOICESPARADOX" => hook(
            K::AddGeneratedRetainedToHand,
            O::relic(
                RelicKind::ChoicesParadox,
                SelectMode::FromSimpleGrid,
                PromptKey::Own,
            ),
            None,
            Some(5),
        ),
        "TOOLBOX" => hook(K::AddGeneratedToHand, O::CHOOSE_A_CARD, None, Some(3)),
        _ => return None,
    })
}

/// The combat-start hooks with a generated offer the player holds: what
/// opened a select that names no source before any card was played.
fn held_hooks(c: &sts2_core::CombatState) -> Vec<HookChoice> {
    use sts2_core::RelicKind as R;
    [
        (R::ChoicesParadox, "CHOICESPARADOX"),
        (R::Toolbox, "TOOLBOX"),
    ]
    .into_iter()
    .filter(|(r, _)| c.relics.owns(*r))
    .filter_map(|(_, name)| hook_choice(name))
    .collect()
}

/// What the player used to open a select.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SelectSource {
    Card(sts2_core::cards::CardId),
    Potion(sts2_core::potions::PotionKind),
}

impl SelectSource {
    /// The card or potion `raw` (the request's `source_model`) names, of the
    /// kind the mod states, if it does.
    fn named(raw: &str, kind: Option<&str>) -> Option<Self> {
        let raw = raw.rsplit('.').next().unwrap_or(raw);
        let card = || sts2_content::names::card_id_from_str(raw).map(Self::Card);
        let potion = || sts2_content::names::potion_kind_from_str(raw).map(Self::Potion);
        match kind {
            Some("card") => card(),
            Some("potion") => potion(),
            None => card().or_else(potion),
            Some(_) => None,
        }
    }

    /// [`Opened::opener`].
    fn opener(self) -> String {
        match self {
            Self::Card(id) => format!("card:{}", id.to_python_name()),
            Self::Potion(k) => format!("potion:{}", k.python_name()),
        }
    }
}

/// The choice a source opened on a copy of the fight ([`probe_source`]).
struct Probed {
    choice: sts2_core::PendingChoice,
    potion: Option<sts2_core::PendingPotionHookResume>,
}

/// The choice `source` opens on the fight `c`, read off a copy of it that
/// uses it. A card is auto-played off the play pile (no cost, no play limit:
/// both were met when the game played it); `c` gets the copy put there if
/// its board shows none. A potion is drunk off the belt.
fn probe_source(
    c: &mut sts2_core::CombatState,
    source: SelectSource,
    upgraded: bool,
) -> Option<Probed> {
    // The copy's creatures outlast the probe: its damage was dealt by the
    // game already, and lands on a target of its own here.
    let copy = |c: &sts2_core::CombatState| {
        let mut sim = c.clone();
        for x in sim.creatures.iter_mut().filter(|x| x.current_hp > 0) {
            x.max_hp = x.max_hp.max(9999);
            x.current_hp = x.max_hp;
        }
        sim
    };
    let mut sim;
    match source {
        SelectSource::Card(id) => {
            let in_play =
                |c: &sts2_core::CombatState| {
                    c.player.play.iter().rev().copied().find(|&u| {
                        sts2_core::card_by_uid(&c.cards, u).is_some_and(|k| k.card_id == id)
                    })
                };
            let uid = match in_play(c) {
                Some(u) => u,
                None => {
                    let mut card = sts2_core::build_card_for_version(id, upgraded, c.game_version)?;
                    let n = u32::try_from(c.cards.len()).ok()?.checked_add(1)?;
                    let uid = sts2_core::CardUid::new(n)?;
                    card.uid = uid;
                    c.cards.push(card);
                    c.player.play.push(uid);
                    uid
                }
            };
            sim = copy(c);
            sts2_core::combat_loop::auto_play_card_on_play(&mut sim, uid, None);
        }
        SelectSource::Potion(kind) => {
            sim = copy(c);
            sim.player.potions.clear();
            sim.player.potion_slot_indices.clear();
            sim.player.potions.push(kind);
            sim.player.potion_slot_indices.push(0);
            let target = c
                .enemy_uids
                .iter()
                .position(|u| c.creatures.iter().any(|x| x.id == u.0 && x.current_hp > 0))
                .and_then(|i| u8::try_from(i).ok());
            for target in [target, None] {
                sts2_core::apply(
                    &mut sim,
                    sts2_core::Action::DrinkPotion {
                        potion_slot: 0,
                        target,
                    },
                );
                if sim.pending_choice.is_some() {
                    break;
                }
            }
        }
    }
    if sim.is_over {
        return None;
    }
    Some(Probed {
        choice: sim.pending_choice?,
        potion: sim.pending_potion_hook_resume,
    })
}

/// Open the choice `like` on the fight `c` over the offered cards `want`:
/// the cards of `pile` (in hand order for the hand, as the engine offers
/// it, as the request lists them for the others), or generated ones
/// (`None`), with the request's pick counts. The engine option -> offered
/// card map; `None`, and no choice, when the pile does not hold them.
fn open_choice(
    c: &mut sts2_core::CombatState,
    state: &Value,
    want: &[Ident],
    like: &sts2_core::PendingChoice,
    pile: Option<sts2_core::cards::PileKind>,
) -> Option<Vec<usize>> {
    use sts2_core::cards::PileKind;
    let options: Vec<sts2_core::ChoiceOption> = match pile {
        None => want
            .iter()
            .map(|&(card_id, upgraded)| sts2_core::ChoiceOption {
                card_id,
                upgraded,
                card_uid: None,
                source_pile: None,
            })
            .collect(),
        Some(pile) => {
            let mut used = vec![false; want.len()];
            let mut found = Vec::with_capacity(want.len());
            for u in sts2_core::cards::pile_iter(&c.player, pile) {
                let Some(k) = sts2_core::card_by_uid(&c.cards, u) else {
                    continue;
                };
                let k = (k.card_id, k.upgraded || k.extra_upgrades > 0);
                if let Some(j) = (0..want.len()).find(|&j| !used[j] && want[j] == k) {
                    used[j] = true;
                    found.push((
                        j,
                        sts2_core::ChoiceOption {
                            card_id: k.0,
                            upgraded: k.1,
                            card_uid: Some(u),
                            source_pile: Some(pile),
                        },
                    ));
                }
            }
            if used.iter().any(|u| !u) {
                return None;
            }
            if pile != PileKind::Hand {
                found.sort_by_key(|(j, _)| *j);
            }
            found.into_iter().map(|(_, o)| o).collect()
        }
    };
    let n = options.len();
    let count = |k: &str, d: u8| {
        get(state, k)
            .as_u64()
            .map_or(usize::from(d), |v| usize::try_from(v).unwrap_or(n))
            .min(n)
    };
    let max_select = count("max_select", like.max_select).max(1);
    let min_select = count("min_select", like.min_select).min(max_select);
    c.pending_choice = Some(sts2_core::PendingChoice {
        options,
        min_select: u8::try_from(min_select).unwrap_or(u8::MAX),
        max_select: u8::try_from(max_select).unwrap_or(u8::MAX),
        can_skip: min_select == 0 || like.can_skip,
        picked: smallvec::SmallVec::new(),
        ..like.clone()
    });
    let map = match_options(c, want);
    if map.is_none() {
        c.pending_choice = None;
    }
    map
}

/// A select card's label: its name, else its id.
fn card_label(c: &Value) -> String {
    for k in ["name", "id"] {
        if truthy(get(c, k)) {
            return py::str_of(get(c, k));
        }
    }
    "?".into()
}

impl AlphaDefect {
    /// A request that carries the kit's frame (protocol v6), of any
    /// decision kind: answered from the frame ([`crate::live`]), track B on
    /// a fight turn, the annotation lane out of a fight; the old way, with
    /// the reason on `advice.contract`, when the lane is off or refuses it.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn frame_v6(
        &self,
        s: &Serving<'_>,
        t: &mut RunTrack,
        state: &Value,
        advice_for: &str,
        frame: Result<crate::live::wire::FrameReq, crate::live::wire::WireError>,
        ctx: Context<'_>,
        log: &mut Vec<(&'static str, String)>,
    ) -> Result<Value, InstinctError> {
        use crate::live::contract::{self, Violation, KIND_COMBAT};
        use crate::live::{annotate, reply};
        let refused = |advice: Result<Value, InstinctError>, contract: Value| {
            advice.map(|mut a| {
                a["contract"] = contract;
                a
            })
        };
        let model = &*s.model;
        let note_tag = format!("AlphaDefect {}", s.entry.file.version);
        let lane = match s.entry.lane() {
            Ok(lane) => lane,
            Err(why) => {
                log.push(("warning", format!("alphadefect: frame lane off: {why}")));
                let why = json!({"ok": false, "lane": "off", "why": why});
                return refused(self.dispatch(s, t, state, advice_for, ctx), why);
            }
        };
        let req = match frame {
            Ok(req) => req,
            Err(e) => {
                let vs = [Violation::new("C-IN-2", e.to_string())];
                log.push(("warning", format!("alphadefect: frame refused: {e}")));
                return refused(self.dispatch(s, t, state, advice_for, ctx), crate::live::refused(&vs));
            }
        };
        let mut adm = match lane.admit(&req) {
            Ok(adm) => adm,
            Err(vs) => {
                let why: Vec<String> = vs.iter().map(|v| format!("{} {}", v.id, v.why)).collect();
                log.push(("warning", format!("alphadefect: frame refused: {}", why.join("; "))));
                return refused(self.dispatch(s, t, state, advice_for, ctx), crate::live::refused(&vs));
            }
        };
        if let Some(v) = contract::surface_note(advice_for, req.kind) {
            log.push(("warning", format!("alphadefect: {}", v.why)));
            adm.notes.push(v);
        }
        let fight_turn = req.kind == KIND_COMBAT;
        let kit = (!fight_turn).then(|| crate::live::frame_codec::copy(&adm.frame));
        let Context { names, cfg, mirror, session, sims } = ctx;
        let answered = if fight_turn {
            let mut runner = LaneTrackB { brain: self, s, t: &mut *t, names, cfg };
            lane.answer_checked(model, state, &req, adm, Some(&mut runner), &note_tag)
        } else {
            lane.answer_checked(model, state, &req, adm, None, &note_tag)
        };
        match answered {
            Ok(checked) => {
                // The answer is whole and checked; the annotation lane may
                // only add display fields to it.
                let checked = match &kit {
                    Some(kit) => {
                        let ctx = Context { names, cfg, mirror, session, sims };
                        let outcome = self.annotation(s, t, state, advice_for, ctx, kit);
                        let ann = annotate::annotate(outcome, kit);
                        if ann.status == "failed" {
                            let why = ann.why.as_deref().unwrap_or("?");
                            log.push(("info", format!("alphadefect: annotation failed ({advice_for}): {why}")));
                        }
                        annotate::attach(checked, &ann)
                    }
                    None => checked,
                };
                Ok(reply::send(checked))
            }
            Err(e) => {
                log.push(("warning", format!("alphadefect: frame lane failed: {e}")));
                let ctx = Context { names, cfg, mirror, session, sims };
                refused(
                    self.dispatch(s, t, state, advice_for, ctx),
                    json!({"ok": false, "lane": "failed", "why": e}),
                )
            }
        }
    }

    /// The annotation lane's run of the old screen path on the rebuild
    /// (`W2-4`): isolated from the answer (a panic is caught, an error is a
    /// reason), off in a fight and when `STS2_LIVE_ANNOTATE` is `off` / `0`.
    fn annotation(
        &self,
        s: &Serving<'_>,
        t: &mut RunTrack,
        state: &Value,
        advice_for: &str,
        ctx: Context<'_>,
        kit: &fool_alphadefect_adapter::obs::Frame,
    ) -> crate::live::annotate::Outcome {
        use crate::live::annotate::{Outcome, Rebuild};
        if !annotate_on() {
            return Outcome::Off("switched off (STS2_LIVE_ANNOTATE)".into());
        }
        if crate::live::contract::in_fight(kit) {
            return Outcome::Off("in a fight: the frame lane answers it alone".into());
        }
        let t0 = Instant::now();
        let mut keep = None;
        let got = std::panic::catch_unwind(AssertUnwindSafe(|| {
            self.dispatch_keep(s, t, state, advice_for, ctx, &mut keep)
        }));
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let old = match got {
            Ok(old) => old,
            Err(_) => {
                // As `advise` does after a panic: the run's track is not trusted.
                t.restart(t.key.clone());
                return Outcome::Failed("engine_panic".into());
            }
        };
        let reason = |e: &InstinctError| match e {
            InstinctError::Unavailable(m) => m.clone(),
            InstinctError::Failed(kind, m) => format!("{kind}: {m}"),
        };
        let Some(read) = keep else {
            return Outcome::Failed(match &old {
                Ok(_) => "the old path answers this screen without a read".into(),
                Err(e) => reason(e),
            });
        };
        let (path, path_note, path_why) = match &old {
            Ok(a) => {
                let path = a.get("path").filter(|p| p.as_array().is_some_and(|p| !p.is_empty())).cloned();
                let note = path
                    .as_ref()
                    .and_then(Value::as_array)
                    .map(|p| sts2_advisor::route::route_note(p));
                (path, note, None)
            }
            Err(e) => (None, None, Some(reason(e))),
        };
        Outcome::Read(Box::new(Rebuild {
            frame: frame_of_copy(&read.frame),
            value: read.out.value,
            next: read.next_value.map(|v| {
                v.into_iter().map(|o| o.map(|(x, kind)| (x, decision_type(&kind)))).collect()
            }),
            path,
            path_note,
            path_why,
            ms,
        }))
    }

    /// The old screen path's read of a request's decision on the rebuild,
    /// without the frame lane (diagnostics and the annotation's L0: the
    /// rebuild's frame of a recorded screen).
    ///
    /// # Errors
    ///
    /// No model, or the old path read nothing (with its reason).
    pub fn screen_read(&self, state: &Value, advice_for: &str) -> Result<Read, String> {
        let s = self.serving(state, &mut Vec::new())?;
        let _tables = sts2_e2e::build::Scope::enter(s.build);
        let names = sts2_advisor::display_names::Names::default();
        let mut guard = lock(&self.run);
        let t = Self::track_for(&mut guard, state);
        t.note_request(state, advice_for);
        t.arm(&s.model);
        let ctx = Context { names: &names, cfg: None, mirror: None, session: None, sims: None };
        let mut keep = None;
        let got = std::panic::catch_unwind(AssertUnwindSafe(|| {
            self.dispatch_keep(&s, t, state, advice_for, ctx, &mut keep)
        }));
        t.last_screen = Some(advice_for.to_string());
        match (keep, got) {
            (Some(r), _) => Ok(r),
            (None, Ok(Err(e))) => Err(format!("{e:?}")),
            (None, Ok(Ok(_))) => Err("no read".into()),
            (None, Err(_)) => Err("engine_panic".into()),
        }
    }
}

/// Whether the annotation lane runs (`STS2_LIVE_ANNOTATE`, default on).
fn annotate_on() -> bool {
    !matches!(
        std::env::var("STS2_LIVE_ANNOTATE").as_deref().map(str::trim),
        Ok("off" | "0" | "false" | "no")
    )
}

/// A frame from its copied arrays (the rebuild's read, [`FrameCopy`]).
#[must_use]
pub fn frame_of_copy(c: &FrameCopy) -> fool_alphadefect_adapter::obs::Frame {
    use fool_alphadefect_adapter::obs::{Frame, HEADER_INTS, TOK_INTS, TOK_PRIV};
    let mut f = Frame::default();
    for (h, x) in f.header.iter_mut().zip(c.header.iter().take(HEADER_INTS)) {
        *h = *x;
    }
    f.ti.clone_from(&c.ti);
    f.tf.clone_from(&c.tf);
    f.tp = vec![0.0; c.ti.len() / TOK_INTS * TOK_PRIV];
    f.ci.clone_from(&c.ci);
    f.cf.clone_from(&c.cf);
    f
}

/// The rebuild's candidates at `host` as keys on the board's UIDs: each as
/// the board move the advisor would send (`slotted`: the board in the
/// engine's slot order), its target turned back to the board's numbering
/// (`roster`), then named through `map`.
pub fn engine_keys(
    host: &Host,
    wire: &Value,
    slotted: &Value,
    roster: Option<&Roster>,
    map: &crate::live::sync::EntityMap,
) -> Vec<Result<crate::live::sync::ActionKey, String>> {
    (0..host.actions().len())
        .map(|i| {
            let mut mv = crate::rules35::step_of(host, wire, slotted, i)
                .ok_or_else(|| format!("engine candidate {i} has no board form"))?;
            if let Some(r) = roster {
                r.retarget(&mut mv);
            }
            map.key_of_move(&mv)
        })
        .collect()
}

/// The rebuild's root of a fight board, without the model (the frame
/// lane's shadow comparison, W0-5): the frame the advisor's host encodes
/// and its candidates keyed onto the board's UIDs.
pub struct LiveProbe {
    pub frame: fool_alphadefect_adapter::obs::Frame,
    pub kind: String,
    pub keys: Vec<Result<crate::live::sync::ActionKey, String>>,
}

impl AlphaDefect {
    /// [`LiveProbe`] of a `combat_action` board on the run's track, as
    /// track B's rebuild reads it (no mirror; the request's history and
    /// `alphadefect` block, as [`AdEvaluator::evaluate`]'s first read).
    ///
    /// # Errors
    ///
    /// The board does not map onto UIDs, or the rebuild fails.
    pub fn live_probe(&self, state: &Value) -> Result<LiveProbe, String> {
        use sts2_advisor::instinct_combat::{combat_fight_remapped, enter_live_combat, room_kind};
        let map = crate::live::sync::EntityMap::of_board(state).map_err(|e| e.to_string())?;
        let build = seat::build_of(state);
        let _tables = sts2_e2e::build::Scope::enter(build);
        let mut guard = lock(&self.run);
        let t = Self::track_for(&mut guard, state);
        t.note_request(state, "combat_action");
        let got = std::panic::catch_unwind(AssertUnwindSafe(|| -> Result<LiveProbe, String> {
            let mut rm = graft_on(build, state)
                .map_err(|e| rebuild_reason(&InstinctError::from(e)))?;
            configure(&mut rm);
            let (mut fight, wire, _) =
                combat_fight_remapped(state, &RecommendConfig::default(), None)
                    .map_err(|e| format!("rebuild: {e}"))?;
            restore_pets(&mut fight, state);
            crate::turn_history::seed(&mut fight, state);
            let room = room_kind(state);
            enter_live_combat(&mut rm, fight, state, room);
            let history = t.history(state);
            history.apply(&mut rm);
            let block = crate::overrides::Block::of(state);
            if let Some(b) = &block {
                b.apply_run(&mut rm, t.host.obs_state_mut());
            }
            let mut f = t.host.observe(&mut rm, t.observed)?;
            if let Some(b) = &block {
                b.apply_frame(&mut f.frame);
            }
            t.observed = true;
            let roster = rm
                .combat
                .as_ref()
                .and_then(|c| Roster::of(c, py::list(state, "enemies")));
            let slotted = roster
                .as_ref()
                .zip(rm.combat.as_ref())
                .map(|(r, c)| r.engine_board(state, c));
            let keys = engine_keys(
                &t.host,
                &wire,
                slotted.as_ref().unwrap_or(state),
                roster.as_ref(),
                &map,
            );
            Ok(LiveProbe { frame: f.frame, kind: f.kind, keys })
        }));
        t.last_screen = Some("combat_action".into());
        got.unwrap_or_else(|_| Err("engine_panic".into()))
    }
}

/// Why track B's rebuild failed, as `advice.track_b.why` names it.
fn rebuild_reason(e: &InstinctError) -> String {
    let m = match e {
        InstinctError::Unavailable(m) => m.clone(),
        InstinctError::Failed(kind, m) => format!("{kind}: {m}"),
    };
    let lower = m.to_lowercase();
    if lower.contains("unknown") || lower.contains("not a known") || lower.contains("no such") {
        format!("unknown_id: {m}")
    } else {
        format!("rebuild: {m}")
    }
}

/// Track B's answer as the lane reads it ([`crate::live::tactics::Line`]).
fn lane_line(advice: &Value, gate: Value) -> crate::live::tactics::Line {
    let best = advice["best"].clone();
    let plan = advice
        .get("plan")
        .and_then(Value::as_array)
        .filter(|p| p.first().is_some_and(|s| sts2_advisor::turn_plan::same_move(s, &best)))
        .cloned()
        .unwrap_or_else(|| vec![best.clone()]);
    let mut records = Map::new();
    for k in ["dominance", "reordered", "rules", "search", "draw_first"] {
        if let Some(v) = advice.get(k) {
            records.insert(k.into(), v.clone());
        }
    }
    crate::live::tactics::Line {
        by_rule: advice.pointer("/search/changed") != Some(&json!(true)),
        best,
        plan,
        records,
        note: advice.get("note").and_then(Value::as_str).map(str::to_string),
        timing: advice.get("timing_ms").cloned().unwrap_or(Value::Null),
        gate,
    }
}

/// Track B on the frame lane: the advisor's fight path ([`AlphaDefect::combat_with`])
/// on the stateless rebuild of the board (no mirror), its root read as track
/// A's policy laid over the rebuild's candidates when they pair one to one
/// with the frame's handles (`G-B1`).
struct LaneTrackB<'r> {
    brain: &'r AlphaDefect,
    s: &'r Serving<'r>,
    t: &'r mut RunTrack,
    names: &'r sts2_advisor::display_names::Names,
    cfg: Option<&'r RecommendConfig>,
}

impl crate::live::tactics::Runner for LaneTrackB<'_> {
    fn run(
        &mut self,
        root: &crate::live::tactics::Root<'_>,
        board: &Value,
        twin: bool,
    ) -> crate::live::tactics::TrackB {
        use crate::live::{gate, instinct, tactics::TrackB};
        let mut gate_rec = Value::Null;
        let mut gate_why: Option<String> = None;
        let mut scratch;
        let t: &mut RunTrack = if twin {
            scratch = self.t.clone();
            &mut scratch
        } else {
            &mut *self.t
        };
        let got = {
            let mut read = |host: &Host,
                            frame: &fool_alphadefect_adapter::obs::Frame,
                            slotted: &Value,
                            wire: &Value,
                            roster: Option<&Roster>|
             -> Result<Output, String> {
                let engine = engine_keys(host, wire, slotted, roster, root.map);
                match gate::bijection(&engine, root.keys) {
                    Ok(order) => {
                        let diff = gate::frame_diff(frame, root.frame, Some(&order));
                        gate_rec = json!({"cand": "bijection", "tok_diff": diff.tok_cells, "diff": diff.to_value()});
                        Ok(instinct::reordered(&root.track_a.out, &order))
                    }
                    Err(fail) => {
                        let diff = gate::frame_diff(frame, root.frame, None);
                        gate_rec = json!({"cand": fail.to_value(), "tok_diff": diff.tok_cells, "diff": diff.to_value()});
                        gate_why = Some(format!("G-B1: {}", fail.reason()));
                        Err(format!("G-B1: {}", fail.reason()))
                    }
                }
            };
            let ctx = Context { names: self.names, cfg: self.cfg, mirror: None, session: None, sims: None };
            let brain = self.brain;
            let s = self.s;
            std::panic::catch_unwind(AssertUnwindSafe(|| {
                brain.combat_with(s, t, board, ctx, Some(&mut read))
            }))
        };
        match got {
            Ok(Ok(advice)) => TrackB::Ran(lane_line(&advice, gate_rec)),
            Ok(Err(e)) => TrackB::Skipped {
                why: gate_why.unwrap_or_else(|| rebuild_reason(&e)),
                gate: gate_rec,
            },
            Err(_) => {
                if !twin {
                    let key = self.t.key.clone();
                    self.t.restart(key);
                }
                TrackB::Skipped { why: "engine_panic".into(), gate: gate_rec }
            }
        }
    }
}

impl ExternalBrain for AlphaDefect {
    fn capabilities(&self, log: &mut Vec<(&'static str, String)>) -> Vec<Value> {
        self.models
            .iter()
            .filter(|e| e.model(log).is_ok())
            .flat_map(|e| e.file.capabilities())
            .collect()
    }

    fn plays(&self, state: &Value) -> bool {
        let Some(seat) = Seat::of(state).filter(|&s| self.entry_of(s).is_some()) else {
            return false;
        };
        sts2_advisor::headless::game_version(state)
            .ok()
            .flatten()
            .is_some_and(|v| seat.builds().iter().any(|b| b.as_str() == v))
    }

    fn advise(
        &self,
        state: &Value,
        advice_for: &str,
        ctx: Context<'_>,
        log: &mut Vec<(&'static str, String)>,
    ) -> Result<Value, InstinctError> {
        let s = self.serving(state, log).map_err(unavailable)?;
        if sts2_advisor::instinct_advisor::is_coop(state) {
            return Err(unavailable(tr("AlphaDefect plays single-player runs only")));
        }
        let _tables = sts2_e2e::build::Scope::enter(s.build);
        let mut guard = lock(&self.run);
        let t = Self::track_for(&mut guard, state);
        t.note_request(state, advice_for);
        t.arm(&s.model);
        let mut lane_log = Vec::new();
        let out = std::panic::catch_unwind(AssertUnwindSafe(|| {
            // Any decision the mod sends its kit's frame for (protocol v6):
            // a fight turn, a card select in a fight, every screen out of one.
            if let Some(frame) = crate::live::wire::frame_of(state) {
                return self.frame_v6(&s, t, state, advice_for, frame, ctx, &mut lane_log);
            }
            self.dispatch(&s, t, state, advice_for, ctx)
        }));
        log.append(&mut lane_log);
        match out {
            Ok(r) => {
                t.last_screen = Some(advice_for.to_string());
                r
            }
            Err(p) => {
                let why = p
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_string()))
                    .unwrap_or_default();
                log.push((
                    "warning",
                    format!("alphadefect: panicked on {advice_for}: {why}"),
                ));
                t.restart(t.key.clone());
                Err(unavailable(tr("AlphaDefect hit an engine error")))
            }
        }
    }

    fn frame_lane(&self) -> Option<Value> {
        self.models
            .iter()
            .any(|e| e.lane().is_ok())
            .then(crate::live::wire::capability)
    }

    fn reset(&self, reason: &str) -> Option<String> {
        for e in &self.models {
            if let Some(Ok(lane)) = e.lane.get() {
                lane.reset();
            }
        }
        let mut t = lock(&self.run);
        let had = t.key.is_some();
        t.restart(None);
        had.then(|| format!("alphadefect: state dropped ({reason})"))
    }

    fn on_human_action(&self, msg: &Value) {
        if get(msg, "decision_type").as_str() != Some("event") {
            return;
        }
        let mut t = lock(&self.run);
        if let Some(track) = &t.event_track {
            t.event_track = Some(screens::note_event_choice(track, msg));
        }
    }
}

#[cfg(test)]
mod dread_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// The estimate counts a win as the floor the request's run wins on, in
    /// the model's numbers and the calibrated ones.
    #[test]
    fn the_estimate_counts_the_requests_clear_floor() {
        use crate::model::{SURV_BINS, SURV_MILESTONES};
        // All the mass on the clear bin.
        let mut surv = vec![-60.0f32; SURV_MILESTONES + SURV_BINS];
        surv[SURV_MILESTONES + SURV_BINS - 1] = 0.0;
        let read = Read {
            out: Output {
                logits: vec![0.0],
                value: 1.0,
                aux: [0.0; 2],
                fh: vec![],
                surv: Some(surv),
            },
            kind: "Map".into(),
            next_value: None,
            ms_model: 0.0,
            ms_lookahead: 0.0,
            frame: FrameCopy {
                header: (0..16).map(|i| if i == H_FLOOR { 20 } else { 0 }).collect(),
                ti: vec![],
                tf: vec![],
                ci: vec![],
                cf: vec![],
            },
            keys: vec![],
        };
        let calib = SurvCalibrator::parse(
            r#"{"version": 1, "modes": {"standard": {"expected_floor": {"clear_floor": 49.0,
                "combat": {"intercept": 0, "expected_floor": 1, "ev": 0, "logit_p_run": 0, "floor": 0},
                "ooc": {"intercept": 0, "expected_floor": 1, "ev": 0, "logit_p_run": 0, "floor": 0}}}}}"#,
        )
        .expect("a calibration");
        for (relics, clear) in [(json!([]), 49.0), (json!([{"id": "GOLDEN_COMPASS"}]), 51.0)] {
            let state = json!({"act": 2, "run_state": {"ascension": 10, "relics": relics}});
            let e = estimate(&read, &state, false, None);
            assert_eq!(e["expected_floor"], json!(clear));
            let e = estimate(&read, &state, false, Some(&calib));
            assert_eq!(e["expected_floor_raw"], json!(clear));
            assert_eq!(e["expected_floor"], json!(clear));
        }
    }

    /// The advised run's host writes the model's observation format, over a
    /// restart too: 27 unless the model is of another.
    #[test]
    fn the_advisors_host_writes_the_models_format() {
        use crate::model::signature_onnx::{write, Graph};
        let file = write(Graph::DcTc);
        let mut model = Model::load(file.path()).expect("the model");
        let mut t = RunTrack::default();
        for format in [27, 28] {
            model.ask_obs_format(format).expect("an unstated format");
            t.arm(&model);
            assert_eq!(t.host.obs_state().format(), format);
            t.restart(None);
            assert_eq!(t.host.obs_state().format(), format);
        }
    }

    /// One way on from a corridor: the route is read ahead from it, on floors
    /// the run has not reached, and none of it becomes the request's read or
    /// moves the run's host. The estimate is then read where the run stands.
    #[test]
    fn test_lone_option_map_estimate_is_current_floor() {
        use crate::model::signature_onnx::{write, Graph};
        sts2_advisor::serve::install_engine();
        let mut state: Value = include_str!("../tests/fixtures/silent_v0115_requests.jsonl")
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).expect("a request"))
            .find(|r| r["advice_for"] == json!("map_select"))
            .expect("a map request");
        let nodes = state["nodes"].as_array_mut().expect("nodes");
        nodes.truncate(1);
        // The act graph as the mod lists it, which a route is read on.
        let rows = state["map"]["rows"].as_array().expect("rows").clone();
        state["map"]["nodes"] = rows
            .iter()
            .flat_map(|r| r.as_array().expect("a row").clone())
            .filter(|n| n["row"] != json!(0))
            .collect();
        let file = write(Graph::DcTc);
        let model = Model::load(file.path()).expect("the model");
        let _tables = sts2_e2e::build::Scope::enter(GameVersion::V0_115_0);
        let mut t = RunTrack::default();
        t.arm(&model);
        let mut before = t.host.clone();
        let mut ev = AdEvaluator::new(&model, &mut t.host, false, false);
        let advice = screens::map(&mut ev, &state, "v0.115.0").expect("an answer");
        assert!(
            advice["path"].as_array().is_some_and(|p| p.len() > 1),
            "the route is read: {advice}"
        );
        assert!(ev.first.is_none() && ev.pick.is_none() && ev.actions.is_empty());
        drop(ev);
        // The run's own position, read after the route as before it.
        let here = |host: &mut Host| {
            let (mut rm, _) = graft::graft_run(&state, "v0.115.0").expect("a graft");
            let floor = rm.run_state.total_floor;
            let mut ev = AdEvaluator::new(&model, host, false, false);
            ev.evaluate(&mut rm, &[]).expect("a read");
            (ev.first.take().expect("the read").frame, floor)
        };
        let (after, floor) = here(&mut t.host);
        let (fresh, _) = here(&mut before);
        assert_eq!(after.header, fresh.header);
        assert_eq!((after.ti, after.tf), (fresh.ti, fresh.tf));
        let asked = state["floor"].as_i64().zip(state["act"].as_i64());
        let asked = asked.map(|(f, a)| sts2_core::runstate::engine_total_floor(f, a));
        assert_eq!(asked, Some(floor.into()), "the floor the player stands on");
    }

    /// A relic that fires once a fight stays fired on the fight rebuilt for a
    /// select; no other relic's counter is carried.
    #[test]
    fn a_relic_fired_this_fight_stays_fired() {
        use sts2_core::RelicKind as R;
        let fight = |relics: &[(R, i32)]| {
            let mut c = sts2_core::CombatState::default();
            for &(kind, counter) in relics {
                let mut r = sts2_core::Relic::new(std::num::NonZeroU32::MIN, kind);
                r.counter = counter;
                c.relics.push(r);
            }
            c
        };
        let kinds = [R::Permafrost, R::CentennialPuzzle, R::Kunai, R::PaelsEye];
        let before = fight(&[(kinds[0], 1), (kinds[1], 0), (kinds[2], 2), (kinds[3], 1)]);
        let mut now = fight(&[(kinds[0], 0), (kinds[1], 0), (kinds[2], 0), (kinds[3], 2)]);
        carry_fired(&mut now, &before);
        let counters: Vec<i32> = now.relics.iter().map(|r| r.counter).collect();
        assert_eq!(counters, [1, 0, 0, 3]);
    }

    /// A pick that resolves the select and opens another one is that
    /// select's last: a choice picked through keeps the picks it holds.
    #[test]
    fn a_choice_the_last_pick_opened_is_another_one() {
        let _tables = sts2_e2e::build::Scope::enter(GameVersion::V0_114_0);
        let case = include_str!("../tests/fixtures/dominance_cases.jsonl")
            .lines()
            .next();
        let case: Value = serde_json::from_str(case.expect("a case")).expect("json");
        let mut rm = read_board(&case["board"], None).rm;
        let open = |n: usize| sts2_core::PendingChoice {
            kind: sts2_core::ChoiceKind::DiscardFromHand,
            origin: sts2_core::ChoiceOrigin::LEGACY,
            options: Vec::new(),
            min_select: 1,
            max_select: 2,
            can_skip: false,
            post_effect: None,
            picked: (0..n).map(|i| i as _).collect(),
        };
        assert!(!opened_another(&rm, 1) && !choice_open(&rm));
        rm.combat.as_mut().expect("a fight").pending_choice = Some(open(1));
        assert!(choice_open(&rm) && !opened_another(&rm, 1));
        rm.combat.as_mut().expect("a fight").pending_choice = Some(open(0));
        assert!(choice_open(&rm) && opened_another(&rm, 1));
    }

    #[test]
    fn the_model_names_follow_one_version() {
        assert_eq!(
            MODEL_RELPATH,
            format!("data/alphadefect/fool_{MODEL_VERSION}.onnx")
        );
        assert_eq!(MODEL_NAME, format!("alphadefect-fool-{MODEL_VERSION}"));
        let file = ModelFile::new(PathBuf::from(MODEL_RELPATH));
        assert_eq!(file.wire_name(Seat::Fool), MODEL_NAME);
    }

    /// The `RouteSummary` records of `f`.
    fn route_records(f: &fool_alphadefect_adapter::obs::Frame) -> usize {
        use fool_alphadefect_adapter::obs::{Tok, TOK_INTS};
        f.ti.chunks(TOK_INTS)
            .filter(|r| r[0] == Tok::RouteSummary as i32)
            .count()
    }

    /// The advisor's host encodes as the model was trained (`route_summary`
    /// on): an out-of-fight frame of the advised run carries the route
    /// summary, from the first request and after a restart, where a host
    /// with the switch off encodes none.
    #[test]
    fn the_advisors_host_encodes_the_route_summary() {
        use fool_alphadefect_adapter::RunConfig;
        let _tables = sts2_e2e::build::Scope::enter(GameVersion::V0_114_0);
        let (mut driver, mut rm) = Host::new_run(&RunConfig {
            seed: "ROUTES".into(),
            ascension: 10,
            ..RunConfig::default()
        })
        .expect("a run");
        let fresh = RunTrack::default();
        let mut restarted = RunTrack::default();
        restarted.restart(None);
        let mut f = driver.observe(&mut rm, false).expect("a frame");
        let mut seen = 0;
        for _ in 0..400 {
            if f.kind != "Combat" && f.kind != "CardSelect" {
                let read = |h: &Host| {
                    let mut sim = rm.clone();
                    h.clone().observe(&mut sim, false).expect("a frame")
                };
                let off = read(&Host::fresh());
                let ours = read(&fresh.host);
                let again = read(&restarted.host);
                assert_eq!(ours.kind, f.kind);
                assert_eq!(route_records(&off.frame), 0, "{}: switch off", f.kind);
                if route_records(&ours.frame) > 0 {
                    assert_eq!(
                        route_records(&again.frame),
                        route_records(&ours.frame),
                        "{}: after a restart",
                        f.kind
                    );
                    seen += 1;
                    if seen >= 3 {
                        break;
                    }
                }
            }
            driver.step(&mut rm, 0).expect("a step");
            f = driver.observe(&mut rm, true).expect("a frame");
        }
        assert!(seen >= 3, "no out-of-fight frame showed the routes");
    }

    /// A run effect's choose-a-card screen (Brain Leech, Lead Paperweight,
    /// Hefty Tablet) is the CARD_REWARD its handler opened, shown as the
    /// host's CardSelect; a plain card reward standing at a CardSelect, or a
    /// choose screen standing elsewhere, is still another screen.
    #[test]
    fn a_choose_screen_is_the_card_offer_its_handler_opened() {
        assert!(!kind_mismatch(&["CARD_REWARD"], "CardSelect", true));
        assert!(!kind_mismatch(&["CARD_REWARD"], "CardReward", false));
        assert!(kind_mismatch(&["CARD_REWARD"], "CardSelect", false));
        assert!(kind_mismatch(&["CARD_REWARD"], "Map", true));
        assert!(kind_mismatch(&["SHOP"], "CardSelect", true));
    }

    fn choice(options: &[(sts2_core::cards::CardId, bool, bool)]) -> sts2_core::CombatState {
        sts2_core::CombatState {
            pending_choice: Some(sts2_core::PendingChoice {
                kind: sts2_core::ChoiceKind::CardSelect,
                origin: sts2_core::ChoiceOrigin::LEGACY,
                options: options
                    .iter()
                    .enumerate()
                    .map(|(i, &(card_id, upgraded, held))| sts2_core::ChoiceOption {
                        card_id,
                        upgraded,
                        card_uid: held.then(|| {
                            sts2_core::CardUid::new(u32::try_from(i).unwrap() + 40).unwrap()
                        }),
                        source_pile: None,
                    })
                    .collect(),
                min_select: 1,
                max_select: 1,
                can_skip: false,
                post_effect: None,
                picked: smallvec::SmallVec::new(),
            }),
            ..Default::default()
        }
    }

    /// The engine's options meet the offered cards by identity, in order;
    /// a generated offer takes the mod's cards; another offer is no match.
    #[test]
    fn a_choices_options_map_onto_the_offered_cards() {
        use sts2_core::cards::CardId as C;
        let want: Vec<Ident> = [
            json!({"id": "CODA", "upgrade_level": 0}),
            json!({"id": "STRIKE_FOOL", "upgrade_level": 0}),
            json!({"id": "STRIKE_FOOL", "upgrade_level": 1}),
        ]
        .iter()
        .map(|c| mod_ident(c).expect("a known card"))
        .collect();
        let mut held = choice(&[
            (C::StrikeFool, true, true),
            (C::Coda, false, true),
            (C::StrikeFool, false, true),
        ]);
        assert_eq!(match_options(&mut held, &want), Some(vec![2, 0, 1]));
        let mut other = choice(&[
            (C::Coda, false, true),
            (C::Coda, false, true),
            (C::StrikeFool, false, true),
        ]);
        assert_eq!(match_options(&mut other, &want), None);
        let mut short = choice(&[(C::Coda, false, true)]);
        assert_eq!(match_options(&mut short, &want), None);
        let mut rolled = choice(&[
            (C::Coda, true, false),
            (C::Coda, true, false),
            (C::Coda, true, false),
        ]);
        assert_eq!(match_options(&mut rolled, &want), Some(vec![0, 1, 2]));
        let ids: Vec<Ident> = rolled
            .pending_choice
            .as_ref()
            .unwrap()
            .options
            .iter()
            .map(|o| (o.card_id, o.upgraded))
            .collect();
        assert_eq!(ids, want, "the offer replaces the rebuild's roll");
    }

    /// The first case's board of `tests/fixtures/dominance_cases.jsonl` (a
    /// Fool `combat_action` request), with `enemies`.
    fn fixture_board(enemies: Value) -> Value {
        let case: Value = serde_json::from_str(
            include_str!("../tests/fixtures/dominance_cases.jsonl")
                .lines()
                .next()
                .expect("a case"),
        )
        .expect("json");
        let mut board = case["board"].clone();
        board["enemies"] = enemies;
        board
    }

    /// What a `combat_action` read of `board` keeps ([`RunTrack::snap_fight`]):
    /// the run grafted as [`AlphaDefect::combat`] grafts it, on `fight` (a
    /// mirror's carried fight) or else the fight built from the board, and
    /// the advisor's host after it observed the fight.
    fn read_board(board: &Value, fight: Option<sts2_core::CombatState>) -> FightSnap {
        use sts2_advisor::instinct_combat::{combat_fight_remapped, enter_live_combat, room_kind};
        sts2_advisor::serve::install_engine();
        let (mut rm, _) = graft::graft_run(board, "v0.114.0").expect("a graft");
        configure(&mut rm);
        let (built, _, _) =
            combat_fight_remapped(board, &RecommendConfig::default(), None).expect("a fight");
        enter_live_combat(&mut rm, fight.unwrap_or(built), board, room_kind(board));
        let mut host = RunTrack::default().host;
        let f = host.observe(&mut rm, false).expect("a frame");
        assert_eq!(f.kind, "Combat");
        FightSnap {
            rm,
            host,
            floor: get(board, "floor").as_i64().unwrap_or(-1),
            board: board.clone(),
        }
    }

    fn idents(ids: &[&str]) -> Vec<Ident> {
        ids.iter()
            .map(|id| mod_ident(&json!({"id": id, "upgrade_level": 0})).expect("a known card"))
            .collect()
    }

    /// The game sends the Knowledge Demon's Sloth curse as `SLOTH`; the
    /// engine names the card `SLOTH_STATUS` (the power is `SLOTH`). The
    /// offer and the grafted deck both know it.
    #[test]
    fn the_demons_sloth_curse_is_a_known_card() {
        use sts2_core::cards::CardId as C;
        for id in ["SLOTH", "CARD.SLOTH", "Sloth", "SLOTH_STATUS"] {
            assert_eq!(mod_ident(&json!({"id": id})), Some((C::SlothStatus, false)), "{id}");
            assert_eq!(
                sts2_wire::graft::resolve_card_id(id, GameVersion::V0_114_0),
                Some(C::SlothStatus),
                "{id}"
            );
        }
        assert_eq!(
            idents(&["DISINTEGRATION", "SLOTH", "MIND_ROT", "WASTE_AWAY"]),
            [
                (C::Disintegration, false),
                (C::SlothStatus, false),
                (C::MindRot, false),
                (C::WasteAway, false)
            ]
        );
    }

    /// The Knowledge Demon's Curse of Knowledge opens its choose-a-card
    /// screen on the enemies' turn, after the player's end of turn: the mod
    /// asks with no source (`card_reward`, `source_model: null`). The end
    /// of turn replayed from the fight's last board opens it, its options
    /// taking the offered curses.
    #[test]
    fn a_choice_the_enemies_turn_opens_replays_from_the_end_of_turn() {
        use sts2_core::cards::CardId as C;
        let _tables = sts2_e2e::build::Scope::enter(GameVersion::V0_114_0);
        let board = fixture_board(json!([{
            "id": "KNOWLEDGE_DEMON", "name": "Knowledge Demon", "hp": 300, "max_hp": 300,
            "block": 0, "is_alive": true, "powers": [],
            "intents": [{"intent_type": "Debuff", "damage": null, "hits": null}],
            "next_move_id": "CURSE_OF_KNOWLEDGE", "combat_id": 1
        }]));
        let snap = read_board(&board, None);
        assert!(snap.host.actions().contains(&RunAction::EndTurn));
        for (offer, alt) in [
            (["DISINTEGRATION", "MIND_ROT"], C::MindRot),
            (["DISINTEGRATION", "SLOTH"], C::SlothStatus),
        ] {
            let want = idents(&offer);
            for source in [None, Some("KNOWLEDGEDEMON")] {
                let opened = AlphaDefect::replay_opener(&snap, &want, source, None, &board)
                    .unwrap_or_else(|e| panic!("{offer:?} from {source:?}: {e:?}"));
                assert_eq!(opened.opener, END_TURN_OPENER);
                assert!(opened.from.is_none());
                assert_eq!(opened.map, [0, 1]);
                let pc = opened
                    .rm
                    .combat
                    .as_ref()
                    .and_then(|c| c.pending_choice.as_ref())
                    .expect("the curse choice");
                assert_eq!(pc.kind, sts2_core::ChoiceKind::MonsterCurseSelect);
                let ids: Vec<C> = pc.options.iter().map(|o| o.card_id).collect();
                assert_eq!(ids, [C::Disintegration, alt]);
            }
            // A source no enemy of the fight is: not the enemies' turn.
            assert!(AlphaDefect::replay_opener(&snap, &want, Some("STRIKEFOOL"), None, &board)
                .is_err());
        }
    }

    /// Only a string names a select's source: the mod's `source_model: null`
    /// (Python's `str` reads it as `None`) names none.
    #[test]
    fn a_null_source_model_names_no_source() {
        for v in [
            json!(null),
            json!(""),
            json!("null"),
            json!("None"),
            json!(3),
        ] {
            assert_eq!(select_source(&json!({"source_model": v})), None, "{v}");
        }
        assert_eq!(select_source(&json!({})), None);
        assert_eq!(
            select_source(&json!({"source_model": "KNOWLEDGE_DEMON"})).as_deref(),
            Some("KNOWLEDGEDEMON")
        );
        assert_eq!(
            select_source(&json!({"source_model": "TouchOfInsanity"})).as_deref(),
            Some("TOUCHOFINSANITY")
        );
    }

    /// The live log's Curse of Knowledge screens (floor 33, `a339` and
    /// `a371`): the mod sends a `card_reward` on the `choose_a_card` surface
    /// with `source_model`, `source_kind` and `source_target_index` all
    /// null, the demon's board embedded as `combat`. As the request is
    /// read, the end of turn of the fight's last board opens it; the null
    /// source once read as `NONE` and matched no move.
    #[test]
    fn the_demons_curse_screen_as_the_mod_sends_it_opens_from_the_end_of_turn() {
        use sts2_core::cards::CardId as C;
        let _tables = sts2_e2e::build::Scope::enter(GameVersion::V0_114_0);
        let demon = |hp: i64, counter: i64, history: &[&str], log: &[&str]| {
            json!({
                "id": "KNOWLEDGE_DEMON", "name": "지식의 악마", "hp": hp, "max_hp": 399,
                "block": 0, "is_alive": true, "is_hittable": true, "is_monster": true,
                "combat_id": 1, "side": "Enemy", "slot": null,
                "curse_of_knowledge_counter": counter,
                "next_move_id": "CURSE_OF_KNOWLEDGE_MOVE",
                "move_history": history,
                "ai": {"log": log, "performed": false,
                       "performed_first_move": !history.is_empty()},
                "intents": [{"intent_type": "Debuff", "kind": "DebuffIntent"}],
                "powers": []
            })
        };
        let first = ["CURSE_OF_KNOWLEDGE_MOVE"];
        let fifth = [
            "CURSE_OF_KNOWLEDGE_MOVE",
            "SLAP_MOVE",
            "KNOWLEDGE_OVERWHELMING_MOVE",
            "PONDER_MOVE",
        ];
        let fifth_log = [&fifth[..], &first[..]].concat();
        let ad = AlphaDefect::new(PathBuf::new());
        for (enemy, offer, alt) in [
            (
                demon(361, 0, &[], &first),
                ["DISINTEGRATION", "MIND_ROT"],
                C::MindRot,
            ),
            (
                demon(175, 1, &fifth, &fifth_log),
                ["DISINTEGRATION", "SLOTH"],
                C::SlothStatus,
            ),
        ] {
            let board = fixture_board(json!([enemy]));
            let floor = get(&board, "floor").as_i64().expect("a floor");
            let cards: Vec<Value> = offer
                .iter()
                .enumerate()
                .map(|(i, id)| {
                    json!({"id": id, "index": i, "upgrade_level": 0, "type": "Status",
                           "is_status": true, "pile": null})
                })
                .collect();
            let mut request = json!({
                "type": "advice_request", "advice_for": "card_reward",
                "surface": "choose_a_card", "source": "FromChooseACardScreen",
                "source_model": null, "source_kind": null,
                "source_target_index": null, "source_upgraded": null,
                "prompt_key": "TO_OBTAIN", "can_skip": false,
                "cards": cards, "combat": board.clone(), "combat_log": [],
            });
            for k in ["floor", "seed", "run_state", "act", "game_version"] {
                request[k] = board[k].clone();
            }
            assert!(sts2_advisor::screen_advice::is_fight_offer(&request));
            let select = sts2_advisor::screen_advice::fight_offer_as_select(&request);
            let mut t = RunTrack::default();
            t.fight = Some(read_board(&board, None));
            let want = idents(&offer);
            let opened = ad
                .open_select(GameVersion::V0_114_0, &mut t, &select, &want, floor, None)
                .unwrap_or_else(|e| panic!("{offer:?}: {e:?}"));
            assert_eq!(opened.opener, END_TURN_OPENER, "{offer:?}");
            assert_eq!(opened.map, [0, 1]);
            let pc = opened
                .rm
                .combat
                .as_ref()
                .and_then(|c| c.pending_choice.as_ref())
                .expect("the curse choice");
            assert_eq!(pc.kind, sts2_core::ChoiceKind::MonsterCurseSelect);
            let ids: Vec<C> = pc.options.iter().map(|o| o.card_id).collect();
            assert_eq!(ids, [C::Disintegration, alt]);
        }
    }

    /// The Lost and Forgotten after The Lost died: the mirror's carried
    /// fight keeps The Lost's slot (slot 0, dead), the game's board lists
    /// The Forgotten alone (index 0). The engine aims every move at slot 1;
    /// the answer aims at the board's 0 and names The Forgotten.
    #[test]
    fn a_target_past_a_dead_enemy_is_the_boards_index() {
        use crate::replay::Taken;
        use sts2_advisor::instinct_combat::combat_fight_remapped;
        let _tables = sts2_e2e::build::Scope::enter(GameVersion::V0_114_0);
        sts2_advisor::serve::install_engine();
        let enemy = |id: &str, name: &str, hp: i64, combat_id: i64| {
            json!({"id": id, "name": name, "hp": hp, "max_hp": 60, "block": 0,
                   "is_alive": true, "powers": [],
                   "intents": [{"intent_type": "Attack", "damage": 6, "hits": 1}],
                   "combat_id": combat_id})
        };
        let lost = enemy("THE_LOST", "사라진 자", 20, 1);
        let forgotten = enemy("THE_FORGOTTEN", "잊힌 자", 45, 2);
        let full = fixture_board(json!([lost, forgotten]));
        let (mut fight, _, _) =
            combat_fight_remapped(&full, &RecommendConfig::default(), None).expect("a fight");
        assert_eq!(fight.enemy_uids.len(), 2);
        let dead = fight.enemy_uids[0];
        let c = fight
            .creatures
            .iter_mut()
            .find(|c| c.id == dead.0)
            .expect("The Lost");
        c.current_hp = 0;
        c.intent = None;
        let board = fixture_board(json!([forgotten]));
        let (_, wire, _) =
            combat_fight_remapped(&board, &RecommendConfig::default(), None).expect("a fight");
        let snap = read_board(&board, Some(fight));
        let st = snap.rm.combat.as_ref().expect("the fight");
        assert_eq!(st.enemy_uids.len(), 2, "the dead enemy keeps its slot");

        let roster = Roster::of(st, py::list(&board, "enemies")).expect("the numberings part");
        assert_eq!(roster.board_index(0), None);
        assert_eq!(roster.board_index(1), Some(0));
        assert_eq!(roster.slot(0), Some(1));
        // A board as long as the fight numbers as the fight does.
        assert_eq!(Roster::of(st, py::list(&full, "enemies")), None);

        // The model's pick: the first aimed play (the engine aims at slot 1).
        let actions = snap.host.actions().to_vec();
        let aimed: Vec<usize> = (0..actions.len())
            .filter(|&i| matches!(actions[i], RunAction::PlayCard { target: Some(_), .. }))
            .collect();
        assert!(!aimed.is_empty(), "an aimed play");
        assert!(aimed
            .iter()
            .all(|&i| matches!(actions[i], RunAction::PlayCard { target: Some(1), .. })));
        let n = actions.len();
        let probs: Vec<f64> = (0..n)
            .map(|i| if i == aimed[0] { 0.5 } else { 0.5 / (n - 1) as f64 })
            .collect();
        let classes: Vec<Value> = actions
            .iter()
            .enumerate()
            .map(|(i, a)| {
                json!({"class": i, "actions": [combat_form(&sts2_wire::emit::run_action_to_value(a))]})
            })
            .collect();
        let pick = Pick {
            decision: json!({"decision_type": "COMBAT_TURN", "is_combat": true, "classes": classes}),
            probs,
            best: aimed[0],
            ms: 0.0,
            extra: Vec::new(),
        };
        // Before: the slot went out as the board's index, past its end.
        let old = sts2_advisor::combat_advice::instinct_combat_advice(&pick, &board, &wire)
            .expect("an answer");
        assert_eq!(old["best"]["target_index"], json!(1));
        assert!(!old["best"]["label"].as_str().unwrap_or("").contains("잊힌 자"));

        // As `AlphaDefect::combat` answers: on the board in slot order, a
        // rule's plan step too, then the targets turned back.
        let slotted = roster.engine_board(&board, st);
        let mut advice =
            sts2_advisor::combat_advice::instinct_combat_advice(&pick, &slotted, &wire)
                .expect("an answer");
        let RunAction::PlayCard { hand_idx, .. } = actions[aimed[0]] else {
            unreachable!()
        };
        let uid = st.player.hand[hand_idx];
        let (steps, _) = rule_steps(
            st,
            &wire,
            &slotted,
            &[Taken::Play {
                uid,
                target: Some(1),
            }],
            false,
        )
        .expect("a plan step");
        advice["plan"] = Value::Array(steps);
        roster.retarget(&mut advice);
        assert_eq!(advice["best"]["target_index"], json!(0));
        let named = |v: &Value| v["label"].as_str().unwrap_or("").ends_with("→ 잊힌 자");
        assert!(named(&advice["best"]), "{}", advice["best"]);
        let mut seen = 0;
        for o in py::list(&advice, "options") {
            if !o["target_index"].is_null() {
                assert_eq!(o["target_index"], json!(0), "{o}");
                assert!(named(o), "{o}");
                seen += 1;
            }
        }
        assert_eq!(seen, aimed.len());
        assert_eq!(advice["plan"][0]["target_index"], json!(0));
        assert!(named(&advice["plan"][0]), "{}", advice["plan"][0]);
    }

    /// Bug 4 on the frame lane: with The Lost dead, the rebuild's fight
    /// keeps its slot and aims at slot 1, the board lists The Forgotten
    /// alone; every aimed move keys onto The Forgotten's UID, and the keys
    /// pair one to one with handles that name it.
    #[test]
    fn a_dead_enemys_slot_keys_onto_the_living_targets_uid() {
        use crate::live::{gate, sync::EntityMap, wire::Handle};
        use sts2_advisor::instinct_combat::combat_fight_remapped;
        let _tables = sts2_e2e::build::Scope::enter(GameVersion::V0_114_0);
        sts2_advisor::serve::install_engine();
        let enemy = |id: &str, hp: i64, combat_id: i64| {
            json!({"id": id, "name": id, "hp": hp, "max_hp": 60, "block": 0,
                   "is_alive": true, "powers": [],
                   "intents": [{"intent_type": "Attack", "damage": 6, "hits": 1}],
                   "combat_id": combat_id})
        };
        let full = fixture_board(json!([enemy("THE_LOST", 20, 1), enemy("THE_FORGOTTEN", 45, 2)]));
        let (mut fight, _, _) =
            combat_fight_remapped(&full, &RecommendConfig::default(), None).expect("a fight");
        let dead = fight.enemy_uids[0];
        let c = fight.creatures.iter_mut().find(|c| c.id == dead.0).expect("The Lost");
        c.current_hp = 0;
        c.intent = None;
        let mut board = fixture_board(json!([enemy("THE_FORGOTTEN", 45, 2)]));
        let hand_len = py::list(&board, "hand").len();
        for i in 0..hand_len {
            board["hand"][i]["uid"] = json!(100 + i);
        }
        let (_, wire, _) =
            combat_fight_remapped(&board, &RecommendConfig::default(), None).expect("a fight");
        let snap = read_board(&board, Some(fight));
        let st = snap.rm.combat.as_ref().expect("the fight");
        let roster = Roster::of(st, py::list(&board, "enemies")).expect("the numberings part");
        let slotted = roster.engine_board(&board, st);
        let map = EntityMap::of_board(&board).expect("uids");
        let keys = engine_keys(&snap.host, &wire, &slotted, Some(&roster), &map);
        let mut aimed = 0;
        for (i, a) in snap.host.actions().iter().enumerate() {
            let k = keys[i].as_ref().expect("a key");
            if let RunAction::PlayCard { target: Some(slot), .. } = a {
                assert_eq!(*slot, 1, "the engine aims at the living slot");
                assert_eq!(k.tgt, Some(2), "{k:?}");
                aimed += 1;
            }
        }
        assert!(aimed > 0);
        // The frame's handles, in another order: the bijection pairs them.
        let mut handles: Vec<Handle> = keys
            .iter()
            .map(|k| {
                let k = k.as_ref().expect("a key");
                Handle { k: k.kind, card: k.card, tgt: k.tgt, slot: k.slot }
            })
            .collect();
        handles.reverse();
        let frame_keys: Vec<_> = handles.iter().map(|h| map.key_of_handle(h)).collect();
        let order = gate::bijection(&keys, &frame_keys).expect("one to one");
        let n = order.len();
        assert!(order.iter().enumerate().all(|(i, &c)| c == n - 1 - i));
    }

    #[test]
    fn a_select_source_names_its_opener_either_way() {
        assert_eq!(
            source_norm("TOUCH_OF_INSANITY"),
            source_norm("TouchOfInsanity")
        );
        assert_eq!(source_norm("potion:x"), "POTIONX");
    }

    /// A pick-N grid asked again after a pick: the taken cards go first and
    /// count as the earlier picks; the answer's buttons are the rest.
    #[test]
    fn a_draw_card_moved_to_the_front_takes_the_crown_only() {
        let opt = |i: i64, best: bool, p: f64| {
            json!({"action": "play", "card_index": i, "stable_idx": i, "target_index": null,
                   "label": format!("card {i}"), "prob": p, "pick_rank": i, "is_best": best})
        };
        let mut advice = json!({
            "best": {"action": "play", "card_index": 0, "label": "card 0"},
            "note": "AlphaDefect v1 (no search) · combat turn",
            "options": [opt(0, true, 0.6), opt(1, false, 0.3)],
        });
        let plan = vec![json!({"action": "play", "card_index": 1, "label": "Deep Stretch"})];
        let v = crate::draw_first::Verdict {
            draw: 1,
            moved_by: 1,
            stop: None,
            outcomes: 4,
            ms: 0.2,
        };
        mark_draw_first(&mut advice, &plan, &v);
        assert_eq!(
            advice["best"],
            json!({"action": "play", "card_index": 1, "label": "Deep Stretch"})
        );
        assert_eq!(
            advice["reordered"],
            json!({"card": "Deep Stretch", "moved_by": 1})
        );
        assert_eq!(advice["options"][1]["is_best"], json!(true));
        assert_eq!(advice["options"][0]["is_best"], json!(false));
        // The model's own probabilities stay.
        assert_eq!(advice["options"][0]["prob"], json!(0.6));
        assert!(advice["note"]
            .as_str()
            .unwrap()
            .ends_with("draw first (order proven not to matter)"));
        // Moved but not to the front: best stays.
        let mut part =
            json!({"best": {"action": "play", "card_index": 0}, "options": [opt(0, true, 0.6)]});
        let two = vec![
            json!({"action": "play", "card_index": 0, "label": "A"}),
            plan[0].clone(),
        ];
        mark_draw_first(
            &mut part,
            &two,
            &crate::draw_first::Verdict { draw: 2, ..v },
        );
        assert_eq!(part["best"]["card_index"], json!(0));
        assert_eq!(part["reordered"]["card"], json!("Deep Stretch"));
    }

    #[test]
    fn a_grids_taken_cards_replay_first() {
        let state = json!({"cards": [{"id": "B", "index": 0}, {"id": "C", "index": 1}],
                           "selected_count": 1, "selected_cards": [{"id": "A"}]});
        let out = with_selected_cards(&state);
        let ids: Vec<&Value> = py::list(&out, "cards").iter().map(|c| &c["id"]).collect();
        assert_eq!(ids, [&json!("A"), &json!("B"), &json!("C")]);
        assert_eq!(out["picked_indices"], json!([0]));
        assert_eq!(
            out["cards"][1]["index"],
            json!(0),
            "the buttons keep their index"
        );
        // Nothing taken, or picks already given: as sent.
        let plain = json!({"cards": [{"id": "B"}]});
        assert_eq!(with_selected_cards(&plain), plain);
    }

    // ─────────────── the live advisor's default rules ───────────────

    /// An environment of `pairs` only.
    fn env_of(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let pairs: Vec<(String, String)> = pairs
            .iter()
            .map(|&(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |k: &str| {
            pairs
                .iter()
                .find(|(key, _)| key == k)
                .map(|(_, v)| v.clone())
        }
    }

    /// The rules the live advisor runs under `env`, by name.
    fn live_rules(env: Env<'_>) -> Vec<&'static str> {
        let r = live_rules_cfg_from(env);
        let r35 = crate::rules35::Cfg::live_from(env);
        let noop = crate::rule_noop_select::Cfg::live_from(env).is_some();
        [
            ("lethal", r.lethal),
            ("draw_first", r.draw_first),
            ("reorder", r.reorder),
            ("swap", r.reorder && r.swap),
            ("next_lethal", r.next_lethal),
            ("veto", r35.veto),
            ("overblock", r35.overblock),
            // One switch holds both passes of `rule_noop_select`.
            ("noop_select", noop),
            ("fewest_steps", noop),
        ]
        .into_iter()
        .filter_map(|(name, on)| on.then_some(name))
        .collect()
    }

    /// The real-game advisor runs the reorder and its swaps, nothing else,
    /// unless a rule is asked for.
    #[test]
    fn the_live_advisor_runs_reorder_and_swap_only_by_default() {
        let none = env_of(&[]);
        assert_eq!(live_rules(&none), ["reorder", "swap"]);
        let r = live_rules_cfg_from(&none);
        assert!((r.budget_ms - 300.0).abs() < f64::EPSILON);
        // Budgets and unrelated switches turn no rule on.
        let budgets = env_of(&[
            ("STS2_RULES_BUDGET_MS", "60000"),
            ("STS2_RULES35_BUDGET_MS", "60000"),
            ("STS2_NOOP_SELECT_BUDGET_MS", "60000"),
            ("STS2_VETO_EQUAL", "off"),
        ]);
        assert_eq!(live_rules(&budgets), ["reorder", "swap"]);
        assert!((live_rules_cfg_from(&budgets).budget_ms - 60000.0).abs() < f64::EPSILON);
    }

    /// Every rule stays reachable: all at once, one by one, or none.
    #[test]
    fn the_live_advisors_other_rules_are_opt_in() {
        let every = [
            "lethal",
            "draw_first",
            "reorder",
            "swap",
            "next_lethal",
            "veto",
            "overblock",
            "noop_select",
            "fewest_steps",
        ];
        assert_eq!(live_rules(&env_of(&[("STS2_RULES", "all")])), every);
        assert!(live_rules(&env_of(&[("STS2_RULES", "off")])).is_empty());
        // `off` wins over any rule turned on.
        assert!(live_rules(&env_of(&[
            ("STS2_RULES", "off"),
            ("STS2_RULES_LETHAL", "on"),
            ("STS2_RULES35", "on"),
            ("STS2_NOOP_SELECT", "on"),
        ]))
        .is_empty());
        for (key, value, more) in [
            ("STS2_RULES_LETHAL", "on", &["lethal"][..]),
            ("STS2_RULES_DRAW_FIRST", "on", &["draw_first"][..]),
            ("STS2_RULES_NEXT_LETHAL", "on", &["next_lethal"][..]),
            ("STS2_RULES35", "on", &["veto", "overblock"][..]),
            ("STS2_RULES35", "veto", &["veto"][..]),
            ("STS2_RULES35", "overblock", &["overblock"][..]),
            (
                "STS2_NOOP_SELECT",
                "on",
                &["noop_select", "fewest_steps"][..],
            ),
        ] {
            let mut want = vec!["reorder", "swap"];
            want.extend_from_slice(more);
            let mut got = live_rules(&env_of(&[(key, value)]));
            got.sort_unstable();
            want.sort_unstable();
            assert_eq!(got, want, "{key}={value}");
        }
        // Rule by rule off under `all`, swaps off alone.
        let mut got = live_rules(&env_of(&[
            ("STS2_RULES", "all"),
            ("STS2_RULES_NEXT_LETHAL", "off"),
            ("STS2_RULES35", "veto"),
            ("STS2_NOOP_SELECT", "off"),
        ]));
        got.sort_unstable();
        assert_eq!(
            got,
            ["draw_first", "lethal", "reorder", "swap", "veto"],
            "all, less next-turn lethal, overblock and the fewest-actions pass"
        );
        assert_eq!(
            live_rules(&env_of(&[("STS2_RULES_SWAP", "off")])),
            ["reorder"]
        );
    }
}
