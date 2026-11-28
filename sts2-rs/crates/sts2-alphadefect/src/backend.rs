//! [`AlphaDefect`]: AlphaDefect's Fool model as an Instinct brain
//! ([`ExternalBrain`]) for the Fool on game v0.114.0.
//!
//! Each request rebuilds the run behind the screen (`graft::graft_run`, on
//! v0.114.0's rules), turns on the AlphaDefect host's engine flags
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

use fool_alphadefect_adapter::obs::Globals;
use fool_alphadefect_adapter::{configure, Host};
use serde_json::{json, Map, Value};
use sts2_advisor::graft::{self, GraftError};
use sts2_advisor::i18n::{tr, trf};
use sts2_advisor::instinct::{self, combat_form, Pick};
use sts2_advisor::instinct_advisor::{
    screen_event, Context, ExternalBrain, InstinctError, FOOL_EXTERNAL_GAME_VERSION,
};
use sts2_advisor::instinct_screens::{self as screens, CardKey, Evaluator};
use sts2_advisor::py::{self, get, truthy};
use sts2_advisor::search::RecommendConfig;
use sts2_core::run_manager::{RunAction, RunManager};
use sts2_core::GameVersion;

use crate::model::{Model, Output};

/// The model, relative to the data root.
pub const MODEL_RELPATH: &str = "data/alphadefect/fool_v32260.onnx";
/// The model's name on the wire (`advice.model`).
pub const MODEL_NAME: &str = "alphadefect-fool-v32260";
/// The note's brain tag.
const NOTE_TAG: &str = "AlphaDefect v32260 (no search)";
/// The Instinct note prefix the shared screen shaping writes.
const INSTINCT_TAG: &str = "Instinct (e2e net, no search)";

/// The model, loaded on first use.
#[derive(Debug, Default)]
struct Slot {
    loaded: bool,
    model: Option<Arc<Model>>,
    error: Option<String>,
}

/// The run being advised: its host and the screens' bookkeeping.
#[derive(Default)]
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
    /// Start over: a fresh host and fresh encoder latches.
    fn restart(&mut self, key: Option<(Value, String)>) {
        *self = Self {
            key,
            ..Self::default()
        };
        fool_alphadefect_adapter::obs::reset_run_globals();
        fool_alphadefect_adapter::obs::run::note_reset();
    }
}

/// AlphaDefect's Fool model as an Instinct brain.
pub struct AlphaDefect {
    path: PathBuf,
    /// Per-option lookahead on the screens (one step, then the value head).
    lookahead: bool,
    slot: Mutex<Slot>,
    run: Mutex<RunTrack>,
    /// The last request's first read and pick (diagnostics, the fidelity check).
    last: Mutex<Option<(Pick, Read)>>,
    /// Record the candidates' [`candidate_key`]s on each read.
    keyed: bool,
}

impl std::fmt::Debug for AlphaDefect {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlphaDefect")
            .field("path", &self.path)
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

/// The board's character is the Fool.
fn is_fool(state: &Value) -> bool {
    let c = get(get(state, "run_state"), "character");
    sts2_advisor::headless::character_display_name(c)
        .map_or_else(|| py::str_of(c), str::to_string)
        .trim()
        .eq_ignore_ascii_case("fool")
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
fn kind_mismatch(expect: &[&str], kind: &str) -> bool {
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
        let _ = probe.take_action(a.clone());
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
}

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
        }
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
    let saved = Globals::save();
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
    saved.restore();
    got.ok().and_then(Result::ok)
}

impl Evaluator for AdEvaluator<'_> {
    fn full_stock(&self) -> bool {
        // The host encodes the whole shopfront (unaffordable wares as locked
        // records), as the AlphaDefect model saw it in training.
        true
    }

    fn evaluate(&mut self, rm: &mut RunManager, expect: &[&str]) -> Result<Pick, String> {
        let t0 = Instant::now();
        configure(rm);
        self.history.apply(rm);
        if let Some(after) = &self.after_first {
            // A later position of the same request (a route hop): read on a
            // copy, leaving the run's host and latches as the first left them.
            let saved = Globals::save();
            let mut h = after.clone();
            let got = (|| {
                let f = h.observe(rm, true)?;
                let out = self.model.eval(&f.frame)?;
                pick_of(&h, &f.kind, &out, t0.elapsed().as_secs_f64() * 1000.0)
            })();
            saved.restore();
            return got;
        }
        if let Some(b) = &self.block {
            b.apply_run(rm);
        }
        let mut f = self.host.observe(rm, self.stepped)?;
        if let Some(b) = &self.block {
            b.apply_frame(&mut f.frame);
        }
        if kind_mismatch(expect, &f.kind) {
            return Err(trf(
                "the rebuilt run stands at {dtype}, not this screen",
                &[("dtype", &decision_type(&f.kind))],
            ));
        }
        let out = self.model.eval(&f.frame)?;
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

/// The estimate block: the value head, and in a fight the combat head.
fn estimate(read: &Read, state: &Value, in_fight: bool) -> Value {
    let mut e = Map::new();
    // No head reads the run's win probability: left null rather than invented.
    e.insert("p_run".into(), Value::Null);
    // The value head reads an out-of-fight deck select on its own scale (the
    // reference host's frames there read -2 to -14 between screens at +2 to
    // +3): no expected value there, rather than a misleading one.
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
        e.insert("p_fight".into(), Value::Null);
    }
    e.insert("hp_loss".into(), Value::Null);
    Value::Object(e)
}

/// Tag an Instinct-shaped answer as this model's.
fn tag(mut advice: Value, read: Option<&Read>, state: &Value, in_fight: bool) -> Value {
    if let Some(note) = advice.get("note").and_then(Value::as_str) {
        let note = match note.strip_prefix(INSTINCT_TAG) {
            Some(rest) => format!("{NOTE_TAG}{rest}"),
            None => format!("{note} · {NOTE_TAG}"),
        };
        advice["note"] = json!(note);
    }
    advice["brain"] = json!("instinct");
    advice["model"] = json!(MODEL_NAME);
    if let Some(read) = read {
        advice["estimate"] = estimate(read, state, in_fight);
    }
    advice
}

impl AlphaDefect {
    /// The brain over the model at `path` (loaded on first use).
    #[must_use]
    pub fn new(path: PathBuf) -> Self {
        Self {
            path,
            lookahead: std::env::var("STS2_ALPHADEFECT_LOOKAHEAD").map_or(true, |v| v != "0"),
            slot: Mutex::new(Slot::default()),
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

    /// The brain for a SimAdvisor: the command line's model, else
    /// [`MODEL_RELPATH`] under the data root; `None` when there is no file.
    #[must_use]
    pub fn for_data_root(root: &Path, explicit: Option<&Path>) -> Option<Self> {
        let path = explicit.map_or_else(|| root.join(MODEL_RELPATH), Path::to_path_buf);
        path.is_file().then(|| Self::new(path))
    }

    /// The model, loading it on first use.
    ///
    /// # Errors
    ///
    /// Why it did not load.
    pub fn model(&self, log: &mut Vec<(&'static str, String)>) -> Result<Arc<Model>, String> {
        let mut s = lock(&self.slot);
        if !s.loaded {
            s.loaded = true;
            let t0 = Instant::now();
            match Model::load(&self.path) {
                Ok(m) => {
                    log.push((
                        "info",
                        format!(
                            "alphadefect: loaded {} ({:.1}s)",
                            self.path.display(),
                            t0.elapsed().as_secs_f64()
                        ),
                    ));
                    s.model = Some(Arc::new(m));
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
        model: &Model,
        t: &mut RunTrack,
        state: &Value,
        advice_for: &str,
        ctx: Context<'_>,
    ) -> Result<Value, InstinctError> {
        let version = FOOL_EXTERNAL_GAME_VERSION;
        match advice_for {
            "combat_action" => return self.combat(model, t, state, ctx),
            "card_select" if !get(state, "combat").is_null() => {
                return Err(unavailable(tr(
                    "AlphaDefect does not read in-fight choices yet",
                )))
            }
            "card_reward" if sts2_advisor::screen_advice::is_fight_offer(state) => {
                return Err(unavailable(tr(
                    "AlphaDefect does not read in-fight choices yet",
                )))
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
                    advice["note"] = json!(format!("{NOTE_TAG} · the chest's one relic"));
                    return Ok(tag(advice, None, state, false));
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
        if let (Some(r), Some(p)) = (&read, ev.pick.take()) {
            *lock(&self.last) = Some((p, r.clone()));
        }
        if read.is_some() {
            t.observed = true;
        }
        let advice = out?;
        let mut advice = tag(advice, read.as_ref(), state, false);
        if let Some(read) = &read {
            annotate_screen(&mut advice, read);
        }
        Ok(advice)
    }

    /// A `combat_action` board.
    fn combat(
        &self,
        model: &Model,
        t: &mut RunTrack,
        state: &Value,
        ctx: Context<'_>,
    ) -> Result<Value, InstinctError> {
        use sts2_advisor::instinct_combat::{combat_fight_remapped, enter_live_combat, room_kind};
        let (mut rm, _notes) = graft::graft_run(state, FOOL_EXTERNAL_GAME_VERSION)?;
        configure(&mut rm);
        let default_cfg = RecommendConfig::default();
        let cfg = ctx.cfg.unwrap_or(&default_cfg);
        let (mut fight, wire, _remap) = combat_fight_remapped(state, cfg, ctx.mirror)
            .map_err(|e| InstinctError::Failed("ValueError".into(), e.to_string()))?;
        restore_pets(&mut fight, state);
        let room = room_kind(state);
        enter_live_combat(&mut rm, fight, state, room);
        let (pick, read) = self.read_fight(model, t, state, &mut rm, room)?;
        let advice = sts2_advisor::combat_advice::instinct_combat_advice(&pick, state, &wire)
            .map_err(unavailable)?;
        let mut advice = tag(advice, Some(&read), state, true);
        annotate_combat(&mut advice, &read, &pick.probs);
        let best = get(&advice, "best").clone();
        match combat_plan(model, &t.host, &rm, state, &wire, &pick, &best) {
            Ok(plan) if !plan.is_empty() => advice["plan"] = Value::Array(plan),
            _ => {}
        }
        advice["timing_ms"] = json!({"model": py::round(read.ms_model, 1)});
        Ok(advice)
    }
}

impl AlphaDefect {
    /// The model on the grafted run `rm`, standing in its fight.
    fn read_fight(
        &self,
        model: &Model,
        t: &mut RunTrack,
        state: &Value,
        rm: &mut RunManager,
        room: sts2_core::runstate::RoomType,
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
        let mut ev = AdEvaluator::new(model, &mut t.host, stepped, false);
        ev.history = history;
        ev.block = crate::overrides::Block::of(state);
        ev.keyed = self.keyed;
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
        let model = self.model(log).map_err(unavailable)?;
        let _tables = sts2_e2e::build::Scope::enter(GameVersion::V0_114_0);
        let mut guard = lock(&self.run);
        let t = Self::track_for(&mut guard, state);
        t.note_request(state, "combat_action");
        let (mut rm, _notes) = graft::graft_run(state, FOOL_EXTERNAL_GAME_VERSION)?;
        configure(&mut rm);
        let room = sts2_advisor::instinct_combat::room_kind(state);
        sts2_advisor::instinct_combat::enter_live_combat(&mut rm, fight, state, room);
        let out = self.read_fight(&model, t, state, &mut rm, room);
        t.last_screen = Some("combat_action".into());
        out
    }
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

/// The model's greedy rollout through this turn, mapped onto the hand
/// (`instinct_combat::combat_plan`'s walk, on the AlphaDefect host).
fn combat_plan(
    model: &Model,
    host: &Host,
    rm: &RunManager,
    state: &Value,
    wire: &Value,
    pick: &Pick,
    best: &Value,
) -> Result<Vec<Value>, String> {
    use sts2_advisor::turn_plan::{first_step, same_move, PlanWalk, MAX_PLAN_STEPS};
    use sts2_core::parity::combat_state_to_bridge_state;
    if !best.is_object() {
        return Ok(Vec::new());
    }
    let lone = first_step(best, state);
    let alone = || lone.clone().into_iter().collect::<Vec<_>>();
    let saved = Globals::save();
    let got = std::panic::catch_unwind(AssertUnwindSafe(|| -> Result<Vec<Value>, String> {
        let mut walk = PlanWalk::new(wire, state);
        let mut sim = rm.clone();
        let mut h = host.clone();
        let mut choice = pick.best;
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
            if walk.done || a == RunAction::EndTurn {
                break;
            }
            let before = sim
                .combat
                .as_ref()
                .map_or_else(|| json!({}), combat_state_to_bridge_state);
            if h.step(&mut sim, choice).is_err() {
                walk.steps.pop();
                break;
            }
            let Some(after) = sim.combat.as_ref().filter(|s| !s.is_over) else {
                break;
            };
            let result = sts2_wire::emit::pending_choice(after).map(|_| "pending_choice");
            walk.advance(
                &action,
                &before,
                &combat_state_to_bridge_state(after),
                result,
            );
            if walk.done {
                break;
            }
            let f = h.observe(&mut sim, true)?;
            if f.kind != "Combat" {
                break;
            }
            choice = model.eval(&f.frame)?.argmax();
        }
        Ok(if walk.steps.is_empty() {
            alone()
        } else {
            walk.steps
        })
    }));
    saved.restore();
    got.unwrap_or_else(|_| Err("the plan's rollout panicked".into()))
}

impl ExternalBrain for AlphaDefect {
    fn capabilities(&self, log: &mut Vec<(&'static str, String)>) -> Vec<Value> {
        if self.model(log).is_ok() {
            vec![json!({"character": "Fool", "game_version": FOOL_EXTERNAL_GAME_VERSION})]
        } else {
            Vec::new()
        }
    }

    fn plays(&self, state: &Value) -> bool {
        is_fool(state)
            && sts2_advisor::headless::game_version(state).ok().flatten()
                == Some(FOOL_EXTERNAL_GAME_VERSION)
    }

    fn advise(
        &self,
        state: &Value,
        advice_for: &str,
        ctx: Context<'_>,
        log: &mut Vec<(&'static str, String)>,
    ) -> Result<Value, InstinctError> {
        let model = self.model(log).map_err(unavailable)?;
        if sts2_advisor::instinct_advisor::is_coop(state) {
            return Err(unavailable(tr("AlphaDefect plays single-player runs only")));
        }
        let _tables = sts2_e2e::build::Scope::enter(GameVersion::V0_114_0);
        let mut guard = lock(&self.run);
        let t = Self::track_for(&mut guard, state);
        t.note_request(state, advice_for);
        let out = std::panic::catch_unwind(AssertUnwindSafe(|| {
            self.dispatch(&model, t, state, advice_for, ctx)
        }));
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

    fn reset(&self, reason: &str) -> Option<String> {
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
mod tests {
    use super::*;

    /// A pick-N grid asked again after a pick: the taken cards go first and
    /// count as the earlier picks; the answer's buttons are the rest.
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
}
