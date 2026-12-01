//! The segment search on the fight net in the live advisor: `run_eval
//! --fight-net` (and `boss2_eval` policy C) brought to `SimAdvisor`.
//!
//! Off unless `STS2_FIGHT_NET` names a fight net (`FNN1`/`FNN2`/`FNN3`); then
//! it stands in for the AD search ([`crate::ad_live`]) as `run_eval` does
//! (the two never run together). A net that does not load, or a setting that
//! does not parse, leaves it off with a log line: the AD search answers as
//! before.
//!
//! As in `run_eval`, after every combat rule: a fight turn (no in-fight
//! choice open) in a wanted room whose model read is unsure
//! ([`crate::ad_search::gated`]) is searched ([`segment::search_net`]); a
//! line it changes takes the crown, and its later moves are followed while
//! they are candidates where they come. A followed move is recognised by the
//! position it was planned for ([`fingerprint`]): a board the line did not
//! foresee (another move was played, a draw went otherwise) drops the line
//! and searches again. The same position asked again gets the same answer
//! without a second search.
//!
//! The panel's record is `advice.seg_search`: what was searched, why the
//! move changed or did not (`why`: the paired gain against the adaptive
//! margin `tau_eff`), the leaf utilities (`u_best`/`u_greedy`, the `FNN3`
//! LCB `u_mean − lcb_beta·u_std` when the net is an ensemble; the AD's
//! values when `STS2_SEG_AD_TOP_K` > 0 re-values the shortlist, `u_kind`
//! `"ad_cascade"`), the front sizes and the time.
//!
//! Settings (environment; `run_eval`'s defaults: `NetCfg::default()` with
//! `screen` 4096 and `pot_cost` 0):
//!
//! ```text
//! STS2_FIGHT_NET=PATH            the net (relative: the data root first); unset/off: off
//! STS2_SEG_PRESET=default|g1a    the base NetCfg (g1a: NetCfg::g1a_full)
//! STS2_SEG_MARGIN=F              margin (finite)
//! STS2_SEG_FRONT_MARGIN_K=F      front-size-adaptive margin coefficient (>= 0)
//! STS2_SEG_LCB_BETA=F            FNN3 ensemble pessimism (>= 0)
//! STS2_SEG_HP_WEIGHT=F           end-HP weight in the legacy utility ([0, 1])
//! STS2_SEG_FRONT=hybrid|exact|legacy
//! STS2_SEG_SCREEN=N STS2_SEG_REFINE=N STS2_SEG_WORLDS=N STS2_SEG_SCREEN_WORLDS=N
//! STS2_SEG_NODE_CAP=N STS2_SEG_Z=F STS2_SEG_POT_COST=F
//! STS2_SEG_BOUNDARY=legacy|act3-boss2|file:PATH   (only at the act-3 second boss)
//! STS2_SEG_PESSIMISM_POT=F
//! STS2_SEG_AD_TOP_K=N            two-stage cascade: the net screens, the AD
//!                                re-values greedy + the top N (0: net only, default;
//!                                at most MAX_AD_TOP_K and below STS2_SEG_SCREEN)
//! STS2_SEG_ROOMS=boss,elite|boss|elite|all        (default boss,elite)
//! STS2_SEG_FOLLOW=on|off         follow a changed line (default on)
//! STS2_SEG_LOG=1                 each decision's record as one stderr line
//! ```

use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use fool_alphadefect_adapter::obs::Globals;
use fool_alphadefect_adapter::Host;
use serde_json::{json, Value};
use sts2_advisor::display_names::Names;
use sts2_advisor::py;
use sts2_advisor::serve::{LogLevel, Logger};
use sts2_core::run_manager::{Phase, RunManager};
use sts2_core::runstate::RoomType;
use sts2_core::CombatState;

use crate::ad_live::{add_note, frame_of, position_seed};
use crate::ad_search::{self, first_index, frame_keys};
use crate::backend::Read;
use crate::boundary_utility::BoundaryArg;
use crate::fight_nnue::Net;
use crate::front::FrontMode;
use crate::model::Model;
use crate::rules35::{crown, name_steps, step_of};
use crate::segment::{self, Move, NetCfg};

/// Which fights are searched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rooms {
    pub boss: bool,
    pub elite: bool,
    pub monster: bool,
}

impl Rooms {
    /// `boss,elite` (default), `boss`, `elite`, `monster`, `all`, comma-joined.
    ///
    /// # Errors
    ///
    /// Another name.
    pub fn parse(s: &str) -> Result<Self, String> {
        let mut r = Self { boss: false, elite: false, monster: false };
        for p in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            match p {
                "boss" => r.boss = true,
                "elite" => r.elite = true,
                "monster" => r.monster = true,
                "all" => r = Self { boss: true, elite: true, monster: true },
                o => return Err(format!("STS2_SEG_ROOMS: boss|elite|monster|all, not {o}")),
            }
        }
        if !(r.boss || r.elite || r.monster) {
            return Err("STS2_SEG_ROOMS: no room".into());
        }
        Ok(r)
    }

    #[must_use]
    pub fn wants(self, room: RoomType) -> bool {
        match room {
            RoomType::Boss => self.boss,
            RoomType::Elite => self.elite,
            RoomType::Monster => self.monster,
            _ => false,
        }
    }

    fn name(self) -> String {
        let mut v = Vec::new();
        for (on, n) in [(self.boss, "boss"), (self.elite, "elite"), (self.monster, "monster")] {
            if on {
                v.push(n);
            }
        }
        v.join(",")
    }
}

impl Default for Rooms {
    fn default() -> Self {
        Self { boss: true, elite: true, monster: false }
    }
}

/// The parsed settings (no net loaded yet).
#[derive(Clone, Debug)]
pub struct Settings {
    pub net: PathBuf,
    pub cfg: NetCfg,
    pub boundary: BoundaryArg,
    pub rooms: Rooms,
    pub follow: bool,
    pub preset: &'static str,
}

/// The largest `STS2_SEG_AD_TOP_K`: each re-valued leaf costs an AD
/// evaluation per world, so the live search stays within a turn's budget.
pub const MAX_AD_TOP_K: usize = 64;

/// What the leaf utilities in `advice.seg_search` are: the AD's values when
/// the cascade re-values the shortlist, else the net's (LCB or mean).
#[must_use]
pub fn u_kind(cfg: &NetCfg, fnn3: bool) -> &'static str {
    if cfg.ad_top_k > 0 {
        "ad_cascade"
    } else if fnn3 && cfg.lcb_beta > 0.0 {
        "lcb"
    } else {
        "mean"
    }
}

/// `run_eval --fight-net`'s base configuration.
#[must_use]
pub fn base_cfg(g1a: bool) -> NetCfg {
    let preset = if g1a { NetCfg::g1a_full() } else { NetCfg::default() };
    NetCfg { screen: 4096, pot_cost: 0.0, ..preset }
}

impl Settings {
    /// The settings from `get` (the environment in the advisor): `None`
    /// when `STS2_FIGHT_NET` is unset, empty, `off` or `0`.
    ///
    /// # Errors
    ///
    /// A value that does not parse or is out of range.
    pub fn parse(get: impl Fn(&str) -> Option<String>) -> Result<Option<Self>, String> {
        let Some(net) = get("STS2_FIGHT_NET").map(|v| v.trim().to_string()) else {
            return Ok(None);
        };
        if net.is_empty() || net == "off" || net == "0" {
            return Ok(None);
        }
        fn num<T: std::str::FromStr>(k: &str, v: Option<String>) -> Result<Option<T>, String> {
            v.map(|v| v.trim().parse::<T>().map_err(|_| format!("{k}: not a number: {v}")))
                .transpose()
        }
        let preset = match get("STS2_SEG_PRESET").as_deref().map(str::trim) {
            None | Some("" | "default") => "default",
            Some("g1a") => "g1a",
            Some(o) => return Err(format!("STS2_SEG_PRESET: default|g1a, not {o}")),
        };
        let mut cfg = base_cfg(preset == "g1a");
        let g = |k: &str| get(k);
        if let Some(x) = num::<f64>("STS2_SEG_MARGIN", g("STS2_SEG_MARGIN"))? {
            cfg.margin = x;
        }
        if let Some(x) = num::<f64>("STS2_SEG_FRONT_MARGIN_K", g("STS2_SEG_FRONT_MARGIN_K"))? {
            cfg.front_margin_k = x;
        }
        if let Some(x) = num::<f32>("STS2_SEG_LCB_BETA", g("STS2_SEG_LCB_BETA"))? {
            cfg.lcb_beta = x;
        }
        if let Some(x) = num::<f32>("STS2_SEG_HP_WEIGHT", g("STS2_SEG_HP_WEIGHT"))? {
            cfg.hp_weight = x;
        }
        if let Some(x) = num::<usize>("STS2_SEG_SCREEN", g("STS2_SEG_SCREEN"))? {
            cfg.screen = x;
        }
        if let Some(x) = num::<usize>("STS2_SEG_REFINE", g("STS2_SEG_REFINE"))? {
            cfg.refine = x;
        }
        if let Some(x) = num::<u32>("STS2_SEG_WORLDS", g("STS2_SEG_WORLDS"))? {
            cfg.worlds = x;
        }
        if let Some(x) = num::<u32>("STS2_SEG_SCREEN_WORLDS", g("STS2_SEG_SCREEN_WORLDS"))? {
            cfg.screen_worlds = x;
        }
        if let Some(x) = num::<usize>("STS2_SEG_NODE_CAP", g("STS2_SEG_NODE_CAP"))? {
            cfg.node_cap = x;
        }
        if let Some(x) = num::<f64>("STS2_SEG_Z", g("STS2_SEG_Z"))? {
            cfg.z = x;
        }
        if let Some(x) = num::<f64>("STS2_SEG_POT_COST", g("STS2_SEG_POT_COST"))? {
            cfg.pot_cost = x;
        }
        if let Some(x) = num::<f32>("STS2_SEG_PESSIMISM_POT", g("STS2_SEG_PESSIMISM_POT"))? {
            cfg.pessimism_pot = x;
        }
        if let Some(x) = num::<usize>("STS2_SEG_AD_TOP_K", g("STS2_SEG_AD_TOP_K"))? {
            cfg.ad_top_k = x;
        }
        if let Some(v) = g("STS2_SEG_FRONT") {
            cfg.front = FrontMode::parse(v.trim()).map_err(|e| format!("STS2_SEG_FRONT: {e}"))?;
        }
        let boundary = match g("STS2_SEG_BOUNDARY") {
            Some(v) if !v.trim().is_empty() => {
                BoundaryArg::parse(v.trim()).map_err(|e| format!("STS2_SEG_BOUNDARY: {e}"))?
            }
            _ => BoundaryArg::Legacy,
        };
        let rooms = match g("STS2_SEG_ROOMS") {
            Some(v) if !v.trim().is_empty() => Rooms::parse(v.trim())?,
            _ => Rooms::default(),
        };
        let follow = match g("STS2_SEG_FOLLOW").as_deref().map(str::trim) {
            None | Some("" | "on" | "1") => true,
            Some("off" | "0") => false,
            Some(o) => return Err(format!("STS2_SEG_FOLLOW: on|off, not {o}")),
        };
        // The same checks as run_eval's and boss2_eval's flags.
        if !cfg.margin.is_finite() {
            return Err("STS2_SEG_MARGIN must be finite".into());
        }
        if !(cfg.front_margin_k.is_finite() && cfg.front_margin_k >= 0.0) {
            return Err("STS2_SEG_FRONT_MARGIN_K must be finite and nonnegative".into());
        }
        if !(cfg.lcb_beta.is_finite() && cfg.lcb_beta >= 0.0) {
            return Err("STS2_SEG_LCB_BETA must be finite and nonnegative".into());
        }
        if !(0.0..=1.0).contains(&cfg.hp_weight) {
            return Err("STS2_SEG_HP_WEIGHT must be in [0, 1]".into());
        }
        if !(cfg.z.is_finite() && cfg.pot_cost.is_finite() && cfg.pessimism_pot.is_finite()) {
            return Err("STS2_SEG_Z / POT_COST / PESSIMISM_POT must be finite".into());
        }
        if cfg.screen == 0 || cfg.worlds == 0 || cfg.refine == 0 || cfg.node_cap == 0 {
            return Err("STS2_SEG_SCREEN / REFINE / WORLDS / NODE_CAP must be positive".into());
        }
        if cfg.ad_top_k > MAX_AD_TOP_K || (cfg.ad_top_k > 0 && cfg.ad_top_k >= cfg.screen) {
            return Err(format!(
                "STS2_SEG_AD_TOP_K must be in [0, {MAX_AD_TOP_K}] and below STS2_SEG_SCREEN ({})",
                cfg.screen
            ));
        }
        Ok(Some(Self { net: net.into(), cfg, boundary, rooms, follow, preset }))
    }

    /// The settings and their summary, as the panel shows them.
    #[must_use]
    pub fn describe(&self) -> Value {
        json!({
            "preset": self.preset,
            "margin": self.cfg.margin,
            "front_margin_k": self.cfg.front_margin_k,
            "lcb_beta": py::round(f64::from(self.cfg.lcb_beta), 4),
            "hp_weight": py::round(f64::from(self.cfg.hp_weight), 4),
            "front": format!("{:?}", self.cfg.front).to_lowercase(),
            "screen": self.cfg.screen,
            "refine": self.cfg.refine,
            "worlds": self.cfg.worlds,
            "z": self.cfg.z,
            "pot_cost": self.cfg.pot_cost,
            "ad_top_k": self.cfg.ad_top_k,
            "boundary": self.boundary.name(),
            "rooms": self.rooms.name(),
            "follow": self.follow,
        })
    }
}

/// The settings with their net loaded.
pub struct Live {
    pub settings: Settings,
    pub path: PathBuf,
    pub net: Net,
    /// The act-3 second boss's utility (`STS2_SEG_BOUNDARY`), resolved.
    pub boundary: Option<Arc<crate::boundary_utility::BoundaryUtility>>,
    pub summary: Value,
}

impl Live {
    /// Load the net of `s` (a relative path: under `root` when it is there).
    ///
    /// # Errors
    ///
    /// The net or the boundary table does not load.
    pub fn load(s: Settings, root: Option<&Path>) -> Result<Self, String> {
        let path = match root {
            Some(r) if s.net.is_relative() && r.join(&s.net).is_file() => r.join(&s.net),
            _ => s.net.clone(),
        };
        let net = Net::load(&path)?;
        let boundary = s.boundary.resolve()?;
        let mut summary = s.describe();
        summary["net"] = json!(path.display().to_string());
        summary["format"] = json!(if net.is_fnn3() { "FNN3" } else { "FNN1/FNN2" });
        summary["k_heads"] = json!(net.k_heads());
        summary["u_kind"] = json!(u_kind(&s.cfg, net.is_fnn3()));
        Ok(Self { settings: s, path, net, boundary, summary })
    }
}

static LIVE: OnceLock<Option<Live>> = OnceLock::new();

/// Read the settings and load the net once (the factory calls it with the
/// data root and the advisor's log; the first [`enabled`] call does it
/// without them otherwise). Off, with a warning, when anything fails.
pub fn init(root: Option<&Path>, log: Option<&Logger>) -> bool {
    LIVE.get_or_init(|| {
        let say = |lvl: LogLevel, msg: String| {
            if let Some(l) = log {
                l(lvl, "realgame_alphadefect", &msg);
            } else {
                eprintln!("{msg}");
            }
        };
        match Settings::parse(|k| std::env::var(k).ok()) {
            Ok(None) => None,
            Err(e) => {
                say(LogLevel::Warning, format!("segment search off (AD search instead): {e}"));
                None
            }
            Ok(Some(s)) => match Live::load(s, root) {
                Ok(l) => {
                    say(LogLevel::Info, format!("segment search on, fight net: {}", l.summary));
                    Some(l)
                }
                Err(e) => {
                    say(
                        LogLevel::Warning,
                        format!("segment search off (AD search instead): fight net: {e}"),
                    );
                    None
                }
            },
        }
    })
    .is_some()
}

/// Whether the segment search answers (a fight net loaded).
#[must_use]
pub fn enabled() -> bool {
    init(None, None)
}

fn live() -> Option<&'static Live> {
    LIVE.get().and_then(Option::as_ref)
}

// ── the line followed across requests ──

/// A card as the board shows it: no uid, and no `energy_spent` (what its
/// last play cost: the engine keeps it on a played card, the mod's board
/// does not send it, so a rebuilt discard pile has it at 0).
fn shown_card(s: &CombatState, u: sts2_core::CardUid) -> Option<u64> {
    let mut c = *sts2_core::card_by_uid(&s.cards, u)?;
    c.uid = sts2_core::CardUid::new(1)?;
    c.energy_spent = 0;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    c.hash(&mut h);
    Some(h.finish())
}

/// The position a move was planned for, as the mod's board shows it (so
/// the line's own forecast, played on the engine, and the next request's
/// rebuild agree): the piles as multisets and the hand in order (a move
/// names its hand index) by [`shown_card`], the orbs, the potions, the
/// energy, the round, each enemy's HP and block, the dominance features
/// ([`segment::features`]), an open choice.
#[must_use]
pub fn fingerprint(s: &CombatState) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let p = &s.player;
    let hand: Vec<Option<u64>> = p.hand.iter().map(|&u| shown_card(s, u)).collect();
    hand.hash(&mut h);
    for pile in [&p.draw, &p.discard, &p.exhaust] {
        let mut v: Vec<Option<u64>> = pile.iter().map(|&u| shown_card(s, u)).collect();
        v.sort_unstable();
        v.hash(&mut h);
    }
    p.orbs.slots.as_slice().hash(&mut h);
    let mut pots: Vec<String> = p.potions.iter().map(|k| format!("{k:?}")).collect();
    pots.sort();
    pots.hash(&mut h);
    segment::features(s).hash(&mut h);
    (s.round, s.player.energy, s.player.stars).hash(&mut h);
    for &u in &s.enemy_uids {
        if let Some(c) = sts2_core::creature_by_id(&s.creatures, u.0) {
            (c.current_hp, c.block).hash(&mut h);
        }
    }
    s.pending_choice.as_ref().map(|p| (p.options.len(), p.picked.len())).hash(&mut h);
    h.finish()
}

/// The last searched position and its line.
struct Pending {
    /// The position of the last answer, and that answer: the host
    /// candidate crowned (`None`: the advice as the rules left it) and the
    /// record shown.
    at: u64,
    crowned: Option<usize>,
    record: Value,
    /// The line's later moves, each with the position it was planned for.
    line: Vec<(u64, Move)>,
}

static PENDING: Mutex<Option<Pending>> = Mutex::new(None);

fn pending() -> std::sync::MutexGuard<'static, Option<Pending>> {
    PENDING.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// `line` (the moves after `first`) played on copies of the host and the
/// run: each move with the position it was planned for, while each is a
/// candidate where it comes (a lone forced candidate in between is taken).
#[must_use]
pub fn plan_positions(host: &Host, rm: &RunManager, first: usize, line: &[Move]) -> Vec<(u64, Move)> {
    let g = Globals::save();
    let mut out = Vec::new();
    let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut h = host.clone();
        let mut r = rm.clone();
        if h.step(&mut r, first).is_err() {
            return;
        }
        'line: for m in line {
            for _ in 0..16 {
                let Ok(f) = h.observe(&mut r, true) else { break 'line };
                let Some(c) = r.combat.as_ref().filter(|c| !c.is_over) else { break 'line };
                if r.phase() != Phase::Combat || f.choices.is_empty() {
                    break 'line;
                }
                let fp = fingerprint(c);
                if let Some(i) = segment::host_move(&h, &r, m) {
                    out.push((fp, m.clone()));
                    if h.step(&mut r, i).is_err() {
                        break 'line;
                    }
                    continue 'line;
                }
                if f.choices.len() != 1 || h.step(&mut r, 0).is_err() {
                    break 'line;
                }
            }
            break;
        }
    }));
    g.restore();
    if got.is_err() {
        out.clear();
    }
    out
}

/// Crown host candidate `c` and show the plan from it along `forced`.
#[allow(clippy::too_many_arguments)]
fn crown_line(
    advice: &mut Value,
    model: &Model,
    host: &Host,
    rm: &RunManager,
    state: &Value,
    wire: &Value,
    c: usize,
    forced: &[Move],
    names: &Names,
) -> Option<Value> {
    let step = step_of(host, wire, state, c)?;
    crown(advice, &step);
    let mut plan =
        crate::backend::plan_rollout_forced(model, host, rm, state, wire, c, &step, forced)
            .map_or_else(|_| Vec::new(), |p| p.steps);
    if plan.is_empty() {
        plan = vec![step.clone()];
    }
    name_steps(&mut plan, names);
    advice["plan"] = Value::Array(plan);
    Some(step)
}

/// Why the search kept or changed the move (`gain` the paired mean gain of
/// the best refined leaf over the greedy one, `tau_eff` the adaptive margin).
fn why(out: &segment::SegOut, st: &segment::NetStats, gain: f64, tau_eff: f64) -> &'static str {
    if out.capped {
        "walk capped"
    } else if out.changed && out.sure_win && out.screened == 1 {
        "sure win line"
    } else if out.changed {
        "gain above margin and z·se"
    } else if out.screened <= 1 || st.valued == 0 {
        "single leaf"
    } else if gain <= 0.0 {
        "greedy leaf best"
    } else if gain <= tau_eff {
        "gain below margin"
    } else {
        "gain below z·se"
    }
}

/// Whether every decision's record goes to stderr as one line
/// (`STS2_SEG_LOG=1`).
fn log_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("STS2_SEG_LOG").is_ok_and(|v| v == "1" || v == "on"))
}

/// Search the position (or follow the line) and crown the search's move if
/// it differs (`advice` as the rules left it). Only when [`enabled`].
#[allow(clippy::too_many_arguments)]
pub fn apply(
    advice: &mut Value,
    timing: &mut Value,
    model: &Model,
    host: &Host,
    rm: &RunManager,
    state: &Value,
    wire: &Value,
    read: &Read,
    room: RoomType,
    names: &Names,
) {
    apply_inner(advice, timing, model, host, rm, state, wire, read, room, names);
    if log_on() {
        if let Some(rec) = advice.get("seg_search") {
            let mut line = rec.clone();
            if let Some(o) = line.as_object_mut() {
                o.remove("cfg");
                o.insert("best".into(), advice.get("best").cloned().unwrap_or(Value::Null));
            }
            eprintln!("seg_search {line}");
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn apply_inner(
    advice: &mut Value,
    timing: &mut Value,
    model: &Model,
    host: &Host,
    rm: &RunManager,
    state: &Value,
    wire: &Value,
    read: &Read,
    room: RoomType,
    names: &Names,
) {
    let Some(live) = live() else { return };
    let s = &live.settings;
    let Some(combat) = rm.combat.as_ref().filter(|c| !c.is_over) else {
        *pending() = None;
        return;
    };
    if !s.rooms.wants(room) {
        *pending() = None;
        return;
    }
    let probs = read.out.probs();
    if probs.len() < 2 {
        return;
    }
    let here = fingerprint(combat);
    let mut guard = pending();
    // The same position asked again: the same answer.
    if let Some(p) = guard.as_ref().filter(|p| p.at == here) {
        let mut rec = p.record.clone();
        rec["cached"] = json!(true);
        if let Some(c) = p.crowned {
            let forced: Vec<Move> = p.line.iter().map(|(_, m)| m.clone()).collect();
            if crown_line(advice, model, host, rm, state, wire, c, &forced, names).is_none() {
                rec["crown_failed"] = json!(true);
            }
        }
        advice["seg_search"] = rec;
        return;
    }
    // A move of the line planned for this position.
    let mut lost = false;
    if let Some(p) = guard.as_mut() {
        if s.follow {
            if let Some(j) = p.line.iter().position(|(fp, _)| *fp == here) {
                let m = p.line[j].1.clone();
                if let Some(c) = segment::host_move(host, rm, &m) {
                    let rest: Vec<(u64, Move)> = p.line.split_off(j + 1);
                    let forced: Vec<Move> = rest.iter().map(|(_, m)| m.clone()).collect();
                    let greedy = read.out.argmax();
                    let label = |c: usize| {
                        step_of(host, wire, state, c).map_or(Value::Null, |s| s["label"].clone())
                    };
                    let mut rec = json!({
                        "ran": false, "followed": true, "changed": c != greedy,
                        "pick": label(c), "model": label(greedy),
                        "left": rest.len(), "cfg": live.summary,
                    });
                    if crown_line(advice, model, host, rm, state, wire, c, &forced, names).is_some() {
                        add_note(advice, &format!("segment line: {}", py::str_of(&rec["pick"])));
                    } else {
                        rec["crown_failed"] = json!(true);
                    }
                    advice["seg_search"] = rec.clone();
                    *guard = Some(Pending { at: here, crowned: Some(c), record: rec, line: rest });
                    return;
                }
            }
        }
        lost = !p.line.is_empty();
    }
    *guard = None;
    // A fight turn the model is unsure of (run_eval's gate).
    if combat.pending_choice.is_some() {
        return;
    }
    let root = frame_of(read);
    if !ad_search::gated(&probs, &ad_search::Cfg::default()) {
        advice["seg_search"] = json!({"ran": false, "why": "model sure", "line_lost": lost});
        return;
    }
    if first_index(&frame_keys(&root)).len() <= 1 {
        advice["seg_search"] = json!({"ran": false, "why": "one move kind", "line_lost": lost});
        return;
    }
    let mut cfg = NetCfg { boundary: None, ..s.cfg.clone() };
    let act3_boss2 = rm.run_state.act_index == 3
        && room == RoomType::Boss
        && rm.run_state.at_second_boss_point();
    if act3_boss2 {
        cfg.boundary = live.boundary.clone();
    }
    let dec = position_seed(&root);
    let t0 = Instant::now();
    let got = {
        let g = Globals::save();
        let r = segment::search_net(host, rm, &probs, model, &live.net, dec, &cfg);
        g.restore();
        r
    };
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    timing["seg_search"] = json!(py::round(ms, 1));
    let (out, st) = match got {
        Ok(x) => x,
        Err(e) => {
            advice["seg_search"] = json!({"ran": false, "why": e, "ms": py::round(ms, 1)});
            return;
        }
    };
    let label =
        |c: usize| step_of(host, wire, state, c).map_or(Value::Null, |s| s["label"].clone());
    let gain = st.best_u - st.greedy_u;
    let tau_eff = segment::adaptive_margin(cfg.margin, cfg.front_margin_k, out.screened);
    let mut rec = json!({
        "ran": true,
        "changed": out.changed,
        "why": why(&out, &st, gain, tau_eff),
        "pick": label(out.best),
        "model": label(out.greedy),
        "u_best": py::round(st.best_u, 4),
        "u_greedy": py::round(st.greedy_u, 4),
        "u_kind": u_kind(&cfg, live.net.is_fnn3()),
        "ad_top_k": cfg.ad_top_k,
        "gain": py::round(gain, 4),
        "tau_eff": py::round(tau_eff, 4),
        "front": out.front, "screened": out.screened, "leaves": out.leaves,
        "nodes": out.nodes, "evals": out.evals, "capped": out.capped,
        "won_line": out.won_line, "sure_win": out.sure_win,
        "line_len": out.line.len(),
        "act3_boss2": act3_boss2,
        "line_lost": lost,
        "ms": py::round(ms, 1),
        "ms_walk": py::round(st.walk_ms, 1),
        "ms_screen": py::round(st.screen_ms, 1),
        "ms_refine": py::round(st.refine_ms, 1),
        "cfg": live.summary,
    });
    if !out.changed {
        if !out.capped && out.screened > 1 {
            add_note(advice, &format!("segment search: model move kept ({} leaves)", out.screened));
        }
        advice["seg_search"] = rec.clone();
        *guard = Some(Pending { at: here, crowned: None, record: rec, line: Vec::new() });
        return;
    }
    let tail: Vec<Move> = out.line.iter().skip(1).cloned().collect();
    let line = if s.follow { plan_positions(host, rm, out.best, &tail) } else { Vec::new() };
    let forced: Vec<Move> = line.iter().map(|(_, m)| m.clone()).collect();
    match crown_line(advice, model, host, rm, state, wire, out.best, &forced, names) {
        Some(step) => {
            let note = format!(
                "segment search: {} instead of {} (gain {:.3} > tau {:.3}, front {})",
                py::str_of(&step["label"]),
                py::str_of(&rec["model"]),
                gain,
                tau_eff,
                out.screened
            );
            add_note(advice, &note);
        }
        None => rec["crown_failed"] = json!(true),
    }
    rec["followable"] = json!(line.len());
    advice["seg_search"] = rec.clone();
    *guard = Some(Pending { at: here, crowned: Some(out.best), record: rec, line });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn parse(kv: &[(&str, &str)]) -> Result<Option<Settings>, String> {
        let m: HashMap<String, String> =
            kv.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())).collect();
        Settings::parse(|k| m.get(k).cloned())
    }

    #[test]
    fn off_without_a_net() {
        assert!(parse(&[]).unwrap().is_none());
        assert!(parse(&[("STS2_FIGHT_NET", "")]).unwrap().is_none());
        assert!(parse(&[("STS2_FIGHT_NET", "off")]).unwrap().is_none());
        // Settings alone do not turn it on.
        assert!(parse(&[("STS2_SEG_MARGIN", "0.05")]).unwrap().is_none());
    }

    #[test]
    fn defaults_are_run_evals() {
        let s = parse(&[("STS2_FIGHT_NET", "n.bin")]).unwrap().unwrap();
        let d = NetCfg::default();
        assert_eq!(s.cfg.screen, 4096);
        assert_eq!(s.cfg.pot_cost, 0.0);
        assert_eq!(s.cfg.margin, d.margin);
        assert_eq!(s.cfg.lcb_beta, d.lcb_beta);
        assert_eq!(s.cfg.hp_weight, d.hp_weight);
        assert_eq!(s.cfg.front, FrontMode::Legacy);
        assert_eq!(s.boundary, BoundaryArg::Legacy);
        assert_eq!(s.rooms, Rooms::default());
        assert!(s.follow);
        assert_eq!(s.cfg.ad_top_k, 0);
        assert_eq!(s.describe()["ad_top_k"], 0);
        assert_eq!(u_kind(&s.cfg, true), if d.lcb_beta > 0.0 { "lcb" } else { "mean" });
        assert_eq!(u_kind(&s.cfg, false), "mean");
    }

    #[test]
    fn ad_top_k_parses_and_is_bounded() {
        let k = |v: &str| parse(&[("STS2_FIGHT_NET", "n.bin"), ("STS2_SEG_AD_TOP_K", v)]);
        // Unset without a net: still off.
        assert!(parse(&[("STS2_SEG_AD_TOP_K", "4")]).unwrap().is_none());
        assert_eq!(k("0").unwrap().unwrap().cfg.ad_top_k, 0);
        assert_eq!(k("").map(|_| ()), Err("STS2_SEG_AD_TOP_K: not a number: ".into()));
        let s = k(" 8 ").unwrap().unwrap();
        assert_eq!(s.cfg.ad_top_k, 8);
        assert_eq!(s.describe()["ad_top_k"], 8);
        assert_eq!(u_kind(&s.cfg, true), "ad_cascade");
        assert_eq!(u_kind(&s.cfg, false), "ad_cascade");
        assert_eq!(k(&MAX_AD_TOP_K.to_string()).unwrap().unwrap().cfg.ad_top_k, MAX_AD_TOP_K);
        for v in ["-1", "x", "1.5", &(MAX_AD_TOP_K + 1).to_string()] {
            assert!(k(v).is_err(), "STS2_SEG_AD_TOP_K={v}");
        }
        // Below the screen: greedy plus K re-valued leaves must fit in it.
        let screen = |n: &str, kk: &str| {
            parse(&[("STS2_FIGHT_NET", "n.bin"), ("STS2_SEG_SCREEN", n), ("STS2_SEG_AD_TOP_K", kk)])
        };
        assert!(screen("4", "4").is_err());
        assert_eq!(screen("4", "3").unwrap().unwrap().cfg.ad_top_k, 3);
        assert_eq!(screen("1", "0").unwrap().unwrap().cfg.ad_top_k, 0);
    }

    #[test]
    fn the_four_knobs_and_the_preset() {
        let s = parse(&[
            ("STS2_FIGHT_NET", "fnn3_v2_highrank.bin"),
            ("STS2_SEG_PRESET", "g1a"),
            ("STS2_SEG_MARGIN", "0.03"),
            ("STS2_SEG_LCB_BETA", "0.5"),
            ("STS2_SEG_HP_WEIGHT", "0.25"),
            ("STS2_SEG_FRONT", "exact"),
            ("STS2_SEG_BOUNDARY", "act3-boss2"),
            ("STS2_SEG_ROOMS", "boss"),
            ("STS2_SEG_FOLLOW", "off"),
        ])
        .unwrap()
        .unwrap();
        assert_eq!(s.cfg.margin, 0.03);
        assert_eq!(s.cfg.front_margin_k, NetCfg::g1a_full().front_margin_k);
        assert_eq!(s.cfg.lcb_beta, 0.5);
        assert_eq!(s.cfg.hp_weight, 0.25);
        assert_eq!(s.cfg.front, FrontMode::Exact);
        assert_eq!(s.boundary, BoundaryArg::Act3Boss2);
        assert_eq!(s.rooms, Rooms { boss: true, elite: false, monster: false });
        assert!(!s.follow);
        let d = s.describe();
        assert_eq!(d["front"], "exact");
        assert_eq!(d["rooms"], "boss");
    }

    #[test]
    fn bad_values_refuse() {
        for (k, v) in [
            ("STS2_SEG_MARGIN", "x"),
            ("STS2_SEG_MARGIN", "inf"),
            ("STS2_SEG_LCB_BETA", "-1"),
            ("STS2_SEG_HP_WEIGHT", "1.5"),
            ("STS2_SEG_FRONT", "wide"),
            ("STS2_SEG_ROOMS", "shop"),
            ("STS2_SEG_PRESET", "g2"),
            ("STS2_SEG_SCREEN", "0"),
            ("STS2_SEG_FOLLOW", "maybe"),
            ("STS2_SEG_AD_TOP_K", "65"),
        ] {
            assert!(parse(&[("STS2_FIGHT_NET", "n.bin"), (k, v)]).is_err(), "{k}={v}");
        }
    }

    #[test]
    fn rooms_parse() {
        assert_eq!(Rooms::parse("all").unwrap(), Rooms { boss: true, elite: true, monster: true });
        assert!(Rooms::parse("boss, elite").unwrap().wants(RoomType::Elite));
        assert!(!Rooms::default().wants(RoomType::Monster));
        assert!(Rooms::parse("").is_err());
    }

    #[test]
    fn a_missing_net_does_not_load() {
        let s = parse(&[("STS2_FIGHT_NET", "/nonexistent/fnn3.bin")]).unwrap().unwrap();
        assert!(Live::load(s, None).is_err());
    }

    #[test]
    fn fingerprint_ignores_uids_but_not_the_board() {
        let _scope = sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0);
        let s = crate::segment::tests::basic_fight();
        let a = fingerprint(&s);
        assert_eq!(a, fingerprint(&s.clone()));
        let mut t = s.clone();
        t.player.energy += 1;
        assert_ne!(a, fingerprint(&t));
        let mut t = s.clone();
        t.player.hand.swap(0, 3);
        assert_ne!(a, fingerprint(&t));
        // What a played card's last play cost is not on the mod's board.
        let mut t = s.clone();
        let u = t.player.hand[0];
        sts2_core::card_by_uid_mut(&mut t.cards, u).unwrap().energy_spent = 1;
        assert_eq!(a, fingerprint(&t));
    }
}
