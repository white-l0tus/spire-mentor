//! Driving a run along an action tape.
//!
//! A Fool run is driven through the AlphaDefect [`Host`], the code
//! `run_eval` itself steps: the same candidate lists, the same automatic
//! steps (gold, no-downside relics, the stall limit), the same indices. The
//! host plays only the Fool, so the other characters are driven on the
//! engine directly ([`Driver::Engine`]).

use fool_alphadefect_adapter::run::{Ending, RunChoice};
use fool_alphadefect_adapter::{configure, Host, RunConfig};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use sts2_core::potions::CharacterId;
use sts2_core::run_manager::{ActionResult, Phase, RunAction, RunManager};
use sts2_core::runstate::{RoomType, ScreenReward};
use sts2_core::{GameMode, GameVersion, RelicId};
use sts2_wire::emit::run_action_to_value;

use crate::combat::{self, Recorder};
use crate::scene;
use crate::telemetry::Telemetry;

/// One tape entry.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum Act {
    /// The index into the decision's candidate list (`run_eval`'s `act`).
    Index(usize),
    /// The engine action (`run_action_to_value`'s object).
    Key(Map<String, Value>),
}

/// The decision a run rests on.
pub struct Position {
    /// The host's decision kind (`Combat`, `CardReward`, `Shop`, ...).
    pub kind: String,
    /// The number of candidates.
    pub n: usize,
    /// The host's candidates (empty for [`Driver::Engine`]).
    pub choices: Vec<RunChoice>,
    pub over: bool,
    pub won: bool,
    /// The host cut the run short (its header 15, `run_eval`'s `stuck`).
    pub cut: bool,
}

pub enum Driver {
    Host(Box<Host>),
    Engine(Vec<RunAction>),
}

impl Driver {
    /// A fresh A10 run, built as `Host::new_run_after_mode` builds it.
    ///
    /// # Errors
    ///
    /// The host refuses the run.
    pub fn new_run(
        seed: &str,
        character: CharacterId,
        mode: GameMode,
    ) -> Result<(Self, RunManager), String> {
        sts2_core::event_log::arm_new_combats(true);
        if character == CharacterId::Fool {
            let cfg = RunConfig {
                seed: seed.to_string(),
                ascension: 10,
                stall_turns: 20,
                loop_cut: true,
                route_summary: true,
            };
            let (host, rm) = Host::new_run_after_mode(Default::default(), &cfg, mode)?;
            return Ok((Self::Host(Box::new(host)), rm));
        }
        // The caller's build scope, as `Host` reads it for the Fool.
        let sv = sts2_e2e::build::current().max(GameVersion::V0_114_0);
        let hash = sv.run_seed_hash(seed);
        sts2_e2e::env::ensure_engine_installed();
        let mut rm = sts2_content::run_callbacks::new_run_manager_for_character_with_ascension(
            hash as i32,
            character,
            10,
        )
        .with_game_version(sv)
        .with_run_seed(hash)
        .with_game_mode(mode)
        .with_neow_start();
        configure(&mut rm);
        // The Crystal Sphere board is the host's; the engine resolves it here.
        rm.run_state.interactive_crystal_sphere = false;
        let mut rm = rm.with_rolled_act1();
        sts2_content::run_callbacks::initialize_run_setup(&mut rm);
        Ok((Self::Engine(Vec::new()), rm))
    }

    /// Come to rest on the next decision.
    ///
    /// # Errors
    ///
    /// The host cannot encode the position.
    pub fn observe(&mut self, rm: &mut RunManager, stepped: bool) -> Result<Position, String> {
        match self {
            Self::Host(host) => {
                let f = host.observe(rm, stepped)?;
                Ok(Position {
                    n: if f.choices.is_empty() {
                        0
                    } else {
                        host.count()
                    },
                    over: f.choices.is_empty() || f.frame.header[4] != 0,
                    won: f.frame.header[5] != 0 && f.frame.header[15] == 0,
                    cut: f.frame.header[15] != 0,
                    kind: f.kind,
                    choices: f.choices,
                })
            }
            Self::Engine(actions) => {
                if rm.phase() == Phase::Event {
                    rm.bind_pending_event();
                }
                *actions = rm.get_available_actions();
                let over = rm.phase() == Phase::RunOver || actions.is_empty();
                Ok(Position {
                    kind: engine_kind(rm, actions).into(),
                    n: actions.len(),
                    choices: Vec::new(),
                    over,
                    won: over && rm.run_state.player_won,
                    cut: false,
                })
            }
        }
    }

    /// The engine actions behind the candidates (empty where the candidates
    /// are not engine actions: the ending screens, the Crystal Sphere).
    pub fn actions(&self) -> &[RunAction] {
        match self {
            Self::Host(h) if h.ending() != Ending::Playing || h.in_crystal_sphere() => &[],
            Self::Host(h) => h.actions(),
            Self::Engine(a) => a,
        }
    }

    /// The final boss is beaten and the host is on its ending screens.
    pub fn ending(&self) -> bool {
        matches!(self, Self::Host(h) if h.ending() != Ending::Playing)
    }

    /// # Errors
    ///
    /// The engine refuses the action.
    pub fn step(&mut self, rm: &mut RunManager, i: usize) -> Result<(), String> {
        match self {
            Self::Host(h) => h.step(rm, i),
            Self::Engine(actions) => {
                let a = *actions.get(i).ok_or("action outside frame")?;
                match rm.take_action(a) {
                    ActionResult::Advanced | ActionResult::RunOver => Ok(()),
                    r => Err(format!("rejected {a:?}: {r:?}")),
                }
            }
        }
    }

    /// The candidate a tape entry names.
    fn resolve(&self, act: &Act, n: usize) -> Result<usize, String> {
        match act {
            Act::Index(i) if *i < n => Ok(*i),
            Act::Index(i) => Err(format!("index {i} outside {n} candidates")),
            Act::Key(key) => {
                // A null field may be left out of a key.
                let bare = |m: &Map<String, Value>| {
                    let mut m = m.clone();
                    m.retain(|_, v| !v.is_null());
                    m
                };
                let want = bare(key);
                self.actions()
                    .iter()
                    .take(n)
                    .position(|a| {
                        run_action_to_value(a)
                            .as_object()
                            .is_some_and(|m| bare(m) == want)
                    })
                    .ok_or_else(|| format!("no candidate is {}", Value::Object(key.clone())))
            }
        }
    }
}

fn engine_kind(rm: &RunManager, actions: &[RunAction]) -> &'static str {
    use RunAction as A;
    let deck_select = actions.iter().any(|a| {
        matches!(
            a,
            A::RemoveDeckCard { .. }
                | A::UpgradeDeckCard { .. }
                | A::TransformDeckCard { .. }
                | A::EnchantDeckCard { .. }
                | A::GrantDeckCard { .. }
                | A::SmithCard { .. }
                | A::ConfirmDeckSelection
        )
    });
    match rm.phase() {
        Phase::RunOver => "GameOver",
        Phase::Combat => "Combat",
        _ if deck_select => "CardSelect",
        Phase::CardReward if rm.card_reward_bundles().is_some() => "Bundle",
        Phase::CardReward if rm.card_offer_choose_screen() => "CardSelect",
        Phase::CardReward => "CardReward",
        Phase::BossRelic | Phase::Event => "Event",
        Phase::Shop => "Shop",
        Phase::RestSite => "RestSite",
        Phase::Treasure => "Treasure",
        Phase::Rewards => "Rewards",
        Phase::MapChoice => "Map",
    }
}

fn character_id(name: &str) -> Option<CharacterId> {
    use CharacterId as C;
    Some(match name.to_ascii_uppercase().as_str() {
        "FOOL" => C::Fool,
        "IRONCLAD" => C::Ironclad,
        "SILENT" => C::Silent,
        "DEFECT" => C::Defect,
        "REGENT" => C::Regent,
        "NECROBINDER" => C::Necrobinder,
        _ => return None,
    })
}

/// Give the last scene its `deck_diff` against the deck `now`, which is
/// returned.
fn close_scene(scenes: &mut [Value], before: &scene::Deck, now: scene::Deck) -> scene::Deck {
    if let Some(last) = scenes.last_mut() {
        if let Some(diff) = scene::deck_diff(before, &now) {
            last["deck_diff"] = diff;
        }
    }
    now
}

/// The Treasure room the run is in, whose scene is still to be filled in.
struct Chest {
    scene: usize,
    relics: Vec<RelicId>,
    gold: i32,
}

impl Chest {
    fn close(self, scenes: &mut [Value], rm: &RunManager) {
        scene::treasure_left(&mut scenes[self.scene], rm, &self.relics, self.gold);
    }
}

/// The post-combat reward phase under way on a won combat floor.
struct CombatRewards {
    floor: i32,
    gold_before: i32,
    relics_before: Vec<RelicId>,
    /// `(reward_screen_entry_index, potion_id, taken)`
    potions: Vec<(usize, String, bool)>,
    /// Reward-screen entry index of a potion currently parked for `PotionSwap`.
    parked_potion: Option<usize>,
    discarded_potions: Vec<String>,
    card_reward_scene: Option<usize>,
}

impl CombatRewards {
    fn start(rm: &RunManager, floor: i32, gold_before: i32, relics_before: Vec<RelicId>) -> Self {
        let mut this = Self {
            floor,
            gold_before,
            relics_before,
            potions: Vec::new(),
            parked_potion: None,
            discarded_potions: Vec::new(),
            card_reward_scene: None,
        };
        this.scan_reward_screen(rm);
        this
    }

    fn scan_reward_screen(&mut self, rm: &RunManager) {
        if rm.phase() != Phase::Rewards {
            return;
        }
        for entry in rm.reward_screen().unwrap_or_default() {
            if let ScreenReward::Potion(kind) = entry.reward {
                if !self.potions.iter().any(|(idx, _, _)| *idx == entry.index) {
                    self.potions
                        .push((entry.index, scene::potion_id(kind), false));
                }
            }
        }
    }

    fn mark_potion_taken(&mut self, entry_idx: usize) {
        if let Some((_, _, taken)) = self.potions.iter_mut().find(|(idx, _, _)| *idx == entry_idx) {
            *taken = true;
        }
    }

    fn close(self, scenes: &mut [Value], rm: &RunManager) {
        let Some(at) = self.card_reward_scene else {
            return;
        };
        let delta = rm.run_state.gold - self.gold_before;
        let gold = (delta > 0).then_some(delta);
        let mut had = self.relics_before;
        let relics: Vec<String> = rm
            .run_state
            .relics
            .iter()
            .filter(|&&r| match had.iter().position(|&x| x == r) {
                Some(i) => {
                    had.swap_remove(i);
                    false
                }
                None => true,
            })
            .map(|&r| scene::relic_id(r))
            .collect();
        let potions: Vec<scene::PotionRewardEntry> = self
            .potions
            .into_iter()
            .map(|(_, id, taken)| scene::PotionRewardEntry { id, taken })
            .collect();
        let summary = scene::CombatRewardSummary {
            gold,
            relics,
            potions,
            discarded_potions: self.discarded_potions,
        };
        if !summary.is_empty() {
            scenes[at]["rewards"] =
                serde_json::to_value(&summary).expect("serialize CombatRewardSummary");
        }
    }
}

/// Write the outcome of the fight whose scene is at `at`.
fn close_fight(scenes: &mut [Value], at: usize, won: bool) {
    let s = &mut scenes[at];
    let screen = if s["screen"] == "boss" {
        "boss"
    } else {
        "combat"
    };
    s[screen]["won"] = json!(won);
}

/// The `SceneReplay v1` document of a tape.
pub fn replay(
    seed: &str,
    character: &str,
    dread: bool,
    actions_json: &str,
    game_version: Option<&str>,
) -> Value {
    drive(seed, character, dread, actions_json, game_version, None)
}

/// The `CombatReplay v1` document of the fight on `target_floor`.
pub fn replay_combat(
    seed: &str,
    character: &str,
    dread: bool,
    actions_json: &str,
    target_floor: u32,
    game_version: Option<&str>,
) -> Value {
    let rec = Recorder::new(target_floor);
    drive(seed, character, dread, actions_json, game_version, Some(rec))
}

/// The builds a tape can be replayed on; `None` is v0.114.0, which the records
/// without a `game_version` field were played on.
fn build_of(name: Option<&str>) -> Option<(GameVersion, &'static str)> {
    match name.map(|n| n.trim_start_matches('v')) {
        None | Some("0.114.0") => Some((GameVersion::V0_114_0, "0.114.0")),
        Some("0.115.0") => Some((GameVersion::V0_115_0, "0.115.0")),
        Some(_) => None,
    }
}

/// The one loop behind both documents. With a recorder it builds no scenes
/// and stops once the recorder is done.
fn drive(
    seed: &str,
    character: &str,
    dread: bool,
    actions_json: &str,
    game_version: Option<&str>,
    mut rec: Option<Recorder>,
) -> Value {
    let build = build_of(game_version);
    let mut doc = json!({
        "format": "SceneReplay",
        "v": 1,
        "seed": seed,
        "character": character.to_ascii_uppercase(),
        "dread": dread,
        "ascension": 10,
        "game_version": build.map(|b| b.1),
        "engine": {"core": sts2_core::SRC_HASH, "content": sts2_content::SRC_HASH},
        "status": "error",
        "error": null,
        "steps": 0,
        "scenes": [],
    });
    if rec.is_some() {
        doc["format"] = json!("CombatReplay");
        for k in ["status", "steps", "scenes"] {
            doc.as_object_mut().map(|o| o.remove(k));
        }
    }
    let fail = |mut doc: Value, error: String, rec: Option<Recorder>| {
        doc["error"] = json!(error);
        match rec {
            Some(rec) => rec.into_document(doc, None),
            None => doc,
        }
    };
    let Some((version, _)) = build else {
        let name = game_version.unwrap_or_default();
        return fail(doc, format!("unknown game_version {name:?}"), rec);
    };
    let Some(cid) = character_id(character) else {
        return fail(doc, format!("unknown character {character:?}"), rec);
    };
    let tape: Vec<Act> = match serde_json::from_str(actions_json) {
        Ok(t) => t,
        Err(e) => return fail(doc, format!("actions: {e}"), rec),
    };
    let mode = if dread {
        GameMode::Dread
    } else {
        GameMode::Standard
    };
    let _scope = sts2_e2e::build::Scope::enter(version);
    let (mut driver, mut rm) = match Driver::new_run(seed, cid, mode) {
        Ok(x) => x,
        Err(e) => return fail(doc, e, rec),
    };

    let mut scenes: Vec<Value> = Vec::new();
    // The deck the last scene showed: what changes until the next one is that
    // scene's `deck_diff`.
    let mut deck = scene::Deck::new();
    let mut tel = Telemetry::default();
    let mut tape_iter = tape.iter();
    let mut steps = 0usize;
    let mut in_fight = false;
    // The encounter of the fight last entered, and its floor.
    let mut fight: Option<(&'static str, i32)> = None;
    // Where the scene of the fight under way is.
    let mut fight_scene: Option<usize> = None;
    let mut chest: Option<Chest> = None;
    let mut combat_rewards: Option<CombatRewards> = None;
    let (status, error) = loop {
        let pre_observe_fight = (rec.is_none() && in_fight).then(|| {
            let gold = rm
                .combat
                .as_ref()
                .filter(|c| rm.phase() == Phase::Combat && !c.is_over)
                .map_or(rm.run_state.gold, |c| c.gold);
            (scene::floor(&rm), gold, rm.run_state.relics.to_vec())
        });
        let pos = match driver.observe(&mut rm, steps > 0) {
            Ok(p) => p,
            Err(e) => break ("error", Some(format!("step {steps}: observe failed: {e}"))),
        };
        tel.at_decision(&rm);
        let fighting =
            rm.phase() == Phase::Combat && rm.combat.as_ref().is_some_and(|c| !c.is_over);
        let new_fight = fighting && !in_fight;
        in_fight = fighting;
        if new_fight {
            fight = sts2_wire::emit::run_manager::combat_encounter_id(&rm)
                .map(|id| (id, rm.run_state.total_floor));
        }
        if !fighting {
            if let Some(at) = fight_scene.take() {
                close_fight(&mut scenes, at, !combat::died(&rm));
            }
        }
        if rec.is_none() {
            if !fighting && !combat::died(&rm) && combat_rewards.is_none() {
                if let Some((floor, gold_before, relics_before)) = pre_observe_fight {
                    combat_rewards = Some(CombatRewards::start(
                        &rm,
                        floor,
                        gold_before,
                        relics_before,
                    ));
                }
            }
            if let Some(cr) = &mut combat_rewards {
                let left_rewards = pos.over
                    || driver.ending()
                    || new_fight
                    || scene::floor(&rm) != cr.floor
                    || !matches!(rm.phase(), Phase::Rewards | Phase::CardReward);
                if left_rewards {
                    if let Some(cr) = combat_rewards.take() {
                        cr.close(&mut scenes, &rm);
                    }
                } else {
                    cr.scan_reward_screen(&rm);
                }
            }
        }
        if let Some(rec) = &mut rec {
            rec.at_decision(&rm, new_fight, fighting);
            if rec.done() {
                break ("incomplete", None);
            }
        }
        if pos.over {
            let left = tape_iter.len();
            break if left > 0 {
                (
                    "error",
                    Some(format!("{left} actions left after the run ended")),
                )
            } else if pos.won {
                ("victory", None)
            } else if pos.cut {
                ("stuck", None)
            } else {
                ("defeat", None)
            };
        }
        let mut scene = match rec {
            Some(_) => None,
            None => scene::decision(&rm, &driver, &pos, new_fight),
        };
        let next = tape_iter
            .next()
            .map(|act| (act, driver.resolve(act, pos.n)));
        if let (Some(s), Some((_, Ok(i)))) = (&mut scene, &next) {
            s["choice"] =
                json!({"index": i, "action": driver.actions().get(*i).map(run_action_to_value)});
        }
        if let Some(mut s) = scene {
            deck = close_scene(&mut scenes, &deck, scene::deck(&rm));
            s["step"] = json!(steps);
            if new_fight {
                fight_scene = Some(scenes.len());
            }
            if s["screen"] == "card_reward" {
                if let Some(cr) = &mut combat_rewards {
                    if cr.card_reward_scene.is_none() {
                        cr.card_reward_scene = Some(scenes.len());
                    }
                }
            }
            scenes.push(s);
        }
        let i = match next {
            None => break ("incomplete", None),
            Some((_, Err(e))) => break ("error", Some(format!("step {steps}: {e}"))),
            Some((_, Ok(i))) => i,
        };
        // The telemetry reads the host's candidate only for its offer lists,
        // which the summary does not use; the engine driver has none.
        let choice = pos.choices.get(i).unwrap_or(&RunChoice::RewardLeave);
        let action = driver.actions().get(i).copied();
        tel.before(&rm, choice, action.as_ref());
        if let Some(rec) = &mut rec {
            rec.before_step(&rm, action.as_ref());
        }
        // A map move may open a chest, so the room it enters is shown as the
        // run was before it.
        let moving = rec.is_none() && matches!(action, Some(RunAction::Move { .. }));
        let before = moving.then(|| {
            if let Some(chest) = chest.take() {
                chest.close(&mut scenes, &rm);
            }
            let owned = (rm.run_state.relics.to_vec(), rm.run_state.gold);
            let floor = scene::floor(&rm);
            (scene::treasure(&rm), scene::deck(&rm), owned, floor)
        });
        let reward_step = if rec.is_none() && combat_rewards.is_some() {
            match action {
                Some(RunAction::DiscardPotion { potion_slot }) => {
                    let discarded = rm
                        .run_state
                        .potions
                        .get(potion_slot)
                        .copied()
                        .map(scene::potion_id);
                    Some((discarded, false, None))
                }
                Some(RunAction::PotionSwap { discard_slot }) => {
                    let discarded = discard_slot
                        .and_then(|slot| rm.run_state.potions.get(slot).copied())
                        .map(scene::potion_id);
                    Some((discarded, discard_slot.is_some(), None))
                }
                Some(RunAction::TakeReward { idx }) if rm.phase() == Phase::Rewards => {
                    let is_potion = rm.reward_screen().unwrap_or_default().iter().any(|e| {
                        e.index == idx && matches!(e.reward, ScreenReward::Potion(_))
                    });
                    let take = is_potion.then_some((idx, rm.run_state.potions.len()));
                    Some((None, false, take))
                }
                _ => None,
            }
        } else {
            None
        };
        if let Err(e) = driver.step(&mut rm, i) {
            break ("error", Some(format!("step {steps}: {e}")));
        }
        tel.after(&rm);
        if rec.is_none() {
            let still_fighting =
                rm.phase() == Phase::Combat && rm.combat.as_ref().is_some_and(|c| !c.is_over);
            if in_fight && !still_fighting && !combat::died(&rm) {
                if let Some(prev) = combat_rewards.take() {
                    prev.close(&mut scenes, &rm);
                }
                combat_rewards = Some(CombatRewards::start(
                    &rm,
                    scene::floor(&rm),
                    rm.run_state.gold,
                    rm.run_state.relics.to_vec(),
                ));
            } else if let Some(cr) = &mut combat_rewards {
                if let Some((discarded, swapped, take_potion)) = reward_step {
                    if let Some(id) = discarded {
                        cr.discarded_potions.push(id);
                    }
                    if swapped {
                        if let Some(idx) = cr.parked_potion.take() {
                            cr.mark_potion_taken(idx);
                        }
                    } else if matches!(action, Some(RunAction::PotionSwap { discard_slot: None })) {
                        cr.parked_potion = None;
                    }
                    if let Some((idx, belt_before)) = take_potion {
                        if rm.run_state.potions.len() > belt_before {
                            cr.mark_potion_taken(idx);
                        } else if !rm.run_state.pending_potion_swaps.is_empty() {
                            cr.parked_potion = Some(idx);
                        }
                    }
                }
                cr.scan_reward_screen(&rm);
            }
        }
        if let Some((mut s, deck_before, (relics, gold), floor)) = before {
            let entered = rm
                .run_state
                .current_room
                .is_some_and(|r| r.room_type == RoomType::Treasure);
            if entered && scene::floor(&rm) != floor {
                scene::treasure_entered(&mut s, &rm);
                s["step"] = json!(steps);
                deck = close_scene(&mut scenes, &deck, deck_before);
                chest = Some(Chest {
                    scene: scenes.len(),
                    relics,
                    gold,
                });
                scenes.push(s);
            }
        }
        steps += 1;
        if let Some(rec) = &mut rec {
            rec.after_step(&rm);
            if rec.done() {
                break ("incomplete", None);
            }
        }
    };

    if let Some(rec) = rec {
        doc["error"] = json!(error);
        return rec.into_document(doc, Some(&rm));
    }
    if let Some(chest) = chest {
        chest.close(&mut scenes, &rm);
    }
    if let Some(cr) = combat_rewards {
        cr.close(&mut scenes, &rm);
    }
    // A tape that ends in a fight leaves its outcome open.
    if let Some(at) = fight_scene {
        if rm.phase() != Phase::Combat {
            close_fight(&mut scenes, at, !combat::died(&rm));
        }
    }

    let death = fight
        .filter(|(_, floor)| status == "defeat" && *floor == rm.run_state.total_floor)
        .map(|(id, _)| id);
    let mut summary = scene::summary(&rm, status, &tel.to_value(&rm, 0), death);
    summary["step"] = json!(steps);
    close_scene(&mut scenes, &deck, scene::deck(&rm));
    scenes.push(summary);
    doc["status"] = json!(status);
    doc["error"] = json!(error);
    doc["steps"] = json!(steps);
    doc["scenes"] = Value::Array(scenes);
    doc
}
