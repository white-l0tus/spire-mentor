//! Fool A10 (v0.114.0) hybrid run bridge: the combat is played by the
//! measured 49.26% baseline (`run_eval --mode greedy --rules all --ad
//! --rooms boss,elite` on `fool_v36500.onnx`), the out-of-combat (OOC)
//! decisions by an outside agent over JSON lines on stdio.
//!
//! One run per process (the run starts from fresh encoder latches, as the
//! first run of a process).
//!
//! The decision loop is `run_eval::play_run`'s greedy path, unchanged in
//! everything that touches the run: the same [`Host`] config, a model eval
//! on every frame with two or more candidates, the dominance rules
//! (`--rules all`), rules 3/5, the AD search in the `--rooms` fights, the
//! rule 1b lethal hold, and the same step counter (it seeds the AD search).
//! The only change: at an OOC decision (no fight on, no combat candidate)
//! with two or more candidates, the pick comes from stdin
//! (`--ooc-mode stdio`) instead of the model's argmax (`--ooc-mode model`,
//! the parity mode: it builds the same OOC message and plays the argmax).
//! In-fight selects (`CardSelect` popups) stay on the model, as in
//! `run_eval`.
//!
//! Protocol (`--ooc-mode stdio`), one JSON object per line:
//!
//! ```text
//! bridge -> agent  {"type":"ooc_decision", "step", "act", "floor", "hp", "max_hp",
//!                   "gold", "screen", "phase", "deck", "relics", "potions",
//!                   "last_combats", "context", "candidates", "model_top_index",
//!                   "model_probs"}
//! agent  -> bridge {"index": i}            (0 <= i < candidates.len())
//! bridge -> agent  {"type":"done", "seed", "win", "act", "floor", "hp", "max_hp",
//!                   "combat_decisions", "ad_searches", "ooc_decisions", "err", ...}
//! ```
//!
//! An OOC decision with one candidate is taken without a round trip.
//! A bad reply (not JSON, no `index`, out of range) gets
//! `{"type":"error", "msg"}` and the bridge reads again; EOF on stdin ends
//! the run with `err: "stdin closed"`.
//!
//! ```text
//! fool_hybrid_bridge --seed GMXS6ME7SR --model fool_v36500.onnx \
//!     [--server /dev/shm/infer.sock] [--rules all|off] [--ad] \
//!     [--rooms boss,elite|all] [--ooc-mode stdio|model]
//! ```

use std::collections::BTreeMap;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use fool_alphadefect_adapter::decision::Choice;
use fool_alphadefect_adapter::run::RunChoice;
use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_alphadefect::model::Model;
use sts2_core::run_manager::{Phase, RunAction, RunManager};
use sts2_core::GameVersion;
use sts2_wire::emit::run_manager as wire;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ooc {
    Stdio,
    Model,
}

struct Args {
    seed: String,
    model: PathBuf,
    server: Option<String>,
    rules: bool,
    ad: bool,
    all_rooms: bool,
    ooc: Ooc,
    ad_sims: usize,
    ad_width: usize,
    rules_budget_ms: f64,
    max_steps: usize,
    max_run_secs: f64,
    trace: bool,
}

fn usage() -> ! {
    eprintln!(
        "fool_hybrid_bridge --seed SEED [--model fool_v36500.onnx] [--server SOCK] \
         [--rules all|off] [--ad] [--rooms boss,elite|all] [--ooc-mode stdio|model] \
         [--ad-sims 32] [--ad-width 7] [--rules-budget-ms 300] [--max-steps 6000] \
         [--max-run-secs 7200] [--trace]"
    );
    std::process::exit(2)
}

fn parse_args() -> Args {
    let mut a = Args {
        seed: String::new(),
        model: PathBuf::from("fool_v36500.onnx"),
        server: None,
        rules: true,
        ad: false,
        all_rooms: false,
        ooc: Ooc::Stdio,
        ad_sims: 32,
        ad_width: 7,
        rules_budget_ms: 300.0,
        max_steps: 6000,
        max_run_secs: 7200.0,
        trace: false,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let next = || v.get(i + 1).cloned().unwrap_or_else(|| usage());
        match v[i].as_str() {
            "--seed" => a.seed = next(),
            "--model" => a.model = PathBuf::from(next()),
            "--server" => a.server = Some(next()),
            "--rules" => {
                a.rules = match next().as_str() {
                    "all" => true,
                    "off" => false,
                    _ => usage(),
                }
            }
            "--rooms" => {
                a.all_rooms = match next().as_str() {
                    "boss,elite" | "elite,boss" => false,
                    "all" => true,
                    _ => usage(),
                }
            }
            "--ooc-mode" => {
                a.ooc = match next().as_str() {
                    "stdio" => Ooc::Stdio,
                    "model" => Ooc::Model,
                    _ => usage(),
                }
            }
            "--ad-sims" => a.ad_sims = next().parse().unwrap_or_else(|_| usage()),
            "--ad-width" => a.ad_width = next().parse().unwrap_or_else(|_| usage()),
            "--rules-budget-ms" => a.rules_budget_ms = next().parse().unwrap_or_else(|_| usage()),
            "--max-steps" => a.max_steps = next().parse().unwrap_or_else(|_| usage()),
            "--max-run-secs" => a.max_run_secs = next().parse().unwrap_or_else(|_| usage()),
            "--ad" | "--trace" => {
                if v[i] == "--ad" {
                    a.ad = true;
                } else {
                    a.trace = true;
                }
                i += 1;
                continue;
            }
            _ => usage(),
        }
        i += 2;
    }
    if a.seed.is_empty() {
        usage();
    }
    a
}

/// A fight, as `run_eval`'s record plus what the OOC agent reads. `act` is
/// the frame header's 0-based act (as `run_eval` records it); the messages
/// give acts 1-based.
#[derive(Default)]
struct Fight {
    room: String,
    act: i64,
    floor: i64,
    enc: Option<String>,
    hp0: i64,
    hp1: Option<i64>,
    turns: i64,
    belt0: usize,
    belt1: Option<usize>,
    potions_used: usize,
    decisions: usize,
    searches: usize,
    changed: usize,
}

impl Fight {
    /// `run_eval`'s per-fight record (the parity surface).
    fn to_value(&self) -> Value {
        json!({"room": self.room, "act": self.act, "floor": self.floor, "enc": self.enc,
               "hp0": self.hp0, "hp1": self.hp1, "hp_lost": self.hp1.map(|h| self.hp0 - h),
               "decisions": self.decisions, "searches": self.searches, "changed": self.changed})
    }

    /// The OOC message's `last_combats` entry.
    fn summary(&self) -> Value {
        // Potions the fight itself made (cards, relics): the belt after,
        // less what was left of the belt before.
        let gained = self
            .belt1
            .map(|b| b.saturating_sub(self.belt0.saturating_sub(self.potions_used)));
        json!({"encounter": self.enc, "room_type": self.room, "act": self.act + 1, "floor": self.floor,
               "turns": self.turns, "hp_before": self.hp0, "hp_after": self.hp1,
               "potions_used": self.potions_used, "potions_gained": gained})
    }
}

/// FNV-1a over the decision stream (the bit-identity check between modes).
struct Digest(u64);

impl Digest {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn add(&mut self, x: u64) {
        for b in x.to_le_bytes() {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }
    fn hex(&self) -> String {
        format!("{:016x}", self.0)
    }
}

// ---------------------------------------------------------------------------
// The OOC message
// ---------------------------------------------------------------------------

fn ench(e: Option<(String, i64)>) -> Value {
    e.map_or(Value::Null, |(id, n)| json!({"id": id, "amount": n}))
}

fn deck_value(rm: &RunManager) -> Value {
    let cards = wire::master_deck_detailed(rm);
    let en = wire::master_deck_enchantments(rm);
    Value::Array(
        cards
            .into_iter()
            .enumerate()
            .map(|(i, (id, up))| {
                json!({"id": id, "upgraded": up, "enchantment": ench(en.get(i).cloned().flatten())})
            })
            .collect(),
    )
}

/// A master-deck card as `{id, upgraded, enchantment, deck_index}`.
fn deck_card(rm: &RunManager, pos: usize) -> Value {
    match rm.run_state.master_deck.get(pos) {
        Some(c) => json!({
            "id": format!("{:?}", c.card_id), "upgraded": c.upgraded,
            "enchantment": ench(wire::card_enchantment(&c.enchantments)),
            "deck_index": pos,
        }),
        None => Value::Null,
    }
}

/// The current act's map nodes by `(col, row)`.
fn map_nodes(rm: &RunManager) -> BTreeMap<(i64, i64), Value> {
    let mut m = BTreeMap::new();
    if let Value::Array(nodes) = wire::act_map(rm) {
        for n in nodes {
            let c = n["col"].as_i64().unwrap_or(-1);
            let r = n["row"].as_i64().unwrap_or(-1);
            m.insert((c, r), n);
        }
    }
    m
}

/// What each map node leads to: room-type counts on every path from a
/// node to the boss (elites, rests, shops, ...), and the min/max of each.
fn path_stats(nodes: &BTreeMap<(i64, i64), Value>, from: (i64, i64)) -> Value {
    // Per node: per room type, (min, max) count on the paths below it
    // (node itself included).
    fn go(
        nodes: &BTreeMap<(i64, i64), Value>,
        at: (i64, i64),
        memo: &mut BTreeMap<(i64, i64), BTreeMap<String, (i64, i64)>>,
    ) -> BTreeMap<String, (i64, i64)> {
        if let Some(v) = memo.get(&at) {
            return v.clone();
        }
        let Some(n) = nodes.get(&at) else {
            return BTreeMap::new();
        };
        let kind = n["point_type"].as_str().unwrap_or("?").to_string();
        let kids: Vec<(i64, i64)> = n["children"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|p| Some((p.get(0)?.as_i64()?, p.get(1)?.as_i64()?)))
                    .collect()
            })
            .unwrap_or_default();
        let mut out: BTreeMap<String, (i64, i64)> = BTreeMap::new();
        if kids.is_empty() {
            out.insert(kind.clone(), (1, 1));
        } else {
            let subs: Vec<_> = kids.iter().map(|k| go(nodes, *k, memo)).collect();
            let mut keys: Vec<String> = subs.iter().flat_map(|s| s.keys().cloned()).collect();
            keys.push(kind.clone());
            keys.sort();
            keys.dedup();
            for k in keys {
                let lo = subs.iter().map(|s| s.get(&k).map_or(0, |x| x.0)).min().unwrap_or(0);
                let hi = subs.iter().map(|s| s.get(&k).map_or(0, |x| x.1)).max().unwrap_or(0);
                let own = i64::from(k == kind);
                out.insert(k, (lo + own, hi + own));
            }
        }
        memo.insert(at, out.clone());
        out
    }
    let mut memo = BTreeMap::new();
    let s = go(nodes, from, &mut memo);
    Value::Object(
        s.into_iter()
            .map(|(k, (lo, hi))| (k, json!([lo, hi])))
            .collect(),
    )
}

/// The screen's context: what the candidates index into.
fn context(rm: &RunManager, kind: &str) -> Value {
    let mut c = serde_json::Map::new();
    match rm.phase() {
        Phase::MapChoice => {
            c.insert("map".into(), wire::act_map(rm));
            c.insert(
                "map_coord".into(),
                wire::map_coord(rm).map_or(Value::Null, |(x, y)| json!([x, y])),
            );
        }
        Phase::Shop => {
            c.insert("shop".into(), wire::shop_inventory(rm));
        }
        Phase::Event => {
            c.insert(
                "event".into(),
                rm.run_state
                    .current_event
                    .map_or(Value::Null, |e| json!(format!("{e:?}"))),
            );
            c.insert("event_options".into(), wire::event_option_infos_with(rm, true));
        }
        Phase::Rewards | Phase::Treasure => {
            c.insert("rewards".into(), wire::reward_screen(rm));
        }
        Phase::RestSite => {
            c.insert(
                "rest_options".into(),
                json!(wire::rest_site_options(rm)
                    .into_iter()
                    .map(|(id, on)| json!({"id": id, "enabled": on}))
                    .collect::<Vec<_>>()),
            );
        }
        _ => {}
    }
    if let Some(b) = wire::card_reward_bundles(rm) {
        c.insert("bundles".into(), json!(b));
    }
    c.insert("room".into(), wire::current_room(rm));
    c.insert("kind".into(), json!(kind));
    Value::Object(c)
}

/// The master-deck position a deck-select action picks (the host's
/// `RunSession` mapping).
fn deck_pos(rm: &RunManager, a: &RunAction) -> Option<usize> {
    let rs = &rm.run_state;
    let picked = rm.deck_select_picked();
    let pick_n = |idx: usize| {
        if picked.is_empty() {
            idx
        } else {
            (0..).filter(|p| !picked.contains(p)).nth(idx).unwrap_or(idx)
        }
    };
    match *a {
        RunAction::ShopRemoveCard { deck_idx } => Some(deck_idx),
        RunAction::RemoveDeckCard { idx } => rs.removal_offer_order().get(pick_n(idx)).copied(),
        RunAction::UpgradeDeckCard { idx } => rs
            .master_deck
            .iter()
            .enumerate()
            .filter(|(_, c)| c.is_upgradable())
            .nth(pick_n(idx))
            .map(|(i, _)| i),
        RunAction::TransformDeckCard { idx } => {
            rm.transform_eligible_deck_indices().get(pick_n(idx)).copied()
        }
        RunAction::EnchantDeckCard { idx } => {
            rm.enchant_eligible_deck_indices().get(pick_n(idx)).copied()
        }
        _ => None,
    }
}

/// One candidate: `{index, kind, label, id, ..., raw}`.
#[allow(clippy::too_many_lines)]
fn candidate(
    rm: &RunManager,
    i: usize,
    ch: &RunChoice,
    act: Option<&RunAction>,
    nodes: &BTreeMap<(i64, i64), Value>,
    shop: &Value,
    rewards: &Value,
    events: &Value,
) -> Value {
    let raw = act.map_or(Value::Null, sts2_wire::emit::run_action_to_value);
    let mut d = serde_json::Map::new();
    d.insert("index".into(), json!(i));
    let mut put = |k: &str, v: Value| {
        d.insert(k.into(), v);
    };
    let row = |list: &Value, key: &str, idx: usize| -> Value {
        list[key]
            .as_array()
            .and_then(|a| a.iter().find(|r| r["idx"].as_u64() == Some(idx as u64)))
            .cloned()
            .unwrap_or(Value::Null)
    };
    let reward = |idx: usize| -> Value {
        rewards
            .as_array()
            .and_then(|a| a.iter().find(|r| r["index"].as_u64() == Some(idx as u64)))
            .cloned()
            .unwrap_or(Value::Null)
    };
    let potion = |slot: usize| -> Value {
        rm.run_state
            .potions
            .get(slot)
            .map_or(Value::Null, |k| json!(format!("{k:?}")))
    };
    match ch {
        RunChoice::Map { row: r, col } => {
            let at = (i64::from(*col), i64::from(*r));
            let n = nodes.get(&at).cloned().unwrap_or(Value::Null);
            let pt = n["point_type"].as_str().unwrap_or("?").to_string();
            put("kind", json!("map"));
            put("label", json!(format!("Go to {pt} (col {col}, row {r})")));
            put("id", json!(pt));
            put("node", json!({"col": col, "row": r, "point_type": pt, "children": n["children"]}));
            put("paths_to_boss", path_stats(nodes, at));
        }
        RunChoice::Cell { x, y, big } => {
            put("kind", json!("crystal_sphere"));
            put(
                "label",
                json!(format!("Crystal Sphere: {} tool at ({x}, {y})", if *big { "big" } else { "small" })),
            );
            put("cell", json!({"x": x, "y": y, "big": big}));
        }
        RunChoice::Event { idx, key } => {
            put("kind", json!("event"));
            put("id", json!(key));
            if rm.phase() == Phase::BossRelic {
                let r = rm.boss_relic_options().get(*idx).map(|r| format!("{r:?}"));
                put("label", json!(format!("Ancient relic: {}", r.clone().unwrap_or_default())));
                put("relic", json!(r));
            } else if let Some(o) = rm
                .run_state
                .neow_offers
                .filter(|_| rm.run_state.act_index == 1 && rm.run_state.total_floor == 0)
                .and_then(|o| [o.positive_1, o.positive_2, o.cursed].get(*idx).copied())
            {
                put("label", json!(format!("Neow: {}", o.snake_case_id())));
                put("relic", json!(o.snake_case_id()));
                if let Some(opt) = events.as_array().and_then(|a| a.get(*idx)) {
                    put("option", opt.clone());
                }
            } else {
                let opt = events.as_array().and_then(|a| a.get(*idx)).cloned();
                let label = opt
                    .as_ref()
                    .and_then(|o| o["label"].as_str().map(str::to_string))
                    .unwrap_or_else(|| key.clone());
                put("label", json!(label));
                put("option", opt.unwrap_or(Value::Null));
            }
        }
        RunChoice::Combat(c) => {
            put("kind", json!("combat"));
            put("label", json!(format!("{c:?}")));
        }
        RunChoice::RewardPotion(k) => {
            put("kind", json!("reward_potion"));
            put("label", json!(format!("Take potion {k:?}")));
            put("id", json!(format!("{k:?}")));
        }
        RunChoice::RewardRelic { relic, is_wax } => {
            put("kind", json!("reward_relic"));
            put("label", json!(format!("Take relic {relic:?}")));
            put("id", json!(format!("{relic:?}")));
            put("is_wax", json!(is_wax));
        }
        RunChoice::RewardSpecialCard(idx) => {
            let e = reward(*idx);
            put("kind", json!("reward_special_card"));
            put("label", json!(format!("Take card {}", e["id"].as_str().unwrap_or("?"))));
            put("id", e["id"].clone());
            put("upgraded", e["upgraded"].clone());
        }
        RunChoice::RewardCards(idx) => {
            let e = reward(*idx);
            put("kind", json!("reward_cards"));
            put("label", json!("Open card reward"));
            put("cards", e["options"].clone());
            put("upgraded", e["upgraded"].clone());
        }
        RunChoice::RewardLeave => {
            put("kind", json!("leave"));
            put("label", json!("Leave / proceed (skip remaining rewards)"));
        }
        RunChoice::ArchitectProceed => {
            put("kind", json!("proceed"));
            put("label", json!("Proceed"));
        }
        RunChoice::CardPick(j) => {
            let id = rm.card_reward_options().get(*j).map(|c| format!("{c:?}"));
            let up = rm.card_reward_upgraded_flags().get(*j).copied().unwrap_or(false);
            let en = rm
                .card_reward_enchantments()
                .get(*j)
                .and_then(wire::card_enchantment);
            put("kind", json!("card_pick"));
            put(
                "label",
                json!(format!("Take card {}{}", id.clone().unwrap_or_default(), if up { "+" } else { "" })),
            );
            put("id", json!(id));
            put("upgraded", json!(up));
            put("enchantment", ench(en));
        }
        RunChoice::CardSkip => {
            put("kind", json!("card_skip"));
            put("label", json!("Skip card reward"));
        }
        RunChoice::CardReroll => {
            put("kind", json!("card_reroll"));
            put("label", json!("Reroll card reward"));
        }
        RunChoice::CardSacrifice => {
            put("kind", json!("card_sacrifice"));
            put("label", json!("Sacrifice card reward"));
        }
        RunChoice::DeckSelect(_) => {
            let screen = rm.deck_select_picked_kind().unwrap_or("deck");
            match act {
                Some(RunAction::GrantDeckCard { idx }) => {
                    let opts = wire::card_grant_options(rm);
                    let en = wire::card_grant_option_enchantments(rm);
                    let (id, up) = opts.get(*idx).cloned().unwrap_or_default();
                    put("kind", json!("deck_grant"));
                    put("label", json!(format!("Add {id}{}", if up { "+" } else { "" })));
                    put("card", json!({"id": id, "upgraded": up,
                                       "enchantment": ench(en.get(*idx).cloned().flatten())}));
                    put("id", json!(id));
                }
                Some(a) => {
                    let what = match a {
                        RunAction::ShopRemoveCard { .. } | RunAction::RemoveDeckCard { .. } => {
                            "remove"
                        }
                        RunAction::UpgradeDeckCard { .. } => "upgrade",
                        RunAction::TransformDeckCard { .. } => "transform",
                        RunAction::EnchantDeckCard { .. } => "enchant",
                        _ => screen,
                    };
                    let card = deck_pos(rm, a).map_or(Value::Null, |p| deck_card(rm, p));
                    put("kind", json!(format!("deck_{what}")));
                    put(
                        "label",
                        json!(format!("{what} {}", card["id"].as_str().unwrap_or("?"))),
                    );
                    put("id", card["id"].clone());
                    put("card", card);
                }
                None => {
                    put("kind", json!("deck_select"));
                    put("label", json!(format!("{ch:?}")));
                }
            }
        }
        RunChoice::DeckConfirm => {
            put("kind", json!("deck_confirm"));
            put("label", json!("Confirm selection"));
        }
        RunChoice::DeckCancel => {
            put("kind", json!("deck_cancel"));
            put("label", json!("Cancel / close selection"));
        }
        RunChoice::UsePotion(s) => {
            put("kind", json!("use_potion"));
            put("label", json!(format!("Drink potion {}", potion(*s).as_str().unwrap_or("?"))));
            put("id", potion(*s));
            put("slot", json!(s));
        }
        RunChoice::DiscardPotion(s) => {
            put("kind", json!("discard_potion"));
            put("label", json!(format!("Discard potion {}", potion(*s).as_str().unwrap_or("?"))));
            put("id", potion(*s));
            put("slot", json!(s));
        }
        RunChoice::BuyCard(j) | RunChoice::BuyRelic(j) | RunChoice::BuyPotion(j) => {
            let (k, list) = match ch {
                RunChoice::BuyCard(_) => ("buy_card", "cards"),
                RunChoice::BuyRelic(_) => ("buy_relic", "relics"),
                _ => ("buy_potion", "potions"),
            };
            let r = row(shop, list, *j);
            put("kind", json!(k));
            put(
                "label",
                json!(format!(
                    "Buy {}{} for {} gold",
                    r["id"].as_str().unwrap_or("?"),
                    if r["upgraded"].as_bool() == Some(true) { "+" } else { "" },
                    r["price"]
                )),
            );
            put("id", r["id"].clone());
            put("price", r["price"].clone());
            put("shop_row", r);
        }
        RunChoice::BuyRemoval => {
            put("kind", json!("buy_removal"));
            put("label", json!(format!("Card removal service for {} gold", shop["removal_cost"])));
            put("price", shop["removal_cost"].clone());
        }
        RunChoice::LeaveShop => {
            put("kind", json!("leave_shop"));
            put("label", json!("Leave shop"));
        }
        RunChoice::Bundle(j) => {
            let pack = wire::card_reward_bundles(rm).and_then(|b| b.get(*j).cloned());
            put("kind", json!("bundle"));
            put("label", json!(format!("Take pack {j}")));
            put("cards", json!(pack));
        }
        RunChoice::TreasureTake => {
            let relic = rewards.as_array().and_then(|a| {
                a.iter().find(|r| r["type"] == "chest_relic").map(|r| r["id"].clone())
            });
            put("kind", json!("treasure_take"));
            put("label", json!("Take the chest relic"));
            put("id", relic.unwrap_or(Value::Null));
        }
        RunChoice::TreasureSkip => {
            put("kind", json!("treasure_skip"));
            put("label", json!("Skip the chest relic"));
        }
        RunChoice::Rest(j) => {
            let opts = wire::rest_site_options(rm);
            let (id, on) = opts.get(*j).cloned().unwrap_or_default();
            put("kind", json!("rest"));
            put("label", json!(format!("Rest site: {id}")));
            put("id", json!(id));
            put("enabled", json!(on));
            if id == "HEAL" {
                let rs = &rm.run_state;
                let heal = rs.compute_rest_site_heal_amount(rs.max_hp * 30 / 100).max(0);
                put("heal", json!(heal.clamp(0, (rs.max_hp - rs.current_hp).max(0))));
            }
        }
        RunChoice::Smith(j) => {
            let id = wire::smith_options(rm).get(*j).cloned();
            let en = wire::smith_option_enchantments(rm).get(*j).cloned().flatten();
            put("kind", json!("smith"));
            put("label", json!(format!("Upgrade {}", id.clone().unwrap_or_default())));
            put("id", json!(id));
            put("enchantment", ench(en));
        }
        RunChoice::ChooseCard(j) => {
            let id = rm.card_reward_options().get(*j).map(|c| format!("{c:?}"));
            put("kind", json!("choose_card"));
            put("label", json!(format!("Choose {}", id.clone().unwrap_or_default())));
            put("id", json!(id));
        }
        RunChoice::ChooseNone => {
            put("kind", json!("choose_none"));
            put("label", json!("Choose none"));
        }
    }
    d.insert("choice".into(), json!(format!("{ch:?}")));
    d.insert("raw".into(), raw);
    Value::Object(d)
}

#[allow(clippy::too_many_arguments)]
fn ooc_message(
    rm: &RunManager,
    host: &Host,
    choices: &[RunChoice],
    kind: &str,
    step: usize,
    header: &[i32; 64],
    last: Vec<Value>,
    top: usize,
    probs: &[f64],
) -> Value {
    let nodes = map_nodes(rm);
    let shop = wire::shop_inventory(rm);
    let rewards = wire::reward_screen(rm);
    let events = wire::event_option_infos_with(rm, true);
    let acts = host.actions();
    let cands: Vec<Value> = choices
        .iter()
        .enumerate()
        .map(|(i, c)| candidate(rm, i, c, acts.get(i), &nodes, &shop, &rewards, &events))
        .collect();
    let rs = &rm.run_state;
    use sts2_core::{runstate::RoomType, RelicId};
    let rooms = rs.act_index.checked_sub(1)
        .and_then(|i| rs.generated_rooms.get(usize::from(i)));
    let boss = rooms.map(|g| if rs.awaiting_second_boss() || rs.at_second_boss_point() {
        g.second_boss_id.unwrap_or(g.boss_id)
    } else { g.boss_id });
    let mut counters = serde_json::Map::new();
    for id in &rs.relics {
        let mut state = serde_json::Map::new();
        if let Some(n) = rs.relic_counters.get(id) {
            state.insert("counter".into(), json!(n));
        }
        if *id == RelicId::Wuppy {
            state.insert("current_hp".into(), json!(rs.wuppy_current_hp()));
            state.insert("max_hp".into(), json!(rs.wuppy_max_hp()));
        }
        if *id == RelicId::WingedBoots {
            state.insert("remaining_charges".into(), json!(sts2_core::runstate::RunState::WINGED_BOOTS_MAX_USES.saturating_sub(rs.winged_boots_off_path_used)));
        }
        if *id == RelicId::ToyBox || rs.wax_relics.contains(id) || rs.melted_relics.contains(id) {
            state.insert("is_melted".into(), json!(rs.melted_relics.contains(id)));
        }
        if !state.is_empty() {
            counters.insert(id.to_python_name().into(), Value::Object(state));
        }
    }
    let odds = |t| rs.unknown_map_point_odds.current.get(&t).copied().unwrap_or(0.0);
    let monster = odds(RoomType::Monster).clamp(0.0, 1.0);
    let treasure = odds(RoomType::Treasure).clamp(0.0, 1.0 - monster);
    let shop_odds = odds(RoomType::Shop).clamp(0.0, 1.0 - monster - treasure);
    let mut ctx = context(rm, kind);
    let base_cost = sts2_core::shop::card_removal_cost(rs.card_shop_removals_used, rs.shop_ascension());
    let removal_cost = rm.shop_inventory().map_or_else(
        || sts2_core::shop::merchant_price_with_modifiers(&rs.active_relics(), base_cost),
        |inv| inv.cost(&rs.active_relics(), inv.removal_cost),
    );
    ctx["act1"] = json!(rs.act1.id().to_ascii_lowercase());
    ctx["boss_id"] = json!(boss);
    ctx["act_boss"] = json!(boss);
    ctx["relic_counters"] = Value::Object(counters);
    ctx["next_removal_cost"] = json!(removal_cost);
    ctx["unknown_odds"] = json!({
        "monster": monster, "treasure": treasure, "shop": shop_odds,
        "event": 1.0 - monster - treasure - shop_odds,
    });
    ctx["monster_combats_this_act"] = json!(rs.monster_combats_this_act);
    if choices.iter().any(|c| matches!(c, RunChoice::DeckSelect(_))) {
        ctx["pending_deck_remaining"] = json!(rm.deck_select_target().unwrap_or(1).saturating_sub(rm.deck_select_picked().len()));
        let cards = |cs: &[sts2_core::cards::Card]| cs.iter().map(|c| format!("{:?}", c.card_id)).collect::<Vec<_>>();
        ctx["pending_post_effects"] = json!({
            "removal_hp_loss": rs.pending_post_removal_hp_loss,
            "removal_max_hp_gain": rs.pending_post_removal_max_hp_gain,
            "removal_gold_loss": rs.pending_post_removal_gold_loss,
            "upgrade_hp_loss": rs.pending_post_upgrade_hp_loss,
            "removal_cards": cards(&rs.pending_post_removal_cards),
            "pick_cards": cards(&rs.pending_post_pick_cards),
            "swipe_returns": cards(&rs.pending_swipe_returns),
            "neows_bones_curses": rs.pending_neows_bones_curses,
            "pick_relic_grants": rs.pending_post_pick_relic_grants.iter().map(|r| r.to_python_name()).collect::<Vec<_>>(),
        });
    }
    json!({
        "type": "ooc_decision",
        "act_bosses": rs.act_index.checked_sub(1)
            .and_then(|i| rs.generated_rooms.get(usize::from(i)))
            .map(|g| [Some(g.boss_id), g.second_boss_id].into_iter().flatten().collect::<Vec<_>>())
            .unwrap_or_default(),
        "step": step,
        "act": header[6] + 1,
        "floor": header[7],
        "hp": rs.current_hp,
        "max_hp": rs.max_hp,
        "gold": wire::gold(rm),
        "screen": kind,
        "phase": format!("{:?}", rm.phase()),
        "deck": deck_value(rm),
        "relics": wire::relics(rm),
        "potions": wire::potions(rm),
        "potion_slots": rs.max_potion_slots,
        "last_combats": last,
        "context": ctx,
        "candidates": cands,
        "model_top_index": top,
        "model_probs": probs.iter().map(|p| (p * 1e4).round() / 1e4).collect::<Vec<_>>(),
    })
}

/// The agent's pick: one `{"index": i}` line, retried on a bad reply.
fn read_pick(
    input: &mut impl BufRead,
    out: &mut impl Write,
    n: usize,
) -> Result<usize, String> {
    loop {
        let mut line = String::new();
        match input.read_line(&mut line) {
            Ok(0) => return Err("stdin closed".into()),
            Ok(_) => {}
            Err(e) => return Err(format!("stdin: {e}")),
        }
        if line.trim().is_empty() {
            continue;
        }
        let got = serde_json::from_str::<Value>(line.trim())
            .map_err(|e| format!("bad json: {e}"))
            .and_then(|v| {
                v.get("index")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| "missing integer `index`".to_string())
            })
            .and_then(|i| {
                usize::try_from(i)
                    .ok()
                    .filter(|&i| i < n)
                    .ok_or_else(|| format!("index {i} out of range 0..{n}"))
            });
        match got {
            Ok(i) => return Ok(i),
            Err(msg) => {
                writeln!(out, "{}", json!({"type": "error", "msg": msg})).map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The run (`run_eval::play_run`, greedy path)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
fn play_run(args: &Args, model: &Model, out: &mut impl Write, input: &mut impl BufRead) -> Value {
    let seed = args.seed.as_str();
    let t0 = Instant::now();
    let mut fights: Vec<Fight> = Vec::new();
    let (mut host, mut rm) = match Host::new_run(&RunConfig {
        seed: seed.to_string(),
        ascension: 10,
        stall_turns: 20,
        loop_cut: true,
        route_summary: true,
    }) {
        Ok(x) => x,
        Err(e) => return json!({"type": "done", "seed": seed, "win": false, "err": e}),
    };
    let mut stepped = false;
    let mut steps = 0usize;
    let mut in_fight = false;
    let mut header = [0i32; 64];
    let mut err: Option<String> = None;
    let mut errors: BTreeMap<String, usize> = BTreeMap::new();
    let mut combat_decisions = 0usize;
    let mut ooc_decisions = 0usize;
    let mut ooc_auto = 0usize;
    let mut ooc_off_model = 0usize;
    let mut ad_searches = 0usize;
    let mut ad_changed = 0usize;
    let mut rules_taken = 0usize;
    let mut held = 0usize;
    let mut r35_taken = 0usize;
    let mut dg_all = Digest::new();
    let mut dg_combat = Digest::new();
    let mut ooc_s = 0.0f64;
    let ad_cfg = sts2_alphadefect::ad_search::Cfg {
        sims: args.ad_sims,
        width: args.ad_width,
        ..Default::default()
    };
    loop {
        let f = match host.observe(&mut rm, stepped) {
            Ok(f) => f,
            Err(e) => {
                err = Some(format!("observe failed: {e}"));
                break;
            }
        };
        let n = f.frame.header.len().min(header.len());
        header[..n].copy_from_slice(&f.frame.header[..n]);
        if f.choices.is_empty() || header[4] != 0 {
            break;
        }
        let combat = f.kind == "Combat" && rm.combat.is_some();
        let fighting =
            rm.phase() == Phase::Combat && rm.combat.as_ref().is_some_and(|c| !c.is_over);
        let rs = &rm.run_state;
        if fighting && !in_fight {
            let c = rm.combat.as_ref().expect("fight");
            fights.push(Fight {
                room: if c.is_boss {
                    "Boss"
                } else if c.is_elite {
                    "Elite"
                } else {
                    "Monster"
                }
                .into(),
                act: i64::from(header[6]),
                floor: i64::from(header[7]),
                enc: wire::combat_encounter_id(&rm).map(str::to_string),
                hp0: i64::from(rs.current_hp),
                belt0: rs.potions.len(),
                ..Fight::default()
            });
        } else if !fighting && in_fight {
            if let Some(fl) = fights.last_mut() {
                fl.hp1 = Some(i64::from(rs.current_hp));
                fl.belt1 = Some(rs.potions.len());
            }
        }
        in_fight = fighting;
        if fighting {
            if let (Some(fl), Some(c)) = (fights.last_mut(), rm.combat.as_ref()) {
                fl.turns = fl.turns.max(i64::from(c.round));
            }
        }
        let nc = f.choices.len();
        let mut probs: Vec<f64> = Vec::new();
        let greedy = if nc > 1 {
            match model.eval(&f.frame) {
                Ok(o) => {
                    probs = o.probs();
                    o.argmax()
                }
                Err(e) => {
                    err = Some(format!("model: {e}"));
                    break;
                }
            }
        } else {
            0
        };
        let mut act = greedy;
        // An OOC decision: no fight on and no combat candidate (an in-fight
        // select stays on the model, as in `run_eval`).
        let ooc = !fighting && !f.choices.iter().any(|c| matches!(c, RunChoice::Combat(_)));
        if ooc {
            if nc > 1 {
                ooc_decisions += 1;
                let ts = Instant::now();
                let last: Vec<Value> = fights[fights.len().saturating_sub(3)..].iter().map(Fight::summary).collect();
                let msg = ooc_message(
                    &rm, &host, &f.choices, &f.kind, steps, &header, last, greedy, &probs,
                );
                if args.ooc == Ooc::Stdio {
                    if let Err(e) = writeln!(out, "{msg}").and_then(|()| out.flush()) {
                        err = Some(format!("stdout: {e}"));
                        break;
                    }
                    match read_pick(input, out, nc) {
                        Ok(i) => act = i,
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                } else if args.trace {
                    eprintln!("{msg}");
                }
                ooc_off_model += usize::from(act != greedy);
                ooc_s += ts.elapsed().as_secs_f64();
            } else {
                ooc_auto += 1;
            }
        } else {
            if combat {
                combat_decisions += 1;
                if let Some(fl) = fights.last_mut() {
                    fl.decisions += 1;
                }
            }
            let fight_turn = combat
                && rm
                    .combat
                    .as_ref()
                    .is_some_and(|c| c.pending_choice.is_none())
                && f.choices
                    .iter()
                    .all(|c| matches!(c, RunChoice::Combat(Choice::Core(_))));
            let room = fights.last().map(|x| x.room.clone()).unwrap_or_default();
            let wanted = args.all_rooms || room == "Boss" || room == "Elite";
            let mut rule_fired = false;
            let mut hold: Option<Vec<sts2_alphadefect::replay::Taken>> = None;
            // `--rules all`: lethal, draw-first, reorder + swaps, next-turn lethal.
            if args.rules && fight_turn && nc > 1 {
                let cfg = sts2_alphadefect::rules::Cfg {
                    lethal: true,
                    reorder: true,
                    swap: true,
                    next_lethal: true,
                    draw_first: true,
                    budget_ms: args.rules_budget_ms,
                    ..sts2_alphadefect::rules::Cfg::default()
                };
                let got = sts2_alphadefect::backend::rules_pick(model, &host, &rm, greedy, &cfg);
                if let Some((pick, r)) = got {
                    if let Some(l) = &r.lethal {
                        hold.clone_from(&l.hold);
                        rule_fired |= l.fired;
                    }
                    rule_fired |= r.reorder.as_ref().is_some_and(|x| x.fired);
                    rule_fired |= r.next_lethal.as_ref().is_some_and(|x| x.fired);
                    if let Some(p) = pick {
                        if p != greedy {
                            rules_taken += 1;
                            act = p;
                        }
                    }
                }
            }
            // Rules 3 / 5 (veto, overblock) on the model's own move.
            if args.rules && fight_turn && nc > 1 && act == greedy && !rule_fired {
                let cfg = sts2_alphadefect::rules35::Cfg {
                    veto: true,
                    overblock: true,
                    ..Default::default()
                };
                let (pick, _) =
                    sts2_alphadefect::rules35::pick(model, &host, &rm, &probs, greedy, &cfg);
                if let Some(p) = pick {
                    if p != greedy {
                        r35_taken += 1;
                        act = p;
                    }
                }
            }
            let act_pre_ad = act;
            if args.ad
                && header[11] != 0
                && wanted
                && nc > 1
                && act == greedy
                && !rule_fired
                && sts2_alphadefect::ad_search::gated(&probs, &ad_cfg)
            {
                let fl = fights.last();
                let act3 = fights
                    .iter()
                    .filter(|x| x.room == "Boss" && x.act == 2)
                    .count();
                let ctx = sts2_alphadefect::ad_search::FightCtx {
                    boss3_first: fl.is_some_and(|x| x.room == "Boss" && x.act == 2) && act3 == 1,
                    floor0: fl.map_or(0, |x| x.floor as i32),
                };
                let dec = sts2_alphadefect::ad_search::decision_seed(seed, steps);
                let got = {
                    let mut ws = sts2_alphadefect::ad_world::EngineWorlds::new(&rm, &host);
                    sts2_alphadefect::ad_search::search(
                        &mut ws, model, &f.frame, &probs, dec, ctx, &ad_cfg,
                    )
                };
                match got {
                    Ok(o) => {
                        ad_searches += 1;
                        ad_changed += usize::from(o.changed);
                        if let Some(fl) = fights.last_mut() {
                            fl.searches += 1;
                            fl.changed += usize::from(o.changed);
                        }
                        if o.changed {
                            act = o.best;
                        }
                    }
                    Err(e) => {
                        *errors
                            .entry(format!("ad: {}", e.chars().take(60).collect::<String>()))
                            .or_default() += 1;
                    }
                }
            }
            // Rule 1b: the held lethal line beats the search's move.
            if act != act_pre_ad {
                if let Some(h) = &hold {
                    if sts2_alphadefect::backend::hold_pick(
                        model,
                        &host,
                        &rm,
                        h,
                        act,
                        sts2_alphadefect::ad_live::HOLD_BUDGET_MS,
                    )
                    .is_ok()
                    {
                        held += 1;
                        if let Some(fl) = fights.last_mut() {
                            fl.changed = fl.changed.saturating_sub(1);
                        }
                        act = act_pre_ad;
                    }
                }
            }
            if fighting
                && matches!(host.actions().get(act), Some(RunAction::DrinkPotion { .. }))
            {
                if let Some(fl) = fights.last_mut() {
                    fl.potions_used += 1;
                }
            }
            dg_combat.add(steps as u64);
            dg_combat.add(act as u64);
        }
        dg_all.add(steps as u64);
        dg_all.add(act as u64);
        if let Err(e) = host.step(&mut rm, act) {
            err = Some(format!("step failed: {e}"));
            break;
        }
        stepped = true;
        steps += 1;
        if steps >= args.max_steps {
            err = Some("step cap".into());
            break;
        }
        if t0.elapsed().as_secs_f64() - ooc_s > args.max_run_secs {
            err = Some("time cap".into());
            break;
        }
    }
    let rs = &rm.run_state;
    if in_fight {
        if let Some(fl) = fights.last_mut() {
            if fl.hp1.is_none() && !rs.player_won {
                fl.hp1 = Some(i64::from(rs.current_hp.max(0)));
            }
        }
    }
    let stuck = err.is_some() || header[15] != 0;
    let win = err.is_none() && header[5] != 0 && header[15] == 0;
    json!({
        "type": "done",
        "seed": seed,
        "win": win,
        "stuck": stuck,
        "act": header[6] + 1,
        "floor": header[7],
        "hp": rs.current_hp.max(0),
        "max_hp": rs.max_hp,
        "steps": steps,
        "combat_decisions": combat_decisions,
        "ad_searches": ad_searches,
        "ad_changed": ad_changed,
        "rules_taken": rules_taken,
        "rules35_taken": r35_taken,
        "held": held,
        "ooc_decisions": ooc_decisions,
        "ooc_auto": ooc_auto,
        "ooc_off_model": ooc_off_model,
        "searches": fights.iter().map(|f| f.searches).sum::<usize>(),
        "changed": fights.iter().map(|f| f.changed).sum::<usize>(),
        "digest": dg_all.hex(),
        "combat_digest": dg_combat.hex(),
        "deck": deck_value(&rm),
        "relics": wire::relics(&rm),
        "errors": errors,
        "err": err,
        "s": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
        "s_ooc_wait": (ooc_s * 10.0).round() / 10.0,
        "infer": model.backend(),
        "fights": fights.iter().map(Fight::to_value).collect::<Vec<_>>(),
    })
}

fn main() {
    let args = parse_args();
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        std::env::set_var("RAYON_NUM_THREADS", "1");
    }
    let _scope = sts2_e2e::build::Scope::enter(GameVersion::V0_114_0);
    sts2_core::event_log::arm_new_combats(true);
    sts2_advisor::serve::install_engine();
    let infer = args
        .server
        .as_ref()
        .map_or_else(|| "tract".to_string(), |s| format!("remote:{s}"));
    let model = Model::open(&infer, &args.model).unwrap_or_else(|e| {
        eprintln!("fool_hybrid_bridge: model: {e}");
        std::process::exit(2)
    });
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    let mut rec = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        play_run(&args, &model, &mut out, &mut input)
    }))
    .unwrap_or_else(|p| {
        let why = p
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_string()))
            .unwrap_or_default();
        json!({"type": "done", "seed": args.seed, "win": false, "stuck": true,
               "err": format!("panic: {}", why.chars().take(200).collect::<String>())})
    });
    rec["rules"] = json!(if args.rules { "all" } else { "off" });
    rec["ad"] = json!(args.ad);
    rec["rooms"] = json!(if args.all_rooms { "all" } else { "boss,elite" });
    rec["ooc_mode"] = json!(match args.ooc {
        Ooc::Stdio => "stdio",
        Ooc::Model => "model",
    });
    let mut out = std::io::stdout().lock();
    writeln!(out, "{rec}").expect("write");
    out.flush().expect("flush");
}
