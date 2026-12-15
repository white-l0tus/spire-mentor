//! The AlphaDefect brain against the AlphaDefect host it imitates.
//!
//! Plays A10 runs (the Fool's on v0.114.0; `--character silent` and
//! `--game-version v0.115.0` for others) with the adapter's [`Host`] and the model
//! (the reference: what AlphaDefect sees in its own runs, as in lockstep),
//! and at the decisions the mod asks about builds the state the mod would
//! send from the reference run (run envelope, map, RNG cursors, the screen's
//! options), runs it through the brain ([`AlphaDefect`]: graft, host, model,
//! the screen handlers), and compares the brain's policy with the
//! reference's over the same candidates: argmax agreement and the total
//! variation distance, by surface.
//!
//! The fight's board is not synthesized: the brain gets the reference's
//! fight state, cloned (`--fight exact`) or sent through the engine wire
//! (`--fight wire`). Everything the rebuild loses beyond that is measured.
//!
//! Surfaces: fights, card rewards, the map, rest sites, shops (with the
//! whole `stock`, as advisor mode sends it), event pages (the player's pick
//! fed back as a `human_action`), Neow and the Ancients' relic offers
//! (`event_neow`, `event_ancient`), out-of-fight deck screens
//! (`card_select`), and in-fight selects (`fight_select:<choice kind>`: the
//! mod's `card_select` with its embedded board, on the choice's first
//! pick; the brain replays the move that opened it from the last fight
//! board). `--plans` also follows each fight read's turn plan: where the
//! reference made the plan's first move and it opened a choice, the plan's
//! `choose` step against the reference's picks there. Candidates are compared by what they do
//! ([`sts2_alphadefect::backend::candidate_key`]): a shop buy by its ware,
//! a deck pick by its card. Columns: argmax agreement, total variation,
//! the reference's mass on candidates the brain lacks, and the value
//! head's difference.
//!
//! `--dread` plays Dread runs.
//!
//! `--compass` hands the reference Golden Compass on reaching Act 2, so Act 2
//! is the golden path and Act 3 follows it; the surfaces are then counted by
//! act, and `--dump` keeps every Act 2 and 3 request up to `FID_DUMP_N` per
//! act and surface, one-option ones included. `--hp N` starts the reference
//! on N HP and max HP, to reach the later acts.
//!
//! `--fight board` sends the fight as the LIVE path gets it: the mod's
//! `combat_action` board (only the fields `SimCombatHandler` sends, built
//! from the engine wire), through the board import, and with `--mirror` the
//! advisor's fight mirror carried across each fight and following the
//! reference's moves as the mod reports them (`human_action`). The frame
//! diff then lists every model input the live path gets wrong.
//!
//! Every answer the brain sends is also held to what the mod reads off it
//! ([`AnswerTally`]): finite win probabilities, the crown on the model's
//! greedy move, and which answers a rule or the search had a part in.
//!
//! Diagnostics: `FID_TOP=N` diff keys per surface, `FID_BOARD_DUMP=1` each
//! board and its engine wire's player, `FID_KEY=<prefix>`
//! prints the frames whose diff starts so, `FID_KINDS=1` every decision's
//! kind and candidates, `FID_VALUES=1` the reference's value head,
//! `FID_SELECT=engine` hands a rebuilt in-fight select the reference's own
//! fight under `--fight board` too, in place of its embedded board,
//! `FID_FAIL=1` every decision the brain gave no answer for, with what
//! opened it and the moves before it,
//! `--dump F` (`FID_DUMP_N` per surface) the requests as the mod sends them.
//!
//! ```text
//! cargo +1.99.1 run --release --example fidelity -- --start 2560 --count 16 \
//!     --fight wire --block --lookahead
//! cargo +1.99.1 run --release --example fidelity -- --character silent \
//!     --game-version v0.115.0 --model silent_v2600.onnx --fight board --block
//! ```

use std::collections::BTreeMap;
use std::path::PathBuf;

use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_advisor::display_names::Names;
use sts2_advisor::instinct::{combat_form, Pick};
use sts2_advisor::instinct_advisor::{Context, ExternalBrain};
use sts2_alphadefect::backend::{AlphaDefect, FrameCopy, Read};
use sts2_alphadefect::model::{Model, Output};
use sts2_core::run_manager::{Phase, RunAction, RunManager};
use sts2_core::GameVersion;

struct Args {
    prefix: String,
    start: usize,
    count: usize,
    fight: String,
    lookahead: bool,
    model: PathBuf,
    /// Print the first few disagreements per surface.
    show: usize,
    max_steps: usize,
    /// Write the first few requests per surface here (JSONL, the mod's
    /// `advice_request` shape) for an end-to-end replay.
    dump: Option<PathBuf>,
    /// Attach the `alphadefect` block the mod would send (the reference's
    /// own values).
    block: bool,
    /// Check the turn plans' choice steps against the reference's picks.
    plans: bool,
    /// `--fight board`: carry the advisor's fight mirror across each fight,
    /// following the reference's moves as the mod reports them.
    mirror: bool,
    /// Whose runs are played, and on which build.
    character: sts2_core::CharacterId,
    game_version: GameVersion,
    /// `--dread`: the reference plays Dread runs, and the envelope names the
    /// mode and the dominion as the mod does.
    game_mode: sts2_core::GameMode,
    /// `--compass`: the reference takes Golden Compass on reaching Act 2.
    compass: bool,
    /// `--hp`: the reference's starting HP and max HP.
    hp: Option<i32>,
}

fn parse_args() -> Args {
    let mut a = Args {
        prefix: "LS".into(),
        start: 2560,
        count: 4,
        fight: "exact".into(),
        lookahead: false,
        model: PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../sts2-pycli/data/alphadefect/fool_v32260.onnx"
        )),
        show: 3,
        max_steps: 3000,
        dump: None,
        block: false,
        plans: false,
        mirror: false,
        character: sts2_core::CharacterId::Fool,
        game_version: GameVersion::V0_114_0,
        game_mode: sts2_core::GameMode::Standard,
        compass: false,
        hp: None,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let next = v.get(i + 1).cloned().unwrap_or_default();
        match v[i].as_str() {
            "--prefix" => a.prefix = next,
            "--start" => a.start = next.parse().expect("--start"),
            "--count" => a.count = next.parse().expect("--count"),
            "--fight" => a.fight = next,
            "--model" => a.model = PathBuf::from(next),
            "--show" => a.show = next.parse().expect("--show"),
            "--character" => {
                a.character = fool_alphadefect_adapter::host::character(&next.to_uppercase())
                    .expect("--character");
            }
            "--game-version" => a.game_version = next.parse().expect("--game-version"),
            "--max-steps" => a.max_steps = next.parse().expect("--max-steps"),
            "--dump" => a.dump = Some(PathBuf::from(next)),
            "--block" => {
                a.block = true;
                i += 1;
                continue;
            }
            "--plans" => {
                a.plans = true;
                i += 1;
                continue;
            }
            "--dread" => {
                a.game_mode = sts2_core::GameMode::Dread;
                i += 1;
                continue;
            }
            "--compass" => {
                a.compass = true;
                i += 1;
                continue;
            }
            "--hp" => a.hp = Some(next.parse().expect("--hp")),
            "--mirror" => {
                a.mirror = true;
                i += 1;
                continue;
            }
            "--lookahead" => {
                a.lookahead = true;
                i += 1;
                continue;
            }
            other => panic!("unknown flag {other}"),
        }
        i += 2;
    }
    a
}

/// A candidate's identity across the two runs: its run action as the
/// handlers read it.
fn action_key(a: &RunAction, combat: bool) -> Value {
    let v = sts2_wire::emit::run_action_to_value(a);
    if combat {
        combat_form(&v)
    } else {
        v
    }
}

fn card_obj(c: &sts2_core::cards::Card, index: Option<usize>) -> Value {
    let mut o = json!({
        "id": c.card_id.to_python_name(),
        "type": format!("{:?}", c.card_type),
        "upgrade_level": i64::from(u8::from(c.upgraded)) + i64::from(c.extra_upgrades),
    });
    if let Some((id, n)) = sts2_wire::emit::run_manager::card_enchantment(&c.enchantments) {
        o["enchantment"] = json!(id);
        o["enchantment_amount"] = json!(n);
    }
    if let Some(i) = index {
        o["index"] = json!(i);
    }
    o
}

const RNG_STREAMS: [&str; 16] = [
    "up_front",
    "shuffle",
    "unknown_map_point",
    "combat_card_generation",
    "combat_potion_generation",
    "combat_card_selection",
    "combat_energy_costs",
    "combat_targets",
    "monster_ai",
    "niche",
    "combat_orbs",
    "treasure_room",
    "rewards",
    "shops",
    "transformations",
    "non_combat_generation",
];

/// The envelope the mod sends with every run-level request.
fn envelope(rm: &RunManager, seed: &str) -> Value {
    let rs = &rm.run_state;
    let deck: Vec<Value> = sts2_wire::emit::run_manager::effective_master_deck_indices(rm)
        .into_iter()
        .map(|i| card_obj(&rs.master_deck[i], None))
        .collect();
    let relics: Vec<Value> = rs
        .relics
        .iter()
        .map(|r| {
            let id = r.to_python_name();
            let mut o = json!({"id": id});
            if rs.wax_relics.contains(r) {
                o["is_wax"] = json!(true);
            }
            if rs.melted_relics.contains(r) {
                o["is_melted"] = json!(true);
            }
            if let Some(&c) = rs.relic_counters.get(r) {
                if let Some(shown) = sts2_e2e::snapshot::display_counter(id, i64::from(c)) {
                    o["counter"] = json!(shown);
                }
            }
            let c = rs.relic_counters.get(r).copied().unwrap_or(0);
            relic_state(&mut o, c, 0, false);
            o
        })
        .collect();
    let slots = rs.max_potion_slots.max(0) as usize;
    let potions: Vec<Value> = (0..slots)
        .map(|i| {
            let held = rs.potions.iter().enumerate().find(|(j, _)| {
                rs.potion_slot_indices
                    .get(*j)
                    .map_or(*j, |&s| usize::from(s))
                    == i
            });
            match held {
                Some((_, k)) => json!({"slot": i, "id": k.python_name()}),
                None => json!({"slot": i, "empty": true}),
            }
        })
        .collect();
    let mut rng = rs.rng.clone();
    let mut counters = serde_json::Map::new();
    for name in RNG_STREAMS {
        if let Some(s) = rng.stream_mut(name) {
            counters.insert(name.into(), json!(s.counter()));
        }
    }
    let mut map = sts2_wire::emit::run_manager::full_map(rm);
    if map.is_object() {
        let cur = rs.current_room.as_ref().and_then(|r| r.map_coord);
        map["current"] = cur.map_or(Value::Null, |c| json!({"col": c.col, "row": c.row}));
        map["visited"] = Value::Array(
            rs.visited_map_coords
                .iter()
                .map(|c| json!({"col": c.col, "row": c.row}))
                .collect(),
        );
    }
    let mut env = json!({
        "seed": seed,
        "act": rs.act_index,
        "floor": rs.total_floor + i32::from(rs.act_index),
        "game_version": rs.game_version.as_str(),
        "player_count": 1,
        "run_state": {
            "character": format!("{:?}", rs.character_id).to_uppercase(),
            "ascension": rs.ascension_level,
            "hp": rs.current_hp,
            "max_hp": rs.max_hp,
            "gold": rs.gold,
            "potions": potions,
            "potion_slot_count": slots,
            "relics": relics,
            "master_deck": deck,
        },
        "rng": {"run_seed": rs.rng.seed, "counters": counters},
        "map": map,
    });
    if rs.game_mode.is_dread() {
        env["run_state"]["game_mode"] = json!(rs.game_mode.as_str());
        env["run_state"]["dominion"] = json!(sts2_wire::emit::run_manager::current_dominion(rm));
    }
    if let Some(r) = rs.current_room {
        env["current_room"] = json!(format!("{:?}", r.room_type));
        // A fight an event option starts: the game's room is the fight's
        // until the next map node (the engine keeps the event room).
        if r.room_type == sts2_core::runstate::RoomType::Event
            && rs.current_event.is_none()
            && EVENT_FIGHT_FLOOR.load(std::sync::atomic::Ordering::Relaxed) == rs.total_floor
        {
            if let Some(c) = rm.combat.as_ref() {
                env["current_room"] = json!(if c.is_boss {
                    "Boss"
                } else if c.is_elite {
                    "Elite"
                } else {
                    "Monster"
                });
            }
        }
    }
    env
}

/// The relic's `is_used_up` and `status` on the wire, as C# holds them
/// (`RelicModel.IsUsedUp`, `Status`): what the reference's encoder reads off
/// the engine's `counter`. Melting disables a relic (`MeltRelicInternal`).
fn relic_state(o: &mut Value, counter: i32, round: i32, in_combat: bool) {
    use fool_alphadefect_adapter::obs::relics;
    let key = format!("RELIC.{}", o["id"].as_str().unwrap_or(""));
    let (_, _, used) = relics::display(&key, counter, round, in_combat);
    let (active, disabled, _) = relics::status(&key, counter, round, in_combat);
    let melted = o["is_melted"].as_bool().unwrap_or(false);
    o["is_used_up"] = json!(used);
    o["status"] = json!(if used || disabled || melted {
        "Disabled"
    } else if active {
        "Active"
    } else {
        "Normal"
    });
}

/// The floor of the last fight an event started (the envelope's room).
static EVENT_FIGHT_FLOOR: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-99);

/// `CamelCase` as the game's `UPPER_SNAKE` entry.
fn entry_of(name: &str) -> String {
    let mut out = String::new();
    for (i, ch) in name.chars().enumerate() {
        if ch.is_ascii_uppercase() && i > 0 {
            out.push('_');
        }
        out.push(ch.to_ascii_uppercase());
    }
    out
}

/// The shop the mod sends: `options` (leave, then every buyable slot),
/// `stock` (every slot), `purge_cost`.
fn shop_message(rm: &RunManager, msg: &mut Value) -> Option<()> {
    use sts2_core::shop::is_shop_entry_available;
    let rs = &rm.run_state;
    let inv = rm.shop_inventory()?;
    let relics = rs.active_relics();
    let mut options = vec![
        json!({"index": 0, "id": "leave_shop", "action": "leave_shop",
                                  "label": "Leave shop", "enabled": true}),
    ];
    let mut stock = Vec::new();
    let mut slot = |kind: &str, base: i32, item: Value, extra: &[(&str, Value)], can: bool| {
        let price = inv.cost(&relics, base);
        let stocked = is_shop_entry_available(base);
        let affordable = price <= rs.gold;
        let mut row = json!({"kind": kind, "label": kind, "price": price, "stocked": stocked,
                             "affordable": affordable, "item": item});
        for (k, v) in extra {
            row[*k] = v.clone();
        }
        if stocked && affordable && can {
            let i = options.len();
            let mut o = json!({"index": i, "id": kind, "action": kind, "label": kind,
                               "enabled": true, "price": price, "item": row["item"].clone()});
            for (k, v) in extra {
                o[*k] = v.clone();
            }
            options.push(o);
            // Advisor mode's stock rows name no option (the autopilot's
            // do): the brain matches them to the options by ware and price.
            if std::env::var("FID_STOCK_OPTION").is_ok() {
                row["option"] = json!(i);
            }
        }
        stock.push(row);
    };
    for (colorless, list) in [(false, &inv.cards), (true, &inv.colorless_cards)] {
        for e in list {
            let item = e.card.as_ref().map_or(Value::Null, |c| {
                let mut o = card_obj(c, None);
                o["type"] = json!(format!("{:?}", c.card_type));
                o
            });
            slot(
                "buy_card",
                e.price,
                item,
                &[
                    ("on_sale", json!(e.on_sale)),
                    ("is_colorless", json!(colorless)),
                ],
                true,
            );
        }
    }
    for e in &inv.relics {
        let item = e
            .relic_id
            .map_or(Value::Null, |r| json!({"id": r.to_python_name()}));
        slot("buy_relic", e.price, item, &[], true);
    }
    let room = rs.potions.len() < rs.max_potion_slots.max(0) as usize;
    for e in &inv.potions {
        let item = e
            .potion_kind
            .map_or(Value::Null, |k| json!({"id": k.python_name()}));
        slot("buy_potion", e.price, item, &[], room);
    }
    let mut purge = None;
    if !inv.fake_merchant {
        let base = if inv.removal_used {
            sts2_core::shop::SHOP_ENTRY_SOLD_OUT_PRICE
        } else {
            inv.removal_cost
        };
        // `purge_cost`: the removal slot is among the purchasable ones.
        let cost = inv.cost(&relics, inv.removal_cost);
        if !inv.removal_used && cost <= rs.gold {
            purge = Some(cost);
        }
        slot("remove_card", base, Value::Null, &[], true);
    }
    msg["options"] = Value::Array(options);
    msg["stock"] = Value::Array(stock);
    msg["player_gold"] = json!(rs.gold);
    if let Some(p) = purge {
        msg["purge_cost"] = json!(p);
    }
    Some(())
}

/// The event page the mod sends (`options`), Neow's and an Ancient's
/// relic offers included: `(bucket, ())`.
fn event_message(rm: &RunManager, msg: &mut Value) -> Option<&'static str> {
    use sts2_core::run_manager::Phase as P;
    let rs = &rm.run_state;
    if rm.phase() == P::BossRelic {
        let options: Vec<Value> = rm
            .boss_relic_options()
            .iter()
            .enumerate()
            .map(|(i, r)| {
                let id = r.to_python_name();
                json!({"index": i, "id": "event_choice", "action": "event_choice", "label": id,
                       "enabled": true, "event_id": "", "text_key": "", "relic_id": id})
            })
            .collect();
        msg["options"] = Value::Array(options);
        return Some("event_ancient");
    }
    let ev = rs.current_event?;
    let event_id = entry_of(ev.python_name());
    if ev == sts2_core::events::EventId::Neow {
        let (a, b, c) = sts2_wire::emit::run_manager::neow_offers(rm)?;
        let options: Vec<Value> = [a, b, c]
            .iter()
            .enumerate()
            .map(|(i, r)| {
                let id = r.to_uppercase();
                json!({"index": i, "id": "event_choice", "action": "event_choice", "label": id,
                       "enabled": true, "event_id": "NEOW",
                       "text_key": format!("NEOW.pages.INITIAL.options.{id}"), "relic_id": id})
            })
            .collect();
        msg["options"] = Value::Array(options);
        return Some("event_neow");
    }
    let infos = sts2_wire::emit::run_manager::event_option_infos_with(rm, false);
    let options: Vec<Value> = infos
        .as_array()?
        .iter()
        .enumerate()
        .map(|(i, o)| {
            let key = o["loc_key"].as_str().filter(|k| !k.is_empty()).map_or_else(
                || {
                    format!(
                        "{event_id}.pages.X.options.{}",
                        o["option_id"].as_str().unwrap_or("")
                    )
                },
                str::to_string,
            );
            json!({"index": i, "id": "event_choice", "action": "event_choice",
                   "label": o["label"], "enabled": o["enabled"], "event_id": event_id,
                   "text_key": key, "relic_id": ""})
        })
        .collect();
    msg["options"] = Value::Array(options);
    msg["event_id"] = json!(event_id);
    Some("event")
}

/// An out-of-fight deck screen the mod sends (`card_select`), from the
/// host's candidates.
fn card_select_message(rm: &RunManager, actions: &[RunAction], msg: &mut Value) -> Option<()> {
    let rs = &rm.run_state;
    let mut prompt = None;
    let mut cards = Vec::new();
    let mut optional = false;
    for a in actions {
        let v = sts2_wire::emit::run_action_to_value(a);
        let verb = v["action"].as_str().unwrap_or("").to_string();
        let p = match verb.as_str() {
            "remove_deck_card" | "shop_remove_card" => "TO_REMOVE",
            "upgrade_deck_card" | "smith_card" => "TO_UPGRADE",
            "transform_deck_card" => "TO_TRANSFORM",
            "enchant_deck_card" => "TO_ENCHANT",
            "grant_deck_card" => "TO_OBTAIN",
            _ => {
                optional = true;
                continue;
            }
        };
        prompt.get_or_insert(p);
        let card = if verb == "grant_deck_card" {
            let g = rs.pending_card_grants.first()?;
            let i = v["idx"].as_u64()? as usize;
            match g.options.get(i) {
                Some(c) => card_obj(c, None),
                // The grid's confirm.
                None => {
                    optional = true;
                    continue;
                }
            }
        } else {
            let k = sts2_alphadefect::backend::candidate_key(rm, a);
            let g = k.get("deck_gone")?;
            let mut o = json!({"id": g[0], "upgrade_level": g[1]});
            if let Some(e) = g[2].as_array() {
                o["enchantment"] = e[0].clone();
                o["enchantment_amount"] = e[1].clone();
            }
            o
        };
        let mut card = card;
        card["index"] = json!(cards.len());
        cards.push(card);
    }
    let prompt = prompt?;
    if prompt == "TO_ENCHANT" {
        let e = rs.pending_deck_enchants.first()?;
        msg["pending_enchantment"] = json!(entry_of(e.enchantment.python_name()));
        msg["enchantment_amount"] = json!(e.amount);
    }
    let (mut min, mut max) = (usize::from(!optional), 1);
    if prompt == "TO_OBTAIN" {
        if let Some(g) = rs.pending_card_grants.first() {
            // The game's grid keeps its bounds; the mod lists the cards
            // still to pick and those taken (`selected_cards`).
            let k = g.picked.len();
            max = g.pick + k;
            min = if g.min_pick > 0 { g.min_pick + k } else { 0 };
            if k > 0 {
                msg["selected_count"] = json!(k);
                msg["selected_cards"] =
                    Value::Array(g.picked.iter().map(|c| card_obj(c, None)).collect());
            }
        }
    }
    msg["prompt_key"] = json!(prompt);
    msg["cards"] = Value::Array(cards);
    msg["min_select"] = json!(min);
    msg["max_select"] = json!(max);
    msg["cancelable"] = json!(optional);
    Some(())
}

/// A wire card as the mod's board serializes it (`SimStateExtractor.
/// SerializeCard`): only the fields the mod sends.
fn board_card(c: &Value, pile: &str, st: &sts2_core::CombatState) -> Value {
    let id = c["id"].clone();
    let cost = c
        .get("cost_override")
        .cloned()
        .unwrap_or_else(|| c["base_cost"].clone());
    let mut o = json!({
        "id": id, "name": id, "pile": pile,
        "upgrade_level": i64::from(c["upgraded"].as_bool().unwrap_or(false))
            + c.get("extra_upgrades").and_then(Value::as_i64).unwrap_or(0),
        "base_cost": c["base_cost"], "cost": cost, "effective_cost": cost,
        "stats": {"damage": c["base_damage"], "block": c["base_block"]},
    });
    for k in [
        "persistent_cost",
        "played_cost",
        "stable_cost",
        "star_cost",
        "persistent_star_cost",
        "base_replay_count",
        "affliction",
        "affliction_stacks",
        "enchantment",
        "enchantment_amount",
    ] {
        if let Some(v) = c.get(k).filter(|v| !v.is_null()) {
            o[k] = v.clone();
        }
    }
    // The layered costs (`SafePersistentCost` & co.): what the instance's
    // own cost becomes once this turn's modifiers wear off, once it is
    // played, and both; sent only where it differs.
    let live = c["stable_idx"]
        .as_u64()
        .and_then(|u| sts2_core::CardUid::new(u32::try_from(u).ok()?))
        .and_then(|u| sts2_core::card_by_uid(&st.cards, u));
    if let Some(card) = live.filter(|k| !k.is_x_cost() && !k.cost.mods().is_empty()) {
        let now = card.cost.local().max(0);
        let mut next = card.cost;
        next.end_of_turn_cleanup();
        let mut again = card.cost;
        again.after_card_played_cleanup();
        let mut both = next;
        both.after_card_played_cleanup();
        for (k, v) in [
            ("persistent_cost", next.local().max(0)),
            ("played_cost", again.local().max(0)),
            ("stable_cost", both.local().max(0)),
        ] {
            if v != now {
                o[k] = json!(v);
            }
        }
    }
    // The combat vars the mod sends (`SimStateExtractor.SerializeCard`).
    let mut vars = serde_json::Map::new();
    for k in ["return_if_played_round", "generated_in_combat"] {
        if let Some(v) = c.get("combat_vars").and_then(|v| v.get(k)) {
            vars.insert(k.into(), v.clone());
        }
    }
    if !vars.is_empty() {
        o["combat_vars"] = Value::Object(vars);
    }
    // The keywords as the mod's bools: the engine's wire names the first two
    // in a hand card's `flags`, and leaves Retain out.
    for k in ["ethereal", "innate"] {
        if c["flags"].as_array().is_some_and(|f| f.contains(&json!(k))) {
            o[k] = json!(true);
        }
    }
    if let Some(card) = live {
        o["type"] = json!(format!("{:?}", card.card_type));
        let (p, uid) = (&st.player, card.uid);
        let retain = sts2_core::card_effects::card_retain_inst(card);
        let sly = sts2_core::card_effects::card_sly_in(card.card_id, st.game_version)
            || p.sly_this_combat.contains(&uid);
        for (k, on) in [
            ("retain", retain),
            ("will_retain", retain || p.retain_this_turn.contains(&uid)),
            ("sly", sly),
            ("sly_this_turn", sly || p.sly_this_turn.contains(&uid)),
        ] {
            o[k] = json!(on);
        }
    }
    o
}

/// A wire power as the board's (`SerializePower`): `NAME_POWER`, amount,
/// what the game displays.
fn board_power(p: &Value) -> Value {
    let name = p["name"].as_str().unwrap_or("");
    json!({"id": format!("{name}_POWER"), "name": name, "amount": p["amount"],
           "display_amount": p.get("display_amount").cloned().unwrap_or(p["amount"].clone())})
}

/// The mod's `combat_action` board for the reference's fight, from the
/// engine wire: what `SimCombatHandler.BuildCombatState` sends (piles,
/// enemies with their move machine's `ai`, the player and the belt), and
/// nothing the engine keeps that the game does not show (arrows, melodies,
/// RNG cursors inside the fight, power counters, the draw order).
fn mod_board(rm: &RunManager, msg: &Value) -> Option<Value> {
    let c = rm.combat.as_ref()?;
    let w = sts2_wire::emit::combat_state_to_value(c).ok()?;
    let mut b = msg.clone();
    b["type"] = json!("combat_action");
    let deck = &w["deck"];
    let pile = |k: &str, name: &str| -> Vec<Value> {
        deck[k]
            .as_array()
            .into_iter()
            .flatten()
            .map(|x| board_card(x, name, c))
            .collect()
    };
    b["hand"] = Value::Array(pile("hand", "Hand"));
    for (k, name) in [
        ("draw_pile", "Draw"),
        ("discard_pile", "Discard"),
        ("exhaust_pile", "Exhaust"),
    ] {
        let cards = pile(k, name);
        b[k] = json!({"type": name, "count": cards.len(), "cards": cards});
    }
    // A select's board: the card that opened it waits here for the picks.
    let play: Vec<Value> = c
        .player
        .play
        .iter()
        .filter_map(|&u| sts2_core::card_by_uid(&c.cards, u))
        .enumerate()
        .map(|(i, k)| card_obj(k, Some(i)))
        .collect();
    b["play_pile"] = json!({"type": "Play", "count": play.len(), "cards": play});
    let enemies: Vec<Value> = w["encounter"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|e| {
            let id = entry_of(e["kind"].as_str().unwrap_or(""));
            let intents: Vec<Value> = e["intents"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|i| {
                    json!({"intent_type": i["kind"],
                           "damage": i.get("effective_amount").cloned().unwrap_or(i["amount"].clone()),
                           "hits": i.get("times").cloned().unwrap_or(json!(1))})
                })
                .collect();
            let mut o = json!({
                "id": id, "name": id, "hp": e["hp"], "max_hp": e["max_hp"], "block": e["block"],
                "is_alive": !e["is_dead"].as_bool().unwrap_or(false),
                "powers": e["powers"].as_array().into_iter().flatten().map(board_power).collect::<Vec<_>>(),
                "next_move_id": e["move_state"], "intents": intents,
            });
            if let Some(ai) = e.get("ai").filter(|a| a.is_object()) {
                let mut a = json!({"log": ai["log"]});
                for k in ["performed_first_move", "performed", "forced_next"] {
                    if let Some(v) = ai.get(k).filter(|v| !v.is_null()) {
                        a[k] = v.clone();
                    }
                }
                o["ai"] = a;
            }
            o
        })
        .collect();
    b["enemies"] = Value::Array(enemies);
    let p = &w["player"];
    let mut player = json!({
        "hp": p["hp"], "max_hp": p["max_hp"], "block": p["block"], "energy": p["energy"],
        "max_energy": p["max_energy"],
        "powers": p["powers"].as_array().into_iter().flatten().map(board_power).collect::<Vec<_>>(),
    });
    for k in [
        "cards_played_this_turn",
        "cards_drawn_this_combat",
        "cards_exhausted_this_combat",
        "unblocked_hits_this_combat",
        "hp_lost_this_turn",
        "bound_card_played_this_turn",
    ] {
        if let Some(v) = p.get(k).filter(|v| !v.is_null()) {
            player[k] = v.clone();
        }
    }
    b["player"] = player;
    b["potions"] = b["run_state"]["potions"].clone();
    // The live relics' counters (the run's are synced when the fight ends).
    if let Some(relics) = b["run_state"]["relics"].as_array_mut() {
        for (r, live) in relics
            .iter_mut()
            .zip(p["relics"].as_array().into_iter().flatten())
        {
            let id = r["id"].as_str().unwrap_or("").to_string();
            match live["counter"]
                .as_i64()
                .and_then(|c| sts2_e2e::snapshot::display_counter(&id, c))
            {
                Some(shown) => r["counter"] = json!(shown),
                None => {
                    if let Some(o) = r.as_object_mut() {
                        o.remove("counter");
                    }
                }
            }
            // A counter the engine keeps on the run stands there in a fight
            // too.
            if !fool_alphadefect_adapter::obs::relics::run_level(&id) {
                let n = live["counter"].as_i64().unwrap_or(0);
                let n = i32::try_from(n).unwrap_or(i32::MAX);
                relic_state(r, n, i32::from(c.turn_number()), true);
            }
        }
    }
    b["orbs"] = json!([]);
    b["orb_capacity"] = json!(0);
    b["round"] = w["round"].clone();
    Some(b)
}

/// The `human_action` the mod reports for the reference's move (the
/// mirror follows it): a play names its card, a drink its potion.
fn world_action(rm: &RunManager, a: Option<&RunAction>) -> Option<Value> {
    let c = rm.combat.as_ref()?;
    match *a? {
        RunAction::PlayCard { hand_idx, target } => {
            let card = c
                .player
                .hand
                .get(hand_idx)
                .and_then(|&u| sts2_core::card_by_uid(&c.cards, u))?;
            Some(json!({"decision_type": "combat_action", "action": "play",
                        "card": {"id": card.card_id.to_python_name(), "upgraded": card.upgraded},
                        "target_index": target}))
        }
        RunAction::DrinkPotion {
            potion_slot,
            target,
        } => {
            let k = c.player.potions.get(potion_slot)?;
            Some(json!({"decision_type": "combat_action", "action": "potion",
                        "potion": {"id": k.python_name()}, "target_index": target}))
        }
        RunAction::EndTurn => Some(json!({"decision_type": "combat_action", "action": "end_turn"})),
        _ => None,
    }
}

/// An in-fight select the mod sends (`card_select` with its embedded
/// board), on the first pick of the reference's choice: `(bucket, message)`
/// by choice kind. The cards carry no names: the brain matches them to
/// the engine's options by id and upgrade.
///
/// `board`: the fight turn's request there, which the mod embeds whole.
fn fight_select_message(rm: &RunManager, seed: &str, board: &Value) -> Option<(String, Value)> {
    let c = rm.combat.as_ref()?;
    let pc = c.pending_choice.as_ref()?;
    if !pc.picked.is_empty() {
        return None;
    }
    let cards: Vec<Value> = pc
        .options
        .iter()
        .enumerate()
        .map(|(i, o)| {
            let card = o.card_uid.and_then(|u| sts2_core::card_by_uid(&c.cards, u));
            let (id, up) = card.map_or((o.card_id, o.upgraded), |k| {
                (k.card_id, k.upgraded || k.extra_upgrades > 0)
            });
            json!({"id": id.to_python_name(), "upgrade_level": i64::from(up), "index": i})
        })
        .collect();
    let mut msg = envelope(rm, seed);
    msg.as_object_mut().expect("object").remove("map");
    let n = cards.len();
    let max = usize::from(pc.max_select).min(n);
    let min = if pc.can_skip {
        0
    } else {
        usize::from(pc.min_select).min(max)
    };
    let (potion, card) = play_source(c);
    // A turn hook's select names the hook (the mod's `source_model`: the
    // relic's or power's `Id.Entry`), as the encoder reads it.
    let hook = || {
        use sts2_core::ChoiceKind as K;
        use sts2_core::PowerKind as P;
        Some(match pc.kind {
            K::ExhaustFromHand if c.player_power_amount(P::Tyranny) > 0 => {
                ("TYRANNY_POWER", "power")
            }
            K::ExhaustFromHand if c.relics.owns(sts2_core::RelicKind::ToastyMittens) => {
                ("TOASTY_MITTENS", "relic")
            }
            K::DiscardFromHand if c.player_power_amount(P::ToolsOfTheTrade) > 0 => {
                ("TOOLS_OF_THE_TRADE_POWER", "power")
            }
            K::DiscardFromHandAndDraw => ("GAMBLING_CHIP", "relic"),
            K::EntropyTransformInHand => ("ENTROPY_POWER", "power"),
            _ => {
                use sts2_core::OriginModel as M;
                return match pc.origin.model {
                    M::Relic(r) => Some((r.python_name(), "relic")),
                    M::Power(p) => Some((p.python_name(), "power")),
                    _ => None,
                };
            }
        })
    };
    let (source, kind) = match (card, potion) {
        (Some(k), _) => (Some(k), "card"),
        (None, Some(k)) => (Some(k), "potion"),
        _ => hook().map_or((None, ""), |(s, k)| (Some(s), k)),
    };
    msg["cards"] = Value::Array(cards);
    msg["min_select"] = json!(min);
    msg["max_select"] = json!(max);
    msg["cancelable"] = json!(pc.can_skip);
    if let Some(src) = source {
        msg["source_model"] = json!(src.rsplit('.').next().unwrap_or(src));
        msg["source_kind"] = json!(kind);
    }
    msg["combat"] = mod_board(rm, board)?;
    Some((format!("fight_select:{:?}", pc.kind), msg))
}

/// The mod's request for the reference's decision, when the check covers it:
/// `(advice_for, message)`.
fn request(
    rm: &RunManager,
    actions: &[RunAction],
    kind: &str,
    seed: &str,
) -> Option<(&'static str, &'static str, Value)> {
    let mut msg = envelope(rm, seed);
    let out = match kind {
        "Shop" if rm.phase() == Phase::Shop => {
            shop_message(rm, &mut msg)?;
            Some(("shop", "shop", msg))
        }
        "Event" => {
            let bucket = event_message(rm, &mut msg)?;
            Some(("event", bucket, msg))
        }
        "CardSelect" if rm.phase() != Phase::Combat => {
            card_select_message(rm, actions, &mut msg)?;
            Some(("card_select", "card_select", msg))
        }
        _ => None,
    };
    if out.is_some() {
        return out;
    }
    let mut msg = envelope(rm, seed);
    let plain = |s: &'static str, m: Value| Some((s, s, m));
    match kind {
        "CardReward" => {
            if rm.card_reward_bundles().is_some() {
                return None;
            }
            let ids = rm.card_reward_options();
            let up = rm.card_reward_upgraded_flags();
            let ench = sts2_wire::emit::run_manager::card_reward_option_enchantments(rm);
            let cards: Vec<Value> = ids
                .iter()
                .enumerate()
                .map(|(i, cid)| {
                    let mut o = json!({
                        "id": cid.to_python_name(),
                        "upgrade_level": i64::from(up.get(i).copied().unwrap_or(false)),
                        "index": i,
                    });
                    if let Some(Some((e, n))) = ench.get(i) {
                        o["enchantment"] = json!(e);
                        o["enchantment_amount"] = json!(n);
                    }
                    o
                })
                .collect();
            if cards.is_empty() {
                return None;
            }
            msg["cards"] = Value::Array(cards);
            msg["can_skip"] = json!(true);
            plain("card_reward", msg)
        }
        "RestSite" => {
            let options: Vec<Value> = rm
                .run_state
                .rest_site_options()
                .iter()
                .filter(|o| o.enabled())
                .enumerate()
                .map(|(i, o)| {
                    json!({"index": i, "id": o.option_id(), "action": "rest_option",
                           "label": o.option_id(), "enabled": true})
                })
                .collect();
            msg["options"] = Value::Array(options);
            plain("rest_site", msg)
        }
        "Map" => {
            let cur = rm.run_state.current_room.as_ref().and_then(|r| r.map_coord);
            let map = rm.run_state.current_act_map.as_ref()?;
            let next: Vec<Value> = rm
                .get_available_actions()
                .iter()
                .filter_map(|a| match a {
                    RunAction::Move { col } => Some((*col, cur.map_or(1, |c| c.row + 1))),
                    _ => None,
                })
                .enumerate()
                .map(|(i, (col, row))| {
                    let ty = map
                        .get_point(sts2_core::map::MapCoord::new(col, row))
                        .map_or("Unknown", |p| {
                            sts2_wire::emit::names::map_point_type_ui_str(p.point_type)
                        });
                    json!({"index": i, "type": ty, "col": col, "row": row})
                })
                .collect();
            if next.is_empty() {
                return None;
            }
            msg["nodes"] = Value::Array(next);
            plain("map_select", msg)
        }
        _ => None,
    }
}

/// The answers as the mod reads them: the estimate's win probabilities, the
/// crown on the model's greedy move, and who had a part in the move.
#[derive(Default)]
struct AnswerTally {
    n: usize,
    /// By `advice.model`, and by the note's brain tag.
    models: BTreeMap<String, usize>,
    tags: BTreeMap<String, usize>,
    /// Records of a rule or a search on the answer (`rules`, `search`, ...).
    records: BTreeMap<&'static str, usize>,
    /// What is wrong with an answer, with the first example.
    wrong: BTreeMap<String, (usize, String)>,
    /// `p_run` and `p_run_hazard`: lowest and highest seen.
    p_run: Option<(f64, f64)>,
    p_run_hazard: Option<(f64, f64)>,
    samples: BTreeMap<&'static str, String>,
}

impl AnswerTally {
    fn note(&mut self, a: &Value, surface: &'static str, fight: bool, read: Option<&(Pick, Read)>) {
        self.n += 1;
        *self.models.entry(a["model"].to_string()).or_default() += 1;
        let note = a["note"].as_str().unwrap_or("");
        *self.tags.entry(note.split(" · ").next().unwrap_or("").into()).or_default() += 1;
        for k in ["rules", "search", "dominance", "reordered", "draw_first"] {
            if a.get(k).is_some_and(|v| !v.is_null()) {
                *self.records.entry(k).or_default() += 1;
            }
        }
        let mut bad = Vec::new();
        let e = &a["estimate"];
        for (k, seen) in [
            ("p_run", &mut self.p_run),
            ("p_run_hazard", &mut self.p_run_hazard),
        ] {
            match e[k].as_f64().filter(|p| (0.0..=1.0).contains(p)) {
                Some(p) => {
                    let (lo, hi) = seen.unwrap_or((p, p));
                    *seen = Some((lo.min(p), hi.max(p)));
                }
                None => bad.push(format!("estimate.{k} is no probability")),
            }
        }
        for k in ["expected_floor", "v_pub"] {
            if e[k].as_f64().is_none() {
                bad.push(format!("estimate.{k} is no number"));
            }
        }
        if !e["milestones"].is_object() {
            bad.push("estimate.milestones is missing".into());
        }
        if surface == "combat_action" && !(e["p_fight"].is_f64() && e["hp_loss_mean"].is_f64()) {
            bad.push("a fight's estimate without p_fight or hp_loss_mean".into());
        }
        if fight && read.is_some_and(|(_, r)| !r.out.logits.iter().all(|x| x.is_finite())) {
            bad.push("a logit is not finite".into());
        }
        // The crowned row holds the policy's greedy candidate: its row's
        // probability is at least that candidate's (rows that share a button
        // are summed).
        let rows = a["options"].as_array().map_or(&[][..], Vec::as_slice);
        let crowned: Vec<&Value> = rows.iter().filter(|o| o["is_best"] == json!(true)).collect();
        if let ([row, ..], Some((pick, _))) = (crowned.as_slice(), read) {
            let p = crowned.iter().filter_map(|r| r["prob"].as_f64()).fold(0.0, f64::max);
            if p + 1e-4 < pick.probs[pick.best] {
                bad.push(format!("{surface}: the crown is not on the greedy move"));
            }
            for k in ["card_index", "target_index", "slot", "index"] {
                let (b, r) = (&a["best"][k], &row[k]);
                if crowned.len() == 1 && !b.is_null() && !r.is_null() && b != r {
                    bad.push(format!("{surface}: best and the crowned row differ"));
                }
            }
        } else if !["one option", "it picked"].iter().any(|n| note.contains(n)) {
            bad.push(format!("{surface}: no crowned row or no read"));
        }
        for b in bad {
            let e = self.wrong.entry(b).or_insert_with(|| (0, a.to_string()));
            e.0 += 1;
        }
        self.samples.entry(surface).or_insert_with(|| {
            json!({"model": a["model"], "note": note, "best": a["best"], "estimate": e}).to_string()
        });
    }

    fn print(&self) {
        println!(
            "\nanswers {}: models {:?}, tags {:?}, rule or search records {:?}",
            self.n, self.models, self.tags, self.records
        );
        println!("  p_run {:?}, p_run_hazard {:?}", self.p_run, self.p_run_hazard);
        for (what, (n, e)) in &self.wrong {
            println!("  WRONG {n} x {what}: {}", e.chars().take(600).collect::<String>());
        }
        for (s, x) in &self.samples {
            println!("  sample {s}: {x}");
        }
    }
}

/// The turn plan's choice steps against the reference's picks there.
#[derive(Default)]
struct PlanTally {
    /// Choices the plan went through, the reference having made the move
    /// that opened them.
    n: usize,
    agree: usize,
    /// The plan made the opening move and stopped before its choice: a
    /// generated offer (by design: its roll is unknown), anything else.
    generated: usize,
    stopped: usize,
    shown: usize,
}

#[derive(Default)]
struct Tally {
    n: usize,
    agree: usize,
    tv: f64,
    unmatched_mass: f64,
    unavailable: usize,
    errors: BTreeMap<String, usize>,
    shown: usize,
    same_frame: usize,
    diff_keys: BTreeMap<String, usize>,
    diff_ex: BTreeMap<String, String>,
    /// Keys seen on frames whose argmax disagrees.
    diff_bad: BTreeMap<String, usize>,
    bad: usize,
    /// Summed |value head difference|, and the largest (with where).
    dv: f64,
    dv_max: (f64, String),
}

/// Compare the brain's pick with the reference's policy over the
/// reference's candidates: `(argmax agrees, total variation, mass of the
/// reference's candidates the brain does not have)`.
fn compare(ref_keys: &[Value], ref_probs: &[f64], bk: &[Value], pick: &Pick) -> (bool, f64, f64) {
    let mut tv = 0.0;
    let mut missing = 0.0;
    let mut used = vec![false; bk.len()];
    for (k, &p) in ref_keys.iter().zip(ref_probs) {
        match bk.iter().enumerate().position(|(j, b)| !used[j] && b == k) {
            Some(j) => {
                used[j] = true;
                tv += (p - pick.probs[j]).abs();
            }
            None => {
                tv += p;
                missing += p;
            }
        }
    }
    for (j, u) in used.iter().enumerate() {
        if !u {
            tv += pick.probs[j];
        }
    }
    let ref_best = ref_probs
        .iter()
        .enumerate()
        .fold(0, |b, (i, &p)| if p > ref_probs[b] { i } else { b });
    let agree = bk.get(pick.best).is_some_and(|b| *b == ref_keys[ref_best]);
    (agree, tv / 2.0, missing)
}

/// What differs between the reference's frame and the brain's: header
/// cells, token (kind, id, zone) multiset, features of matched tokens.
fn frame_diff(a: &FrameCopy, b: &FrameCopy) -> Vec<String> {
    use fool_alphadefect_adapter::obs::{vocab, TOK_FEATS, TOK_INTS};
    let mut out = Vec::new();
    for (i, (x, y)) in a.header.iter().zip(&b.header).enumerate() {
        if x != y && i != 12 && i != 13 {
            out.push(format!("h{i}:{x}->{y}"));
        }
    }
    let toks = |f: &FrameCopy| -> Vec<(i32, i32, i32, i32)> {
        f.ti.as_chunks::<TOK_INTS>()
            .0
            .iter()
            .map(|t| (t[0], t[1], t[2], t[4]))
            .collect()
    };
    let (ta, tb) = (toks(a), toks(b));
    let name = |t: &(i32, i32, i32, i32)| format!("k{}:{}:z{}", t.0, vocab::key(t.1), t.2);
    let mut used = vec![false; tb.len()];
    for (i, t) in ta.iter().enumerate() {
        match (0..tb.len()).find(|&j| !used[j] && tb[j] == *t) {
            Some(j) => {
                used[j] = true;
                let fa = &a.tf[i * TOK_FEATS..(i + 1) * TOK_FEATS];
                let fb = &b.tf[j * TOK_FEATS..(j + 1) * TOK_FEATS];
                for c in 0..TOK_FEATS {
                    if (fa[c] - fb[c]).abs() > 1e-6 {
                        out.push(format!("{}[{c}]:{}->{}", name(t), fa[c], fb[c]));
                    }
                }
            }
            None => out.push(format!("-{}", name(t))),
        }
    }
    for (j, t) in tb.iter().enumerate() {
        if !used[j] {
            out.push(format!("+{}", name(t)));
        }
    }
    if a.ci != b.ci {
        out.push("cand_ints".into());
    } else if a.cf.iter().zip(&b.cf).any(|(x, y)| (x - y).abs() > 1e-6) {
        out.push("cand_feats".into());
    }
    out
}

fn main() {
    let args = parse_args();
    let _scope = sts2_e2e::build::Scope::enter(args.game_version);
    sts2_core::event_log::arm_new_combats(true);
    let model = Model::load(&args.model).expect("model");
    let brain = AlphaDefect::new(args.model.clone())
        .with_lookahead(args.lookahead)
        .with_keys(true);
    let names = Names::default();
    let mut tallies: BTreeMap<String, Tally> = BTreeMap::new();
    let mut ms: Vec<f64> = Vec::new();
    let mut dumped: BTreeMap<String, usize> = BTreeMap::new();
    let mut dump = args
        .dump
        .as_ref()
        .map(|p| std::fs::File::create(p).expect("dump file"));
    let mut request_id = 0;
    let mut interned: BTreeMap<String, &'static str> = BTreeMap::new();
    let cfg = sts2_advisor::search::RecommendConfig::default();
    let mut mirror = sts2_advisor::advisor_mirror::AdvisorMirror::new(true, false);
    let mut plan_tally = PlanTally::default();
    let mut answers = AnswerTally::default();
    let mut ref_carry = fool_alphadefect_adapter::obs::ObsState::default();
    for s in args.start..args.start + args.count {
        let seed = format!("{}{s:05}", args.prefix);
        let (mut host, mut rm) = Host::new_run_as(std::mem::take(&mut ref_carry), &RunConfig {
            seed: seed.clone(),
            ascension: 10,
            stall_turns: 20,
            loop_cut: true,
            route_summary: sts2_alphadefect::backend::MODEL_ROUTE_SUMMARY,
        }, args.game_mode, args.character)
        .expect("new run");
        host.obs_state_mut().set_format(model.obs_format().ver);
        host.obs_state_mut().set_tactical(model.tactical().ver);
        if let Some(hp) = args.hp {
            rm.debug_set_player(Some(hp), Some(hp), None);
        }
        brain.reset("new seed");
        EVENT_FIGHT_FLOOR.store(-99, std::sync::atomic::Ordering::Relaxed);
        let mut stepped = false;
        let mut steps = 0;
        // The reference's last moves (`FID_FAIL`).
        let mut recent: Vec<String> = Vec::new();
        // The last fight read's plan trace, with the reference's move there.
        let mut plan_trace: Option<(Value, Vec<Value>)> = None;
        // The plan's picks on the choice the reference is in, and its own.
        let mut plan_choice: Option<(Vec<Value>, Vec<Value>)> = None;
        let outcome = loop {
            if args.compass
                && rm.run_state.act_index == 2
                && !rm
                    .run_state
                    .relics
                    .contains(&sts2_core::RelicId::GoldenCompass)
            {
                sts2_wire::graft::force_add_relic(&mut rm, "GOLDEN_COMPASS").expect("compass");
            }
            let f = match host.observe(&mut rm, stepped) {
                Ok(f) => f,
                Err(e) => break format!("observe failed: {e}"),
            };
            if f.choices.is_empty()
                || rm.phase() == Phase::RunOver
                || host.ending() != Default::default()
            {
                break format!(
                    "over (floor {}, won {})",
                    rm.run_state.total_floor, rm.run_state.player_won
                );
            }
            let out: Output = model.eval(&f.frame).expect("model");
            let ref_frame = FrameCopy::of(&f.frame);
            if std::env::var("FID_VALUES").is_ok() {
                eprintln!(
                    "VAL {seed} {steps} {} {} {:.4} {:.4} {}",
                    f.kind,
                    rm.run_state.total_floor,
                    out.value,
                    out.p_fight(),
                    f.choices.len()
                );
            }
            let probs = out.probs();
            let combat = f.kind == "Combat";
            // The fight's turns (no in-fight choice) and the screens covered.
            let fight_turn = combat
                && rm
                    .combat
                    .as_ref()
                    .is_some_and(|c| c.pending_choice.is_none())
                && f.choices.iter().all(|c| {
                    matches!(
                        c,
                        fool_alphadefect_adapter::run::RunChoice::Combat(
                            fool_alphadefect_adapter::decision::Choice::Core(_)
                        )
                    )
                });
            let fight_msg = |rm: &RunManager| {
                let mut msg = envelope(rm, &seed);
                msg.as_object_mut().expect("object").remove("map");
                if let Some(c) = rm.combat.as_ref() {
                    msg["room_type"] = json!(if c.is_boss {
                        "Boss"
                    } else if c.is_elite {
                        "Elite"
                    } else {
                        "Monster"
                    });
                }
                if let Some(e) = sts2_wire::emit::run_manager::combat_encounter_id(rm) {
                    msg["encounter_id"] = json!(e);
                }
                // The live belt (the run's is synced only when the fight ends).
                if let Some(c) = rm.combat.as_ref() {
                    let p = &c.player;
                    let slots = usize::from(p.potion_slots);
                    let belt: Vec<Value> = (0..slots)
                        .map(|i| {
                            let held = p.potions.iter().enumerate().find(|(j, _)| {
                                p.potion_slot_indices
                                    .get(*j)
                                    .map_or(*j, |&s| usize::from(s))
                                    == i
                            });
                            match held {
                                Some((_, k)) => json!({"slot": i, "id": k.python_name()}),
                                None => json!({"slot": i, "empty": true}),
                            }
                        })
                        .collect();
                    msg["run_state"]["potions"] = Value::Array(belt);
                    msg["run_state"]["potion_slot_count"] = json!(slots);
                }
                // The board's enemies, as far as the block's arrows index them.
                if let Some(c) = rm.combat.as_ref() {
                    let enemies: Vec<Value> = c
                        .enemy_uids
                        .iter()
                        .filter_map(|u| c.creatures.iter().find(|x| x.id == u.0))
                        .map(|x| json!({"hp": x.current_hp, "max_hp": x.max_hp}))
                        .collect();
                    msg["enemies"] = Value::Array(enemies);
                }
                // The board's pets (`SimStateExtractor.SerializePets`).
                if let Some(c) = rm.combat.as_ref() {
                    let pets: Vec<Value> = c
                        .creatures
                        .iter()
                        .filter(|p| {
                            p.species.is_some()
                                && !c.enemy_uids.contains(&sts2_core::CreatureUid(p.id))
                        })
                        .map(|p| {
                            json!({"id": entry_of(p.monster_id.0), "is_alive": p.current_hp > 0,
                                   "hp": p.current_hp, "max_hp": p.max_hp, "block": p.block,
                                   "powers": []})
                        })
                        .collect();
                    msg["pets"] = Value::Array(pets);
                }
                msg
            };
            if fight_turn
                && rm
                    .run_state
                    .current_room
                    .is_some_and(|r| r.room_type == sts2_core::runstate::RoomType::Event)
            {
                EVENT_FIGHT_FLOOR.store(
                    rm.run_state.total_floor,
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
            let in_fight_select = f.kind == "CardSelect" && rm.phase() == Phase::Combat;
            // The plan's choice step against the reference's own picks: the
            // choice the last turn's plan went through, once it closes.
            let first_pick = in_fight_select
                && rm
                    .combat
                    .as_ref()
                    .and_then(|c| c.pending_choice.as_ref())
                    .is_some_and(|pc| pc.picked.is_empty());
            if let Some((want, got)) = plan_choice.as_mut() {
                if in_fight_select && !first_pick {
                    // A later pick of the same choice.
                } else {
                    plan_tally.n += 1;
                    if want == got {
                        plan_tally.agree += 1;
                    } else if plan_tally.shown < args.show {
                        plan_tally.shown += 1;
                        println!("  {seed} step {steps} plan choice: plan {want:?} vs ref {got:?}");
                    }
                    plan_choice = None;
                }
            }
            if first_pick {
                if let Some((opener, trace)) = plan_trace.take() {
                    let generated = rm
                        .combat
                        .as_ref()
                        .and_then(|c| c.pending_choice.as_ref())
                        .is_some_and(|pc| pc.options.iter().all(|o| o.card_uid.is_none()));
                    // A choice the move opened (its card in play, its potion
                    // in use): a turn hook's choice is no plan's.
                    let move_opened = rm.combat.as_ref().is_some_and(|c| {
                        let (potion, card) = play_source(c);
                        potion.is_some() || card.is_some()
                    });
                    if trace.first() == Some(&opener) && move_opened {
                        match trace.get(1).and_then(|t| t.get("choose")) {
                            Some(keys) => {
                                plan_choice = Some((
                                    keys.as_array().cloned().unwrap_or_default(),
                                    Vec::new(),
                                ));
                            }
                            None if generated => plan_tally.generated += 1,
                            None => {
                                plan_tally.stopped += 1;
                                if plan_tally.shown < args.show {
                                    plan_tally.shown += 1;
                                    let kind = rm
                                        .combat
                                        .as_ref()
                                        .and_then(|c| c.pending_choice.as_ref())
                                        .map(|pc| {
                                            format!(
                                                "{:?} {:?}",
                                                pc.kind,
                                                play_source(
                                                    rm.combat.as_ref().expect("fight")
                                                )
                                            )
                                        });
                                    println!(
                                        "  {seed} step {steps} plan stopped at {opener} ({} steps, {kind:?})",
                                        trace.len()
                                    );
                                }
                            }
                        }
                    }
                }
            }
            if fight_turn {
                plan_trace = None;
            }
            let req = if fight_turn {
                Some(("combat_action", "combat_action", fight_msg(&rm)))
            } else if in_fight_select {
                fight_select_message(&rm, &seed, &fight_msg(&rm)).map(|(bucket, msg)| {
                    let b: &'static str = interned
                        .entry(bucket.clone())
                        .or_insert_with(|| Box::leak(bucket.into_boxed_str()));
                    ("card_select", b, msg)
                })
            } else {
                request(&rm, host.actions(), &f.kind, &seed)
            };
            // The mod asks on every screen: the brain sees each decision's room.
            if req.is_none() {
                if combat {
                    brain.note_request(&fight_msg(&rm), "combat_action");
                } else {
                    brain.note_request(&envelope(&rm, &seed), "other");
                }
            }
            let req = req.map(|(surface, bucket, mut msg)| {
                if args.block {
                    msg["alphadefect"] = sts2_alphadefect::overrides::from_reference(
                        &f.frame,
                        &rm,
                        host.obs_state(),
                        combat || in_fight_select,
                    );
                }
                (surface, bucket, msg)
            });
            if std::env::var("FID_KINDS").is_ok() && probs.len() > 1 {
                eprintln!(
                    "KIND {} {:?} covered={} ev={:?} {}",
                    f.kind,
                    rm.phase(),
                    req.is_some(),
                    rm.run_state.current_event.map(|e| e.python_name()),
                    host.actions()
                        .iter()
                        .map(|a| sts2_wire::emit::run_action_to_value(a).to_string())
                        .collect::<Vec<_>>()
                        .join(" ")
                );
            }
            // With `--compass`, each act's surfaces on their own.
            let act = rm.run_state.act_index;
            let by_act = |b: &str| format!("a{act}:{b}");
            let mut event_pick_wire = None;
            if let (Some((surface, bucket, msg)), true) = (req, host.actions().len() == probs.len())
            {
                let keys: Vec<Value> = host
                    .actions()
                    .iter()
                    .map(|a| {
                        if combat && surface == "combat_action" {
                            action_key(a, true)
                        } else {
                            sts2_alphadefect::backend::candidate_key(&rm, a)
                        }
                    })
                    .collect();
                if bucket == "event" {
                    event_pick_wire = host
                        .actions()
                        .get(out.argmax())
                        .and_then(|a| sts2_wire::emit::run_action_to_value(a)["idx"].as_u64());
                }
                if let Some(file) = dump.as_mut().filter(|_| !args.compass || act >= 2) {
                    let kind = if args.compass {
                        by_act(surface)
                    } else {
                        surface.to_string()
                    };
                    let n = dumped.entry(kind).or_default();
                    let cap: usize = std::env::var("FID_DUMP_N")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(2);
                    if *n < cap && (probs.len() > 1 || args.compass) {
                        use std::io::Write as _;
                        *n += 1;
                        request_id += 1;
                        // With `--fight board`, the board the brain is asked about.
                        let board = (surface == "combat_action" && args.fight == "board")
                            .then(|| mod_board(&rm, &msg))
                            .flatten();
                        let mut m = board.unwrap_or_else(|| msg.clone());
                        m["type"] = json!("advice_request");
                        m["advice_for"] = json!(surface);
                        m["brain"] = json!("instinct");
                        m["request_id"] = json!(format!("fid{request_id}"));
                        m["state_id"] = json!(request_id);
                        m["reference"] =
                            json!({"best": keys[out.argmax()], "p": probs[out.argmax()]});
                        writeln!(file, "{m}").expect("dump");
                    }
                }
                brain.clear_last();
                let t0 = std::time::Instant::now();
                let mut log = Vec::new();
                let got: Result<Option<(Pick, Read)>, String> =
                    if surface == "combat_action" && args.fight == "board" {
                        // The live path: the mod's board, through the board
                        // import and the advisor's fight mirror.
                        let board = mod_board(&rm, &msg).ok_or_else(|| "no board".to_string());
                        if let (Ok(b), Ok(_)) = (&board, std::env::var("FID_BOARD_DUMP")) {
                            let w = sts2_advisor::board::combat_wire(b, None, 10, 0, 0);
                            eprintln!("BOARD {b}");
                            eprintln!("WIRE {:?}", w.map(|(w, warn)| (w["player"].clone(), warn)));
                        }
                        board.and_then(|b| {
                            let ctx = Context {
                                names: &names,
                                cfg: Some(&cfg),
                                mirror: args.mirror.then_some(&mut mirror),
                                session: None,
                                sims: None,
                            };
                            let r = brain
                                .advise(&b, "combat_action", ctx, &mut log)
                                .map(|a| {
                                    answers.note(&a, "combat_action", true, brain.last().as_ref());
                                    brain.last()
                                })
                                .map_err(|e| e.to_string());
                            let _ = mirror.take_log();
                            r
                        })
                    } else if surface == "combat_action" {
                        let c = rm.combat.as_ref().expect("fight").clone();
                        let fight = if args.fight == "wire" {
                            sts2_wire::emit::combat_state_to_value(&c)
                                .map_err(|e| e.to_string())
                                .and_then(|w| {
                                    sts2_advisor::combat_mirror::build_state(&w)
                                        .map(|m| m.state)
                                        .map_err(|e| e.to_string())
                                })
                        } else {
                            Ok(c)
                        };
                        let read = fight.and_then(|fight| {
                            brain
                                .read_fight_state(&msg, fight, &mut log)
                                .map(Some)
                                .map_err(|e| e.to_string())
                        });
                        if read.is_ok() && args.plans {
                            plan_trace = brain
                                .last_plan_trace()
                                .map(|t| (keys[out.argmax()].clone(), t));
                        }
                        read
                    } else if in_fight_select {
                        // The reference's fight, off its choice: what the select's
                        // embedded board says, for a select rebuilt on it. With
                        // `--fight board` the embedded board itself, as live.
                        let mut c = rm.combat.as_ref().expect("fight").clone();
                        c.pending_choice = None;
                        let engine = std::env::var("FID_SELECT").is_ok_and(|v| v == "engine");
                        let fight = if args.fight == "board" && !engine {
                            None
                        } else if args.fight == "wire" {
                            sts2_wire::emit::combat_state_to_value(&c)
                                .ok()
                                .and_then(|w| sts2_advisor::combat_mirror::build_state(&w).ok())
                                .map(|m| m.state)
                        } else {
                            Some(c)
                        };
                        brain
                            .advise_fight_select(&msg, fight, &mut log)
                            .map(|a| {
                                answers.note(&a, "fight_select", true, brain.last().as_ref());
                                brain.last()
                            })
                            .map_err(|e| e.to_string())
                    } else {
                        let ctx = Context {
                            names: &names,
                            cfg: None,
                            mirror: None,
                            session: None,
                            sims: None,
                        };
                        brain
                            .advise(&msg, surface, ctx, &mut log)
                            .map(|a| {
                                answers.note(&a, surface, false, brain.last().as_ref());
                                brain.last()
                            })
                            .map_err(|e| e.to_string())
                    };
                ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                let t = tallies
                    .entry(if args.compass {
                        by_act(bucket)
                    } else {
                        bucket.to_string()
                    })
                    .or_default();
                match got {
                    Ok(Some((pick, read))) => {
                        let bframe = &read.frame;
                        let dv = (f64::from(out.value) - f64::from(read.out.value)).abs();
                        t.dv += dv;
                        if dv > t.dv_max.0 {
                            t.dv_max = (dv, format!("{seed} {steps}"));
                        }
                        let diffs = frame_diff(&ref_frame, bframe);
                        if let Ok(k) = std::env::var("FID_KEY") {
                            if diffs.iter().any(|d| d.starts_with(&k)) {
                                eprintln!(
                                    "KEY {seed} {steps} {bucket} floor={} room={} {}",
                                    rm.run_state.total_floor,
                                    msg["current_room"],
                                    diffs
                                        .iter()
                                        .filter(|d| d.starts_with(&k))
                                        .cloned()
                                        .collect::<Vec<_>>()
                                        .join(" ")
                                );
                            }
                        }
                        if diffs.is_empty() {
                            t.same_frame += 1;
                        }
                        for d in &diffs {
                            // The feature, without the values.
                            let k = d
                                .split(':')
                                .take(if d.starts_with('h') { 1 } else { 3 })
                                .collect::<Vec<_>>()
                                .join(":");
                            let k = k.split("->").next().unwrap_or("").to_string();
                            *t.diff_keys.entry(k.clone()).or_default() += 1;
                            t.diff_ex.entry(k).or_insert_with(|| d.clone());
                        }
                        let bk: Vec<Value> = if surface == "combat_action" {
                            pick.decision
                                .get("classes")
                                .and_then(Value::as_array)
                                .map(|c| c.iter().map(|cl| cl["actions"][0].clone()).collect())
                                .unwrap_or_default()
                        } else {
                            read.keys.clone()
                        };
                        let (agree, tv, miss) = compare(&keys, &probs, &bk, &pick);
                        if !agree {
                            t.bad += 1;
                            let mut seen = std::collections::BTreeSet::new();
                            for d in &diffs {
                                let k = d
                                    .split(':')
                                    .take(if d.starts_with('h') { 1 } else { 3 })
                                    .collect::<Vec<_>>()
                                    .join(":");
                                let k = k.split("->").next().unwrap_or("").to_string();
                                if seen.insert(k.clone()) {
                                    *t.diff_bad.entry(k).or_default() += 1;
                                }
                            }
                        }
                        t.n += 1;
                        t.agree += usize::from(agree);
                        t.tv += tv;
                        t.unmatched_mass += miss;
                        if !agree && t.shown < args.show {
                            t.shown += 1;
                            let best = out.argmax();
                            println!(
                                "  {seed} step {steps} {surface}: ref {} ({:.2}) vs brain {} ({:.2}); tv {tv:.3}",
                                keys[best], probs[best], bk.get(pick.best).cloned().unwrap_or_default(), pick.probs[pick.best]
                            );
                            println!(
                                "    frame diff: {}",
                                diffs.iter().take(12).cloned().collect::<Vec<_>>().join(" ")
                            );
                        }
                    }
                    Ok(None) => {
                        *t.errors
                            .entry("answered without the model (one option)".into())
                            .or_default() += 1
                    }
                    Err(e) => {
                        t.unavailable += 1;
                        if std::env::var("FID_FAIL").is_ok() {
                            let c = rm.combat.as_ref();
                            let pc = c.and_then(|c| c.pending_choice.as_ref());
                            println!(
                                "FAIL {seed} {steps} {bucket} floor={} round={:?} source={} kind={} origin={:?} n={:?} play={:?} cards={} recent={recent:?}: {e}",
                                rm.run_state.total_floor,
                                c.map(|c| c.turn_number()),
                                msg["source_model"],
                                msg["source_kind"],
                                pc.map(|p| p.origin.model),
                                pc.map(|p| (p.min_select, p.max_select, p.can_skip)),
                                c.map(|c| {
                                    c.player
                                        .play
                                        .iter()
                                        .filter_map(|&u| sts2_core::card_by_uid(&c.cards, u))
                                        .map(|k| k.card_id.to_python_name())
                                        .collect::<Vec<_>>()
                                }),
                                msg["cards"]
                                    .as_array()
                                    .into_iter()
                                    .flatten()
                                    .map(|k| k["id"].as_str().unwrap_or("?"))
                                    .collect::<Vec<_>>()
                                    .join(","),
                            );
                        }
                        let e: String = e.chars().take(80).collect();
                        *t.errors.entry(e).or_default() += 1;
                    }
                }
            }
            let a = out.argmax();
            if let (Some((_, got)), true) = (plan_choice.as_mut(), in_fight_select) {
                if let Some(k) = host
                    .actions()
                    .get(a)
                    .and_then(|x| sts2_alphadefect::backend::choice_key(&rm, x))
                    .filter(|k| *k != json!("confirm"))
                {
                    got.push(k);
                }
            }
            if args.mirror && fight_turn {
                if let Some(follow) = world_action(&rm, host.actions().get(a)) {
                    mirror.on_world_action(&follow);
                    let _ = mirror.take_log();
                }
            }
            if std::env::var("FID_FAIL").is_ok() {
                recent.push(keys_of_step(&rm, host.actions().get(a)));
                if recent.len() > 4 {
                    recent.remove(0);
                }
            }
            if let Err(e) = host.step(&mut rm, a) {
                break format!("step failed: {e}");
            }
            if let Some(i) = event_pick_wire {
                // The player's pick on the event page (the brain's trail).
                brain.on_human_action(&json!({"decision_type": "event", "choice": {"index": i}}));
            }
            stepped = true;
            steps += 1;
            if steps >= args.max_steps {
                break "step cap".into();
            }
        };
        // The next seed's reference host continues from this one's encoder
        // latches (the won-combat count is process-wide, as in the reference host).
        ref_carry = host.obs_state().clone();
        println!(
            "{seed}: {steps} steps, act {}, {outcome}",
            rm.run_state.act_index
        );
    }
    println!(
        "\nsurface            n   agree    mean TV  unmatched  unavailable  mean|dV|  max|dV|"
    );
    let (mut n, mut ag, mut tv) = (0, 0, 0.0);
    for (s, t) in &tallies {
        let d = t.n.max(1) as f64;
        println!(
            "{s:<16} {:>5}  {:>6.1}%  {:>8.4}  {:>9.4}  {:>5}  {:>8.4}  {:>7.3} ({})",
            t.n,
            100.0 * t.agree as f64 / d,
            t.tv / d,
            t.unmatched_mass / d,
            t.unavailable,
            t.dv / d,
            t.dv_max.0,
            t.dv_max.1
        );
        println!(
            "    identical frames: {:.1}%",
            100.0 * t.same_frame as f64 / d
        );
        for (e, k) in &t.errors {
            println!("    {k} x {e}");
        }
        let mut keys: Vec<_> = t.diff_keys.iter().collect();
        keys.sort_by(|a, b| b.1.cmp(a.1));
        let top: usize = std::env::var("FID_TOP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10);
        for (k, c) in keys.iter().take(top) {
            println!(
                "    diff {:>5.1}% (in {:>5.1}% of disagreements) {k}   e.g. {}",
                100.0 * **c as f64 / d,
                100.0 * t.diff_bad.get(*k).copied().unwrap_or(0) as f64 / t.bad.max(1) as f64,
                t.diff_ex.get(*k).map_or("", String::as_str)
            );
        }
        n += t.n;
        ag += t.agree;
        tv += t.tv;
    }
    println!(
        "all              {n:>5}  {:>6.1}%  {:>8.4}",
        100.0 * ag as f64 / n.max(1) as f64,
        tv / n.max(1) as f64
    );
    if args.plans {
        println!(
            "plan choose steps {:>5}  {:>6.1}% match the reference's picks; stopped at the opener: {} generated offers, {} other",
            plan_tally.n,
            100.0 * plan_tally.agree as f64 / plan_tally.n.max(1) as f64,
            plan_tally.generated,
            plan_tally.stopped
        );
    }
    answers.print();
    ms.sort_by(f64::total_cmp);
    if !ms.is_empty() {
        println!(
            "brain ms/request: median {:.1}, p90 {:.1}, max {:.1}",
            ms[ms.len() / 2],
            ms[ms.len() * 9 / 10],
            ms[ms.len() - 1]
        );
    }
}

/// A reference move by name, for the `FID_FAIL` trail.
fn keys_of_step(rm: &RunManager, a: Option<&RunAction>) -> String {
    let Some(a) = a else { return "?".into() };
    if let Some(k) = sts2_alphadefect::backend::choice_key(rm, a) {
        return k.to_string();
    }
    match world_action(rm, Some(a)) {
        Some(w) if !w["card"].is_null() => format!("play {}", w["card"]["id"]),
        Some(w) if !w["potion"].is_null() => format!("potion {}", w["potion"]["id"]),
        _ => sts2_wire::emit::run_action_to_value(a).to_string(),
    }
}

/// The mod's view of what opened a fight select: the potion in use and the
/// card on top of the play pile, as `vocab` keys. (The encoder now reads the
/// engine's `PendingChoice::origin`; the mod's `source_model` is still this.)
fn play_source(st: &sts2_core::CombatState) -> (Option<&'static str>, Option<&'static str>) {
    use fool_alphadefect_adapter::obs::vocab;
    let potion = st
        .pending_potion_hook_resume
        .as_ref()
        .map(|p| vocab::key(vocab::potion(p.kind)));
    let card = st
        .player
        .play
        .last()
        .and_then(|&u| sts2_core::card_by_uid(&st.cards, u))
        .map(|c| vocab::key(vocab::card(c.card_id)));
    (potion, card)
}
