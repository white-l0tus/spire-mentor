//! The snapshots: the HUD and the open screen, read from the run only.
//!
//! Ids are the game's model ids without their category (`STRIKE_FOOL`,
//! `AEONGLASS_BOSS`), the `id` column of `localization_kor`.

use std::collections::{BTreeMap, BTreeSet};

use fool_alphadefect_adapter::obs::{relics as relic_display, vocab};
use fool_alphadefect_adapter::run::RunChoice;
use serde_json::{json, Value};
use sts2_core::cards::Card;
use sts2_core::events::{EventId, EventVar};
use sts2_core::monsters::MonsterKind;
use sts2_core::potions::PotionKind;
use sts2_core::run_manager::{Phase, RunAction, RunManager};
use sts2_core::runstate::{RestSiteOption, RunState};
use sts2_core::RelicId;

use crate::replay::{Driver, Position};

/// The game's id for the engine's name in vocabulary category `cat`.
pub(crate) fn game_id(cat: &'static str, name: &str) -> String {
    // An exact key first: the fallback ignores suffixes such as `_CARD`.
    if vocab::id_quiet(&format!("{cat}.{name}")) != vocab::UNKNOWN {
        return name.to_string();
    }
    match vocab::model_key(cat, name) {
        Some(k) => k.split_once('.').map_or(k, |(_, id)| id).to_string(),
        None => screaming(name),
    }
}

/// `BrainLeech` as `BRAIN_LEECH`; `BRAIN_LEECH` as it is.
fn screaming(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 8);
    let mut lower = false;
    for c in name.chars() {
        if c.is_ascii_uppercase() && lower {
            out.push('_');
        }
        lower = c.is_ascii_lowercase() || c.is_ascii_digit();
        out.push(c.to_ascii_uppercase());
    }
    out
}

pub(crate) fn relic_id(r: RelicId) -> String {
    game_id("RELIC", r.to_python_name())
}

pub(crate) fn potion_id(p: PotionKind) -> String {
    game_id("POTION", p.python_name())
}

/// The Decimillipede's three segments share one name in the game's table.
pub(crate) fn monster_id(m: MonsterKind) -> String {
    let id = game_id("MONSTER", m.python_name());
    if id.starts_with("DECIMILLIPEDE_SEGMENT") {
        return "DECIMILLIPEDE_SEGMENT".into();
    }
    id
}

fn card(c: &Card) -> Value {
    let mut v = json!({"id": game_id("CARD", c.card_id.to_python_name()), "upgraded": c.upgraded});
    if c.extra_upgrades > 0 {
        v["upgrade_level"] = json!(u32::from(c.upgraded) + u32::from(c.extra_upgrades));
    }
    if let Some((e, amount)) = c.enchantments.first() {
        v["enchantment"] = json!({"id": game_id("ENCHANTMENT", e.python_name()), "amount": amount});
    }
    v
}

/// An enchantment gained or changed on an existing card between two scenes.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct EnchantDiff {
    pub card: String,
    pub enchantment: String,
    pub amount: i32,
}

/// One potion offered on a post-combat reward screen and whether it was taken.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct PotionRewardEntry {
    pub id: String,
    pub taken: bool,
}

/// Post-combat rewards (gold, relics, potions, discarded potions) attached to
/// a combat floor's `card_reward` scene as `rewards`.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct CombatRewardSummary {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gold: Option<i32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub relics: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub potions: Vec<PotionRewardEntry>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub discarded_potions: Vec<String>,
}

impl CombatRewardSummary {
    pub fn is_empty(&self) -> bool {
        self.gold.is_none()
            && self.relics.is_empty()
            && self.potions.is_empty()
            && self.discarded_potions.is_empty()
    }
}

/// One copy of a card in the deck: its upgrade level and optional enchantment.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct DeckEntry {
    pub level: u8,
    pub enchantment: Option<(String, i32)>,
}

/// The deck as each card id's copies (upgrade level and optional enchantment),
/// sorted ascending.
pub type Deck = BTreeMap<String, Vec<DeckEntry>>;

pub fn deck(rm: &RunManager) -> Deck {
    let mut deck = Deck::new();
    for c in &rm.run_state.master_deck {
        let level = u8::from(c.upgraded).saturating_add(c.extra_upgrades);
        let id = game_id("CARD", c.card_id.to_python_name());
        let enchantment = c
            .enchantments
            .first()
            .map(|(e, amt)| (game_id("ENCHANTMENT", e.python_name()), amt));
        deck.entry(id)
            .or_default()
            .push(DeckEntry { level, enchantment });
    }
    deck.values_mut().for_each(|entries| entries.sort());
    deck
}

/// Compact card tag for per-scene `deck` snapshots: `ID`, `ID+`, `ID+2`,
/// optionally suffixed with `@ENCHANT` or `@ENCHANT:AMT` when `amount > 0`.
fn card_tag(c: &Card) -> String {
    let id = game_id("CARD", c.card_id.to_python_name());
    let level = u8::from(c.upgraded).saturating_add(c.extra_upgrades);
    let mut tag = levelled(&id, level);
    if let Some((e, amount)) = c.enchantments.first() {
        let ench = game_id("ENCHANTMENT", e.python_name());
        tag.push('@');
        tag.push_str(&ench);
        if amount > 0 {
            use std::fmt::Write;
            let _ = write!(tag, ":{amount}");
        }
    }
    tag
}

fn deck_snapshot(rm: &RunManager) -> Vec<String> {
    rm.run_state.master_deck.iter().map(card_tag).collect()
}

/// A card id with its upgrade level: `ID`, `ID+`, `ID+2`.
pub(crate) fn levelled(id: &str, level: u8) -> String {
    match level {
        0 => id.to_string(),
        1 => format!("{id}+"),
        n => format!("{id}+{n}"),
    }
}

/// What turns `before` into `after`, or `None` if nothing does. Per card id,
/// identical `(level, enchantment)` copies cancel; same-level enchantment
/// changes produce `enchanted`; a leftover copy that can pair with a leftover
/// higher one is `upgraded` (the bare id, plus `enchanted` if its enchantment
/// also changed); and the rest are `added` or `removed` (`ID`, `ID+`, `ID+2`).
/// Empty lists are left out.
pub fn deck_diff(before: &Deck, after: &Deck) -> Option<Value> {
    let (mut added, mut removed, mut upgraded, mut enchanted) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let ids: BTreeSet<&String> = before.keys().chain(after.keys()).collect();
    for id in ids {
        let mut old = before.get(id).cloned().unwrap_or_default();
        let mut new = after.get(id).cloned().unwrap_or_default();

        // 1. Exact matches (same level and enchantment) cancel out.
        new.retain(|entry| match old.iter().position(|x| x == entry) {
            Some(i) => {
                old.remove(i);
                false
            }
            None => true,
        });

        // 2. Same-level enchantment changes (e.g. SELF_HELP_BOOK).
        new.retain(|entry| {
            let pos = old
                .iter()
                .position(|x| x.level == entry.level && x.enchantment.is_none())
                .or_else(|| old.iter().position(|x| x.level == entry.level));
            match pos {
                Some(i) => {
                    old.remove(i);
                    if let Some((ench, amount)) = &entry.enchantment {
                        enchanted.push(EnchantDiff {
                            card: levelled(id, entry.level),
                            enchantment: ench.clone(),
                            amount: *amount,
                        });
                    }
                    false
                }
                None => true,
            }
        });

        // 3. Upgrades (old.level < new.level) or newly added copies.
        for entry in new {
            let pos = old
                .iter()
                .position(|x| x.level < entry.level && x.enchantment == entry.enchantment)
                .or_else(|| old.iter().position(|x| x.level < entry.level));
            if let Some(i) = pos {
                let prev = old.remove(i);
                upgraded.push(id.clone());
                if entry.enchantment != prev.enchantment {
                    if let Some((ench, amount)) = entry.enchantment {
                        enchanted.push(EnchantDiff {
                            card: levelled(id, entry.level),
                            enchantment: ench,
                            amount,
                        });
                    }
                }
            } else {
                added.push(levelled(id, entry.level));
            }
        }
        removed.extend(old.into_iter().map(|entry| levelled(id, entry.level)));
    }
    let mut diff = serde_json::Map::new();
    if !added.is_empty() {
        diff.insert("added".to_string(), json!(added));
    }
    if !removed.is_empty() {
        diff.insert("removed".to_string(), json!(removed));
    }
    if !upgraded.is_empty() {
        diff.insert("upgraded".to_string(), json!(upgraded));
    }
    if !enchanted.is_empty() {
        diff.insert("enchanted".to_string(), json!(enchanted));
    }
    (!diff.is_empty()).then_some(Value::Object(diff))
}

/// The run-level counter the AlphaDefect encoder shows for an owned relic
/// (`obs::run`'s `run_counter`).
fn run_counter(rs: &RunState, r: RelicId) -> i32 {
    match r {
        RelicId::PaelsTooth => rs.paels_tooth_stored.len() as i32,
        RelicId::WingedBoots => rs.winged_boots_off_path_used as i32,
        RelicId::PaelsWing => rs.pael_state.sacrificed_count as i32,
        _ => rs
            .relic_counters
            .get(&r)
            .copied()
            .unwrap_or_else(|| r.to_relic_kind().map_or(0, |k| k.initial_counter())),
    }
}

/// `counter` is the number on the relic's icon (`null`: none shown), `used`
/// whether the game greys it out (used up, disabled or melted wax).
fn relics(rm: &RunManager) -> Value {
    let rs = &rm.run_state;
    let combat = live_combat(rm);
    rs.relics
        .iter()
        .map(|&r| {
            let id = relic_id(r);
            let in_fight = combat
                .filter(|_| !relic_display::run_level(&id))
                .and_then(|c| {
                    let kind = r.to_relic_kind()?;
                    c.relics.iter().find(|x| x.kind == kind).map(|x| x.counter)
                });
            let counter = in_fight.unwrap_or_else(|| run_counter(rs, r));
            let round = combat.map_or_else(
                || i32::from(rs.obs_shadow.last_combat_turn.get()),
                |c| i32::from(c.round),
            );
            let (amount, show, used_up) =
                relic_display::display(&id, counter, round, combat.is_some());
            let (_, disabled, _) = relic_display::status(&id, counter, round, combat.is_some());
            let used = used_up || disabled || rs.melted_relics.contains(&r);
            let mut v = json!({"id": id, "counter": show.then_some(amount), "used": used});
            if rs.wax_relics.contains(&r) {
                v["wax"] = json!(true);
            }
            v
        })
        .collect()
}

fn live_combat(rm: &RunManager) -> Option<&sts2_core::CombatState> {
    rm.combat
        .as_ref()
        .filter(|c| rm.phase() == Phase::Combat && !c.is_over)
}

/// The floor as the game numbers it (each act's Ancient room is a floor,
/// which the engine's `total_floor` leaves out): `run_eval`'s `floor`.
pub fn floor(rm: &RunManager) -> i32 {
    rm.run_state.total_floor + i32::from(rm.run_state.act_index)
        - i32::from(rm.awaiting_ancient_entry())
}

/// The HUD and where the run stands. In a fight the combat's own HP, gold
/// and belt are the live ones.
fn base(rm: &RunManager, screen: &str) -> Value {
    let rs = &rm.run_state;
    let (hp, max_hp, gold, belt) = match live_combat(rm) {
        Some(c) => (
            c.player.current_hp,
            c.player.max_hp,
            c.gold,
            belt(&c.player.potions, &c.player.potion_slot_indices),
        ),
        None => (
            rs.current_hp,
            rs.max_hp,
            rs.gold,
            belt(&rs.potions, &rs.potion_slot_indices),
        ),
    };
    let slots = usize::try_from(rs.max_potion_slots).unwrap_or(0);
    let mut potions = vec![
        None;
        belt.iter()
            .map(|(s, _)| s + 1)
            .max()
            .unwrap_or(0)
            .max(slots)
    ];
    for (slot, p) in belt {
        potions[slot] = Some(potion_id(p));
    }
    let room = rs
        .current_room
        .map(|r| screaming(&format!("{:?}", r.room_type)).to_ascii_lowercase());
    let act_id = match rs.act_index {
        0 | 1 => screaming(&format!("{:?}", rs.act1)),
        2 => "HIVE".into(),
        _ => "GLORY".into(),
    };
    json!({
        "screen": screen,
        "floor": floor(rm),
        "act": rs.act_index,
        "act_id": act_id,
        "room": room,
        "hp": hp.max(0),
        "max_hp": max_hp,
        "gold": gold,
        "potion_slots": slots,
        "potions": potions,
        "relics": relics(rm),
    })
}

/// Each potion with its belt slot (its position where no slot is recorded).
fn belt(potions: &[PotionKind], slots: &[u8]) -> Vec<(usize, PotionKind)> {
    let recorded = slots.len() == potions.len();
    potions
        .iter()
        .enumerate()
        .map(|(i, &p)| (if recorded { usize::from(slots[i]) } else { i }, p))
        .collect()
}

fn scene(rm: &RunManager, screen: &str, payload: Value) -> Value {
    let mut v = base(rm, screen);
    // The engine's room for an Ancient is an event room.
    if screen == "ancient" {
        v["room"] = json!("ancient");
    }
    if screen != "summary" {
        v["deck"] = json!(deck_snapshot(rm));
    }
    v[screen] = payload;
    v
}

/// A Treasure room's scene, taken before the move into it (the chest is
/// opened by that move). [`treasure_entered`] moves it to the room and
/// [`treasure_left`] fills in what the chest gave.
pub fn treasure(rm: &RunManager) -> Value {
    scene(
        rm,
        "treasure",
        json!({"relics_gained": [], "gold_gained": 0}),
    )
}

pub fn treasure_entered(s: &mut Value, rm: &RunManager) {
    let now = base(rm, "treasure");
    for k in ["floor", "act", "act_id"] {
        s[k] = now[k].clone();
    }
    s["room"] = json!("Treasure");
}

/// The relics and gold the run has now beyond `relics` and `gold`.
pub fn treasure_left(s: &mut Value, rm: &RunManager, relics: &[RelicId], gold: i32) {
    let mut had = relics.to_vec();
    let gained: Vec<String> = rm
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
        .map(|&r| relic_id(r))
        .collect();
    s["treasure"] = json!({"relics_gained": gained, "gold_gained": rm.run_state.gold - gold});
}

/// The snapshot before this decision, if it is one the replay shows: a
/// fight's first decision, an Ancient, a card reward, a shop, a rest site or
/// an event.
pub fn decision(
    rm: &RunManager,
    driver: &Driver,
    pos: &Position,
    new_fight: bool,
) -> Option<Value> {
    // The host's ending screens after the last boss are not scenes.
    if driver.ending() {
        return None;
    }
    let rs = &rm.run_state;
    if let Some(c) = live_combat(rm) {
        return new_fight.then(|| {
            let screen = if c.is_boss { "boss" } else { "combat" };
            scene(rm, screen, fight(rm, c))
        });
    }
    let actions = driver.actions();
    let has = |f: fn(&RunAction) -> bool| actions.iter().any(f);
    if has(|a| matches!(a, RunAction::PickBossRelic { .. })) {
        let id = rs
            .generated_rooms
            .get(usize::from(rs.act_index.saturating_sub(1)))
            .and_then(|a| a.ancient)
            .map(|a| a.entry());
        let options: Vec<Value> = rm
            .boss_relic_options()
            .iter()
            .map(|&r| json!({"relic": relic_id(r)}))
            .collect();
        return Some(scene(rm, "ancient", json!({"id": id, "options": options})));
    }
    match pos.kind.as_str() {
        "Event" if has(|a| matches!(a, RunAction::EventChoice { .. })) => {
            let neow = rs
                .neow_offers
                .filter(|_| rs.act_index == 1 && rs.total_floor == 0);
            Some(match neow {
                Some(o) => {
                    let options: Vec<Value> = [o.positive_1, o.positive_2, o.cursed]
                        .iter()
                        .map(|r| json!({"relic": game_id("RELIC", r.snake_case_id())}))
                        .collect();
                    scene(rm, "ancient", json!({"id": "NEOW", "options": options}))
                }
                None => scene(rm, "event", event(rs, &pos.choices)),
            })
        }
        "CardReward" => Some(scene(rm, "card_reward", card_reward(rm))),
        "Shop" => shop(rm).map(|s| scene(rm, "shop", s)),
        "RestSite" if has(|a| matches!(a, RunAction::RestOption { .. })) => {
            Some(scene(rm, "rest", rest(rs, actions)))
        }
        _ => None,
    }
}

/// A fight as it starts. `won` is filled in when it ends.
fn fight(rm: &RunManager, c: &sts2_core::CombatState) -> Value {
    let rs = &rm.run_state;
    let encounter = sts2_wire::emit::run_manager::combat_encounter_id(rm);
    let second = rs
        .generated_rooms
        .get(usize::from(rs.act_index.saturating_sub(1)))
        .and_then(|a| a.second_boss_id)
        .is_some_and(|id| Some(id) == encounter);
    let enemies: Vec<Value> = c
        .enemy_uids
        .iter()
        .filter_map(|u| c.creatures.iter().find(|e| e.id == u.0))
        .map(|e| {
            json!({
                "id": e.species.map(monster_id),
                "hp": e.current_hp,
                "max_hp": e.max_hp,
            })
        })
        .collect();
    // The HUD's HP already has the start-of-combat heals; the run's is the HP
    // the room was entered with (`run_eval`'s `hp0`).
    let mut v = json!({
        "encounter": encounter,
        "won": null,
        "entry_hp": rs.current_hp,
        "enemies": enemies,
    });
    if c.is_boss {
        v["second"] = json!(second);
    }
    v
}

fn card_reward(rm: &RunManager) -> Value {
    let upgraded = rm.card_reward_upgraded_flags();
    let enchantments = rm.card_reward_enchantments();
    let cards: Vec<Value> = rm
        .card_reward_options()
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let mut v = json!({
                "id": game_id("CARD", c.to_python_name()),
                "upgraded": upgraded.get(i).copied().unwrap_or(false),
            });
            if let Some((e, amount)) = enchantments.get(i).and_then(|e| e.first()) {
                v["enchantment"] =
                    json!({"id": game_id("ENCHANTMENT", e.python_name()), "amount": amount});
            }
            v
        })
        .collect();
    json!({"cards": cards})
}

/// The shop's stock, in the order `shop_buy_*`'s `idx` counts it (character
/// cards, then colorless). A sold entry has no price.
fn shop(rm: &RunManager) -> Option<Value> {
    let rs = &rm.run_state;
    let inv = rm.shop_inventory()?;
    let owned = rs.active_relics();
    let price =
        |base: i32| sts2_core::shop::is_shop_entry_available(base).then(|| inv.cost(&owned, base));
    let cards: Vec<Value> = inv
        .cards
        .iter()
        .chain(inv.colorless_cards.iter())
        .map(|e| {
            let mut v = e.card.as_ref().map_or_else(|| json!({"id": null}), card);
            v["price"] = json!(price(e.price));
            v["colorless"] = json!(e.is_colorless);
            v["sale"] = json!(e.on_sale);
            v
        })
        .collect();
    let relics: Vec<Value> = inv
        .relics
        .iter()
        .map(|e| json!({"id": e.relic_id.map(relic_id), "price": price(e.price)}))
        .collect();
    let potions: Vec<Value> = inv
        .potions
        .iter()
        .map(|e| json!({"id": e.potion_kind.map(potion_id), "price": price(e.price)}))
        .collect();
    let removal = sts2_core::shop::merchant_price_with_modifiers(
        &owned,
        sts2_core::shop::card_removal_cost(rs.card_shop_removals_used, rs.ascension_level),
    );
    Some(json!({
        "cards": cards,
        "relics": relics,
        "potions": potions,
        "removal_price": removal,
        "removal_used": inv.removal_used,
    }))
}

/// The rest site's options, in `rest_option`'s `idx` order.
fn rest(rs: &RunState, actions: &[RunAction]) -> Value {
    let options: Vec<Value> = rs
        .rest_site_options()
        .iter()
        .enumerate()
        .map(|(idx, o)| {
            let id = match o {
                RestSiteOption::Rest => "HEAL".to_string(),
                o => {
                    let name = format!("{o:?}");
                    screaming(name.split([' ', '{']).next().unwrap_or(&name))
                }
            };
            let enabled = actions.contains(&RunAction::RestOption { idx });
            json!({"id": id, "enabled": enabled})
        })
        .collect();
    let nominal = rs
        .compute_rest_site_heal_amount(rs.max_hp * 30 / 100)
        .max(0);
    let heal = nominal.clamp(0, (rs.max_hp - rs.current_hp).max(0));
    json!({"options": options, "heal": heal})
}

/// The event page, its options in `event_choice`'s `idx` order. `key` is the
/// game's localization path, `vars` the values its template takes.
fn event(rs: &RunState, choices: &[RunChoice]) -> Value {
    let id = rs
        .current_event
        .map(|e: EventId| game_id("EVENT", e.python_name()));
    let options: Vec<Value> = sts2_content::events::dispatch::present(rs)
        .unwrap_or_default()
        .into_iter()
        .enumerate()
        .map(|(idx, o)| {
            // The host corrects the keys of a few multi-page events.
            let key = choices.iter().find_map(|c| match c {
                RunChoice::Event { idx: i, key } if *i == idx => Some(key.as_str()),
                _ => None,
            });
            let mut v = json!({
                "key": key.unwrap_or(o.loc_key),
                "label": o.label,
                "enabled": o.enabled,
            });
            if !o.vars.is_empty() {
                v["vars"] = Value::Object(
                    o.vars
                        .iter()
                        .map(|(name, x)| {
                            let x = match x {
                                EventVar::Int(n) => json!(n),
                                EventVar::Text(t) => json!(t),
                            };
                            ((*name).to_string(), x)
                        })
                        .collect(),
                );
            }
            v
        })
        .collect();
    json!({"id": id, "page": rs.event_state.page, "options": options})
}

/// The end of the tape: the deck and relics it leaves, and what `run_eval`'s
/// telemetry counts as smithed and removed (a Smith's upgrades; removals in
/// a shop room).
pub fn summary(rm: &RunManager, status: &str, telemetry: &Value, death: Option<&str>) -> Value {
    let rs = &rm.run_state;
    let ids = |k: &str| -> Vec<String> {
        telemetry[k]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(|c| game_id("CARD", c))
            .collect()
    };
    let owned: Vec<String> = rs.relics.iter().map(|&r| relic_id(r)).collect();
    let payload = json!({
        "result": status,
        "death": death,
        "deck": rs.master_deck.iter().map(card).collect::<Vec<_>>(),
        "relics": owned,
        "smith_cards": ids("smith_cards"),
        "removed_cards": ids("removed_cards"),
    });
    let mut v = scene(rm, "summary", payload);
    // A lost fight's HP is not always written back to the run.
    if status == "defeat" {
        v["hp"] = json!(0);
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use sts2_core::cards::{CardId, EnchantmentId};

    fn mk_deck(items: &[(&str, u8, Option<(&str, i32)>)]) -> Deck {
        let mut d = Deck::new();
        for &(id, level, ench) in items {
            d.entry(id.to_string()).or_default().push(DeckEntry {
                level,
                enchantment: ench.map(|(e, a)| (e.to_string(), a)),
            });
        }
        d.values_mut().for_each(|v| v.sort());
        d
    }

    #[test]
    fn deck_diff_tracks_enchantments() {
        // Enchanting an unupgraded card (e.g. SELF_HELP_BOOK -> SWIFT 2)
        let before = mk_deck(&[("QUIVER", 0, None), ("KI_WHIP", 1, None)]);
        let after = mk_deck(&[
            ("QUIVER", 0, Some(("SWIFT", 2))),
            ("KI_WHIP", 1, Some(("SHARP", 2))),
        ]);
        let diff = deck_diff(&before, &after).expect("diff");
        assert_eq!(
            diff,
            json!({
                "enchanted": [
                    {"card": "KI_WHIP+", "enchantment": "SHARP", "amount": 2},
                    {"card": "QUIVER", "enchantment": "SWIFT", "amount": 2},
                ]
            })
        );

        // Identical enchanted deck produces None
        assert_eq!(deck_diff(&after, &after), None);

        // One of two copies enchanted
        let before2 = mk_deck(&[("QUIVER", 0, None), ("QUIVER", 0, None)]);
        let after2 = mk_deck(&[("QUIVER", 0, None), ("QUIVER", 0, Some(("SWIFT", 2)))]);
        assert_eq!(
            deck_diff(&before2, &after2),
            Some(json!({
                "enchanted": [{"card": "QUIVER", "enchantment": "SWIFT", "amount": 2}]
            }))
        );

        // Simultaneous upgrade + enchant on same card
        let before3 = mk_deck(&[("QUIVER", 0, None)]);
        let after3 = mk_deck(&[("QUIVER", 1, Some(("SWIFT", 2)))]);
        assert_eq!(
            deck_diff(&before3, &after3),
            Some(json!({
                "upgraded": ["QUIVER"],
                "enchanted": [{"card": "QUIVER+", "enchantment": "SWIFT", "amount": 2}]
            }))
        );

        // Newly added pre-enchanted card shows up in added, not enchanted
        let before4 = mk_deck(&[("QUIVER", 0, None)]);
        let after4 = mk_deck(&[("QUIVER", 0, None), ("QUIVER", 0, Some(("SWIFT", 2)))]);
        assert_eq!(
            deck_diff(&before4, &after4),
            Some(json!({"added": ["QUIVER"]}))
        );
    }

    #[test]
    fn card_tag_formats_upgrade_and_enchantment() {
        let mut c = Card::pod_defaults();
        c.card_id = CardId::StrikeFool;
        assert_eq!(card_tag(&c), "STRIKE_FOOL");

        c.upgraded = true;
        assert_eq!(card_tag(&c), "STRIKE_FOOL+");

        c.enchantments.set(EnchantmentId::Sharp, 2);
        assert_eq!(card_tag(&c), "STRIKE_FOOL+@SHARP:2");

        let mut c0 = Card::pod_defaults();
        c0.card_id = CardId::StrikeFool;
        c0.enchantments.set(EnchantmentId::Swift, 0);
        assert_eq!(card_tag(&c0), "STRIKE_FOOL@SWIFT");
    }
}
