//! A player snapshot of the reference game (`Snapshot.Player`, the
//! `SerializablePlayer` JSON the V(s) data stores) put onto a run, and a boss
//! fight built on it.
//!
//! Ported from AlphaDefect's `sts2-serve` combat mode (`restore_snapshot`,
//! which follows C# `Player.SyncWithSerializedPlayer`): max HP, HP, gold,
//! potion slots; the deck (upgrades, enchantments, the saved properties of
//! Mad Science and Genetic Algorithm); the relics (counters, wax, melted);
//! the potions by slot. Everything is added silently (no on-obtain effects).
//! The run's random streams are the new run's own (the fights are reseeded
//! anyway).

use serde_json::Value;
use sts2_content::cards::colorless::{set_mad_science_variant, TinkerTimeRider};
use sts2_core::cards::{CardId, CardType, EnchantmentId};
use sts2_core::potions::PotionKind;
use sts2_core::run_manager::RunManager;
use sts2_core::runstate::{RoomType, RunState};
use sts2_core::RelicId;

/// A saved property: `{"ints": [{"name", "value"}], "bools": [...]}`.
fn prop<'a>(props: &'a Value, kind: &str, name: &str) -> Option<&'a Value> {
    props[kind].as_array()?.iter().find(|e| e["name"] == name).map(|e| &e["value"])
}

fn upper_snake(camel: &str) -> String {
    let mut s = String::new();
    for (i, ch) in camel.chars().enumerate() {
        if ch.is_ascii_uppercase() && i > 0 {
            s.push('_');
        }
        s.push(ch.to_ascii_uppercase());
    }
    s
}

fn enchantment_from_str(name: &str) -> Option<EnchantmentId> {
    use EnchantmentId as E;
    const ALL: [E; 23] = [
        E::RoyallyApproved, E::Steady, E::TezcatarasEmber, E::SoulsPower, E::Instinct, E::Goopy, E::Sharp, E::Momentum,
        E::Corrupted, E::Favored, E::Vigorous, E::Nimble, E::Spiral, E::Glam, E::Adroit, E::Swift, E::Sown, E::Imbued,
        E::Slither, E::SlumberingEssence, E::PerfectFit, E::Clone, E::Inky,
    ];
    ALL.into_iter().find(|e| upper_snake(&format!("{e:?}")) == name)
}

/// A relic's saved properties in the engine's `relic_counters` terms (the
/// ones fights read; each checked against C# and the engine by the original
/// port).
fn relic_counter(rid: RelicId, props: &Value) -> Option<i32> {
    use RelicId as R;
    let int = |name: &str| prop(props, "ints", name).and_then(Value::as_i64).map(|v| v as i32);
    let flag = |name: &str| prop(props, "bools", name).and_then(Value::as_bool).map(i32::from);
    match rid {
        R::PenNib | R::Nunchaku => int("AttacksPlayed"),
        R::IronClub => int("CardsPlayed"),
        R::TuningFork => int("SkillsPlayed"),
        R::Pendulum | R::HappyFlower | R::FakeHappyFlower | R::PollinousCore => int("TurnsSeen"),
        R::JossPaper => int("CardsExhausted"),
        R::Girya => int("TimesLifted"),
        R::PumpkinCandle => int("KindleCount"),
        R::EmberTea => int("CombatsLeft"),
        R::LizardTail => flag("WasUsed"),
        R::VenerableTeaSet | R::FakeVenerableTeaSet => flag("GainEnergyInNextCombat"),
        // The engine counts down from 5; C# counts the elites beaten.
        R::SwordOfStone => int("ElitesDefeated").map(|n| 5 - n),
        _ => None,
    }
}

/// What [`restore`] could not carry over (saved relic properties it has no
/// counter for), by `RELIC:property`.
#[derive(Default, Debug)]
pub struct Unmapped(pub Vec<String>);

/// Put the player snapshot `snap` onto `rs`.
///
/// # Errors
///
/// A field is missing, or a card, relic, enchantment or potion is unknown.
pub fn restore(rs: &mut RunState, snap: &Value) -> Result<Unmapped, String> {
    let version = rs.game_version;
    let int = |k: &str| snap[k].as_i64().map(|v| v as i32).ok_or_else(|| format!("snapshot: no {k}"));
    rs.max_hp = int("max_hp")?;
    rs.current_hp = int("current_hp")?;
    rs.gold = int("gold")?;
    rs.max_potion_slots = int("max_potion_slot_count")?;
    let mut un = Unmapped::default();

    rs.master_deck.clear();
    for c in snap["deck"].as_array().ok_or("snapshot: no deck")? {
        let id = c["id"].as_str().ok_or("snapshot: card without id")?.trim_start_matches("CARD.");
        let cid = sts2_content::names::card_id_from_str(id).ok_or_else(|| format!("unknown card {id}"))?;
        let mut card = sts2_content::cards::spec_index::card_pod_from_id(cid, false).ok_or_else(|| format!("card {id} has no definition"))?;
        card.normalize_for_version(version);
        for _ in 0..c["current_upgrade_level"].as_u64().unwrap_or(0) {
            card.upgrade_for(version);
        }
        let props = &c["props"];
        match cid {
            CardId::MadScience => {
                // C# CardType: Attack 1, Skill 2, Power 3; the riders in the engine's order.
                let ty = match prop(props, "ints", "TinkerTimeType").and_then(Value::as_i64) {
                    Some(2) => CardType::Skill,
                    Some(3) => CardType::Power,
                    _ => CardType::Attack,
                };
                let rider = prop(props, "ints", "TinkerTimeRider").and_then(Value::as_u64).unwrap_or(0);
                const RIDERS: [&str; 10] =
                    ["none", "sapping", "violence", "choking", "energized", "wisdom", "chaos", "expertise", "curious", "improvement"];
                let rider = RIDERS
                    .get(rider as usize)
                    .and_then(|n| TinkerTimeRider::from_wire_name(n))
                    .unwrap_or(TinkerTimeRider::None);
                set_mad_science_variant(&mut card, ty, rider);
            }
            CardId::GeneticAlgorithm => {
                if let Some(b) = prop(props, "ints", "CurrentBlock").and_then(Value::as_i64) {
                    card.base_block = b as i32;
                }
            }
            _ => {}
        }
        if let Some(e) = c["enchantment"].as_object() {
            let name = e["id"].as_str().unwrap_or("").trim_start_matches("ENCHANTMENT.");
            let ench = enchantment_from_str(name).ok_or_else(|| format!("unknown enchantment {name}"))?;
            let amount = e["amount"].as_i64().unwrap_or(1) as i32;
            let _ = sts2_content::enchantments::apply_static_enchantment(&mut card, ench, amount);
        }
        rs.master_deck.push(card);
    }

    rs.relics.clear();
    rs.relic_counters.clear();
    rs.wax_relics.clear();
    rs.melted_relics.clear();
    for r in snap["relics"].as_array().ok_or("snapshot: no relics")? {
        let id = r["id"].as_str().ok_or("snapshot: relic without id")?.trim_start_matches("RELIC.");
        let rid = sts2_content::names::relic_id_from_str(id)
            .or_else(|| sts2_content::names::relic_id_from_str_any_build(id))
            .ok_or_else(|| format!("unknown relic {id}"))?;
        rs.relics.push(rid);
        let props = &r["props"];
        if prop(props, "bools", "IsWax").and_then(Value::as_bool) == Some(true) {
            rs.wax_relics.insert(rid);
        }
        if prop(props, "bools", "IsMelted").and_then(Value::as_bool) == Some(true) {
            rs.melted_relics.insert(rid);
        }
        if let Some(n) = relic_counter(rid, props) {
            rs.relic_counters.insert(rid, n);
        } else {
            for kind in ["ints", "bools"] {
                for e in props[kind].as_array().into_iter().flatten() {
                    let name = e["name"].as_str().unwrap_or("");
                    if name != "IsWax" && name != "IsMelted" {
                        un.0.push(format!("{id}:{name}"));
                    }
                }
            }
        }
    }

    rs.potions.clear();
    rs.potion_slot_indices.clear();
    let mut pots: Vec<(u64, PotionKind)> = Vec::new();
    for p in snap["potions"].as_array().into_iter().flatten() {
        let id = p["id"].as_str().ok_or("snapshot: potion without id")?.trim_start_matches("POTION.");
        let kind = sts2_content::names::potion_kind_from_str(id).ok_or_else(|| format!("unknown potion {id}"))?;
        pots.push((p["slot_index"].as_u64().unwrap_or(0), kind));
    }
    pots.sort_by_key(|p| p.0);
    for (slot, kind) in pots.into_iter().take(sts2_core::potions::MAX_POTIONS) {
        rs.potions.push(kind);
        rs.potion_slot_indices.push(slot as u8);
    }
    Ok(un)
}

/// `rm` (a fresh run of the host) moved to act `act` floor `floor`, the
/// player restored from `snap`, standing in the boss fight `boss` (its first
/// decision is the host's next observe).
///
/// # Errors
///
/// The snapshot does not restore, or the encounter does not build.
pub fn boss_fight(rm: &mut RunManager, snap: &Value, boss: &str, act: u8, floor: i32) -> Result<Unmapped, String> {
    let un = restore(&mut rm.run_state, snap)?;
    rm.run_state.act_index = act;
    rm.run_state.total_floor = floor;
    rm.combat = None;
    rm.run_state.event_combat = None;
    let boss = boss.trim_start_matches("ENCOUNTER.");
    let c = sts2_content::run_callbacks::enter_combat_for_encounter(&mut rm.run_state, boss, RoomType::Boss)
        .ok_or_else(|| format!("encounter {boss} does not build"))?;
    if c.is_over {
        return Err("the fight is over at its start".into());
    }
    rm.debug_set_room_type(RoomType::Boss);
    rm.debug_enter_combat(c, RoomType::Boss);
    Ok(un)
}
