//! The request's `alphadefect` block: what the game mod reads off the live
//! game for AlphaDefect's observation and a rebuilt run cannot know (the
//! fight's history counters, the run's odds and shop removals, the act's
//! beaten bosses). Each value is computed in the mod exactly as AlphaDefect's
//! C# engine computes it (`AlphaDefect-Public/engine/Sts2Headless/Engine/`);
//! the brain puts it on the rebuilt run, or over the frame's own cell, and
//! falls back to the engine's value where the block is absent.
//!
//! ```text
//! "alphadefect": {
//!   "v": 1,
//!   "combat_stats": {"0": {"1": 3, "5": 2, ...}, "2": {...}, "3": {...}, "4": {...}},
//!   "stars": {"0": 0, "1": 0, "8": 0, "9": 0},
//!   "header": {"24": 1, "25": 1},
//!   "run": {"potion_odds": 0.5, "card_shop_removals_used": 1,
//!           "unknown_odds": {"monster": 0.2, "elite": -1, "treasure": 0.04, "shop": 0.06}}
//! }
//! ```
//!
//! On a card reward opened off a reward screen the block also carries the
//! set's other rewards (`"rewards"`): `card_slots`, the set positions of all
//! its card rewards (taken, skipped and open ones included), and `pending`,
//! each reward still waiting (`{"slot", "kind": "card"|"potion"|"relic"|
//! "special_card"|"gold", "cards"|"id"|"card"|"amount", "is_wax"}`), as C#
//! `RewardsFlow.Unclaimed` lists them beside the open one.
//!
//! `combat_stats` is keyed by the combat-stat record's subtype (its feature
//! 0: 0 the player's turn and fight counts, 2 discards and draws, 3 the
//! format-22 counts, 4 the Fool's) and then by feature index; `stars` is the
//! `STAT:STARS` record's features; `header` overrides header cells.

use fool_alphadefect_adapter::obs::{vocab, Frame, Tok, Zone, TOK_INTS};
use serde_json::Value;
use sts2_core::run_manager::RunManager;
use sts2_core::runstate::RoomType;

/// The parsed block.
#[derive(Debug, Clone, Default)]
pub struct Block {
    /// `(subtype, feature, value)`.
    pub combat_stats: Vec<(i32, usize, f32)>,
    /// `(feature, value)` of the `STAT:STARS` record.
    pub stars: Vec<(usize, f32)>,
    pub header: Vec<(usize, i32)>,
    pub potion_odds: Option<f32>,
    pub removals_used: Option<u32>,
    pub unknown_odds: Vec<(RoomType, f32)>,
    /// The reward set behind an open card reward: `(card_slots, pending)`.
    pub rewards: Option<(Vec<usize>, Vec<Value>)>,
    /// The Fool's arrows (`arrows`): the slots, and the impaled enemies.
    pub arrows: Option<Arrows>,
}

/// The block's `arrows`: `PlayerCombatState.Arrows` and the enemies'
/// `ImpaledPower`s, as the game holds them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Arrows {
    /// Each slot in gain order: `(retrieved, destroy after impaled)`.
    pub slots: Vec<(bool, bool)>,
    /// `(index in the board's enemies, the slots stuck in it in dislodge
    /// order, HitCounter)`.
    pub impaled: Vec<(usize, Vec<usize>, i32)>,
}

/// A reward-set card as the engine builds it.
fn reward_card(v: &Value, version: sts2_core::GameVersion) -> Option<sts2_core::cards::Card> {
    let spec = sts2_wire::graft::card_spec(&sts2_advisor::graft::card_spec(v)).ok()?;
    sts2_wire::graft::build_card(&spec, version).ok()
}

/// A waiting reward of the block as the engine's screen reward.
fn screen_reward(
    v: &Value,
    version: sts2_core::GameVersion,
) -> Option<sts2_core::runstate::ScreenReward> {
    use sts2_core::runstate::{CardReward, ScreenReward};
    let id = v.get("id").and_then(Value::as_str).unwrap_or("");
    Some(match v.get("kind").and_then(Value::as_str)? {
        "card" => {
            let cards: Vec<_> = v
                .get("cards")?
                .as_array()?
                .iter()
                .map(|c| reward_card(c, version))
                .collect::<Option<_>>()?;
            ScreenReward::Card(CardReward::from_cards(&cards))
        }
        "potion" => ScreenReward::Potion(sts2_wire::graft::resolve_potion(id)?),
        "relic" => ScreenReward::Relic {
            relic: sts2_wire::graft::resolve_relic_id(
                id.strip_prefix("RELIC.").unwrap_or(id),
                version,
            )?,
            is_wax: v.get("is_wax").and_then(Value::as_bool).unwrap_or(false),
        },
        "special_card" => ScreenReward::SpecialCard(reward_card(v.get("card")?, version)?),
        "gold" => ScreenReward::Gold(i32::try_from(v.get("amount")?.as_i64()?).ok()?),
        _ => return None,
    })
}

fn num(v: &Value) -> Option<f64> {
    v.as_f64()
}

impl Block {
    /// The block of a request (`state["alphadefect"]`, or `combat`'s on an
    /// in-fight screen), when it has one.
    #[must_use]
    pub fn of(state: &Value) -> Option<Self> {
        let b = state
            .get("alphadefect")
            .or_else(|| state.get("combat").and_then(|c| c.get("alphadefect")))?;
        let mut out = Self::default();
        if let Some(cs) = b.get("combat_stats").and_then(Value::as_object) {
            for (sub, feats) in cs {
                let Ok(sub) = sub.parse::<i32>() else {
                    continue;
                };
                for (k, v) in feats.as_object().into_iter().flatten() {
                    if let (Ok(k), Some(v)) = (k.parse::<usize>(), num(v)) {
                        if k > 0 && k < fool_alphadefect_adapter::obs::TOK_FEATS {
                            out.combat_stats.push((sub, k, v as f32));
                        }
                    }
                }
            }
        }
        for (k, v) in b
            .get("stars")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
        {
            if let (Ok(k), Some(v)) = (k.parse::<usize>(), num(v)) {
                if k < fool_alphadefect_adapter::obs::TOK_FEATS {
                    out.stars.push((k, v as f32));
                }
            }
        }
        for (k, v) in b
            .get("header")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
        {
            if let (Ok(k), Some(v)) = (k.parse::<usize>(), v.as_i64()) {
                if k < fool_alphadefect_adapter::obs::HEADER_INTS {
                    out.header.push((k, i32::try_from(v).unwrap_or(0)));
                }
            }
        }
        let run = b.get("run");
        out.potion_odds = run
            .and_then(|r| r.get("potion_odds"))
            .and_then(num)
            .map(|v| v as f32);
        out.removals_used = run
            .and_then(|r| r.get("card_shop_removals_used"))
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok());
        if let Some(o) = run
            .and_then(|r| r.get("unknown_odds"))
            .and_then(Value::as_object)
        {
            for (k, rt) in [
                ("monster", RoomType::Monster),
                ("elite", RoomType::Elite),
                ("treasure", RoomType::Treasure),
                ("shop", RoomType::Shop),
            ] {
                if let Some(v) = o.get(k).and_then(num) {
                    out.unknown_odds.push((rt, v as f32));
                }
            }
        }
        if let Some(r) = b.get("rewards") {
            let slots = r
                .get("card_slots")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_u64().map(|u| u as usize))
                        .collect()
                })
                .unwrap_or_default();
            let pending = r
                .get("pending")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            out.rewards = Some((slots, pending));
        }
        if let Some(a) = b.get("arrows") {
            let mut arrows = Arrows::default();
            for slot in a
                .get("slots")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let status = slot.get("status").and_then(Value::as_str).unwrap_or("");
                arrows.slots.push((
                    status.eq_ignore_ascii_case("retrieved"),
                    slot.get("destroy_after_impaled").and_then(Value::as_bool) == Some(true),
                ));
            }
            for e in a
                .get("impaled")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let Some(enemy) = e.get("enemy").and_then(Value::as_u64) else {
                    continue;
                };
                let stuck = e
                    .get("arrows")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_u64().map(|u| u as usize))
                    .collect();
                let hits = e.get("hit_counter").and_then(num).map_or(3, |v| v as i32);
                arrows.impaled.push((enemy as usize, stuck, hits));
            }
            out.arrows = Some(arrows);
        }
        Some(out)
    }

    /// Put the run-level values on a rebuilt run (before it is encoded), and
    /// the reward set's card rewards on the latches of the host that encodes it.
    pub fn apply_run(&self, rm: &mut RunManager, lat: &mut fool_alphadefect_adapter::obs::ObsState) {
        if let (Some((slots, pending)), sts2_core::run_manager::Phase::CardReward) =
            (&self.rewards, rm.phase())
        {
            let version = rm.run_state.game_version;
            let entries: Vec<_> = pending
                .iter()
                .filter_map(|p| {
                    let slot = p.get("slot")?.as_u64()? as usize;
                    Some((slot, screen_reward(p, version)?))
                })
                .collect();
            rm.debug_set_reward_screen(entries);
            lat.seed_card_rewards(slots);
        }
        let rs = &mut rm.run_state;
        if let Some(p) = self.potion_odds {
            rs.potion_reward_odds.current_value = p;
        }
        if let Some(n) = self.removals_used {
            rs.card_shop_removals_used = n;
        }
        for &(rt, v) in &self.unknown_odds {
            rs.unknown_map_point_odds.current.insert(rt, v);
        }
    }

    /// Put the frame-level values over the encoded frame's cells.
    pub fn apply_frame(&self, f: &mut Frame) {
        for &(k, v) in &self.header {
            f.header[k] = v;
        }
        if self.combat_stats.is_empty() && self.stars.is_empty() {
            return;
        }
        let stars = vocab::id("STAT:STARS");
        let n = f.num_tokens();
        for t in 0..n {
            let base = (f.tok_base + t) * TOK_INTS;
            let (kind, id, zone) = (f.ti[base], f.ti[base + 1], f.ti[base + 2]);
            if zone != Zone::Ally as i32 {
                continue;
            }
            let tok = i32::try_from(t).unwrap_or(i32::MAX);
            if kind == Tok::CombatStat as i32 {
                let sub = f.tok_feat(tok, 0) as i32;
                for &(s, k, v) in &self.combat_stats {
                    if s == sub {
                        f.set_tok_feat(tok, k, v);
                    }
                }
            } else if kind == Tok::Power as i32 && id == stars {
                for &(k, v) in &self.stars {
                    f.set_tok_feat(tok, k, v);
                }
            }
        }
    }
}

/// The combat-stat features the mod sends per subtype: the ones C# counts
/// off the fight's history (`CombatStats.cs` `AddCombatStats` 1-12 and
/// `AddStats22` 1-5, `Silent.cs` `AddSilentStats` 1-2, `Fool.cs`
/// `AddFoolStats` 5-12).
#[must_use]
pub fn sent_features(sub: i32) -> &'static [usize] {
    match sub {
        0 => &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        2 => &[1, 2],
        3 => &[1, 2, 3, 4, 5],
        4 => &[5, 6, 7, 8, 9, 10, 11, 12],
        _ => &[],
    }
}

/// The block a reference frame and run would carry (the fidelity check's
/// stand-in for the mod: the host's own values, through the same path;
/// `lat` the reference host's encoder latches).
#[must_use]
pub fn from_reference(
    f: &Frame,
    rm: &RunManager,
    lat: &fool_alphadefect_adapter::obs::ObsState,
    in_fight: bool,
) -> Value {
    use serde_json::{json, Map};
    let mut cs: Map<String, Value> = Map::new();
    let mut stars = Map::new();
    let star_id = vocab::id("STAT:STARS");
    for t in 0..f.num_tokens() {
        let base = (f.tok_base + t) * TOK_INTS;
        let (kind, id, zone) = (f.ti[base], f.ti[base + 1], f.ti[base + 2]);
        if zone != Zone::Ally as i32 || !in_fight {
            continue;
        }
        let tok = i32::try_from(t).unwrap_or(i32::MAX);
        if kind == Tok::CombatStat as i32 {
            let sub = f.tok_feat(tok, 0) as i32;
            let feats: Map<String, Value> = sent_features(sub)
                .iter()
                .map(|&k| (k.to_string(), json!(f.tok_feat(tok, k))))
                .collect();
            cs.insert(sub.to_string(), Value::Object(feats));
        } else if kind == Tok::Power as i32 && id == star_id {
            for k in [0, 1, 8, 9] {
                stars.insert(k.to_string(), json!(f.tok_feat(tok, k)));
            }
        }
    }
    let rs = &rm.run_state;
    let odds = &rs.unknown_map_point_odds.current;
    let o = |rt| odds.get(&rt).copied().unwrap_or(0.0);
    let rewards = (rm.phase() == sts2_core::run_manager::Phase::CardReward)
        .then(|| rm.reward_screen())
        .flatten()
        .map(|screen| {
            use sts2_core::runstate::ScreenReward as R;
            let card = |c: &sts2_core::cards::Card| {
                let mut o = json!({"id": c.card_id.to_python_name(),
                                   "upgrade_level": i64::from(u8::from(c.upgraded)) + i64::from(c.extra_upgrades)});
                if let Some((e, n)) = sts2_wire::emit::run_manager::card_enchantment(&c.enchantments) {
                    o["enchantment"] = json!(e);
                    o["enchantment_amount"] = json!(n);
                }
                o
            };
            let pending: Vec<Value> = screen
                .iter()
                .filter_map(|e| {
                    let mut v = match &e.reward {
                        R::Card(cr) => {
                            let cards: Vec<Value> = cr
                                .options
                                .iter()
                                .enumerate()
                                .map(|(i, &id)| {
                                    let mut c = sts2_core::Card::pod_defaults();
                                    c.card_id = id;
                                    c.upgraded = cr.upgraded.get(i).copied().unwrap_or(false);
                                    if let Some(en) = cr.enchantments.get(i) {
                                        c.enchantments = *en;
                                    }
                                    card(&c)
                                })
                                .collect();
                            json!({"kind": "card", "cards": cards})
                        }
                        R::Potion(k) => json!({"kind": "potion", "id": k.python_name()}),
                        R::Relic { relic, is_wax } => {
                            json!({"kind": "relic", "id": relic.to_python_name(), "is_wax": is_wax})
                        }
                        R::SpecialCard(c) => json!({"kind": "special_card", "card": card(c)}),
                        R::Gold(n) => json!({"kind": "gold", "amount": n}),
                        _ => return None,
                    };
                    v["slot"] = json!(e.index);
                    Some(v)
                })
                .collect();
            json!({"card_slots": lat.card_reward_indices(),
                   "pending": pending})
        });
    let mut block = json!({
        "v": 1,
        "combat_stats": cs,
        "stars": stars,
        "header": {"24": f.header[24], "25": f.header[25]},
        "run": {
            "potion_odds": rs.potion_reward_odds.current_value,
            "card_shop_removals_used": rs.card_shop_removals_used,
            "unknown_odds": {"monster": o(RoomType::Monster), "elite": o(RoomType::Elite),
                              "treasure": o(RoomType::Treasure), "shop": o(RoomType::Shop)},
        },
    });
    if let Some(r) = rewards {
        block["rewards"] = r;
    }
    // The arrows, as `AlphaDefectBlock.Arrows` reads them off the game
    // (enemies by their place in the roster, as the board lists them).
    if let Some((c, fool)) = rm
        .combat
        .as_ref()
        .filter(|_| in_fight)
        .and_then(|c| Some((c, c.player.fool.as_deref()?)))
        .filter(|(_, f)| !f.arrows.is_empty())
    {
        use sts2_core::fool::ArrowStatus;
        let slots: Vec<Value> = fool
            .arrows
            .iter()
            .map(|a| {
                json!({"status": if a.status == ArrowStatus::Retrieved { "Retrieved" } else { "Away" },
                       "destroy_after_impaled": a.destroy_after_impaled})
            })
            .collect();
        let impaled: Vec<Value> = fool
            .impaled
            .iter()
            .filter_map(|(u, stuck)| {
                let i = c.enemy_uids.iter().position(|e| e == u)?;
                Some(json!({"enemy": i, "arrows": stuck.to_vec(),
                            "hit_counter": sts2_core::fool::impaled_hit_counter(c, *u).unwrap_or(3)}))
            })
            .collect();
        block["arrows"] = json!({"slots": slots, "impaled": impaled});
    }
    block
}
