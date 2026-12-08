//! `CombatReplay v1`: one floor's fight, turn by turn. The [`Recorder`] only
//! reads the run, which [`crate::replay`]'s loop drives as for the scenes.

use serde::Serialize;
use serde_json::{json, Value};
use sts2_core::run_manager::{Phase, RunAction, RunManager};
use sts2_core::{card_by_uid, creature_by_id, CombatState, CreatureUid, PowerUid};
use sts2_wire::emit::run_action_to_value;

use crate::scene::{self, game_id, monster_id, potion_id};

/// An active buff or debuff on the player or an enemy (`amount != 0`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PowerSnap {
    pub id: String,
    pub amount: i32,
}

struct Turn {
    number: u16,
    start: Value,
    events: Vec<Value>,
}

/// The fight on floor [`Recorder::new`] was given (the first one there).
pub struct Recorder {
    target: i32,
    /// `act`, `room` and `encounter`, once the fight is reached.
    fight: Option<(u8, Option<String>, Option<&'static str>)>,
    won: Option<bool>,
    turns: Vec<Value>,
    turn: Option<Turn>,
    /// The event of the step under way.
    event: Option<Value>,
    done: bool,
}

impl Recorder {
    pub fn new(target_floor: u32) -> Self {
        Self {
            target: i32::try_from(target_floor).unwrap_or(i32::MAX),
            fight: None,
            won: None,
            turns: Vec::new(),
            turn: None,
            event: None,
            done: false,
        }
    }

    /// The fight is over, or the run is past the floor: no need to go on.
    pub fn done(&self) -> bool {
        self.done
    }

    pub fn at_decision(&mut self, rm: &RunManager, new_fight: bool, fighting: bool) {
        if self.fight.is_none() {
            let floor = scene::floor(rm);
            if !(new_fight && floor == self.target) {
                self.done = floor > self.target;
                return;
            }
            let room = rm
                .run_state
                .current_room
                .map(|r| format!("{:?}", r.room_type));
            let encounter = sts2_wire::emit::run_manager::combat_encounter_id(rm);
            self.fight = Some((rm.run_state.act_index, room, encounter));
        }
        match rm.combat.as_ref().filter(|_| fighting) {
            Some(c) => {
                self.turn.get_or_insert_with(|| Turn {
                    number: c.turn_number(),
                    start: start(c),
                    events: Vec::new(),
                });
            }
            // The host's stall limit ends a fight between two decisions.
            None => self.end(rm),
        }
    }

    pub fn before_step(&mut self, rm: &RunManager, action: Option<&RunAction>) {
        if self.turn.is_some() {
            if let (Some(c), Some(a)) = (rm.combat.as_ref(), action) {
                self.event = Some(event(c, a));
            }
        }
    }

    pub fn after_step(&mut self, rm: &RunManager) {
        let (Some(mut e), Some(c)) = (self.event.take(), rm.combat.as_ref()) else {
            return;
        };
        let Some(turn) = self.turn.as_mut() else {
            return;
        };
        if e["action"] != "end_turn" {
            e["hp"] = json!(c.player.current_hp.max(0));
            e["block"] = json!(c.player.block);
            e["energy"] = json!(c.player.energy);
            e["hand"] = json!(hand_names(c));
            e["draw_count"] = json!(c.player.draw.len());
            e["discard_count"] = json!(c.player.discard.len());
            let powers = player_powers(c);
            if !powers.is_empty() {
                e["powers"] = json!(powers);
            }
            e["enemies"] = enemies(c);
        }
        turn.events.push(e);
        if rm.phase() != Phase::Combat || c.is_over {
            self.end(rm);
        } else if c.turn_number() != turn.number {
            self.close_turn(Some(c));
        } else if turn.events.iter().all(|e| e["action"] == "choose") {
            // A turn-start select comes before the hand is complete.
            turn.start = start(c);
        }
    }

    fn close_turn(&mut self, c: Option<&CombatState>) {
        let Some(t) = self.turn.take() else {
            return;
        };
        let end = c.map(|c| {
            let mut v = json!({
                "hp": c.player.current_hp.max(0),
                "block": c.player.block,
                "enemies": enemies(c),
            });
            let powers = player_powers(c);
            if !powers.is_empty() {
                v["powers"] = json!(powers);
            }
            v
        });
        self.turns
            .push(json!({"turn": t.number, "start": t.start, "events": t.events, "end": end}));
    }

    fn end(&mut self, rm: &RunManager) {
        self.close_turn(rm.combat.as_ref());
        self.won = Some(!died(rm));
        self.done = true;
    }

    /// The document, from the run where the loop left it and the loop's
    /// `error`.
    pub fn into_document(mut self, mut doc: Value, rm: Option<&RunManager>) -> Value {
        // The tape ran out (or failed) in the fight.
        self.close_turn(rm.and_then(|rm| rm.combat.as_ref()));
        if self.fight.is_none() && doc["error"].is_null() {
            doc["error"] = json!(format!("no combat on floor {}", self.target));
        }
        let (act, room, encounter) = match self.fight {
            Some((act, room, encounter)) => (Some(act), room, encounter),
            None => (None, None, None),
        };
        doc["floor"] = json!(self.target);
        doc["act"] = json!(act);
        doc["room"] = json!(room);
        doc["encounter"] = json!(encounter);
        doc["won"] = json!(self.won);
        doc["turns"] = Value::Array(self.turns);
        doc
    }
}

/// The run ended on a lost fight.
pub fn died(rm: &RunManager) -> bool {
    rm.phase() == Phase::RunOver && !rm.run_state.player_won
}

/// A card in a list: `ID`, `ID+`, `ID+2`, as `deck_diff` writes them.
fn card_name(c: &sts2_core::cards::Card) -> String {
    let id = game_id("CARD", c.card_id.to_python_name());
    scene::levelled(&id, u8::from(c.upgraded).saturating_add(c.extra_upgrades))
}

/// The player's current hand as `ID`, `ID+`, `ID+2` strings.
fn hand_names(c: &CombatState) -> Vec<String> {
    c.player
        .hand
        .iter()
        .filter_map(|&u| card_by_uid(&c.cards, u))
        .map(card_name)
        .collect()
}

/// Active non-zero powers for a power uid list.
fn power_snaps(c: &CombatState, uids: &[PowerUid]) -> Vec<PowerSnap> {
    let mut out = Vec::new();
    for uid in uids {
        if let Some(p) = c.powers.iter().find(|p| p.id == uid.0) {
            if p.amount != 0 {
                out.push(PowerSnap {
                    id: p.kind.python_name().to_string(),
                    amount: p.amount,
                });
            }
        }
    }
    out
}

/// Active non-zero powers on the player (union of mirror creature and legacy
/// `player.powers`, deduped by arena id).
fn player_powers(c: &CombatState) -> Vec<PowerSnap> {
    let creature_powers = c
        .player
        .creature_uid
        .and_then(|uid| creature_by_id(&c.creatures, uid.0))
        .map(|cr| cr.powers.as_slice());
    match creature_powers {
        Some(cp) => {
            let mut merged: Vec<PowerUid> = cp.to_vec();
            for uid in &c.player.powers {
                if !merged.iter().any(|u| u.0 == uid.0) {
                    merged.push(*uid);
                }
            }
            power_snaps(c, &merged)
        }
        None => power_snaps(c, &c.player.powers),
    }
}

/// The enemies, in the order a `target` counts them.
fn enemies(c: &CombatState) -> Value {
    c.enemy_uids
        .iter()
        .filter_map(|u| creature_by_id(&c.creatures, u.0))
        .map(|e| {
            // A beaten Waterfall Giant is kept at a sentinel HP.
            let (hp, max_hp) = e.scored_hp(10);
            let intent = e
                .intent
                .filter(|_| hp > 0 && !c.is_over)
                .map(|i| sts2_wire::emit::combat::intent_to_value(i, c, CreatureUid(e.id)));
            let (kind, damage, hits) = match &intent {
                Some(i) => {
                    let damage = i["effective_amount"].as_i64();
                    let hits = damage.map(|_| i["times"].as_i64().unwrap_or(1));
                    (i["kind"].clone(), damage, hits)
                }
                None => (Value::Null, None, None),
            };
            let mut v = json!({
                "id": e.species.map(monster_id),
                "hp": hp.max(0),
                "max_hp": max_hp,
                "block": e.block,
                "intent": kind,
                "intent_dmg": damage,
                "intent_hits": hits,
            });
            let powers = power_snaps(c, &e.powers);
            if !powers.is_empty() {
                v["powers"] = json!(powers);
            }
            v
        })
        .collect()
}

fn start(c: &CombatState) -> Value {
    let p = &c.player;
    let max_energy = sts2_core::combat_loop::effective_max_energy(c)
        + sts2_content::relics::shop_event::paels_flesh_max_energy_bonus(c);
    let mut v = json!({
        "hp": p.current_hp.max(0),
        "max_hp": p.max_hp,
        "block": p.block,
        "energy": p.energy,
        "max_energy": max_energy,
        "hand": hand_names(c),
        "draw_count": p.draw.len(),
        "discard_count": p.discard.len(),
        "exhaust_count": p.exhaust.len(),
        "enemies": enemies(c),
    });
    let powers = player_powers(c);
    if !powers.is_empty() {
        v["powers"] = json!(powers);
    }
    v
}

/// What `action` is about to do, read before it is taken.
fn event(c: &CombatState, action: &RunAction) -> Value {
    let option = |i: usize| c.pending_choice.as_ref().and_then(|p| p.options.get(i));
    match *action {
        RunAction::PlayCard { hand_idx, target } => {
            let card = c
                .player
                .hand
                .get(hand_idx)
                .and_then(|&u| card_by_uid(&c.cards, u));
            json!({
                "action": "play_card",
                "card": card.map(|k| game_id("CARD", k.card_id.to_python_name())),
                "upgraded": card.is_some_and(|k| k.upgraded),
                "target": target,
            })
        }
        RunAction::DrinkPotion {
            potion_slot,
            target,
        } => json!({
            "action": "drink_potion",
            "potion": c.player.potions.get(potion_slot).map(|&p| potion_id(p)),
            "target": target,
        }),
        RunAction::CombatResolveChoice { option: i } => {
            let picked = i.and_then(option);
            json!({
                "action": "choose",
                "card": picked.map(|o| game_id("CARD", o.card_id.to_python_name())),
                "upgraded": picked.is_some_and(|o| o.upgraded),
            })
        }
        RunAction::CombatResolveChoiceTakeFirst { count } => {
            let cards: Vec<String> = (0..usize::from(count))
                .filter_map(option)
                .map(|o| {
                    scene::levelled(
                        &game_id("CARD", o.card_id.to_python_name()),
                        u8::from(o.upgraded),
                    )
                })
                .collect();
            json!({"action": "choose", "cards": cards})
        }
        ref other => json!({"action": run_action_to_value(other)["action"]}),
    }
}
