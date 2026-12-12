//! `--telemetry`: what a run was offered and what it took, for the record's
//! `telemetry` object. Reads the run only (`&RunManager`), so the run is the
//! same with or without it.
//!
//! * `card_offers`: every card reward screen. A skip, a Pael's Wing sacrifice
//!   and the set a Driftwood reroll replaces have `picked: null`. Choose-a-card
//!   grids and Scroll Boxes bundles are not card rewards.
//! * `ancient_offers`: Neow and the later Ancients.
//! * `smith_cards` / `smith_count`: cards upgraded by a rest site's Smith and
//!   the Smiths taken (one Smith can upgrade more than one card).
//! * `removed_cards`: cards removed in a shop room (the removal service, and a
//!   removal picked there for a relic).
//! * `smith_events` / `remove_events`: `smith_cards` / `removed_cards`, entry
//!   for entry, as `{card, act, floor}`.
//! * `shop_bought_relics`: relics bought in a shop room, or taken there by
//!   Lord's Parasol. The Fake Merchant is an event, not a shop.
//! * `events_seen`: events in the order first met; Neow, as an Ancient, is left
//!   to `ancient_offers`.
//!
//! Ids are the engine's `SCREAMING_SNAKE` model ids, without upgrade marks.
//! `act` and `floor` (in `card_offers` too) are 1-based and say where the
//! choice was made; `floor` counts over the whole run, as the record's `floor`
//! does.

use fool_alphadefect_adapter::run::RunChoice;
use serde_json::{json, Value};
use sts2_core::cards::CardId;
use sts2_core::events::EventId;
use sts2_core::run_manager::{Phase, RunAction, RunManager};
use sts2_core::runstate::{RestSiteOption, RoomType};
use sts2_core::RelicId;

/// Where a choice was made, both 1-based.
#[derive(Clone, Copy, Default, PartialEq)]
struct At {
    act: u8,
    /// The game's floor (the frame header's), not `total_floor`.
    floor: u32,
}

fn at(rm: &RunManager) -> At {
    let rs = &rm.run_state;
    let floor = rs.total_floor + i32::from(rs.act_index) - i32::from(rm.awaiting_ancient_entry());
    At {
        act: rs.act_index,
        floor: floor.max(0) as u32,
    }
}

/// A card upgraded by a Smith, or removed in a shop.
struct CardEvent {
    card: &'static str,
    at: At,
}

fn events(list: &[CardEvent]) -> Vec<Value> {
    list.iter()
        .map(|e| json!({"card": e.card, "act": e.at.act, "floor": e.at.floor}))
        .collect()
}

struct CardOffer {
    at: At,
    cards: Vec<&'static str>,
    picked: Option<&'static str>,
}

/// The deck cards' ids and upgrade levels, in deck order.
type Deck = Vec<(CardId, u32)>;

/// What [`Telemetry::after`] compares the run with after the step.
#[derive(Default)]
struct Before {
    at: At,
    smith: Option<Deck>,
    removal: Option<Deck>,
    parasol_relics: Option<Vec<RelicId>>,
    bought: Option<RelicId>,
    rest: bool,
}

#[derive(Default)]
pub struct Telemetry {
    card_offers: Vec<CardOffer>,
    ancient_offers: Vec<(Vec<&'static str>, Option<&'static str>)>,
    smith_cards: Vec<&'static str>,
    removed_cards: Vec<&'static str>,
    smith_events: Vec<CardEvent>,
    remove_events: Vec<CardEvent>,
    shop_bought_relics: Vec<&'static str>,
    events_seen: Vec<String>,
    rest_count: usize,
    smith_count: usize,
    shop_visits: usize,
    /// The floor of the last shop counted.
    shop_floor: Option<i32>,
    /// The Neow choice is recorded.
    neow: bool,
    /// A Smith is open at this rest site, and whether it is counted yet.
    smith: Option<bool>,
    before: Before,
}

fn in_shop(rm: &RunManager) -> bool {
    rm.run_state
        .current_room
        .is_some_and(|r| r.room_type == RoomType::Shop)
}

fn deck(rm: &RunManager) -> Deck {
    rm.run_state
        .master_deck
        .iter()
        .map(|c| {
            (
                c.card_id,
                u32::from(c.upgraded) + u32::from(c.extra_upgrades),
            )
        })
        .collect()
}

/// `BrainLeech` as `BRAIN_LEECH`.
fn screaming(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 8);
    let mut lower = false;
    for c in name.chars() {
        if c.is_ascii_uppercase() && lower {
            out.push('_');
        }
        lower = !c.is_ascii_uppercase();
        out.push(c.to_ascii_uppercase());
    }
    out
}

impl Telemetry {
    /// The run rests on a decision.
    pub fn at_decision(&mut self, rm: &RunManager) {
        let rs = &rm.run_state;
        if in_shop(rm) && self.shop_floor != Some(rs.total_floor) {
            self.shop_floor = Some(rs.total_floor);
            self.shop_visits += 1;
        }
        if let Some(e) = rs.current_event.filter(|e| *e != EventId::Neow) {
            let id = screaming(e.python_name());
            if !self.events_seen.contains(&id) {
                self.events_seen.push(id);
            }
        }
    }

    /// `choice` (the engine's `action`, when it has one) is about to be taken.
    pub fn before(&mut self, rm: &RunManager, choice: &RunChoice, action: Option<&RunAction>) {
        let rs = &rm.run_state;
        let mut b = Before {
            at: at(rm),
            ..Before::default()
        };
        match choice {
            RunChoice::CardPick(i) => self.card_offer(rm, Some(*i)),
            RunChoice::CardSkip | RunChoice::CardReroll | RunChoice::CardSacrifice => {
                self.card_offer(rm, None);
            }
            RunChoice::Event { idx, .. }
                if !self.neow && rs.act_index == 1 && rs.total_floor == 0 =>
            {
                if let Some(o) = rs.neow_offers {
                    let offered: Vec<&'static str> = [o.positive_1, o.positive_2, o.cursed]
                        .iter()
                        .map(|r| r.snake_case_id())
                        .collect();
                    let picked = offered.get(*idx).copied();
                    self.ancient_offers.push((offered, picked));
                    self.neow = true;
                }
            }
            _ => {}
        }
        match action {
            Some(RunAction::PickBossRelic { idx }) => {
                let offered: Vec<&'static str> = rm
                    .boss_relic_options()
                    .iter()
                    .map(|r| r.to_python_name())
                    .collect();
                let picked = offered.get(*idx).copied();
                self.ancient_offers.push((offered, picked));
            }
            Some(RunAction::RestOption { idx }) if rm.phase() == Phase::RestSite => {
                self.smith = None;
                match rs.rest_site_options().get(*idx) {
                    Some(RestSiteOption::Rest) => b.rest = true,
                    Some(RestSiteOption::Smith { .. }) => {
                        self.smith = Some(false);
                        b.smith = Some(deck(rm));
                    }
                    _ => {}
                }
            }
            Some(
                RunAction::SmithCard { .. }
                | RunAction::UpgradeDeckCard { .. }
                | RunAction::ConfirmDeckSelection,
            ) if self.smith.is_some() => b.smith = Some(deck(rm)),
            Some(RunAction::ShopRemoveCard { .. } | RunAction::RemoveDeckCard { .. })
                if in_shop(rm) =>
            {
                b.removal = Some(deck(rm));
            }
            Some(RunAction::ShopBuyRelic { idx }) if in_shop(rm) => {
                b.bought = rm
                    .shop_inventory()
                    .and_then(|inv| inv.relics.get(*idx))
                    .and_then(|e| e.relic_id);
            }
            Some(RunAction::Move { .. }) => self.smith = None,
            _ => {}
        }
        // Lord's Parasol buys the whole shop on entry, with no purchase action.
        if rs.owns_active_relic(RelicId::LordsParasol) {
            b.parasol_relics = Some(rs.relics.clone());
        }
        self.before = b;
    }

    /// The step succeeded.
    pub fn after(&mut self, rm: &RunManager) {
        let b = std::mem::take(&mut self.before);
        self.rest_count += usize::from(b.rest);
        if let Some(old) = b.smith {
            let mut any = false;
            for ((id, was), (now_id, now)) in old.into_iter().zip(deck(rm)) {
                if id == now_id && now > was {
                    let card = id.to_python_name();
                    self.smith_cards.push(card);
                    self.smith_events.push(CardEvent { card, at: b.at });
                    any = true;
                }
            }
            if any && self.smith == Some(false) {
                self.smith = Some(true);
                self.smith_count += 1;
            }
        }
        if let Some(old) = b.removal {
            let mut left: Vec<CardId> = deck(rm).into_iter().map(|(id, _)| id).collect();
            for (id, _) in old {
                match left.iter().position(|x| *x == id) {
                    Some(i) => {
                        left.swap_remove(i);
                    }
                    None => {
                        let card = id.to_python_name();
                        self.removed_cards.push(card);
                        self.remove_events.push(CardEvent { card, at: b.at });
                    }
                }
            }
        }
        match b.parasol_relics.filter(|_| in_shop(rm)) {
            Some(mut had) => {
                for r in &rm.run_state.relics {
                    match had.iter().position(|x| x == r) {
                        Some(i) => {
                            had.swap_remove(i);
                        }
                        None => self.shop_bought_relics.push(r.to_python_name()),
                    }
                }
            }
            None => self
                .shop_bought_relics
                .extend(b.bought.map(RelicId::to_python_name)),
        }
    }

    fn card_offer(&mut self, rm: &RunManager, pick: Option<usize>) {
        let cards: Vec<&'static str> = rm
            .card_reward_options()
            .iter()
            .map(|c| c.to_python_name())
            .collect();
        let picked = pick.and_then(|i| cards.get(i).copied());
        let at = at(rm);
        // A skipped reward can be opened again from the reward screen: one offer.
        match self.card_offers.last_mut() {
            Some(o) if o.at == at && o.picked.is_none() && o.cards == cards => {
                o.picked = picked;
            }
            _ => self.card_offers.push(CardOffer { at, cards, picked }),
        }
    }

    pub fn to_value(&self, rm: &RunManager, elites_visited: usize) -> Value {
        json!({
            "card_offers": self.card_offers.iter()
                .map(|o| json!({"cards": o.cards, "picked": o.picked,
                                "act": o.at.act, "floor": o.at.floor}))
                .collect::<Vec<_>>(),
            "ancient_offers": self.ancient_offers.iter()
                .map(|(offered, picked)| json!({"offered": offered, "picked": picked}))
                .collect::<Vec<_>>(),
            "smith_cards": self.smith_cards,
            "removed_cards": self.removed_cards,
            "smith_events": events(&self.smith_events),
            "remove_events": events(&self.remove_events),
            "shop_bought_relics": self.shop_bought_relics,
            "events_seen": self.events_seen,
            "relics": rm.run_state.relics.iter().map(|r| r.to_python_name()).collect::<Vec<_>>(),
            "rest_count": self.rest_count,
            "smith_count": self.smith_count,
            "shop_visits": self.shop_visits,
            "elites_visited": elites_visited,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fool_alphadefect_adapter::{Host, RunConfig};
    use sts2_core::{GameMode, GameVersion};

    #[test]
    fn event_ids_are_screaming_snake() {
        for (name, id) in [
            ("BrainLeech", "BRAIN_LEECH"),
            ("Trial", "TRIAL"),
            ("FieldOfManSizedHoles", "FIELD_OF_MAN_SIZED_HOLES"),
            ("TheFutureOfPotions", "THE_FUTURE_OF_POTIONS"),
        ] {
            assert_eq!(screaming(name), id);
        }
    }

    /// Runs played by a seeded random policy that is kept alive, so that they
    /// pass shops, rest sites, events and the later Ancients: the telemetry
    /// agrees with itself and with the run, and watching does not change it.
    #[test]
    fn telemetry_follows_random_runs() {
        telemetry_follows_random_runs_on(GameVersion::V0_114_0);
    }

    #[test]
    fn telemetry_follows_random_runs_v0115() {
        telemetry_follows_random_runs_on(GameVersion::V0_115_0);
    }

    fn telemetry_follows_random_runs_on(version: GameVersion) {
        let _scope = sts2_e2e::build::Scope::enter(version);
        sts2_core::event_log::arm_new_combats(true);
        let mut total = [0usize; 8];
        for mode in [GameMode::Standard, GameMode::Dread] {
            for n in 0..24u64 {
                let watched = drive(n, mode, true);
                let plain = drive(n, mode, false);
                assert_eq!(watched.1, plain.1, "telemetry changed run {n}");
                let t = watched.0.expect("telemetry");
                let list = |k: &str| t[k].as_array().expect("list").clone();
                for o in list("card_offers") {
                    let cards = o["cards"].as_array().expect("cards");
                    assert!(!cards.is_empty(), "{o}");
                    assert!(o["picked"].is_null() || cards.contains(&o["picked"]), "{o}");
                }
                let ancients = list("ancient_offers");
                assert!(!ancients.is_empty(), "run {n}: no Neow");
                for o in &ancients {
                    let offered = o["offered"].as_array().expect("offered");
                    assert!(offered.contains(&o["picked"]), "{o}");
                }
                assert!(list("smith_cards").len() >= t["smith_count"].as_u64().unwrap() as usize);
                for (events, cards) in [
                    ("smith_events", "smith_cards"),
                    ("remove_events", "removed_cards"),
                ] {
                    let names: Vec<Value> =
                        list(events).iter().map(|e| e["card"].clone()).collect();
                    assert_eq!(names, list(cards), "run {n}: {events}");
                }
                for k in ["card_offers", "smith_events", "remove_events"] {
                    let mut last = (1, 1);
                    for e in list(k) {
                        let act = e["act"].as_u64().expect("act");
                        let floor = e["floor"].as_u64().expect("floor");
                        assert!((1..=3).contains(&act), "{k}: {e}");
                        assert!(act >= last.0 && floor >= last.1, "{k}: {e} after {last:?}");
                        last = (act, floor);
                    }
                }
                for (i, k) in [
                    "card_offers",
                    "smith_cards",
                    "removed_cards",
                    "shop_bought_relics",
                    "events_seen",
                ]
                .iter()
                .enumerate()
                {
                    total[i] += list(k).len();
                }
                total[5] += ancients.len() - 1;
                total[6] += t["rest_count"].as_u64().unwrap() as usize;
                total[7] += t["shop_visits"].as_u64().unwrap() as usize;
            }
        }
        eprintln!("telemetry totals {total:?}");
        assert!(
            total.iter().all(|&x| x > 0),
            "a field never filled: {total:?}"
        );
    }

    /// The telemetry (when `watch`) and a trace of the run.
    fn drive(n: u64, mode: GameMode, watch: bool) -> (Option<Value>, Vec<(usize, i32, i32)>) {
        let cfg = RunConfig {
            seed: format!("TELEMETRY{n}"),
            ascension: 10,
            stall_turns: 20,
            loop_cut: true,
            route_summary: true,
        };
        let (mut host, mut rm) =
            Host::new_run_after_mode(Default::default(), &cfg, mode).expect("a run");
        let mut tel = watch.then(Telemetry::default);
        let mut trace = Vec::new();
        let mut x = n.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut stepped = false;
        for _ in 0..2500 {
            // Alive through the fights, so that the run gets far.
            rm.run_state.max_hp = 9999;
            rm.run_state.current_hp = 9999;
            rm.run_state.gold = 2000;
            if let Some(c) = rm.combat.as_mut().filter(|c| !c.is_over) {
                c.player.current_hp = 9999;
                for id in c.enemy_uids.clone() {
                    if let Some(e) = c.creatures.iter_mut().find(|e| e.id == id.0) {
                        e.current_hp = e.current_hp.min(1);
                    }
                }
            }
            let Ok(f) = host.observe(&mut rm, stepped) else {
                break;
            };
            if f.choices.is_empty() || f.frame.header[4] != 0 {
                break;
            }
            if let Some(t) = &mut tel {
                t.at_decision(&rm);
                // The frame's act is 0-based.
                let h = &f.frame.header;
                let here = at(&rm);
                assert_eq!(
                    (i32::from(here.act), here.floor as i32),
                    (h[6] + 1, h[7]),
                    "run {n}"
                );
            }
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            // Attack, buy and smith more often than chance would.
            let wanted: Vec<usize> = (0..f.choices.len())
                .filter(|&i| {
                    matches!(
                        host.actions().get(i),
                        Some(
                            RunAction::PlayCard { .. }
                                | RunAction::ShopBuyRelic { .. }
                                | RunAction::ShopRemoveCard { .. }
                        )
                    )
                })
                .collect();
            let i = if !wanted.is_empty() && x % 8 != 0 {
                wanted[(x >> 8) as usize % wanted.len()]
            } else {
                (x >> 8) as usize % f.choices.len()
            };
            trace.push((i, rm.run_state.total_floor, f.choices.len() as i32));
            if let Some(t) = &mut tel {
                t.before(&rm, &f.choices[i], host.actions().get(i));
            }
            if host.step(&mut rm, i).is_err() {
                break;
            }
            if let Some(t) = &mut tel {
                t.after(&rm);
            }
            stepped = true;
        }
        if let Some(t) = &tel {
            let history = &rm.run_state.map_point_history;
            let shops = history.iter().filter(|e| e.room_type == RoomType::Shop);
            assert_eq!(t.shop_visits, shops.count(), "run {n}: shop visits");
        }
        (tel.map(|t| t.to_value(&rm, 0)), trace)
    }
}
