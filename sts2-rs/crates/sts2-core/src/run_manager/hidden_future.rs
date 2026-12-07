//! [`RunManager::redeal_hidden_future`]: redraw everything about a run's
//! future the player cannot see, from a search seed and public facts only,
//! for honest out-of-combat search worlds (AD OOC search, `reseed_ooc`).
//!
//! The three run structs ([`RunManager`], [`RunState`], [`RunRngSet`]) are
//! destructured without `..`, and every field is marked:
//!
//! - **hidden**: redrawn here;
//! - **derived**: recomputed here from what was redrawn (the master seed's
//!   views);
//! - **public**: what the player sees or has done, a deterministic function
//!   of that, or configuration; left as it is.
//!
//! A field added to any of the three fails to compile here until it is
//! classified.
//!
//! **An event in progress.** The engine rebuilds an open event's page from
//! the run on every look, where C# built it once when the event began: its
//! own stream off the master seed (`RunRngSet::named(<its entry>)`, C#'s
//! `EventModel.Rng`), a peek at the relic bag (Relic Trader), the Rewards
//! stream, ... Redrawing any of that would change the page on screen. So
//! with an event open the whole redraw waits (`RunState::deferred_redeal`)
//! and runs when the event's room is left (`RunState::exit_event_room`),
//! on the run as it stands then. What this leaves true: whatever the open
//! event draws until it ends (its own outcomes, an event fight's draw order
//! and roster). After that, everything is redrawn as usual.
//!
//! **Card offers not yet opened** (a second card reward on the screen,
//! Prayer Wheel / White Star) have their cards rolled already and are left
//! as they are: a search must not start from such a position
//! ([`RunManager::has_unopened_card_offer`]).
//!
//! The fight in progress, if any, has hidden state of its own (the draw
//! pile's unknown order, the legacy `CombatState::rng`, enemy-side
//! snapshots): that is the blindfold's job
//! ([`crate::blindfold::blindfold_root_by_state`]). Its copy of the run
//! streams (`CombatState::run_rng`, the live one during a fight) is redrawn
//! here with the run's.

use std::collections::BTreeMap;

use super::RunManager;
use crate::dotnet_rng::Rng;
use crate::run_rng_set::{splitmix64, RunRngSet};
use crate::runstate::{RelicRarity, RunState};
use crate::RelicId;

/// Salt of the new master seed.
const K_SEED: u64 = 0x00C5_EED0_0000_5EED;
/// Salt base of the named streams (stream `i` takes `K_STREAM + i`).
const K_STREAM: u64 = 0x00C5_EED0_5700_0000;
/// Salt base of the relic bags' shuffles.
const K_BAG: u64 = 0x00C5_EED0_BA60_0000;
/// Salt base of the in-progress content streams (event, Crystal Sphere).
const K_CONTENT: u64 = 0x00C5_EED0_C047_0000;

fn stream(s: u64, salt: u64) -> Rng {
    Rng::from_search_seed(splitmix64(s ^ salt))
}

/// Sort `v` (dropping the order the true run left it in), then shuffle it
/// from `r`: the result depends on `v`'s contents and `r` only.
fn reorder(v: &mut [RelicId], r: &mut Rng) {
    v.sort_unstable();
    r.shuffle(v);
}

fn reorder_buckets(b: &mut BTreeMap<RelicRarity, Vec<RelicId>>, r: &mut Rng) {
    for v in b.values_mut() {
        reorder(v, r);
    }
}

impl RunManager {
    /// Whether a card offer other than the one on screen waits unopened with
    /// its cards already rolled: a card reward still on this reward screen or
    /// one under it, a queued card reward, card select or card bundle. The
    /// player has not seen those cards and no redraw reaches them.
    #[must_use]
    pub fn has_unopened_card_offer(&self) -> bool {
        use crate::runstate::{Reward, ScreenReward};
        let screens = self
            .reward_screen
            .iter()
            .chain(self.outer_reward_screens.iter().map(|(s, _)| s));
        screens
            .flatten()
            .any(|e| matches!(e.reward, ScreenReward::Card(_)))
            || self
                .run_state
                .pending_rewards
                .iter()
                .any(|r| matches!(r, Reward::Card(c) if !c.options.is_empty()))
            || !self.run_state.pending_card_selects.is_empty()
            || !self.run_state.pending_bundles.is_empty()
    }

    /// Redraw the run's hidden future from `s` (see the module docs): the
    /// master seed (and so every stream derived from it on demand: the
    /// per-content `named` / `named_at` streams, later acts' maps, the
    /// legacy combat stream of the next fight), every named run stream, the
    /// unseen rooms ([`crate::run_room_gen::redeal_rooms`]), the relic
    /// bags' order, and the streams of an event or Crystal Sphere in
    /// progress.
    ///
    /// Two runs whose public state is the same get the same hidden future
    /// for the same `s`, whatever their hidden states were; different `s`
    /// give independent futures.
    ///
    /// Not C# behaviour; a search tool. The legacy AD `reseed` (C#
    /// `RunSession.Reseed`) is a separate, partial redraw.
    pub fn redeal_hidden_future(&mut self, s: u64) {
        let RunManager {
            run_state,
            combat,                      // hidden (its run streams; the rest: blindfold_root)
            seed,                        // derived (the master seed's `i32` view)
            character_id: _,             // public
            ascension_level: _,          // public
            game_version: _,             // public (the run's own is read)
            heal_after_combat: _,        // public
            phase: _,                    // public
            callbacks: _,                // configuration
            card_reward_options: _,      // public (on screen)
            card_reward_upgraded: _,     // public
            card_reward_enchantments: _, // public
            card_reward_bundles: _,      // public
            boss_relic_options: _,       // public
            pending_boss_act_advance: _, // public
            pending_run_win: _,          // public
            ancient_heal_done: _,        // public
            dread_act_entry_done: _,     // public
            resume_event_after_rewards: _, // public
            resume_shop_after_rewards: _, // public
            parasol_resume: _,           // public
            resume_rest_site_after_rewards: _, // public
            card_offer_choose_screen: _, // public
            pending_choose_screen_post_add: _, // public
            card_offer_can_skip: _,      // public
            shop_inventory: _,           // public (the whole stock is shown)
            blitz_shop: _,               // public (Blitz only)
            blitz_pick: _,               // public (Blitz only)
            potion_lock_floor: _,        // public
            blitz_chest: _,              // public (Blitz only; never set in a Standard run)
            reward_screen: _,            // public (card rewards' options are in the frame)
            outer_reward_screens: _,     // public
            reward_screen_must_take: _,  // public
            explicit_combat_reward_proceed: _, // configuration
            card_reward_from_custom_screen: _, // public
            card_reward_reroll: _,       // public
            card_reward_reroll_hook: _,  // public
            deferred_pick_order: _,      // public
            card_reward_reroll_uniform: _, // public
            custom_reward_skipped: _,    // public
            combat_reward_screen_open: _, // public
            interactive_ancient_entry: _, // configuration
            awaiting_ancient_entry: _,   // public
        } = self;

        // `with_run_seed`'s `i32` view of the master seed (the engine draws
        // on it nowhere; it only mirrors it).
        *seed = seed_view(master_seed(run_state.game_version, s));
        if run_state.current_event.is_some() {
            // An event in progress (module docs): the redraw waits for it to
            // end; a fight it started keeps the run streams it has (the
            // fight's own hidden state is `blindfold_root`'s).
            run_state.deferred_redeal = Some(s);
            return;
        }
        run_state.redeal_hidden_future(s);
        if let Some(c) = combat.as_mut() {
            // The fight's copy is the live one (it overwrites the run's when
            // the fight ends): the same redraw.
            c.run_rng = run_state.rng.clone();
        }
    }
}

/// The new master seed of the redraw `s`, in the build's range.
fn master_seed(v: crate::GameVersion, s: u64) -> u64 {
    v.normalize_seed(splitmix64(s ^ K_SEED))
}

/// `RunManager::seed`, the master seed's `i32` view (`with_run_seed`).
#[allow(clippy::cast_possible_truncation)]
fn seed_view(master: u64) -> i32 {
    master as i32
}

impl RunState {
    /// The [`RunState`] part of [`RunManager::redeal_hidden_future`], run
    /// straight away or, with an event open, when the event's room is left
    /// ([`RunState::exit_event_room`]).
    #[allow(clippy::too_many_lines)]
    pub(crate) fn redeal_hidden_future(&mut self, s: u64) {
        let fresh = master_seed(self.game_version, s);
        let RunState {
            pending_rewards: _,                  // public (rewards on offer)
            relic_rewards: _,                    // public
            pending_card_selects: _,             // public
            pending_card_grants: _,              // public
            pending_bundles: _,                  // public
            card_reward_upgraded_flags: _,       // public
            card_reward_enchantments: _,         // public
            card_slate_not_card_reward: _,       // public
            relics: _,                           // public
            last_obtained_relic: _,              // public
            last_combat_gold_proportion: _,      // public
            pending_extra_reward_gold: _,        // public
            combat_gold_bounds_override: _,      // configuration
            dusty_tome_setup_card: _,            // public (shown on the ancient's hover)
            current_room: _,                     // public
            in_ancient_room: _,                  // public
            current_hp: _,                       // public
            max_hp: _,                           // public
            gold: _,                             // public
            relic_counters: _,                   // public
            wax_relics: _,                       // public
            melted_relics: _,                    // public
            wuppy_max_hp: _,                     // public
            current_event: _,                    // public (none is open here)
            event_state,                         // hidden: its `rng` (below)
            event_combat: _,                     // public
            neow_offers: _,                      // public
            max_potion_slots: _,                 // public
            potions: _,                          // public
            potion_slot_indices: _,              // public
            master_deck: _,                      // public
            card_shop_removals_used: _,          // public
            rewards_rng_seed,                    // derived (legacy shim of the master seed)
            act_index,                           // public
            fur_coat_act_index: _,               // public
            winged_boots_off_path_used: _,       // public
            defer_followup_rewards: _,           // public
            visited_map_coords: _,               // public
            map_point_history: _,                // public
            act_floor: _,                        // public
            total_floor: _,                      // public
            monster_combats_this_act,            // public (queue cursor)
            elite_combats_this_act,              // public (queue cursor)
            interactive_card_removal: _,         // configuration
            rest_site_taken: _,                  // public
            pending_deck_removals: _,            // public
            pending_removal_basic_tag: _,        // public
            pending_removal_paels_tooth: _,      // public
            pending_paels_tooth_picks: _,        // public
            pending_post_removal_cards: _,       // public
            pending_post_removal_hp_loss: _,     // public
            pending_post_removal_max_hp_gain: _, // public
            pending_post_removal_gold_loss: _,   // public
            pending_post_upgrade_hp_loss: _,     // public
            deck_pick_manual_confirm: _,         // configuration
            pending_post_pick_cards: _,          // public
            pending_swipe_returns: _,            // public
            pending_neows_bones_curses: _,       // public
            pending_post_pick_relic_grants: _,   // public
            interactive_card_upgrade: _,         // configuration
            pending_deck_upgrades: _,            // public
            interactive_card_transform: _,       // configuration
            pending_deck_transforms: _,          // public
            pending_claws_selection: _,          // public
            pending_deck_enchants: _,            // public
            interactive_potion_swap: _,          // configuration
            pending_potion_swaps: _,             // public
            potions_overflow_dropped: _,         // public
            direct_event_relic_grant: _,         // configuration
            crystal_sphere_digger: _,            // public
            interactive_crystal_sphere: _,       // configuration
            pending_crystal_sphere,              // hidden: its board's `Rng` (below)
            withhold_abandon_run_options: _,     // configuration
            ooc_potion_actions: _,               // configuration
            card_reward_reroll_actions: _,       // configuration
            host: _,                             // configuration
            obs_shadow: _,                       // public
            crystal_sphere_reward_rng,           // hidden (below)
            deck_select_screens: _,              // configuration
            deck_select_picked: _,               // public
            cook_select_open: _,                 // public
            reward_screen: _,                    // configuration
            reward_capture: _,                   // public
            reward_set_must_take: _,             // public
            rooms_generated: _,                  // public
            ascension_level: _,                  // public
            game_version,                        // public
            game_mode,                           // public
            current_act_map: _,                  // public (the map is shown)
            spoils_quest_coord: _,               // public (marked on the map)
            pinned_act_boss: _,                  // public
            generated_rooms,                     // hidden: unseen rooms (below)
            visited_event_ids,                   // public
            acts,                                // hidden: `event_ids_shuffled` (below)
            coop_maps: _,                        // configuration
            card_rarity_odds: _,                 // public (a function of public history)
            unknown_map_point_odds: _,           // public (a function of public history)
            pending_choice: _,                   // public
            rng,                                 // hidden (below)
            relic_grab_bag,                      // hidden: order (below)
            relic_grab_bag_by_rarity,            // hidden: order (below)
            relic_grab_bag_fallback,             // hidden: order (below)
            boss_relic_pool,                     // hidden: order (below)
            shared_relic_grab_bag_by_rarity,     // hidden: order (below)
            pael_state: _,                       // public
            potion_reward_odds: _,               // public (a function of public history)
            paels_tooth_stored: _,               // public
            is_over: _,                          // public
            player_won: _,                       // public
            has_double_boss,                     // public
            act1,                                // public
            character_id: _,                     // public
            current_encounter_idx: _,            // public (the fight in progress)
            deferred_redeal,                     // derived: this redraw, done
        } = self;
        *deferred_redeal = None;

        // `with_run_seed`'s legacy shim of the master seed.
        *rewards_rng_seed = u64::from(seed_view(fresh) as u32);

        // The run streams, all of them.
        let RunRngSet {
            seed,                     // derived: the new master seed
            game_version: _,          // public
            up_front,                 // hidden
            shuffle,                  // hidden
            unknown_map_point,        // hidden (what a `?` turns into)
            combat_card_generation,   // hidden
            combat_potion_generation, // hidden
            combat_card_selection,    // hidden
            combat_energy_costs,      // hidden
            combat_targets,           // hidden
            monster_ai,               // hidden
            niche,                    // hidden
            combat_orbs,              // hidden
            treasure_room,            // hidden
            run_manager,              // hidden
            rewards,                  // hidden
            shops,                    // hidden
            transformations,          // hidden
            non_combat_generation,    // hidden
            map_rngs,                 // hidden (below)
        } = rng;
        *seed = fresh;
        let streams = [
            up_front,
            shuffle,
            unknown_map_point,
            combat_card_generation,
            combat_potion_generation,
            combat_card_selection,
            combat_energy_costs,
            combat_targets,
            monster_ai,
            niche,
            combat_orbs,
            treasure_room,
            run_manager,
            rewards,
            shops,
            transformations,
            non_combat_generation,
        ];
        for (i, r) in streams.into_iter().enumerate() {
            *r = stream(s, K_STREAM + i as u64);
        }
        // A map RNG is drawn only when its act's map is built (run set-up,
        // act advance): the shown maps are built, later acts' come from the
        // new seed, so none is kept (a kept one would carry the true seed).
        map_rngs.clear();

        // The unseen rooms, after the streams (they read `up_front`).
        let cx = crate::run_room_gen::RoomRedealCx {
            version: *game_version,
            mode: *game_mode,
            has_double_boss: *has_double_boss,
            act1: *act1,
            act_index: *act_index,
            monster_combats: *monster_combats_this_act,
            elite_combats: *elite_combats_this_act,
        };
        // A copy of the redrawn `up_front` draws them, as the C# run set-up
        // draws rooms from `UpFront`.
        crate::run_room_gen::redeal_rooms(
            generated_rooms,
            acts,
            &rng.up_front,
            visited_event_ids,
            cx,
        );

        // The relic bags: contents are public (what is left after what the
        // player saw), the order is not.
        let mut bag = stream(s, K_BAG);
        reorder_buckets(relic_grab_bag_by_rarity, &mut bag);
        reorder_buckets(shared_relic_grab_bag_by_rarity, &mut bag);
        reorder(relic_grab_bag_fallback, &mut bag);
        reorder(boss_relic_pool, &mut bag);
        // The flat view's order is never read; sorted, it is canonical.
        relic_grab_bag.sort_unstable();

        // Streams of content in progress.
        let crate::events::MultiPageEventState {
            page: _,          // public
            rng: event_rng,   // hidden
            scratch: _,       // public (what the page shows)
            fake_merchant: _, // public (the shop is shown)
            entry: _,         // public
        } = event_state;
        if let Some(r) = event_rng.as_mut() {
            *r = stream(s, K_CONTENT);
        }
        if let Some(p) = pending_crystal_sphere.as_mut() {
            p.0 = stream(s, K_CONTENT + 1);
        }
        if let Some(r) = crystal_sphere_reward_rng.as_mut() {
            *r = stream(s, K_CONTENT + 2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::EventId;
    use crate::potions::CharacterId;

    fn run() -> RunManager {
        let mut rm = RunManager::new(12_345, CharacterId::Ironclad);
        rm.run_state.has_double_boss = true;
        let mut up = rm.run_state.rng.up_front.clone();
        rm.run_state.generated_rooms = crate::run_room_gen::generate_all_rooms_for(
            rm.run_state.game_version,
            &mut up,
            true,
            rm.run_state.act1,
        );
        rm.run_state.act_index = 1;
        let _ = rm.run_state.rng.map_rng(1);
        rm
    }

    /// Out of an event: a new master seed and its views, every stream and
    /// later map redrawn, a pure function of `s`.
    #[test]
    fn the_seed_and_streams_are_redrawn_from_s() {
        let rm = run();
        let mut a = rm.clone();
        a.redeal_hidden_future(1);
        let mut b = rm.clone();
        b.redeal_hidden_future(2);
        assert_ne!(a.run_state.rng.seed, rm.run_state.rng.seed);
        assert_ne!(a.run_state.rng.seed, b.run_state.rng.seed);
        assert_eq!(a.seed, a.run_state.rng.seed as i32);
        assert_eq!(a.run_state.rewards_rng_seed, u64::from(a.seed as u32));
        assert!(a.run_state.rng.map_rngs.is_empty());
        assert_eq!(a.run_state.deferred_redeal, None);
        let draw = |r: &RunManager| {
            r.run_state
                .rng
                .unknown_map_point
                .clone()
                .next_int(0, 1 << 30)
        };
        assert_ne!(draw(&a), draw(&rm));
        assert_ne!(draw(&a), draw(&b));
        // The current act's visible boss and second boss stay; a later act
        // is re-rolled.
        let (g, h) = (&rm.run_state.generated_rooms, &a.run_state.generated_rooms);
        assert_eq!(g[0].boss_id, h[0].boss_id);
        assert_eq!(g[2].second_boss_id.is_some(), h[2].second_boss_id.is_some());
        let mut c = rm.clone();
        c.redeal_hidden_future(1);
        assert_eq!(
            crate::hashing::run_hash(&a),
            crate::hashing::run_hash(&c),
            "same s, same world"
        );
    }

    /// With an event open, nothing changes until its room is left; then
    /// the redraw runs as it would have out of the event.
    #[test]
    fn an_open_event_defers_the_redraw_until_it_ends() {
        let mut rm = run();
        rm.run_state.enter_event_room(EventId::LostWisp);
        rm.run_state.event_state.rng = Some(rm.run_state.rng.named("LOST_WISP"));
        let mut a = rm.clone();
        a.redeal_hidden_future(7);
        assert_eq!(a.run_state.deferred_redeal, Some(7));
        let mut shown = a.run_state.clone();
        shown.deferred_redeal = None;
        assert_eq!(shown, rm.run_state, "the run changed with the event open");
        assert_eq!(a.run_state.exit_event_room(), Some(EventId::LostWisp));
        assert_eq!(a.run_state.deferred_redeal, None);
        let mut b = rm.clone();
        let _ = b.run_state.exit_event_room();
        b.redeal_hidden_future(7);
        assert_eq!(a.run_state, b.run_state);
        assert_eq!(a.seed, b.seed);
        assert_ne!(a.run_state.rng.seed, rm.run_state.rng.seed);
    }

    /// The event order from the cursor on comes from public facts only: two
    /// orders that differ past the cursor give the same order.
    #[test]
    fn the_event_order_ignores_the_hidden_tail() {
        let rm = run();
        let mut b = rm.clone();
        let g = &mut b.run_state.generated_rooms[0].events_shuffled;
        g.reverse();
        b.run_state.acts[0].event_ids_shuffled.reverse();
        let (mut a, mut b) = (rm, b);
        a.run_state.acts[0].events_visited = 0;
        b.run_state.acts[0].events_visited = 0;
        a.redeal_hidden_future(3);
        b.redeal_hidden_future(3);
        assert_eq!(
            a.run_state.generated_rooms[0].events_shuffled,
            b.run_state.generated_rooms[0].events_shuffled
        );
        assert_eq!(
            a.run_state.acts[0].event_ids_shuffled,
            b.run_state.acts[0].event_ids_shuffled
        );
    }
}
