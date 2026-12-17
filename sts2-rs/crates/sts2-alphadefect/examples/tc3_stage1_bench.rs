//! Stage-1 lossless DFS optimizations for the `tc=3` columns: sub-DFS profiler,
//! per-optimization ablation and A/B against the reference solver, all by
//! model-free replay of `experiments/_shared_cache/tc3_80runs_v0115/`.
//! See `experiments/tc3_stage1_bench/REPORT.md`.
#![allow(clippy::all, clippy::pedantic, dead_code, unused_imports)]
#![recursion_limit = "512"]

mod bench {
    // The reference solver, replay harness and leak perturbation: the exact source
    // `tc3_release_bench.bin` was built from. Everything below only adds to it.
    include!("/home/bluearan/sts2/experiments/tc3_release_bench/src/bench.rs");

    use smallvec::SmallVec;
    use std::hash::{BuildHasherDefault, Hasher};
    use sts2_core::cards::Card;
    use sts2_core::{CardUid, TurnEvents};

    // ───────────────────────────── toggles ─────────────────────────────

    const MOVES: u32 = 1; // 1. zero-heap dedup key in moves()
    const POOL: u32 = 2; // 2. depth pool + copy_combat_state
    const DOM: u32 = 4; // 3. leaf after children, abort k=1..3 once dominated
    const PERF_SUB: u32 = 8; // 4a. stop expanding once a perfect line is in the front
    const PERF_LEAF: u32 = 16; // 4b. skip the leaf once a perfect line is in the front
    const LOG: u32 = 32; // 5a. disarm the event log on the canonical root
    const HASH: u32 = 64; // 5b. identity hasher for the u64-keyed memo
    const INPLACE: u32 = 128; // 5c. run the last end-turn of a leaf in the node's own state
    const LCACHE: u32 = 256; // 5d. reuse a node's leaf when pass 1 re-expands it
    const SHORT: u32 = 512; // 5e. the root-level shortcuts of tc3_release_bench

    const NAMES: &[(&str, u32)] = &[
        ("moves", MOVES),
        ("pool", POOL),
        ("dom", DOM),
        ("perfsub", PERF_SUB),
        ("perfleaf", PERF_LEAF),
        ("log", LOG),
        ("hash", HASH),
        ("inplace", INPLACE),
        ("lcache", LCACHE),
        ("short", SHORT),
    ];

    fn parse_flags(s: &str) -> u32 {
        s.split('+')
            .filter(|x| !x.is_empty() && *x != "none")
            .map(|x| NAMES.iter().find(|n| n.0 == x).unwrap_or_else(|| panic!("flag {x}")).1)
            .fold(0, |a, b| a | b)
    }

    // ───────────────────── 1. zero-heap moves() dedup ─────────────────────

    type Moves = SmallVec<[Taken; 16]>;

    /// `moves(st)` with the dedup key held as a `Copy` value: the card with its uid
    /// normalised (what `replay::card_key` Debug-prints) plus the target, or the raw
    /// uid when the arena has no such card (`card_key`'s `?uid` branch).
    fn moves_fast(st: &CombatState) -> Moves {
        #[derive(PartialEq)]
        enum Key {
            Card(Card, Option<u8>),
            Missing(CardUid, Option<u8>),
        }
        let mut out = Moves::new();
        let mut seen: SmallVec<[Key; 12]> = SmallVec::new();
        for a in sts2_core::legal_actions(st) {
            match a {
                Action::PlayCard { hand_index, target } => {
                    let Some(&uid) = st.player.hand.get(usize::from(hand_index)) else {
                        continue;
                    };
                    let key = match sts2_core::card_by_uid(&st.cards, uid) {
                        Some(c) => {
                            let mut c = *c;
                            c.uid = CardUid::new(1).expect("nonzero");
                            Key::Card(c, target)
                        }
                        None => Key::Missing(uid, target),
                    };
                    if seen.contains(&key) {
                        continue;
                    }
                    seen.push(key);
                    out.push(Taken::Play { uid, target });
                }
                Action::ResolveChoice { selection } => match selection.as_slice() {
                    [] => out.push(Taken::Pick(None)),
                    [i] => {
                        let o = st
                            .pending_choice
                            .as_ref()
                            .and_then(|pc| pc.options.get(usize::from(*i)));
                        out.push(match o.and_then(|o| o.card_uid) {
                            Some(u) => Taken::Pick(Some(u)),
                            None => Taken::PickAt(*i),
                        });
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        out
    }

    // ───────────────────── 2. allocation-reusing state copy ─────────────────────

    fn copy_player(dst: &mut sts2_core::PlayerCombatState, src: &sts2_core::PlayerCombatState) {
        // Exhaustive: a new engine field fails to compile here.
        let sts2_core::PlayerCombatState {
            hand,
            draw,
            discard,
            exhaust,
            play,
            pinned_top,
            pinned_bottom,
            deferred_draw_order,
            energy,
            max_energy,
            stars,
            current_hp,
            max_hp,
            block,
            powers,
            character,
            potions,
            potion_slot_indices,
            potion_slots,
            orbs,
            creature_uid,
            pet_uid,
            shivs_played_this_turn,
            skills_played_this_turn,
            card_plays_started_this_turn,
            cards_first_in_series_this_turn,
            request_end_turn_after_play,
            retain_this_turn,
            sly_this_turn,
            sly_this_combat,
            pending_retain_count,
            cards_played_this_turn,
            stars_gained_this_turn,
            powered_hits_this_turn,
            powered_hits_by_target_this_turn,
            powered_hits_at_card_play_start,
            attack_command_suppressed_this_play,
            vigor_latch_card,
            fool,
            generated_cards_this_combat,
        } = src;
        dst.hand.clone_from(hand);
        dst.draw.clone_from(draw);
        dst.discard.clone_from(discard);
        dst.exhaust.clone_from(exhaust);
        dst.play.clone_from(play);
        dst.pinned_top.clone_from(pinned_top);
        dst.pinned_bottom.clone_from(pinned_bottom);
        dst.deferred_draw_order = *deferred_draw_order;
        dst.energy = *energy;
        dst.max_energy = *max_energy;
        dst.stars = *stars;
        dst.current_hp = *current_hp;
        dst.max_hp = *max_hp;
        dst.block = *block;
        dst.powers.clone_from(powers);
        dst.character = *character;
        dst.potions.clone_from(potions);
        dst.potion_slot_indices.clone_from(potion_slot_indices);
        dst.potion_slots = *potion_slots;
        dst.orbs.slots.clone_from(&orbs.slots);
        dst.orbs.capacity = orbs.capacity;
        dst.orbs.sized = orbs.sized;
        dst.creature_uid = *creature_uid;
        dst.pet_uid = *pet_uid;
        dst.shivs_played_this_turn = *shivs_played_this_turn;
        dst.skills_played_this_turn = *skills_played_this_turn;
        dst.card_plays_started_this_turn = *card_plays_started_this_turn;
        dst.cards_first_in_series_this_turn = *cards_first_in_series_this_turn;
        dst.request_end_turn_after_play = *request_end_turn_after_play;
        dst.retain_this_turn.clone_from(retain_this_turn);
        dst.sly_this_turn.clone_from(sly_this_turn);
        dst.sly_this_combat.clone_from(sly_this_combat);
        dst.pending_retain_count = *pending_retain_count;
        dst.cards_played_this_turn = *cards_played_this_turn;
        dst.stars_gained_this_turn = *stars_gained_this_turn;
        dst.powered_hits_this_turn = *powered_hits_this_turn;
        dst.powered_hits_by_target_this_turn.clone_from(powered_hits_by_target_this_turn);
        dst.powered_hits_at_card_play_start = *powered_hits_at_card_play_start;
        dst.attack_command_suppressed_this_play = *attack_command_suppressed_this_play;
        dst.vigor_latch_card = *vigor_latch_card;
        match (dst.fool.as_deref_mut(), fool.as_deref()) {
            (Some(d), Some(s)) => *d = s.clone(),
            _ => dst.fool = fool.clone(),
        }
        dst.generated_cards_this_combat = *generated_cards_this_combat;
    }

    fn copy_turn_events(dst: &mut TurnEvents, src: &TurnEvents) {
        let TurnEvents {
            extra_turns_taken_this_combat,
            taking_extra_turn,
            cards_drawn_by_effect_this_turn,
            extra_card_rewards_this_combat,
            feral_claimed_in_play,
            juggling_card_to_clone,
            after_played_is_auto_play,
            status_cards_drawn_this_turn,
            doom_applied_by_player_this_turn,
            osty_attacks_this_turn,
            fetch_played_this_turn,
            osty_attacks_at_card_play_start,
            osty_attack_command_open,
            player_attack_hit_open,
            black_hole_stars_spent_on_play,
            monologue_armed,
            player_plating_early_tick,
            bone_flute_latched,
            osty_powered_hits_by_target_this_turn,
            cards_exhausted_this_turn,
            cards_exhausted_this_combat,
            hp_lost_this_turn,
            unblocked_damage_received_this_combat,
            painful_stabs_wounds_owed,
            energy_spent_this_turn,
            zero_cost_attacks_played_this_turn,
            card_plays_finished_this_turn,
            card_plays_finished_last_player_turn,
            cards_discarded_this_turn,
            newly_dead_this_turn,
            deferred_enemy_deaths,
            removed_in_damage_scope,
            card_play_faulted,
            flower_grant_pending,
            ended_at_choice_pause,
            deferred_hit_tails,
            bound_cards_afflicted_by_chains_this_turn,
            chains_bound_card_played_this_turn,
            lightning_orbs_channeled_this_combat,
            player_card_plays_this_combat,
            ethereal_cards_played_this_combat,
            exhaust_sweep_ethereal,
            joss_paper_ethereal_count,
            last_attack_skill_played,
            prev_round_last_attack_skill_played,
            block_zero_at_turn_end,
            block_before_late_turn_end,
            after_shuffle_relics_deferred,
            nonblocking_hook_depth,
            when_all_hook,
            card_death_capture,
            parked_hook_choices,
            nightmare_snapshots,
            hand_count_at_side_turn_end,
            unmovable_card_block_plays,
            pen_nib_attack_to_double,
            music_box_card_being_played,
            card_play_log,
            record_card_play_log,
            event_log,
            resolving_auto_play,
            rupture_deferred_strength,
            cardless_player_damage,
            fur_coat_one_hp,
            dread_weak_encounter,
            dread_explosive,
            dread_knowledge_choice_opened,
            monster_performing_move,
        } = src;
        dst.extra_turns_taken_this_combat = *extra_turns_taken_this_combat;
        dst.taking_extra_turn = *taking_extra_turn;
        dst.cards_drawn_by_effect_this_turn = *cards_drawn_by_effect_this_turn;
        dst.extra_card_rewards_this_combat = *extra_card_rewards_this_combat;
        dst.feral_claimed_in_play = *feral_claimed_in_play;
        dst.juggling_card_to_clone = *juggling_card_to_clone;
        dst.after_played_is_auto_play = *after_played_is_auto_play;
        dst.status_cards_drawn_this_turn = *status_cards_drawn_this_turn;
        dst.doom_applied_by_player_this_turn = *doom_applied_by_player_this_turn;
        dst.osty_attacks_this_turn = *osty_attacks_this_turn;
        dst.fetch_played_this_turn.clone_from(fetch_played_this_turn);
        dst.osty_attacks_at_card_play_start = *osty_attacks_at_card_play_start;
        dst.osty_attack_command_open = *osty_attack_command_open;
        dst.player_attack_hit_open = *player_attack_hit_open;
        dst.black_hole_stars_spent_on_play = *black_hole_stars_spent_on_play;
        dst.monologue_armed.clone_from(monologue_armed);
        dst.player_plating_early_tick = *player_plating_early_tick;
        dst.bone_flute_latched = *bone_flute_latched;
        dst.osty_powered_hits_by_target_this_turn
            .clone_from(osty_powered_hits_by_target_this_turn);
        dst.cards_exhausted_this_turn = *cards_exhausted_this_turn;
        dst.cards_exhausted_this_combat = *cards_exhausted_this_combat;
        dst.hp_lost_this_turn = *hp_lost_this_turn;
        dst.unblocked_damage_received_this_combat = *unblocked_damage_received_this_combat;
        dst.painful_stabs_wounds_owed = *painful_stabs_wounds_owed;
        dst.energy_spent_this_turn = *energy_spent_this_turn;
        dst.zero_cost_attacks_played_this_turn = *zero_cost_attacks_played_this_turn;
        dst.card_plays_finished_this_turn = *card_plays_finished_this_turn;
        dst.card_plays_finished_last_player_turn = *card_plays_finished_last_player_turn;
        dst.cards_discarded_this_turn = *cards_discarded_this_turn;
        dst.newly_dead_this_turn.clone_from(newly_dead_this_turn);
        dst.deferred_enemy_deaths.clone_from(deferred_enemy_deaths);
        dst.removed_in_damage_scope = *removed_in_damage_scope;
        dst.card_play_faulted = *card_play_faulted;
        dst.flower_grant_pending = *flower_grant_pending;
        dst.ended_at_choice_pause = *ended_at_choice_pause;
        dst.deferred_hit_tails.clone_from(deferred_hit_tails);
        dst.bound_cards_afflicted_by_chains_this_turn = *bound_cards_afflicted_by_chains_this_turn;
        dst.chains_bound_card_played_this_turn = *chains_bound_card_played_this_turn;
        dst.lightning_orbs_channeled_this_combat = *lightning_orbs_channeled_this_combat;
        dst.player_card_plays_this_combat = *player_card_plays_this_combat;
        dst.ethereal_cards_played_this_combat = *ethereal_cards_played_this_combat;
        dst.exhaust_sweep_ethereal = *exhaust_sweep_ethereal;
        dst.joss_paper_ethereal_count = *joss_paper_ethereal_count;
        dst.last_attack_skill_played = *last_attack_skill_played;
        dst.prev_round_last_attack_skill_played = *prev_round_last_attack_skill_played;
        dst.block_zero_at_turn_end = *block_zero_at_turn_end;
        dst.block_before_late_turn_end = *block_before_late_turn_end;
        dst.after_shuffle_relics_deferred = *after_shuffle_relics_deferred;
        dst.nonblocking_hook_depth = *nonblocking_hook_depth;
        dst.when_all_hook = *when_all_hook;
        dst.card_death_capture.clone_from(card_death_capture);
        dst.parked_hook_choices.clone_from(parked_hook_choices);
        dst.nightmare_snapshots.clone_from(nightmare_snapshots);
        dst.hand_count_at_side_turn_end = *hand_count_at_side_turn_end;
        dst.unmovable_card_block_plays.clone_from(unmovable_card_block_plays);
        dst.pen_nib_attack_to_double = *pen_nib_attack_to_double;
        dst.music_box_card_being_played = *music_box_card_being_played;
        dst.card_play_log.clone_from(card_play_log);
        dst.record_card_play_log = *record_card_play_log;
        // Private rows: no in-place copy. Free of heap work once disarmed (LOG).
        dst.event_log = event_log.clone();
        dst.resolving_auto_play = *resolving_auto_play;
        dst.rupture_deferred_strength.clone_from(rupture_deferred_strength);
        dst.cardless_player_damage = *cardless_player_damage;
        dst.fur_coat_one_hp = *fur_coat_one_hp;
        dst.dread_weak_encounter = *dread_weak_encounter;
        dst.dread_explosive = *dread_explosive;
        dst.dread_knowledge_choice_opened = *dread_knowledge_choice_opened;
        dst.monster_performing_move = *monster_performing_move;
    }

    /// `*dst = src.clone()`, keeping `dst`'s heap buffers where the engine's public
    /// surface allows it.
    fn copy_combat_state(dst: &mut CombatState, src: &CombatState) {
        let CombatState {
            phase,
            round,
            side,
            rng,
            run_rng,
            creatures,
            cards,
            powers,
            relics,
            potions,
            player,
            allies,
            enemy_uids,
            resolving_card,
            pending_choice,
            pending_play,
            pending_turn_setup_resume,
            pending_curse_choice,
            pending_potion_hook_resume,
            pending_enemy_exec_resume,
            enemy_side_capture,
            enemy_side_replay,
            pending_draw_resume,
            pending_snecko_cost_randomize,
            pending_cluster_resume,
            pending_collect_resume,
            pending_play_phase_tail,
            pending_hand_draw_resume,
            pending_relic_hand_draw_resume,
            pending_wlp_retain_resume,
            pending_end_turn_resume,
            pending_autoplay_resume,
            autoplay_inline_resolve,
            vakuu_selector,
            host,
            exec,
            combat_log,
            swipe_stolen,
            deck_link,
            escaped_creatures,
            coop,
            heist_recovered_gold,
            event_combat_timed_out,
            gold,
            is_over,
            player_won,
            ascension,
            game_version,
            game_mode,
            dominion,
            master_deck,
            attacks,
            last_added_card,
            is_elite,
            is_boss,
            act_index,
            total_floor,
            energy_wasted,
            cards_drawn,
            pending_run_gold_loss,
            last_drawn_card,
            enemy_turn_end_last_participant,
            ended_at_enemy_turn_end,
            obs_shadow,
        } = src;
        dst.phase = *phase;
        dst.round = *round;
        dst.side = *side;
        dst.rng.clone_from(rng);
        dst.run_rng.clone_from(run_rng);
        if dst.creatures.len() == creatures.len() {
            for (d, s) in dst.creatures.iter_mut().zip(creatures) {
                let sts2_core::Creature {
                    id,
                    current_hp,
                    max_hp,
                    block,
                    powers,
                    species,
                    monster_id,
                    intent,
                    intent_history,
                    ai,
                } = s;
                d.id = *id;
                d.current_hp = *current_hp;
                d.max_hp = *max_hp;
                d.block = *block;
                d.powers.clone_from(powers);
                d.species = *species;
                d.monster_id = *monster_id;
                d.intent.clone_from(intent);
                d.intent_history.clone_from(intent_history);
                d.ai.clone_from(ai);
            }
        } else {
            dst.creatures.clone_from(creatures);
        }
        // Private `Vec`. Same ids and tags in the same order means the store's private
        // gate bits and late-effect memo still hold, so only the rows are copied.
        if dst.cards.len() == cards.len()
            && dst
                .cards
                .iter()
                .zip(cards.iter())
                .all(|(a, b)| a.card_id == b.card_id && a.tags == b.tags)
        {
            dst.cards.copy_from_slice(cards.as_slice());
        } else {
            dst.cards = cards.clone();
        }
        // Private `Vec` + private id index. Same (id, kind) rows: overwrite through
        // `get_mut_by_id`; otherwise clone.
        if dst.powers.as_slice().len() == powers.as_slice().len()
            && dst
                .powers
                .as_slice()
                .iter()
                .zip(powers.as_slice())
                .all(|(a, b)| a.id == b.id && a.kind == b.kind)
        {
            for p in powers.as_slice() {
                *dst.powers.get_mut_by_id(p.id).expect("same ids") = *p;
            }
        } else {
            dst.powers = powers.clone();
        }
        // Private `Vec`, derived views rebuild per push: reuse only when kinds match.
        if dst.relics.len() == relics.len()
            && dst
                .relics
                .iter()
                .zip(relics.iter())
                .all(|(a, b)| a.kind == b.kind && a.is_melted == b.is_melted)
        {
            dst.relics.clone_from_slice(relics.as_slice());
        } else {
            dst.relics = relics.clone();
        }
        dst.potions.clone_from(potions);
        copy_player(&mut dst.player, player);
        dst.allies.clone_from(allies);
        dst.enemy_uids.clone_from(enemy_uids);
        dst.resolving_card = *resolving_card;
        dst.pending_choice.clone_from(pending_choice);
        dst.pending_play.clone_from(pending_play);
        dst.pending_turn_setup_resume = *pending_turn_setup_resume;
        dst.pending_curse_choice = *pending_curse_choice;
        dst.pending_potion_hook_resume = *pending_potion_hook_resume;
        dst.pending_enemy_exec_resume.clone_from(pending_enemy_exec_resume);
        dst.enemy_side_capture.clone_from(enemy_side_capture);
        dst.enemy_side_replay.clone_from(enemy_side_replay);
        dst.pending_draw_resume = *pending_draw_resume;
        dst.pending_snecko_cost_randomize = *pending_snecko_cost_randomize;
        dst.pending_cluster_resume.clone_from(pending_cluster_resume);
        dst.pending_collect_resume.clone_from(pending_collect_resume);
        dst.pending_play_phase_tail = *pending_play_phase_tail;
        dst.pending_hand_draw_resume = *pending_hand_draw_resume;
        dst.pending_relic_hand_draw_resume = *pending_relic_hand_draw_resume;
        dst.pending_wlp_retain_resume = *pending_wlp_retain_resume;
        dst.pending_end_turn_resume = *pending_end_turn_resume;
        dst.pending_autoplay_resume.clone_from(pending_autoplay_resume);
        dst.autoplay_inline_resolve = *autoplay_inline_resolve;
        dst.vakuu_selector = *vakuu_selector;
        dst.host = *host;
        dst.exec.clone_from(exec);
        copy_turn_events(&mut dst.combat_log, combat_log);
        dst.swipe_stolen.clone_from(swipe_stolen);
        dst.deck_link = *deck_link;
        dst.escaped_creatures = *escaped_creatures;
        dst.coop.clone_from(coop);
        dst.heist_recovered_gold = *heist_recovered_gold;
        dst.event_combat_timed_out = *event_combat_timed_out;
        dst.gold = *gold;
        dst.is_over = *is_over;
        dst.player_won = *player_won;
        dst.ascension = *ascension;
        dst.game_version = *game_version;
        dst.game_mode = *game_mode;
        dst.dominion = *dominion;
        dst.master_deck.clone_from(master_deck);
        dst.attacks = *attacks;
        dst.last_added_card = *last_added_card;
        dst.is_elite = *is_elite;
        dst.is_boss = *is_boss;
        dst.act_index = *act_index;
        dst.total_floor = *total_floor;
        dst.energy_wasted = *energy_wasted;
        dst.cards_drawn = *cards_drawn;
        dst.pending_run_gold_loss = *pending_run_gold_loss;
        dst.last_drawn_card = *last_drawn_card;
        dst.enemy_turn_end_last_participant = *enemy_turn_end_last_participant;
        dst.ended_at_enemy_turn_end = *ended_at_enemy_turn_end;
        dst.obs_shadow = *obs_shadow;
    }

    // ───────────────────── 5b. identity hasher ─────────────────────

    #[derive(Default)]
    struct IdHasher(u64);

    impl Hasher for IdHasher {
        fn finish(&self) -> u64 {
            self.0
        }
        fn write(&mut self, _: &[u8]) {
            unreachable!("u64 keys only")
        }
        fn write_u64(&mut self, x: u64) {
            self.0 = x;
        }
    }

    enum Memo1 {
        Std(HashMap<u64, Entry1>),
        Id(HashMap<u64, Entry1, BuildHasherDefault<IdHasher>>),
    }

    impl Memo1 {
        fn get(&self, k: &u64) -> Option<&Entry1> {
            match self {
                Memo1::Std(m) => m.get(k),
                Memo1::Id(m) => m.get(k),
            }
        }
        fn insert(&mut self, k: u64, e: Entry1) {
            match self {
                Memo1::Std(m) => {
                    m.insert(k, e);
                }
                Memo1::Id(m) => {
                    m.insert(k, e);
                }
            }
        }
    }

    // ───────────────────── the Stage-1 search ─────────────────────

    /// What the memo remembers of a node's own end-of-turn point.
    #[derive(Clone, Copy)]
    enum LeafSlot {
        None,
        /// The worst case over every roll.
        Full(Pt),
        /// The worst case over the rolls run before a frontier point dominated it:
        /// an upper bound of the real leaf.
        Bound(Pt),
    }

    struct Entry1 {
        front: Rc<Vec<Pt>>,
        complete: bool,
        pass: u8,
        leaf: LeafSlot,
    }

    /// States kept alive across nodes and decisions so their buffers are reused.
    #[derive(Default)]
    struct Pool {
        free: Vec<Box<CombatState>>,
    }

    impl Pool {
        fn take(&mut self, src: &CombatState) -> Box<CombatState> {
            match self.free.pop() {
                Some(mut b) => {
                    copy_combat_state(&mut b, src);
                    b
                }
                None => Box::new(src.clone()),
            }
        }
        fn give(&mut self, b: Box<CombatState>) {
            self.free.push(b);
        }
    }

    struct S1<'p> {
        on: u32,
        cx: Ctx0,
        memo: Memo1,
        nodes: usize,
        limit: usize,
        pass: u8,
        pool: &'p mut Pool,
    }

    /// Won with everything dead and no HP lost. Nothing a leaf can return beats it
    /// except a line that ends the turn with more HP than it started (a heal).
    fn perfect(cx: &Ctx0, q: &Pt) -> bool {
        q.won && !q.dead && q.loss <= 0 && q.kills >= cx.alive0 && q.dmg >= cx.enemy0
    }

    impl S1<'_> {
        #[inline]
        fn is(&self, f: u32) -> bool {
            self.on & f != 0
        }

        fn end_of(&mut self, st: &CombatState, seed: Option<u64>) -> (Pt, bool) {
            let run = |cx: &Ctx0, s: &mut CombatState| {
                if let Some(seed) = seed {
                    reseed_all(s, seed);
                }
                run_end_turn(s);
                let p = leaf_once(cx, s);
                let (a, b) = (streams(st), streams(s));
                let moved = [S_LEGACY, S_TARGETS, S_ORBS]
                    .iter()
                    .any(|&i| a[i].counter() != b[i].counter());
                (p, moved)
            };
            if self.is(POOL) {
                let mut b = self.pool.take(st);
                let r = run(&self.cx, &mut b);
                self.pool.give(b);
                r
            } else {
                let mut s = st.clone();
                run(&self.cx, &mut s)
            }
        }

        /// `leaf(cx, st)`. May leave `st` advanced past its end of turn (INPLACE), so
        /// it must be the last use of `st`. With DOM, stops rolling as soon as a point
        /// of `f` dominates the running worst case (the final one is no better).
        fn leaf(&mut self, st: &mut CombatState, f: &[Pt], cached: LeafSlot) -> LeafSlot {
            if self.is(LCACHE) {
                match cached {
                    LeafSlot::Full(p) => return cached_full(p),
                    LeafSlot::Bound(p) if f.iter().any(|q| ge(q, &p)) => return cached,
                    _ => {}
                }
            }
            if self.is(PERF_LEAF) && f.iter().any(|q| perfect(&self.cx, q)) {
                return LeafSlot::None;
            }
            let multi = alive_enemies(st) > 1;
            if self.is(INPLACE) && !multi {
                run_end_turn(st);
                return LeafSlot::Full(leaf_once(&self.cx, st));
            }
            let (mut p, moved) = self.end_of(st, None);
            if !(multi && moved) {
                return LeafSlot::Full(p);
            }
            for k in 1..4u64 {
                if self.is(DOM) && f.iter().any(|q| ge(q, &p)) {
                    return LeafSlot::Bound(p);
                }
                let q = if self.is(INPLACE) && k == 3 {
                    reseed_all(st, PUBLIC_SEED ^ k);
                    run_end_turn(st);
                    leaf_once(&self.cx, st)
                } else {
                    self.end_of(st, Some(PUBLIC_SEED ^ k)).0
                };
                p = Pt {
                    dead: p.dead || q.dead,
                    won: p.won && q.won,
                    loss: p.loss.max(q.loss),
                    kills: p.kills.min(q.kills),
                    dmg: p.dmg.min(q.dmg),
                };
            }
            LeafSlot::Full(p)
        }

        fn front(&mut self, st: &mut CombatState, depth: usize) -> (Rc<Vec<Pt>>, bool) {
            let key = sts2_core::state_hash(st);
            let mut cached = LeafSlot::None;
            if let Some(e) = self.memo.get(&key) {
                if e.complete || e.pass == self.pass || self.nodes >= self.limit {
                    return (e.front.clone(), e.complete);
                }
                cached = e.leaf;
            }
            self.nodes += 1;
            let mut f = Vec::new();
            let mut complete = true;
            let has_leaf = st.pending_choice.is_none() || st.is_over;
            // The leaf goes after the children when it wants their frontier or wants
            // to consume `st`. The frontier is a set of maximal points, so insertion
            // order does not change it.
            let late = self.on & (DOM | INPLACE | PERF_LEAF) != 0;
            let mut slot = LeafSlot::None;
            if has_leaf && !late {
                slot = self.leaf(st, &f, cached);
                if let LeafSlot::Full(p) | LeafSlot::Bound(p) = slot {
                    insert(&mut f, p);
                }
            }
            if !st.is_over {
                if depth == 0 {
                    complete = false;
                } else {
                    let list: Moves = if self.is(MOVES) {
                        moves_fast(st)
                    } else {
                        moves(st).into_iter().collect()
                    };
                    for t in list {
                        if self.nodes >= self.limit {
                            complete = false;
                            break;
                        }
                        if self.is(PERF_SUB) && f.iter().any(|q| perfect(&self.cx, q)) {
                            break;
                        }
                        let child = if self.is(POOL) {
                            let mut c = self.pool.take(st);
                            let r = if replay::exec(&mut c, t).is_err() || !public_step(st, &c) {
                                None
                            } else {
                                Some(self.front(&mut c, depth - 1))
                            };
                            self.pool.give(c);
                            r
                        } else {
                            let mut c = st.clone();
                            if replay::exec(&mut c, t).is_err() || !public_step(st, &c) {
                                None
                            } else {
                                Some(self.front(&mut c, depth - 1))
                            }
                        };
                        let Some((cf, cc)) = child else { continue };
                        complete &= cc;
                        for p in cf.iter() {
                            insert(&mut f, *p);
                        }
                    }
                }
            }
            if has_leaf && late {
                slot = self.leaf(st, &f, cached);
                if let LeafSlot::Full(p) | LeafSlot::Bound(p) = slot {
                    insert(&mut f, p);
                }
            }
            let f = Rc::new(f);
            self.memo.insert(key, Entry1 { front: f.clone(), complete, pass: self.pass, leaf: slot });
            (f, complete)
        }
    }

    fn cached_full(p: Pt) -> LeafSlot {
        LeafSlot::Full(p)
    }

    /// `solve(real, cands, cap, false, true)` with the Stage-1 toggles `on`.
    fn solve_s1(real: &CombatState, cands: &[Cand], cap: usize, on: u32, pool: &mut Pool) -> Solved {
        let short = on & SHORT != 0;
        let n = cands.len();
        let mut cols = vec![Cols::default(); n];
        if short && !cands.iter().any(|c| matches!(c, Cand::Play(_))) {
            return Solved {
                cols,
                nodes: 0,
                complete: true,
                best: None,
                best_dmg_line_loss: 0,
                n_masked: 0,
            };
        }
        let mut root = canonical(real);
        if on & LOG != 0 {
            root.combat_log.event_log.disarm_for_search();
        }
        let cx = Ctx0 {
            hp0: root.player.current_hp,
            enemy0: enemy_hp_sum(&root),
            alive0: alive_count(&root),
        };
        let mut kids: Vec<Option<CombatState>> = vec![None; n];
        let mut roots = 0usize;
        if short {
            let carries = root.player_power_amount(PowerKind::Barricade) > 0
                || root.player_power_amount(PowerKind::Blur) > 0
                || root.relics.owns(RelicKind::SturdyClamp);
            let mut hp_now: Option<i32> = None;
            let mut saved_by_gain: SmallVec<[(i32, i32); 8]> = SmallVec::new();
            for (i, c) in cands.iter().enumerate() {
                match *c {
                    Cand::End => roots += 1,
                    Cand::Play(t) => {
                        let mut k = root.clone();
                        let ok = replay::exec(&mut k, t).is_ok();
                        let public = ok && public_step(&root, &k);
                        if ok && !carries {
                            let gain = if public {
                                Some(k.player.block - root.player.block)
                            } else {
                                stripped(&root, t).map(|a| a.player.block - root.player.block)
                            };
                            if let Some(gain) = gain.filter(|g| *g > 0) {
                                let saved = match saved_by_gain.iter().find(|x| x.0 == gain) {
                                    Some(x) => x.1,
                                    None => {
                                        let now = *hp_now.get_or_insert_with(|| {
                                            let mut e = root.clone();
                                            run_end_turn(&mut e);
                                            e.player.current_hp.max(0)
                                        });
                                        let mut with = root.clone();
                                        with.player.block += gain;
                                        run_end_turn(&mut with);
                                        let v = with.player.current_hp.max(0) - now;
                                        saved_by_gain.push((gain, v));
                                        v
                                    }
                                };
                                cols[i].waste = (gain - saved).clamp(0, gain);
                            }
                        }
                        if public {
                            kids[i] = Some(k);
                            roots += 1;
                        }
                    }
                    Cand::Potion | Cand::Other => {}
                }
            }
            if roots < 2 {
                return Solved {
                    cols,
                    nodes: 0,
                    complete: true,
                    best: None,
                    best_dmg_line_loss: 0,
                    n_masked: 0,
                };
            }
        } else {
            let mut ended = root.clone();
            run_end_turn(&mut ended);
            let hp_now = ended.player.current_hp.max(0);
            for (i, c) in cands.iter().enumerate() {
                if let Cand::Play(t) = *c {
                    let mut k = root.clone();
                    if replay::exec(&mut k, t).is_ok() && public_step(&root, &k) {
                        kids[i] = Some(k);
                    }
                    cols[i].waste = overblock(&root, t, hp_now);
                }
            }
        }
        let mut s = S1 {
            on,
            cx,
            memo: if on & HASH != 0 { Memo1::Id(HashMap::default()) } else { Memo1::Std(HashMap::new()) },
            nodes: 0,
            limit: 0,
            pass: 0,
            pool,
        };
        let mut fronts: Vec<Option<(Rc<Vec<Pt>>, bool)>> = vec![None; n];
        for (i, c) in cands.iter().enumerate() {
            if matches!(c, Cand::End) {
                fronts[i] = Some((Rc::new(vec![leaf(&s.cx, &root)]), true));
            }
        }
        for pass in 0..2u8 {
            s.pass = pass;
            let todo: SmallVec<[usize; 16]> = (0..n)
                .filter(|&i| kids[i].is_some() && !fronts[i].as_ref().is_some_and(|f| f.1))
                .collect();
            for (j, &i) in todo.iter().enumerate() {
                let left = cap.saturating_sub(s.nodes);
                if pass == 1 && left == 0 {
                    break;
                }
                s.limit = s.nodes + (left / (todo.len() - j)).max(1);
                let k = kids[i].as_ref().expect("a child");
                // `front` may consume its state, and a root child is used by both passes.
                let (f, done) = if on & POOL != 0 {
                    let mut w = s.pool.take(k);
                    let r = s.front(&mut w, 12);
                    s.pool.give(w);
                    r
                } else if on & INPLACE != 0 {
                    let mut w = k.clone();
                    s.front(&mut w, 12)
                } else {
                    let k = kids[i].as_mut().expect("a child");
                    s.front(k, 12)
                };
                fronts[i] = match fronts[i].take() {
                    Some((old, _)) => {
                        let mut m = (*old).clone();
                        for p in f.iter() {
                            insert(&mut m, *p);
                        }
                        Some((Rc::new(m), done))
                    }
                    None => Some((f, done)),
                };
            }
        }
        let nodes = s.nodes;
        assemble(fronts, cols, nodes)
    }

    // ───────────────────── sub-DFS profiler ─────────────────────

    #[inline(always)]
    fn tsc() -> u64 {
        unsafe { core::arch::x86_64::_rdtsc() }
    }

    const B_CLONE: usize = 0;
    const B_DROP: usize = 1;
    const B_EXEC: usize = 2;
    const B_PUBLIC: usize = 3;
    const B_L0_CLONE: usize = 4;
    const B_L0_END: usize = 5;
    const B_LK_CLONE: usize = 6;
    const B_LK_END: usize = 7;
    const B_LEGAL: usize = 8;
    const B_DEDUP: usize = 9;
    const B_HASH: usize = 10;
    const B_MEMO: usize = 11;
    const N_B: usize = 12;
    const B_NAMES: [&str; N_B] = [
        "front: st.clone()",
        "front: drop child state",
        "replay::exec",
        "public_step",
        "leaf k=0: clone + drop",
        "leaf k=0: run_end_turn",
        "leaf k=1..3: clone + reseed + drop",
        "leaf k=1..3: run_end_turn",
        "moves: legal_actions",
        "moves: card_key + format! dedup",
        "state_hash",
        "HashMap lookup + insert",
    ];

    #[derive(Default)]
    struct Prof {
        /// Stage-1 toggles the instrumented search applies (LOG, MOVES, DOM, INPLACE).
        on: u32,
        t: [u64; N_B],
        nodes: u64,
        calls: u64,
        children: u64,
        leaves: u64,
        random_leaves: u64,
        dfs_cycles: u64,
        dfs_ns: u64,
        solve_ns: u64,
        phase: [u64; 32],
        log_rows: u64,
        decisions: u64,
        /// Cycles of measurement-only work, taken out of the DFS total.
        extra_cycles: u64,
    }

    macro_rules! timed {
        ($p:expr, $b:expr, $e:expr) => {{
            let t0 = tsc();
            let r = $e;
            $p.t[$b] += tsc() - t0;
            r
        }};
    }

    fn run_end_turn_prof(p: &mut Prof, s: &mut CombatState) {
        if s.is_over {
            return;
        }
        for phase in 0..sts2_core::combat_loop::END_TURN_PHASE_COUNT - 1 {
            let t0 = tsc();
            let r = sts2_core::combat_loop::end_turn_phase(s, phase);
            p.phase[phase as usize] += tsc() - t0;
            match r {
                sts2_core::StepResult::Advanced => {}
                _ => break,
            }
            if s.is_over {
                break;
            }
        }
    }

    fn leaf_prof(p: &mut Prof, cx: &Ctx0, st: &mut CombatState, f: &[Pt]) -> Pt {
        p.leaves += 1;
        let multi = alive_enemies(st) > 1;
        let inplace = p.on & INPLACE != 0;
        if inplace && !multi {
            let t0 = tsc();
            run_end_turn_prof(p, st);
            p.t[B_L0_END] += tsc() - t0;
            return leaf_once(cx, st);
        }
        let mut s = timed!(p, B_L0_CLONE, st.clone());
        let t0 = tsc();
        run_end_turn_prof(p, &mut s);
        p.t[B_L0_END] += tsc() - t0;
        let mut pt = leaf_once(cx, &s);
        let moved = {
            let (a, b) = (streams(st), streams(&s));
            [S_LEGACY, S_TARGETS, S_ORBS].iter().any(|&i| a[i].counter() != b[i].counter())
        };
        timed!(p, B_L0_CLONE, drop(s));
        if multi && moved {
            p.random_leaves += 1;
            for k in 1..4u64 {
                if p.on & DOM != 0 && f.iter().any(|q| ge(q, &pt)) {
                    break;
                }
                let q = if inplace && k == 3 {
                    timed!(p, B_LK_CLONE, reseed_all(st, PUBLIC_SEED ^ k));
                    let t0 = tsc();
                    run_end_turn_prof(p, st);
                    p.t[B_LK_END] += tsc() - t0;
                    leaf_once(cx, st)
                } else {
                    let mut t = timed!(p, B_LK_CLONE, {
                        let mut t = st.clone();
                        reseed_all(&mut t, PUBLIC_SEED ^ k);
                        t
                    });
                    let t0 = tsc();
                    run_end_turn_prof(p, &mut t);
                    p.t[B_LK_END] += tsc() - t0;
                    let q = leaf_once(cx, &t);
                    timed!(p, B_LK_CLONE, drop(t));
                    q
                };
                pt = Pt {
                    dead: pt.dead || q.dead,
                    won: pt.won && q.won,
                    loss: pt.loss.max(q.loss),
                    kills: pt.kills.min(q.kills),
                    dmg: pt.dmg.min(q.dmg),
                };
            }
        }
        pt
    }

    fn moves_prof(p: &mut Prof, st: &CombatState) -> Vec<Taken> {
        if p.on & MOVES != 0 {
            // legal_actions is timed on its own and subtracted from the fused call.
            let t0 = tsc();
            std::hint::black_box(sts2_core::legal_actions(st));
            let legal = tsc() - t0;
            let t1 = tsc();
            let out = moves_fast(st);
            let all = tsc() - t1;
            p.t[B_LEGAL] += legal;
            p.t[B_DEDUP] += all.saturating_sub(legal);
            p.extra_cycles += legal;
            return out.into_vec();
        }
        let acts = timed!(p, B_LEGAL, sts2_core::legal_actions(st));
        let t0 = tsc();
        let mut out = Vec::new();
        let mut seen: Vec<String> = Vec::new();
        for a in acts {
            match a {
                Action::PlayCard { hand_index, target } => {
                    let Some(&uid) = st.player.hand.get(usize::from(hand_index)) else {
                        continue;
                    };
                    let key = format!("{}|{target:?}", replay::card_key(st, uid));
                    if seen.contains(&key) {
                        continue;
                    }
                    seen.push(key);
                    out.push(Taken::Play { uid, target });
                }
                Action::ResolveChoice { selection } => match selection.as_slice() {
                    [] => out.push(Taken::Pick(None)),
                    [i] => {
                        let o = st
                            .pending_choice
                            .as_ref()
                            .and_then(|pc| pc.options.get(usize::from(*i)));
                        out.push(match o.and_then(|o| o.card_uid) {
                            Some(u) => Taken::Pick(Some(u)),
                            None => Taken::PickAt(*i),
                        });
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        drop(seen);
        p.t[B_DEDUP] += tsc() - t0;
        out
    }

    fn front_prof(p: &mut Prof, s: &mut Search, st: &mut CombatState, depth: usize) -> (Rc<Vec<Pt>>, bool) {
        p.calls += 1;
        let key = timed!(p, B_HASH, sts2_core::state_hash(st));
        let hit = timed!(p, B_MEMO, {
            match s.memo.get(&key) {
                Some(e) if e.complete || e.pass == s.pass || s.nodes >= s.limit => {
                    Some((e.front.clone(), e.complete))
                }
                _ => None,
            }
        });
        if let Some(h) = hit {
            return h;
        }
        s.nodes += 1;
        let mut f = Vec::new();
        let mut complete = true;
        let has_leaf = st.pending_choice.is_none() || st.is_over;
        let late = p.on & (DOM | INPLACE) != 0;
        if has_leaf && !late {
            let pt = leaf_prof(p, &s.cx, st, &f);
            insert(&mut f, pt);
        }
        if !st.is_over {
            if depth == 0 {
                complete = false;
            } else {
                for t in moves_prof(p, st) {
                    if s.nodes >= s.limit {
                        complete = false;
                        break;
                    }
                    p.children += 1;
                    let mut c = timed!(p, B_CLONE, st.clone());
                    let err = timed!(p, B_EXEC, replay::exec(&mut c, t).is_err());
                    if err || !timed!(p, B_PUBLIC, public_step(st, &c)) {
                        timed!(p, B_DROP, drop(c));
                        continue;
                    }
                    let (cf, cc) = front_prof(p, s, &mut c, depth - 1);
                    timed!(p, B_DROP, drop(c));
                    complete &= cc;
                    for pt in cf.iter() {
                        insert(&mut f, *pt);
                    }
                }
            }
        }
        if has_leaf && late {
            let pt = leaf_prof(p, &s.cx, st, &f);
            insert(&mut f, pt);
        }
        let f = Rc::new(f);
        timed!(p, B_MEMO, {
            s.memo.insert(key, Entry { front: f.clone(), complete, pass: s.pass });
        });
        (f, complete)
    }

    fn solve_subprof(p: &mut Prof, real: &CombatState, cands: &[Cand], cap: usize) -> Solved {
        let all = Instant::now();
        let mut root = canonical(real);
        if p.on & LOG != 0 {
            root.combat_log.event_log.disarm_for_search();
        }
        let cx = Ctx0 {
            hp0: root.player.current_hp,
            enemy0: enemy_hp_sum(&root),
            alive0: alive_count(&root),
        };
        let mut ended = root.clone();
        run_end_turn(&mut ended);
        let hp_now = ended.player.current_hp.max(0);
        let mut s = Search { cx, memo: HashMap::new(), nodes: 0, limit: 0, pass: 0 };
        let n = cands.len();
        let mut fronts: Vec<Option<(Rc<Vec<Pt>>, bool)>> = vec![None; n];
        let mut kids: Vec<Option<CombatState>> = vec![None; n];
        let mut cols = vec![Cols::default(); n];
        for (i, c) in cands.iter().enumerate() {
            match *c {
                Cand::End => fronts[i] = Some((Rc::new(vec![leaf(&s.cx, &root)]), true)),
                Cand::Play(t) => {
                    let mut k = root.clone();
                    if replay::exec(&mut k, t).is_ok() && public_step(&root, &k) {
                        kids[i] = Some(k);
                    }
                    cols[i].waste = overblock(&root, t, hp_now);
                }
                _ => {}
            }
        }
        let (t0, c0) = (Instant::now(), tsc());
        for pass in 0..2u8 {
            s.pass = pass;
            let todo: Vec<usize> = (0..n)
                .filter(|&i| kids[i].is_some() && !fronts[i].as_ref().is_some_and(|f| f.1))
                .collect();
            for (j, &i) in todo.iter().enumerate() {
                let left = cap.saturating_sub(s.nodes);
                if pass == 1 && left == 0 {
                    break;
                }
                s.limit = s.nodes + (left / (todo.len() - j)).max(1);
                let mut k = kids[i].as_ref().expect("a child").clone();
                let (f, done) = front_prof(p, &mut s, &mut k, 12);
                fronts[i] = match fronts[i].take() {
                    Some((old, _)) => {
                        let mut m = (*old).clone();
                        for pt in f.iter() {
                            insert(&mut m, *pt);
                        }
                        Some((Rc::new(m), done))
                    }
                    None => Some((f, done)),
                };
            }
        }
        p.dfs_cycles += tsc() - c0;
        p.dfs_ns += t0.elapsed().as_nanos() as u64;
        p.nodes += s.nodes as u64;
        p.decisions += 1;
        p.log_rows += real.combat_log.event_log.rows().len() as u64;
        let out = assemble(fronts, cols, s.nodes);
        p.solve_ns += all.elapsed().as_nanos() as u64;
        out
    }

    // ───────────────────── replay selection ─────────────────────

    /// `--files 0,4,8` picks recording files (sorted), `--per-file N` their first N runs
    /// (the observation state carries over inside a file, so only prefixes replay).
    fn chunks_of(o: &Opt) -> Vec<Vec<Value>> {
        let all = load_chunks(o.get("recs"), 999);
        let per: usize = o.or("per-file", "999").parse().unwrap();
        let files = o.or("files", "all");
        let pick: Vec<usize> = if files == "all" {
            (0..all.len()).collect()
        } else {
            files.split(',').map(|x| x.parse().unwrap()).collect()
        };
        pick.into_iter()
            .map(|i| all[i].iter().filter(|v| (v["idx"].as_u64().unwrap() as usize) % 5 < per).cloned().collect())
            .collect()
    }

    fn for_each_decision(o: &Opt, mut f: impl FnMut(&Value, &StepInfo, &CombatState, &[Cand], bool)) -> usize {
        let mut runs = 0;
        for chunk in chunks_of(o) {
            let mut carry = ObsState::default();
            carry.set_format(chunk[0]["obs_format"].as_u64().unwrap() as _);
            carry.set_tactical(2);
            for rec in &chunk {
                runs += 1;
                replay_run(rec, &mut carry, |host, rm, info, _, over| {
                    let st = rm.combat.as_ref().expect("fight");
                    let cands = cands_of(host, rm);
                    f(rec, info, st, &cands, over.is_some());
                }, |_, _| {});
                eprintln!("{} {} {} done", rec["tag"], rec["mode"], rec["idx"]);
            }
        }
        runs
    }

    fn caps_of(o: &Opt) -> Vec<usize> {
        o.or("caps", "256,1024").split(',').map(|x| x.parse().unwrap()).collect()
    }

    fn prof_mode(o: &Opt) {
        let caps = caps_of(o);
        let on = parse_flags(&o.or("flags", "none"));
        let mut ps: Vec<Prof> = caps.iter().map(|_| Prof { on, ..Prof::default() }).collect();
        let mut bad = 0usize;
        let mut plain_ns = vec![0u64; caps.len()];
        let wall = Instant::now();
        let runs = for_each_decision(o, |_, _, st, cands, _| {
            for (ci, &cap) in caps.iter().enumerate() {
                let t = Instant::now();
                let want = solve(st, cands, cap, false, true);
                plain_ns[ci] += t.elapsed().as_nanos() as u64;
                let got = solve_subprof(&mut ps[ci], st, cands, cap);
                if want.nodes != got.nodes || c3(&want) != c3(&got) {
                    bad += 1;
                }
            }
        });
        println!("runs {runs}, decisions {}, instrumented-vs-reference mismatches {bad}, wall {:.0}s", ps[0].decisions, wall.elapsed().as_secs_f64());
        for (ci, p) in ps.iter().enumerate() {
            let d = p.decisions as f64;
            let ns_per_cycle = p.dfs_ns as f64 / p.dfs_cycles as f64;
            let dfs_us = (p.dfs_ns as f64 - p.extra_cycles as f64 * ns_per_cycle) / d / 1e3;
            println!(
                "\n## cap {}: solve {:.0} us/decision (uninstrumented {:.0}), DFS {:.0} us = {:.1}% of solve",
                caps[ci], p.solve_ns as f64 / d / 1e3, plain_ns[ci] as f64 / d / 1e3, dfs_us,
                100.0 * p.dfs_ns as f64 / p.solve_ns as f64
            );
            println!(
                "per decision: {:.1} nodes, {:.1} front calls, {:.1} child clones, {:.1} leaves ({:.1}% random); event-log rows at root {:.0}",
                p.nodes as f64 / d, p.calls as f64 / d, p.children as f64 / d, p.leaves as f64 / d,
                100.0 * p.random_leaves as f64 / p.leaves.max(1) as f64, p.log_rows as f64 / d
            );
            println!("| bucket | us/decision | % of DFS |\n| --- | ---: | ---: |");
            let mut sum = 0.0;
            for b in 0..N_B {
                let us = p.t[b] as f64 * ns_per_cycle / d / 1e3;
                sum += us;
                println!("| {} | {:.1} | {:.1}% |", B_NAMES[b], us, 100.0 * us / dfs_us);
            }
            println!("| other (recursion, frontier insert, Rc, timers) | {:.1} | {:.1}% |", dfs_us - sum, 100.0 * (dfs_us - sum) / dfs_us);
            let end: u64 = p.phase.iter().sum();
            print!("run_end_turn by end_turn_phase index:");
            for (i, c) in p.phase.iter().enumerate() {
                if *c > 0 {
                    print!(" {i}: {:.1}%", 100.0 * *c as f64 / end as f64);
                }
            }
            println!();
        }
    }

    // ───────────────────── ablation / A/B ─────────────────────

    #[derive(Default)]
    struct Arm {
        ns: u64,
        bad3: [usize; 3],
        bad_dec: usize,
        bad_full: usize,
        bad_nodes: usize,
    }

    /// Every decision is solved by the reference and by each `--variants` entry
    /// (`;`-separated, each a `+`-joined flag list), in an order that rotates per decision.
    fn ab_mode(o: &Opt) {
        let caps = caps_of(o);
        let spec = o.get("variants").to_string();
        let names: Vec<String> = spec.split(';').map(str::to_string).collect();
        let flags: Vec<u32> = names.iter().map(|s| parse_flags(s)).collect();
        let arms = flags.len() + 1;
        let mut pools: Vec<Pool> = (0..arms).map(|_| Pool::default()).collect();
        let mut acc: Vec<Vec<Arm>> = caps.iter().map(|_| (0..arms).map(|_| Arm::default()).collect()).collect();
        let out_path = o.or("out", "/dev/null");
        let mut out = std::io::BufWriter::new(std::fs::File::create(&out_path).expect("output file"));
        let (mut n, mut overrides, mut values) = (0usize, 0usize, 0usize);
        let mut moves_bad = 0usize;
        let wall = Instant::now();
        let runs = for_each_decision(o, |rec, info, st, cands, over| {
            if moves(st).as_slice() != moves_fast(st).as_slice() {
                moves_bad += 1;
            }
            let mut per = Map::new();
            for j in 0..caps.len() {
                let ci = (j + n) % caps.len();
                let cap = caps[ci];
                let mut got: Vec<Option<(Solved, u64)>> = (0..arms).map(|_| None).collect();
                for h in 0..arms {
                    let a = (h + n / caps.len()) % arms;
                    let t = Instant::now();
                    let s = if a == 0 {
                        solve(st, cands, cap, false, true)
                    } else {
                        solve_s1(st, cands, cap, flags[a - 1], &mut pools[a])
                    };
                    got[a] = Some((s, t.elapsed().as_nanos() as u64));
                }
                let got: Vec<(Solved, u64)> = got.into_iter().map(Option::unwrap).collect();
                let want = c3(&got[0].0);
                values += want.len() * 3;
                for (a, (s, ns)) in got.iter().enumerate() {
                    let arm = &mut acc[ci][a];
                    arm.ns += ns;
                    let have = c3(s);
                    let mut any = have.len() != want.len();
                    for (x, y) in want.iter().zip(&have) {
                        for k in 0..3 {
                            if x[k] != y[k] {
                                arm.bad3[k] += 1;
                                any = true;
                            }
                        }
                    }
                    if any {
                        arm.bad_dec += 1;
                        if arm.bad_dec <= 5 {
                            eprintln!("MISMATCH [{}] cap {cap} {} step {}: {want:?} vs {have:?}", names[a - 1], rec["seed"], info.step);
                        }
                    }
                    if a > 0 && flags[a - 1] & SHORT == 0 {
                        let same = got[0].0.cols.iter().zip(&s.cols).all(|(x, y)| x.values() == y.values());
                        arm.bad_full += usize::from(!same);
                        arm.bad_nodes += usize::from(got[0].0.nodes != s.nodes);
                    }
                }
                per.insert(cap.to_string(), json!(got.iter().map(|g| g.1).collect::<Vec<_>>()));
            }
            n += 1;
            overrides += usize::from(over);
            writeln!(out, "{}", json!({
                "tag": rec["tag"], "mode": rec["mode"], "seed": rec["seed"], "idx": rec["idx"],
                "step": info.step, "is_override": over, "ns": per,
            })).expect("write");
        });
        out.flush().expect("flush");
        println!(
            "runs {runs}, decisions {n}, overrides {overrides}, shipped values per arm {values}, moves() list mismatches at decision roots {moves_bad}, wall {:.0}s",
            wall.elapsed().as_secs_f64()
        );
        for (ci, cap) in caps.iter().enumerate() {
            println!("\n## cap {cap}");
            println!("| arm | mean us | vs reference | COND_FRONT | P_WIN_AFTER | WASTE | decisions differing | all-11-column diffs | node-count diffs |");
            println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
            let base = acc[ci][0].ns as f64;
            for (a, arm) in acc[ci].iter().enumerate() {
                let name = if a == 0 { "reference" } else { names[a - 1].as_str() };
                let full = if a > 0 && flags[a - 1] & SHORT != 0 {
                    ("n/a".to_string(), "n/a".to_string())
                } else {
                    (arm.bad_full.to_string(), arm.bad_nodes.to_string())
                };
                println!(
                    "| {name} | {:.1} | {:+.2}% | {} | {} | {} | {} | {} | {} |",
                    arm.ns as f64 / n as f64 / 1e3,
                    100.0 * (base / arm.ns as f64 - 1.0),
                    arm.bad3[0], arm.bad3[1], arm.bad3[2], arm.bad_dec, full.0, full.1
                );
            }
        }
    }

    // ───────────────────── leak harness ─────────────────────

    /// Verbatim from `tc3_fp_audit.rs`: same public state, other hidden state.
    fn perturbed(st: &CombatState, seed: u64) -> CombatState {
        let mut c = st.clone();
        fn pile(c: &mut CombatState, seed: u64) {
            c.for_each_enemy_side_snapshot(|s| pile(s, seed));
            let p = &mut c.player;
            let idx: Vec<usize> = (0..p.draw.len())
                .filter(|&i| !p.pinned_top.contains(&p.draw[i]) && !p.pinned_bottom.contains(&p.draw[i]))
                .collect();
            let mut x = seed;
            for k in (1..idx.len()).rev() {
                x = splitmix64(x);
                let j = (x % (k as u64 + 1)) as usize;
                p.draw.swap(idx[k], idx[j]);
            }
        }
        pile(&mut c, seed);
        reseed_all(&mut c, splitmix64(seed ^ 0xD1CE));
        c
    }

    /// The audit's leak test on the Stage-1 solver, without a model: 5 decisions per
    /// arm (20 states) taken from the recordings, 16 clones each with the unknown draw
    /// order and every RNG stream replaced, both caps, all 11 columns compared.
    fn leak_mode(o: &Opt) {
        let on = parse_flags(o.get("flags"));
        let caps = caps_of(o);
        let mut pool = Pool::default();
        let (mut states, mut clones, mut values, mut reordered) = (0usize, 0usize, 0usize, 0usize);
        let mut max_diff = 0i32;
        let mut seen = 0usize;
        let mut taken = 0usize;
        let mut file_key = String::new();
        for_each_decision(o, |rec, _, st, cands, _| {
            let key = format!("{}{}", rec["tag"], rec["mode"]);
            if key != file_key {
                file_key = key;
                seen = 0;
                taken = 0;
            }
            seen += 1;
            let plays = cands.iter().filter(|c| matches!(c, Cand::Play(_))).count();
            if taken >= 5 || seen % 40 != 7 || plays < 2 || st.player.draw.len() < 3 {
                return;
            }
            taken += 1;
            let mut all = |s: &CombatState| -> Vec<[i32; 11]> {
                let mut v = Vec::new();
                for &cap in &caps {
                    let r = solve_s1(s, cands, cap, on, &mut pool);
                    if on & SHORT != 0 {
                        v.extend(c3(&r).into_iter().map(|c| {
                            let mut a = [0; 11];
                            a[..3].copy_from_slice(&c);
                            a
                        }));
                    } else {
                        v.extend(r.cols.iter().map(Cols::values));
                    }
                }
                v
            };
            let base = all(st);
            for k in 0..16u64 {
                let p = perturbed(st, splitmix64((states as u64) << 8 | (k + 1)));
                reordered += usize::from(p.player.draw != st.player.draw);
                let got = all(&p);
                assert_eq!(got.len(), base.len());
                for (a, b) in base.iter().zip(&got) {
                    for (x, y) in a.iter().zip(b) {
                        values += 1;
                        max_diff = max_diff.max((x - y).abs());
                    }
                }
                clones += 1;
            }
            states += 1;
        });
        println!(
            "{}",
            json!({"flags": o.get("flags"), "states": states, "clones": clones,
                   "clones_with_new_draw_order": reordered, "values_compared": values,
                   "max_abs_diff": max_diff as f64})
        );
        if max_diff != 0 {
            std::process::exit(1);
        }
    }

    pub fn stage1_main() {
        let v: Vec<String> = std::env::args().skip(1).collect();
        let mode = v.first().cloned().unwrap_or_default();
        let mut kv = HashMap::new();
        for p in v.get(1..).unwrap_or(&[]).chunks(2) {
            kv.insert(p[0].trim_start_matches("--").to_string(), p[1].clone());
        }
        let o = Opt { kv };
        let _scope = sts2_e2e::build::Scope::enter(GameVersion::V0_115_0);
        sts2_core::event_log::arm_new_combats(true);
        sts2_advisor::serve::install_engine();
        match mode.as_str() {
            "prof" => prof_mode(&o),
            "ab" => ab_mode(&o),
            "leak" => leak_mode(&o),
            _ => {
                eprintln!("usage: tc3_stage1_bench prof|ab|leak --recs DIR [--files all|0,4] [--per-file N] [--caps 256,1024] ...");
                std::process::exit(2);
            }
        }
    }
}

fn main() {
    bench::stage1_main()
}
