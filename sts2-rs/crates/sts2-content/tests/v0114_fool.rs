//! Game build v0.114.0 (the Fool rework): the card, power and relic changes
//! against v0.113.0, each pinned on both builds where the old behaviour still
//! holds. Values from `sts2-wiki/decompiled/v0.114.0/` (`Models.Cards`,
//! `Models.Powers`, `Commands/MelodyCmd.cs`). Same harness as `cards_fool.rs`.
#![allow(dead_code)]

use smallvec::SmallVec;
use std::num::NonZeroU32;

use sts2_content::cards::dispatch as content_dispatch;
use sts2_content::cards::v0111::card_pod_for;
use sts2_core::cards::{CardId, CardTag};
use sts2_core::fool;
use sts2_core::potions::CharacterId;
use sts2_core::{
    CombatPhase, CombatState, Creature, CreatureUid, GameVersion, IntentHistory, MonsterId,
    MonsterKind, Power, PowerKind, PowerUid,
};

const V113: GameVersion = GameVersion::V0_113_0;
const V114: GameVersion = GameVersion::V0_114_0;

fn add_enemy(state: &mut CombatState, raw: u32, hp: i32) -> CreatureUid {
    let id = NonZeroU32::new(raw).expect("nz");
    state.creatures.push(Creature {
        id,
        current_hp: hp,
        max_hp: hp,
        block: 0,
        powers: SmallVec::new(),
        species: Some(MonsterKind::Nibbit),
        intent: None,
        intent_history: IntentHistory::default(),
        monster_id: MonsterId("Nibbit"),
        ai: None,
    });
    state.enemy_uids.push(CreatureUid(id));
    CreatureUid(id)
}

/// The Fool with one arrow, 10 energy, against one 100-HP Nibbit.
fn fresh(version: GameVersion) -> CombatState {
    content_dispatch::ensure_installed();
    sts2_content::relics::dispatch::ensure_installed();
    let mut state = CombatState {
        game_version: version,
        ..CombatState::default()
    };
    let _ = add_enemy(&mut state, 1, 100);
    state.player.current_hp = 80;
    state.player.max_hp = 80;
    state.player.energy = 10;
    state.player.max_energy = 3;
    state.player.character = Some(CharacterId::Fool);
    let _ = state.init_player_creature();
    state.phase = CombatPhase::PlayerPlayPhase;
    state
}

fn new_card(state: &mut CombatState, id: CardId, upgraded: bool) -> sts2_core::CardUid {
    let raw = u32::try_from(state.cards.len() + 1).expect("u32");
    let uid = sts2_core::CardUid::new(raw).expect("nz");
    let mut card = card_pod_for(id, upgraded, state.game_version).expect("spec");
    card.uid = uid;
    state.cards.push(card);
    uid
}

fn push_hand(state: &mut CombatState, id: CardId, upgraded: bool) -> u8 {
    let uid = new_card(state, id, upgraded);
    state.player.hand.push(uid);
    u8::try_from(state.player.hand.len() - 1).expect("u8")
}

fn push_draw(state: &mut CombatState, id: CardId) {
    let uid = new_card(state, id, false);
    state.player.draw.push(uid);
}

fn play(state: &mut CombatState, id: CardId, upgraded: bool, target: Option<u8>) {
    let i = push_hand(state, id, upgraded);
    let _ = sts2_core::combat_loop::play_card(state, i, target);
}

fn add_player_power(state: &mut CombatState, raw: u32, kind: PowerKind, amount: i32) {
    let pid = NonZeroU32::new(raw).expect("nz");
    state.powers.push(Power::new(pid, kind, amount));
    state.player.powers.push(PowerUid(pid));
}

fn add_enemy_power(state: &mut CombatState, raw: u32, kind: PowerKind, amount: i32) {
    let pid = NonZeroU32::new(raw).expect("nz");
    state.powers.push(Power::new(pid, kind, amount));
    state.creatures[0].powers.push(PowerUid(pid));
}

fn enemy_hp(state: &CombatState) -> i32 {
    state.creatures[0].current_hp
}

fn hand_ids(state: &CombatState) -> Vec<CardId> {
    state
        .player
        .hand
        .iter()
        .map(|u| state.cards[u.get() as usize - 1].card_id)
        .collect()
}

#[test]
fn spec_overlay_changes_costs_values_and_keywords() {
    use sts2_core::card_effects::{card_exhausts_inst, card_retain_inst};
    content_dispatch::ensure_installed();
    let pod = |id, up, v| card_pod_for(id, up, v).expect("spec");
    // ArrowStab.cs: cost 1 -> 2, Damage 9 -> 13 (+2).
    assert_eq!(pod(CardId::ArrowStab, false, V113).cost.base(), 1);
    assert_eq!(pod(CardId::ArrowStab, false, V114).cost.base(), 2);
    assert_eq!(pod(CardId::ArrowStab, false, V114).base_damage, 13);
    assert_eq!(pod(CardId::ArrowStab, true, V114).base_damage, 15);
    // TheShot.cs: cost 0, Exhaust, flat 20 (+5).
    let shot = pod(CardId::TheShot, false, V114);
    assert_eq!((shot.cost.base(), shot.base_damage), (0, 20));
    assert!(card_exhausts_inst(&shot));
    assert_eq!(pod(CardId::TheShot, true, V114).base_damage, 25);
    // Recall.cs: cost 0, Exhaust + Retain; the upgrade drops Exhaust only.
    let recall = pod(CardId::Recall, false, V114);
    assert_eq!(recall.cost.base(), 0);
    assert!(card_exhausts_inst(&recall) && card_retain_inst(&recall));
    let recall_up = pod(CardId::Recall, true, V114);
    assert!(!card_exhausts_inst(&recall_up) && card_retain_inst(&recall_up));
    assert!(!card_exhausts_inst(&pod(CardId::Recall, false, V113)));
    // Temperance.cs: Block 30 -> 20 (+5); WahChoKi.cs: cost 2, 8/8 (+2).
    assert_eq!(pod(CardId::Temperance, false, V114).base_block, 20);
    assert_eq!(pod(CardId::Temperance, true, V114).base_block, 25);
    let wck = pod(CardId::WahChoKi, true, V114);
    assert_eq!(
        (wck.cost.base(), wck.base_damage, wck.base_block),
        (2, 10, 10)
    );
    // New cards.
    let twin = pod(CardId::TwinShot, true, V114);
    assert_eq!((twin.cost.base(), twin.base_damage), (1, 10));
    assert!(card_exhausts_inst(&pod(CardId::Optimism, false, V114)));
    assert!(!card_exhausts_inst(&pod(CardId::Optimism, true, V114)));
}

#[test]
fn fool_pool_swaps_rapid_shot_for_twin_shot_and_adds_optimism() {
    use sts2_content::cards::pool_order::{generate_all_cards, Pool};
    let old = generate_all_cards(Pool::Character(CharacterId::Fool), V113);
    let new = generate_all_cards(Pool::Character(CharacterId::Fool), V114);
    assert_eq!((old.len(), new.len()), (90, 91));
    let nock = new.iter().position(|&c| c == CardId::Nock).expect("Nock");
    assert_eq!(new[nock + 1], CardId::Optimism);
    let rapid = old
        .iter()
        .position(|&c| c == CardId::RapidShot)
        .expect("RapidShot");
    assert_eq!(
        new[rapid + 1],
        CardId::TwinShot,
        "RapidShot's slot, one later"
    );
    assert!(!new.contains(&CardId::RapidShot));
}

#[test]
fn twin_shot_hits_twice_with_one_arrow() {
    for (up, per) in [(false, 7), (true, 10)] {
        let mut s = fresh(V114);
        play(&mut s, CardId::TwinShot, up, Some(0));
        assert_eq!(enemy_hp(&s), 100 - 2 * per, "up={up}");
        assert!(fool::creature_is_impaled(&s, s.enemy_uids[0]));
        assert_eq!(fool::available_arrow_count(&s), 0);
    }
}

#[test]
fn arrow_stab_gives_aim_instead_of_a_shoot_card() {
    for (up, aim) in [(false, 6), (true, 8)] {
        let mut s = fresh(V114);
        play(&mut s, CardId::ArrowStab, up, Some(0));
        assert_eq!(s.player_power_amount(PowerKind::Aim), aim, "up={up}");
    }
}

#[test]
fn trick_shot_draws_when_it_shoots() {
    for (up, draws) in [(false, 2), (true, 3)] {
        let mut s = fresh(V114);
        for _ in 0..5 {
            push_draw(&mut s, CardId::StrikeFool);
        }
        play(&mut s, CardId::TrickShot, up, Some(0));
        assert_eq!(s.player.hand.len(), draws, "up={up}");
        assert!(
            !hand_ids(&s).contains(&CardId::TrickShot),
            "no longer returns to hand"
        );
        // Without an arrow: no shot, no draw.
        play(&mut s, CardId::TrickShot, up, Some(0));
        assert_eq!(s.player.hand.len(), draws);
    }
}

#[test]
fn heavy_shot_triples_aim() {
    for (v, up, want) in [
        (V113, false, 20 + 2 * 3),
        (V114, false, 16 + 3 * 3),
        (V114, true, 17 + 4 * 3),
    ] {
        let mut s = fresh(v);
        add_player_power(&mut s, 90, PowerKind::Aim, 3);
        play(&mut s, CardId::HeavyShot, up, Some(0));
        assert_eq!(enemy_hp(&s), 100 - want, "{v:?} up={up}");
    }
}

#[test]
fn florescence_transforms_a_hand_card_into_the_shot() {
    // One hand card: taken without a prompt.
    let mut s = fresh(V114);
    let _ = push_hand(&mut s, CardId::StrikeFool, false);
    play(&mut s, CardId::Florescence, true, None);
    assert_eq!(hand_ids(&s), [CardId::TheShot]);
    let shot = &s.cards[s.player.hand[0].get() as usize - 1];
    assert!(shot.upgraded && shot.base_damage == 25);
    // Two: a pick, answered with the second.
    let mut s = fresh(V114);
    let _ = push_hand(&mut s, CardId::StrikeFool, false);
    let _ = push_hand(&mut s, CardId::DefendFool, false);
    play(&mut s, CardId::Florescence, false, None);
    let pc = s.pending_choice.as_ref().expect("transform pick");
    assert_eq!(pc.kind, sts2_core::ChoiceKind::TransformInHandToTheShot);
    let _ = sts2_core::resolve_choice_atomic_apply(&mut s, &[1]);
    assert_eq!(hand_ids(&s), [CardId::StrikeFool, CardId::TheShot]);
}

#[test]
fn growth_blocks_and_turns_a_sadness_into_a_clone() {
    let mut s = fresh(V114);
    let _ = push_hand(&mut s, CardId::Sadness, false);
    play(&mut s, CardId::Growth, true, None);
    assert_eq!(s.player.block, 11);
    assert_eq!(hand_ids(&s), [CardId::Growth]);
    let g = &s.cards[s.player.hand[0].get() as usize - 1];
    assert!(g.upgraded, "a clone of the upgraded Growth");
    assert_eq!(s.player_power_amount(PowerKind::Stretch), 0);
}

#[test]
fn optimism_exhausts_sadness_and_draws_that_many() {
    let mut s = fresh(V114);
    let _ = push_hand(&mut s, CardId::Sadness, false);
    let _ = push_hand(&mut s, CardId::Sadness, false);
    let _ = push_hand(&mut s, CardId::StrikeFool, false);
    for _ in 0..3 {
        push_draw(&mut s, CardId::DefendFool);
    }
    play(&mut s, CardId::Optimism, false, None);
    assert_eq!(
        hand_ids(&s),
        [CardId::StrikeFool, CardId::DefendFool, CardId::DefendFool]
    );
    assert_eq!(s.player.draw.len(), 1);
}

#[test]
fn played_this_turn_counts_a_started_play_from_v0114() {
    for (v, want) in [(V113, false), (V114, true)] {
        let mut s = fresh(v);
        let uid = new_card(&mut s, CardId::WahTouch, false);
        fool::note_play_started(&mut s, uid);
        assert_eq!(fool::played_this_turn(&s, CardTag::Wah), want, "{v:?}");
        fool::note_play_finished(&mut s, uid);
        assert!(fool::played_this_turn(&s, CardTag::Wah), "{v:?}");
    }
}

#[test]
fn harmonic_shield_has_a_base() {
    for (v, up, want) in [(V113, false, 0), (V114, false, 4), (V114, true, 6)] {
        let mut s = fresh(v);
        play(&mut s, CardId::HarmonicShield, up, None);
        assert_eq!(s.player.block, want, "{v:?} up={up}");
    }
}

#[test]
fn tune_upgrades_a_hand_card_on_the_first_ki() {
    let mut s = fresh(V114);
    add_player_power(&mut s, 90, PowerKind::Tune, 1);
    let _ = push_hand(&mut s, CardId::StrikeFool, false);
    play(&mut s, CardId::KiWhip, false, Some(0));
    let strike = &s.cards[s.player.hand[0].get() as usize - 1];
    assert!(strike.upgraded, "first Ki play upgrades it");
    assert_eq!(s.player_power_amount(PowerKind::FreeCard), 0);
}

#[test]
fn hard_to_kill_caps_hp_loss_after_block() {
    // Justice 30 into 5 block under HardToKill 9: v0.113 caps the damage
    // (9 - 5 = 4 HP), v0.114 caps the HP loss (min(25, 9) = 9).
    for (v, lost) in [(V113, 4), (V114, 9)] {
        let mut s = fresh(v);
        add_enemy_power(&mut s, 80, PowerKind::HardToKill, 9);
        s.creatures[0].block = 5;
        play(&mut s, CardId::Justice, false, Some(0));
        assert_eq!(enemy_hp(&s), 100 - lost, "{v:?}");
    }
}

#[test]
fn the_fool_no_longer_falls_back_to_unplayable_cards() {
    let mut s = fresh(V114);
    let _ = push_hand(&mut s, CardId::Sadness, false);
    play(&mut s, CardId::TheFool, false, None);
    assert_eq!(hand_ids(&s), [CardId::Sadness]);
}

#[test]
fn small_value_changes() {
    let cases: [(CardId, bool, fn(&CombatState) -> i32, i32); 4] = [
        (CardId::TheEmperor, false, |s| s.player.energy, 13),
        (
            CardId::Bounce,
            false,
            |s| s.player_power_amount(PowerKind::Stretch),
            8,
        ),
        (
            CardId::ArcheryCard,
            false,
            |s| s.player_power_amount(PowerKind::Archery),
            6,
        ),
        (
            CardId::HoningCard,
            false,
            |s| s.player_power_amount(PowerKind::Honing),
            100,
        ),
    ];
    for (id, up, read, want) in cases {
        let mut s = fresh(V114);
        play(&mut s, id, up, None);
        let got = read(&s);
        // TheEmperor costs 0 (tarot); everything else checks its power.
        assert_eq!(got, want, "{id:?}");
    }
}

#[test]
fn vitriol_and_sorrowful_strike_sadness_counts() {
    let count = |s: &CombatState| {
        hand_ids(s)
            .into_iter()
            .filter(|c| *c == CardId::Sadness)
            .count()
    };
    for (v, vit, sor) in [(V113, 1, 2), (V114, 2, 1)] {
        let mut s = fresh(v);
        play(&mut s, CardId::Vitriol, false, Some(0));
        assert_eq!(count(&s), vit, "{v:?} Vitriol");
        let mut s = fresh(v);
        play(&mut s, CardId::SorrowfulStrike, false, Some(0));
        assert_eq!(count(&s), sor, "{v:?} SorrowfulStrike");
    }
}

#[test]
fn clone_rest_option_comes_from_the_enchanted_card() {
    use sts2_core::cards::EnchantmentId;
    use sts2_core::relics::RelicId;
    use sts2_core::runstate::{RestSiteOption, RunState};
    sts2_content::relics::dispatch::ensure_installed();
    let pod = |id| sts2_content::cards::spec_index::card_pod_from_id(id, false).unwrap();
    for (v, with_card, offered) in [
        (V113, false, true),
        (V114, false, false),
        (V114, true, true),
    ] {
        let mut rs = RunState::new();
        rs.game_version = v;
        rs.relics = vec![RelicId::PaelsGrowth];
        let mut strike = pod(CardId::StrikeFool);
        if with_card {
            strike.set_enchantment(EnchantmentId::Clone, 1);
        }
        rs.master_deck = vec![pod(CardId::DefendFool), strike];
        assert_eq!(
            rs.rest_site_options().contains(&RestSiteOption::Clone),
            offered,
            "{v:?} with_card={with_card}"
        );
    }
}

#[test]
fn timber_on_kill_hit_keeps_vigor_in_one_attack_context() {
    // Vigor 5: Timber's 20 (+5) kills the 10-HP enemy; the on-kill hit (30)
    // is a second `AttackCommand` in v0.113.0 (Vigor already spent) and the
    // same `AttackContext` in v0.114.0 (Vigor still applies).
    for (v, other_loss) in [(V113, 30), (V114, 35)] {
        let mut s = fresh(v);
        s.creatures[0].current_hp = 10;
        let b = add_enemy(&mut s, 50, 100);
        add_player_power(&mut s, 90, PowerKind::Vigor, 5);
        play(&mut s, CardId::Timber, false, Some(0));
        let hp = s.creatures.iter().find(|c| c.id == b.0).unwrap().current_hp;
        assert_eq!(hp, 100 - other_loss, "{v:?}");
    }
}

#[test]
fn happy_flower_grants_in_the_early_turn_start_pass_from_v0114() {
    use sts2_core::relic_effects::happy_flower::{
        happy_flowers_before_side_turn_start_v0114, happy_flowers_turn_start_early_v0114,
    };
    for (v, energy) in [(V113, 10), (V114, 11)] {
        let mut s = fresh(v);
        s.relics.push(sts2_core::Relic {
            id: NonZeroU32::new(100).expect("nz"),
            kind: sts2_core::RelicKind::HappyFlower,
            counter: 2,
            is_wax: false,
            is_melted: false,
        });
        happy_flowers_before_side_turn_start_v0114(&mut s);
        happy_flowers_turn_start_early_v0114(&mut s);
        assert_eq!(s.player.energy, energy, "{v:?}");
    }
}

/// v0.114.0 `HappyFlower.BeforeSideTurnStart` counts the turn before the hand
/// draw: a fight that a drawn card ends (Hellraiser auto-playing a Strike)
/// still advanced `TurnsSeen` (lockstep seed LX01185 step 544: C# 1, Rust 0).
#[test]
fn happy_flower_counts_the_turn_before_the_hand_draw_on_v0114() {
    let mut s = fresh(V114);
    s.relics.push(sts2_core::Relic {
        id: NonZeroU32::new(100).expect("nz"),
        kind: sts2_core::RelicKind::HappyFlower,
        counter: 0,
        is_wax: false,
        is_melted: false,
    });
    // Hellraiser plays the drawn Strike, which fells the last enemy mid-draw.
    add_player_power(&mut s, 200, PowerKind::Hellraiser, 1);
    s.creatures[0].current_hp = 1;
    for _ in 0..5 {
        push_draw(&mut s, CardId::StrikeFool);
    }
    s.phase = sts2_core::CombatPhase::PlayerTurnStart;
    s.round = 2;
    let _ = sts2_core::combat_loop::start_player_turn(&mut s);
    assert!(s.is_over, "the drawn Strike ended the fight");
    let counter = s
        .relics
        .iter()
        .find(|r| r.kind == sts2_core::RelicKind::HappyFlower)
        .map(|r| r.counter);
    assert_eq!(counter, Some(1));
}

/// v0.114.0 `WahChoKi.cs:45-48` attacks before `GainBlock` (v0.113.0 gained
/// block first). Against Thorns the order shows: block first soaks the
/// reflected hit, attack first takes it on HP. Lockstep LS02700 step 518: the
/// attack killed Magi Knight, Dampen's removal re-upgraded the card, and C#
/// gained the upgraded block (11) where Rust had already gained the
/// downgraded one (9).
#[test]
fn wah_cho_ki_attacks_before_block_on_v0114() {
    for (version, hp, block) in [(V113, 80, 9 - 3), (V114, 80 - 3, 8)] {
        let mut s = fresh(version);
        add_enemy_power(&mut s, 50, PowerKind::Thorns, 3);
        play(&mut s, CardId::WahChoKi, false, Some(0));
        assert_eq!(
            (s.player.current_hp, s.player.block),
            (hp, block),
            "{version:?}"
        );
    }
}

/// v0.114.0 `CreatureCmd.Damage` dry-runs the hit's block absorption before
/// `BeforeDamageReceived` (CreatureCmd.cs:312-335): Thorns kills the 3-HP
/// attacker, its Impaled arrow comes back, Twine gives 4 block — and the hit
/// still lands against the 5 block it saw first (6 − 5 = 1 HP lost). v0.113.x
/// ran the hook first, so the Twine block soaked the hit. Lockstep LS03206
/// step 181 (C# 58 HP, Rust 59).
#[test]
fn twine_block_from_a_thorns_kill_does_not_soak_the_hit_on_v0114() {
    for (version, hp_lost) in [(V113, 0), (V114, 1)] {
        let mut s = fresh(version);
        let foe = s.enemy_uids[0];
        play(&mut s, CardId::FoolishShot, false, Some(0));
        assert_eq!(fool::arrows_in(&s, foe), 1, "{version:?}: arrow stuck");
        s.creatures[0].current_hp = 3;
        add_player_power(&mut s, 60, PowerKind::Thorns, 3);
        s.relics.push(sts2_core::Relic {
            id: NonZeroU32::new(101).expect("nz"),
            kind: sts2_core::RelicKind::Twine,
            counter: 0,
            is_wax: false,
            is_melted: false,
        });
        s.player.block = 5;
        s.sync_creature_block_from_player();
        let before = s.player.current_hp;
        let _ = sts2_core::combat_loop::apply_damage_to_player(
            &mut s,
            sts2_core::hooks::CreatureRef::Enemy(foe),
            6,
            sts2_core::hooks::ValueProps::MOVE,
            None,
        );
        assert_eq!(
            s.creatures[0].current_hp, 0,
            "{version:?}: thorns killed it"
        );
        assert_eq!(before - s.player.current_hp, hp_lost, "{version:?}");
    }
}

/// v0.114.0 Punch of Joy+ turns two Sadness into Joy through one
/// `CardCmd.Transform(list)`: the originals leave the hand in shuffle order,
/// each noting its index at removal, and the Joys go back in at those indices
/// sorted (`PileIndexSort`). With `[Sadness, Strike, Sadness]` the order
/// decides the layout: the first Sadness drawn first gives `[Joy, Joy,
/// Strike]`; the last one first gives `[Joy, Strike, Joy]`. Transforming each
/// in place only ever gave the second (LS04486 step 517).
#[test]
fn punch_of_joy_places_two_joys_like_a_batch_transform() {
    let (mut packed, mut spread) = (0, 0);
    for seed in 0..32 {
        let mut s = fresh(GameVersion::V0_114_0);
        s.run_rng = sts2_core::run_rng_set::RunRngSet::new(seed);
        let _ = push_hand(&mut s, CardId::Sadness, false);
        let _ = push_hand(&mut s, CardId::StrikeFool, false);
        let _ = push_hand(&mut s, CardId::Sadness, false);
        play(&mut s, CardId::PunchOfJoy, true, Some(0));
        let h = hand_ids(&s);
        if h == [CardId::Joy, CardId::Joy, CardId::StrikeFool] {
            packed += 1;
        } else if h == [CardId::Joy, CardId::StrikeFool, CardId::Joy] {
            spread += 1;
        } else {
            panic!("unexpected hand {h:?}");
        }
    }
    assert!(packed > 0 && spread > 0, "packed {packed}, spread {spread}");
}
