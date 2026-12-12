//! Fool cards that move, generate or transform cards with pre-v0.113
//! machinery: TheWorld, TheHierophant, TheLovers, Judgement, Growth and
//! PunchOfJoy. Values from the v0.113.0 decomp `Models.Cards/<Name>.cs`.
use sts2_core::card_cx::CardCx;
use smallvec::SmallVec;
use sts2_core::card_effects::{self, deal_damage_player_to_enemy, EffectResult};
use sts2_core::cards::CardId;
use sts2_core::energy_cost::CostExpiry;
use sts2_core::potions::CharacterId;
use sts2_core::{CardUid, CombatState, CreatureUid, PowerKind};

use super::helpers::{apply_to_player, current_block, current_damage, fool_card, upgraded, var};

/// C# `CardPile.MaxCardsInHand - hand.Count`, floored at 0. The played card
/// is already on the Play pile, so it does not count.
fn free_hand_slots(state: &CombatState) -> usize {
    sts2_core::cards::HAND_LIMIT.saturating_sub(state.player.hand.len())
}

/// `TheWorld.cs`: `Discard.TakeRandom(min(5 (+2), free slots),
/// Rng.CombatCardSelection)` moved to hand. `TakeRandom` shuffles the whole
/// discard pile (even when nothing is taken) and keeps the first `count`.
pub(crate) fn play_the_world(state: &mut CardCx<'_>, _t: Option<CreatureUid>) -> EffectResult {
    let count = usize::try_from(var(state, 5, 7))
        .unwrap_or(0)
        .min(free_hand_slots(state));
    let mut pool: SmallVec<[CardUid; 32]> = state.player.discard.iter().copied().collect();
    let version = state.game_version;
    state
        .run_rng
        .combat_card_selection
        .shuffle_for(version, pool.as_mut_slice());
    pool.truncate(count);
    for uid in pool {
        state.move_card_to_hand(uid);
    }
    EffectResult::Resolved
}

/// `TheHierophant.cs`: `GetDistinctForCombat(ColorlessCardPool, 3 (+1),
/// Rng.CombatCardGeneration)`; each card costs 1 less this turn or until
/// played (`EnergyCost.AddThisTurnOrUntilPlayed(-1)`), then goes to hand.
pub(crate) fn play_the_hierophant(
    state: &mut CardCx<'_>,
    _t: Option<CreatureUid>,
) -> EffectResult {
    let count = usize::try_from(var(state, 3, 4)).unwrap_or(0);
    let ids = crate::cards::colorless::distinct_colorless_modifier_ids(state, count);
    // v0.114.0 `TheHierophant.cs`: `AddGeneratedCardsToCombat` with no cost
    // change.
    let discount = state.game_version < sts2_core::GameVersion::V0_114_0;
    for id in ids {
        if let Some(mut card) = crate::cards::spec_index::card_pod_from_id(id, false) {
            if discount {
                card.cost.add(-1, CostExpiry::TurnOrPlayed);
            }
            let _ = card_effects::spawn_card_into_hand(state, card);
        }
    }
    EffectResult::Resolved
}

/// `ModelDb.AllCharacters` order; v0.113.0 adds The Fool last.
const ALL_CHARACTERS: [CharacterId; 6] = [
    CharacterId::Ironclad,
    CharacterId::Silent,
    CharacterId::Regent,
    CharacterId::Necrobinder,
    CharacterId::Defect,
    CharacterId::Fool,
];

/// `TheLovers.cs`: every unlocked character pool except the owner's (kept
/// when it is the only one), `GetForCombat(.., MaxCardsInHand - hand,
/// Rng.CombatCardGeneration)` = one `NextItem` per card over the filtered
/// concatenation, each upgraded when TheLovers is, then all to hand.
pub(crate) fn play_the_lovers(state: &mut CardCx<'_>, _t: Option<CreatureUid>) -> EffectResult {
    let own = state.player.character;
    let mut pool: SmallVec<[CardId; 512]> = SmallVec::new();
    for ch in ALL_CHARACTERS {
        if Some(ch) == own {
            continue;
        }
        pool.extend(
            crate::cards::colorless::helpers::fight_pool(state, ch)
                .iter()
                .map(|s| s.id),
        );
    }
    let count = free_hand_slots(state);
    if pool.is_empty() {
        return EffectResult::Resolved;
    }
    let up = upgraded(state);
    let len = i32::try_from(pool.len()).expect("pool fits in i32");
    let picks: SmallVec<[CardId; 10]> = (0..count)
        .map(|_| {
            let i = state
                .run_rng
                .combat_card_generation
                .next_int_exclusive(0, len);
            pool[usize::try_from(i).expect("non-negative index")]
        })
        .collect();
    for id in picks {
        if let Some(card) = crate::cards::spec_index::card_pod_from_id(id, up) {
            let _ = card_effects::spawn_card_into_hand(state, card);
        }
    }
    EffectResult::Resolved
}

/// `Judgement.cs`: when the target is alive at or below 30 (+10) HP,
/// `CreatureCmd.SetCurrentHp(target, 0)`, which kills it through
/// `CreatureCmd.Kill` (no damage pipeline: the same direct HP zero as
/// Doom's kill).
pub(crate) fn play_judgement(state: &mut CardCx<'_>, t: Option<CreatureUid>) -> EffectResult {
    let t = t.expect("Judgement: AnyEnemy-targeted");
    let threshold = var(state, 30, 40);
    let hp = state
        .creatures
        .iter()
        .find(|c| c.id == t.0)
        .map_or(0, |c| c.current_hp);
    if hp > 0 && hp <= threshold {
        let target = sts2_core::hooks::CreatureRef::Enemy(t);
        let props = sts2_core::hooks::ValueProps::UNBLOCKABLE
            .union(sts2_core::hooks::ValueProps::UNPOWERED);
        let _ = sts2_core::damage::apply_damage_direct_kill(state, target, t, hp, props);
    }
    EffectResult::Resolved
}

/// The hand's Sadness cards, in hand order.
fn sadness_in_hand(state: &CombatState) -> SmallVec<[CardUid; 10]> {
    state
        .player
        .hand
        .iter()
        .copied()
        .filter(|uid| state.cards[uid.0.get() as usize - 1].card_id == CardId::Sadness)
        .collect()
}

/// `Growth.cs`: exhaust every Sadness in hand, then
/// `Apply<StretchPower>(4 (+2) x count)` (a 0 amount applies nothing).
pub(crate) fn play_growth(state: &mut CardCx<'_>, _t: Option<CreatureUid>) -> EffectResult {
    if state.game_version >= sts2_core::GameVersion::V0_114_0 {
        return play_growth_v0114(state);
    }
    let sadness = sadness_in_hand(state);
    for &uid in &sadness {
        let _ = card_effects::exhaust_card_uid(state, uid);
    }
    let per = var(state, 4, 6);
    let n = i32::try_from(sadness.len()).unwrap_or(i32::MAX);
    apply_to_player(state, PowerKind::Stretch, per.saturating_mul(n));
    EffectResult::Resolved
}

/// `Growth.cs` (v0.114.0): `GainBlock` (8, +3); then, when the hand holds
/// Sadness, `StableShuffle(Rng.CombatCardSelection)` them and transform the
/// first into a clone of this Growth.
#[allow(deprecated, clippy::disallowed_methods)] // I-D1 legacy card-source read (Phase 1.7)
fn play_growth_v0114(state: &mut CombatState) -> EffectResult {
    card_effects::gain_block_player(state, current_block(state));
    let mut sadness = sadness_in_hand(state);
    if sadness.is_empty() {
        return EffectResult::Resolved;
    }
    shuffle_sadness(state, &mut sadness);
    let Some(me) = card_effects::resolving_card_uid(state) else {
        return EffectResult::Resolved;
    };
    let clone = state.cards[me.0.get() as usize - 1].create_clone();
    if let Some(new_uid) = card_effects::transform_card_in_place(state, sadness[0], clone) {
        state.inherit_clone_flags(me, new_uid);
    }
    EffectResult::Resolved
}

/// `list.StableShuffle(Rng.CombatCardSelection)` over hand Sadness cards.
fn shuffle_sadness(state: &mut CombatState, sadness: &mut [CardUid]) {
    let version = state.game_version;
    let cards = &state.cards;
    let cmp = |a: CardUid, b: CardUid| {
        sts2_core::cards::card_model_compare_for(
            &cards[a.0.get() as usize - 1],
            &cards[b.0.get() as usize - 1],
            version,
        )
    };
    state
        .run_rng
        .combat_card_selection
        .stable_shuffle_by_for(version, sadness, &cmp);
}

/// `Optimism.cs` (v0.114.0): exhaust every Sadness in hand, then
/// `Draw(count)` when there was any. v0.115.0: `Draw(count x Cards)`, Cards
/// 1 (+1).
pub(crate) fn play_optimism(state: &mut CardCx<'_>, _t: Option<CreatureUid>) -> EffectResult {
    let sadness = sadness_in_hand(state);
    for &uid in &sadness {
        let _ = card_effects::exhaust_card_uid(state, uid);
    }
    if !sadness.is_empty() {
        let mut n = i32::try_from(sadness.len()).unwrap_or(i32::MAX);
        if state.game_version >= sts2_core::GameVersion::V0_115_0 {
            n = n.saturating_mul(var(state, 1, 2));
        }
        let was_suspended = state.pending_draw_resume.is_some();
        let _ = sts2_core::cards::draw_via_state(state, n);
        crate::cards::draw_then::after_draw(state, was_suspended, sts2_core::DrawThen::None);
    }
    EffectResult::Resolved
}

/// `PunchOfJoy.cs`: attack (13, +4); then, when the hand holds Sadness,
/// `StableShuffle(Rng.CombatCardSelection)` them and transform the first
/// into Joy.
pub(crate) fn play_punch_of_joy(state: &mut CardCx<'_>, t: Option<CreatureUid>) -> EffectResult {
    let t = t.expect("PunchOfJoy: AnyEnemy-targeted");
    let _ = state.damage(t, state.base_damage());
    let state: &mut CombatState = state;
    let mut sadness = sadness_in_hand(state);
    if sadness.is_empty() {
        return EffectResult::Resolved;
    }
    let version = state.game_version;
    let cards = &state.cards;
    let cmp = |a: CardUid, b: CardUid| {
        sts2_core::cards::card_model_compare_for(
            &cards[a.0.get() as usize - 1],
            &cards[b.0.get() as usize - 1],
            version,
        )
    };
    state.run_rng.combat_card_selection.stable_shuffle_by_for(
        version,
        sadness.as_mut_slice(),
        &cmp,
    );
    // v0.114.0: the first `Cards` 1 (+1) of them, each into its own Joy.
    let n = if version >= sts2_core::GameVersion::V0_114_0 {
        usize::try_from(var(state, 1, 2)).unwrap_or(1)
    } else {
        1
    };
    // C# `CardCmd.Transform(list)` (CardCmd.cs:394-475): it removes every
    // original first, in list (shuffle) order, noting each one's hand index
    // at removal time; it then sorts by that index (`PileIndexSort`) and
    // inserts each replacement at its noted index. With two Sadness the
    // second's index is taken after the first left the hand, so the Joys do
    // not always land on the Sadness slots (LS04486 step 517).
    let mut work: Vec<CardUid> = state.player.hand.to_vec();
    let mut noted: Vec<(usize, CardUid)> = Vec::new();
    for &uid in sadness.iter().take(n) {
        if let Some(i) = work.iter().position(|&u| u == uid) {
            work.remove(i);
            noted.push((i, uid));
        }
    }
    noted.sort_by_key(|&(i, _)| i);
    let mut joys: Vec<(usize, CardUid)> = Vec::new();
    for (i, uid) in noted {
        if let Some(joy) = card_effects::transform_card_in_place(state, uid, fool_card(CardId::Joy))
        {
            joys.push((i, joy));
        }
    }
    if joys.len() > 1 {
        let mut hand: Vec<CardUid> = state
            .player
            .hand
            .iter()
            .copied()
            .filter(|u| !joys.iter().any(|(_, j)| j == u))
            .collect();
        for (i, joy) in joys {
            hand.insert(i.min(hand.len()), joy);
        }
        state.player.hand = hand.into_iter().collect();
    }
    EffectResult::Resolved
}

/// `LockedIn.cs`: `CardSelectCmd.FromCombatPile(Draw, 1, filter: Shoot tag)`,
/// the pick to hand (the SecretWeapon shape).
pub(crate) fn play_locked_in(state: &mut CardCx<'_>, _t: Option<CreatureUid>) -> EffectResult {
    crate::cards::colorless::helpers::move_card_from_draw_to_hand_where(
        state,
        sts2_core::cards::CardId::LockedIn,
        |c| c.has_tag(sts2_core::cards::CardTag::Shoot),
    );
    EffectResult::Resolved
}

/// `TheHermit.cs`: `CardSelectCmd.FromHandForDiscard(1)`; a Curse pick is
/// exhausted, anything else discarded; then `Draw(2 (+1))`. A hand of at most
/// one card resolves without a prompt; a combat already ending opens nothing
/// (`FromHand` returns empty) and goes straight to the draw.
pub(crate) fn play_the_hermit(state: &mut CardCx<'_>, _t: Option<CreatureUid>) -> EffectResult {
    // v0.114.0 `TheHermit.cs`: `CardsVar(3)` (+1).
    let draw = if state.game_version >= sts2_core::GameVersion::V0_114_0 {
        var(state, 3, 4)
    } else {
        var(state, 2, 3)
    };
    let hand: SmallVec<[CardUid; 16]> = state.player.hand.iter().copied().collect();
    if sts2_core::combat_loop::combat_is_ending(state) {
        card_effects::discard_or_exhaust_curses_then_draw(state, &[], draw);
    } else if hand.len() <= 1 {
        card_effects::discard_or_exhaust_curses_then_draw(state, &hand, draw);
    } else {
        let options: Vec<sts2_core::ChoiceOption> = hand
            .iter()
            .map(|&uid| {
                let c = &state.cards[uid.0.get() as usize - 1];
                sts2_core::ChoiceOption {
                    card_id: c.card_id,
                    upgraded: c.upgraded,
                    card_uid: Some(uid),
                    source_pile: Some(sts2_core::cards::PileKind::Hand),
                }
            })
            .collect();
        state.open_hand_choice(sts2_core::PendingChoice {
            kind: sts2_core::ChoiceKind::DiscardFromHand,
            // `TheHermit.cs`: `FromHandForDiscard(prefs(DiscardSelectionPrompt), null, this)`.
            origin: sts2_core::ChoiceOrigin::card(
                sts2_core::cards::CardId::TheHermit,
                sts2_core::SelectMode::FromHandForDiscard,
                sts2_core::PromptKey::ToDiscard,
            ),
            options,
            min_select: 1,
            max_select: 1,
            can_skip: false,
            post_effect: Some(sts2_core::PostChoiceEffect::CurseExhaustThenDraw(draw)),
            picked: SmallVec::new(),
        });
    }
    EffectResult::Resolved
}
