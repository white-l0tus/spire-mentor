//! Kernel parity: the calc queries against the legacy folds they replace.
//!
//! - `Src::legacy_resolving` equals the legacy wrappers (`hooks::modify_damage`,
//!   `card_effects::modify_player_block_move`) on the same state.
//! - `Src::preview(card, spent)` equals the legacy fold on a clone with
//!   `resolving_card = Some(card)` and that card's `energy_spent = spent` (the
//!   observation encoder's `preview_with` scratch state, plan I-X2 short form).
//! - `Overrides` equal the clones they stand in for (`pd_no_aim`'s zeroed
//!   powers, `fool::stretch_preview_state`).
//! - `BlockParts` reproduces the floored block at every base, so the encoder's
//!   probing of `modify_player_block_move` is no longer needed.

use super::{
    block_parts, damage, damage_parts, hit_results, BlockQuery, CalcMode, CardSource, DamageQuery,
    Overrides, Src,
};
use crate::cards::{CardId, CardTag, CardTags, CardType, EnchantmentId};
use crate::hooks::owner_scoped_power_folds::{fold_kinds, random_state, Rng, PROPS};
use crate::hooks::{self, BlockCtx, CreatureRef, DamageCtx, DamageParts, ValueProps};
use crate::{CardUid, CombatState, GameVersion, PowerKind, PowerKindSet, PowerUid};
use std::num::NonZeroU32;

const VERSIONS: [GameVersion; 4] = [
    GameVersion::V0_107_1,
    GameVersion::V0_113_0,
    GameVersion::V0_114_0,
    GameVersion::V0_115_0,
];

fn extra_card(n: u32, card_id: CardId, card_type: CardType, tags: CardTags) -> crate::Card {
    crate::Card {
        uid: CardUid::new(n).unwrap(),
        card_id,
        cost: crate::CardEnergyCost::new(1),
        card_type,
        target_type: crate::cards::TargetType::Enemy,
        upgraded: false,
        extra_upgrades: 0,
        base_damage: 6,
        base_block: 5,
        combat_vars: crate::cards::CombatVars::new(),
        enchantments: crate::cards::CardEnchantments::new(),
        tags,
        energy_spent: 0,
        base_replay_count: 0,
        keyword_override: None,
        affliction: None,
    }
}

fn push_player_power(state: &mut CombatState, kind: PowerKind, amount: i32, counter: i32) {
    let raw = u32::try_from(state.powers.len()).unwrap() + 1;
    let uid = NonZeroU32::new(raw).unwrap();
    state.powers.push(crate::Power {
        id: uid,
        kind,
        amount,
        counter,
        applier: None,
        skip_next_tick: false,
    });
    state.player.powers.push(PowerUid(uid));
}

/// `random_state` plus everything the source-reading arms look at: enchanted
/// cards, Aim's command latch, Vigor's latch, OneForAll's spent energy, the
/// auto-play flag, a Minion relic, a stated resolving card, the game version.
fn decorated_state(rng: &mut Rng) -> (CombatState, Vec<CreatureRef>) {
    let (mut state, parties) = random_state(rng, &fold_kinds());
    state.game_version = VERSIONS[rng.below(3) as usize];
    state.cards.push(extra_card(
        4,
        CardId::HeavyShot,
        CardType::Attack,
        CardTags::one(CardTag::Shoot),
    ));
    state.cards.push(extra_card(
        5,
        CardId::WahHammer,
        CardType::Attack,
        CardTags::NONE,
    ));
    let n_cards = u32::try_from(state.cards.len()).unwrap();
    for card in state.cards.iter_mut() {
        card.energy_spent = i32::try_from(rng.below(3)).unwrap();
        card.upgraded = rng.coin();
        match rng.below(6) {
            0 => card.add_enchantment(EnchantmentId::Sharp, 2),
            1 => card.add_enchantment(EnchantmentId::Corrupted, 1),
            2 => card.add_enchantment(EnchantmentId::Favored, 1),
            3 => card.add_enchantment(EnchantmentId::Nimble, 3),
            _ => {}
        }
    }
    if rng.below(3) == 0 {
        state.relics.push(crate::Relic {
            id: NonZeroU32::new(42).unwrap(),
            kind: crate::RelicKind::VitruvianMinion,
            counter: 0,
            is_wax: false,
            is_melted: false,
        });
    }
    // Arm-specific powers on the player (random_state rarely gives them).
    for kind in [
        PowerKind::Vigor,
        PowerKind::Aim,
        PowerKind::OneForAll,
        PowerKind::Accuracy,
        PowerKind::Quietus,
        PowerKind::Gigantification,
        PowerKind::Stretch,
    ] {
        if rng.below(3) == 0 {
            let counter = i32::try_from(rng.below(n_cards + 1)).unwrap();
            push_player_power(
                &mut state,
                kind,
                1 + i32::try_from(rng.below(4)).unwrap(),
                counter,
            );
        }
    }
    state.player.vigor_latch_card =
        [None, CardUid::new(1 + rng.below(n_cards))][rng.below(2) as usize];
    state.resolving_card = [None, CardUid::new(1 + rng.below(n_cards))][rng.below(2) as usize];
    state.combat_log.resolving_auto_play = rng.coin();
    if rng.coin() {
        let fool = crate::fool::FoolState::default();
        if rng.coin() {
            let latches = crate::attack::AttackLatches {
                aim: Some(1),
                aim_source: CardUid::new(1 + rng.below(n_cards + 1)),
                quietus: false,
            };
            state.attacks.restore(0, latches, None);
        }
        state.player.fool = Some(Box::new(fool));
    }
    (state, parties)
}

fn same_parts(a: &DamageParts, b: &DamageParts) -> bool {
    a.additive == b.additive
        && a.mul == b.mul
        && a.cap == b.cap
        && a.enchant_additive == b.enchant_additive
        && a.enchant_mul == b.enchant_mul
}

/// The observation encoder's old scratch state for a preview of `card`.
fn preview_clone(state: &CombatState, card: CardUid, spent: Option<i32>) -> CombatState {
    let mut s = state.clone();
    s.resolving_card = Some(card);
    if let Some(spent) = spent {
        s.cards[card.0.get() as usize - 1].energy_spent = spent;
    }
    s
}

fn all_props() -> Vec<ValueProps> {
    let mut v = PROPS.to_vec();
    v.push(ValueProps::MOVE.union(ValueProps::FROM_ARROW));
    v
}

#[test]
#[allow(deprecated, clippy::disallowed_methods)] // I-D1 legacy card-source read (Phase 1.7)
fn legacy_src_equals_modify_damage() {
    let mut rng = Rng(0xCA1C_0001);
    for _ in 0..300 {
        let (state, parties) = decorated_state(&mut rng);
        for &a in &parties {
            for &b in &parties {
                for props in all_props() {
                    let ctx = DamageCtx {
                        dealer: a,
                        target: b,
                        props,
                    };
                    let q = DamageQuery {
                        src: Src::legacy_resolving(a),
                        target: b,
                        props,
                        mode: CalcMode::Exec,
                    };
                    assert!(same_parts(
                        &damage_parts(&state, &q, &Overrides::NONE),
                        &hooks::modify_damage_parts(&state, &ctx)
                    ));
                    for base in [-3, 0, 1, 7, 13] {
                        assert_eq!(
                            damage(&state, base, &q),
                            hooks::modify_damage(&state, base, &ctx)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn preview_src_equals_resolving_clone_damage() {
    let mut rng = Rng(0xCA1C_0002);
    let (mut checked, mut moved) = (0usize, 0usize);
    for _ in 0..300 {
        let (state, parties) = decorated_state(&mut rng);
        let n_cards = u32::try_from(state.cards.len()).unwrap();
        for raw in 1..=n_cards {
            let card = CardUid::new(raw).unwrap();
            for spent in [None, Some(0), Some(2)] {
                let scratch = preview_clone(&state, card, spent);
                for &a in &parties {
                    for &b in &parties {
                        for props in all_props() {
                            let ctx = DamageCtx {
                                dealer: a,
                                target: b,
                                props,
                            };
                            let q = DamageQuery {
                                src: Src::preview(card, spent).with_dealer(a),
                                target: b,
                                props,
                                mode: CalcMode::Preview,
                            };
                            let want = hooks::modify_damage_parts(&scratch, &ctx);
                            let got = damage_parts(&state, &q, &Overrides::NONE);
                            assert!(same_parts(&got, &want), "{q:?}: {got:?} vs {want:?}");
                            for base in [0, 1, 7, 13] {
                                let want = hooks::modify_damage(&scratch, base, &ctx);
                                assert_eq!(damage(&state, base, &q), want, "{q:?} base {base}");
                                checked += 1;
                                moved +=
                                    usize::from(want != hooks::modify_damage(&state, base, &ctx));
                            }
                        }
                    }
                }
            }
        }
    }
    // The source must actually matter on a good share of the queries, or the
    // comparison above proves nothing.
    assert!(moved * 50 > checked, "source moved {moved} of {checked}");
}

#[test]
fn zeroed_player_powers_equal_the_zeroed_clone() {
    let zero = PowerKindSet::from_kinds(&[
        PowerKind::Aim,
        PowerKind::Quietus,
        PowerKind::Strength,
        PowerKind::Vigor,
        PowerKind::Honing,
    ]);
    let ov = Overrides {
        zero_player_powers: zero,
        stretch_preview: false,
    };
    let mut rng = Rng(0xCA1C_0003);
    let (mut checked, mut moved) = (0usize, 0usize);
    for _ in 0..300 {
        let (state, parties) = decorated_state(&mut rng);
        let card = CardUid::new(4).unwrap(); // HeavyShot
        let mut scratch = preview_clone(&state, card, None);
        for pu in scratch.player_power_uids() {
            if let Some(p) = scratch
                .powers
                .get_mut_by_id(pu.0)
                .filter(|p| zero.contains(p.kind))
            {
                p.amount = 0;
            }
        }
        for &b in &parties {
            for props in all_props() {
                let ctx = DamageCtx {
                    dealer: CreatureRef::Player,
                    target: b,
                    props,
                };
                let q = DamageQuery {
                    src: Src::preview(card, None),
                    target: b,
                    props,
                    mode: CalcMode::Preview,
                };
                let want = hooks::modify_damage_parts(&scratch, &ctx);
                let got = damage_parts(&state, &q, &ov);
                assert!(same_parts(&got, &want), "{q:?}: {got:?} vs {want:?}");
                checked += 1;
                moved += usize::from(!same_parts(
                    &got,
                    &damage_parts(&state, &q, &Overrides::NONE),
                ));
            }
        }
    }
    assert!(moved * 20 > checked, "override moved {moved} of {checked}");
}

/// Every base the encoder's old probe touched, and the ordinary range.
fn block_bases() -> impl Iterator<Item = i32> {
    (-10..=80)
        .chain([1_000_000, 2_000_000])
        .chain((0..16).map(|j| 1_000_000 + j))
}

#[test]
#[allow(deprecated, clippy::disallowed_methods)] // I-D1 legacy card-source read (Phase 1.7)
fn block_parts_equal_modify_player_block_move_at_every_base() {
    let mut rng = Rng(0xCA1C_0004);
    let mut non_unit = 0usize;
    for _ in 0..400 {
        let (state, _) = decorated_state(&mut rng);
        // Legacy source on the state itself.
        let legacy = block_parts(
            &state,
            &crate::card_effects::player_block_move_query(),
            &Overrides::NONE,
        );
        for base in block_bases() {
            assert_eq!(
                legacy.floor(base),
                crate::card_effects::modify_player_block_move(&state, base),
                "legacy base {base}"
            );
            assert_eq!(
                legacy.is_positive(base),
                crate::card_effects::player_block_move_is_positive(&state, base)
            );
            let (n, d) = legacy.value_frac(base);
            assert_eq!(i64::from(legacy.floor(base)), n.div_euclid(d).max(0));
        }
        // A preview of each card against the resolving clone.
        let n_cards = u32::try_from(state.cards.len()).unwrap();
        for raw in 1..=n_cards {
            let card = CardUid::new(raw).unwrap();
            let scratch = preview_clone(&state, card, Some(1));
            for props in [ValueProps::MOVE, ValueProps::UNPOWERED] {
                let q = BlockQuery {
                    src: Src::preview(card, Some(1)),
                    target: CreatureRef::Player,
                    props,
                    mode: CalcMode::Preview,
                };
                let parts = block_parts(&state, &q, &Overrides::NONE);
                non_unit += usize::from(parts.mul.num != parts.mul.den);
                let ctx = BlockCtx {
                    target: CreatureRef::Player,
                    props,
                    card_source: crate::card_effects::resolving_card_uid(&scratch),
                };
                for base in block_bases() {
                    assert_eq!(
                        parts.floor(base),
                        hooks::modify_block(&scratch, base, &ctx),
                        "{q:?} base {base}"
                    );
                }
            }
        }
    }
    assert!(non_unit > 50, "only {non_unit} non-unit block multipliers");
}

#[test]
fn stretch_preview_override_equals_the_staged_clone() {
    let ov = Overrides {
        zero_player_powers: PowerKindSet::EMPTY,
        stretch_preview: true,
    };
    let mut rng = Rng(0xCA1C_0005);
    let mut staged = 0usize;
    for _ in 0..400 {
        let (mut state, _) = decorated_state(&mut rng);
        if rng.coin() {
            push_player_power(&mut state, PowerKind::Stretch, 2, 0);
        }
        let n_cards = u32::try_from(state.cards.len()).unwrap();
        for raw in 1..=n_cards {
            let card = CardUid::new(raw).unwrap();
            let stretched = crate::fool::stretch_preview_state(&state, card);
            staged += usize::from(stretched.is_some());
            let reference = stretched.as_ref().unwrap_or(&state);
            let ctx = BlockCtx {
                target: CreatureRef::Player,
                props: ValueProps::MOVE,
                card_source: Some(card),
            };
            let q = BlockQuery {
                src: Src::preview(card, None),
                target: CreatureRef::Player,
                props: ValueProps::MOVE,
                mode: CalcMode::Preview,
            };
            let parts = block_parts(&state, &q, &ov);
            for base in block_bases() {
                assert_eq!(
                    parts.floor(base),
                    hooks::modify_block(reference, base, &ctx),
                    "{q:?} base {base}"
                );
            }
        }
    }
    assert!(staged > 50, "only {staged} staged Stretch previews");
}

#[test]
#[allow(deprecated, clippy::disallowed_methods)] // I-D1 legacy card-source read (Phase 1.7)
fn hit_results_match_block_then_modify_hp_lost() {
    let mut rng = Rng(0xCA1C_0006);
    for _ in 0..200 {
        let (mut state, parties) = decorated_state(&mut rng);
        for c in state.creatures.iter_mut() {
            c.block = i32::try_from(rng.below(8)).unwrap();
        }
        for &b in &parties {
            for props in all_props().into_iter().chain([ValueProps::UNBLOCKABLE]) {
                let q = DamageQuery {
                    src: Src::legacy_resolving(CreatureRef::Player),
                    target: b,
                    props,
                    mode: CalcMode::Preview,
                };
                for amount in [0, 1, 4, 9] {
                    let Some(r) = hit_results(&state, &q, amount) else {
                        continue;
                    };
                    assert_eq!(r.blocked + r.unblocked, amount);
                    let ctx = hooks::HpLostCtx {
                        dealer: CreatureRef::Player,
                        target: b,
                        props,
                    };
                    assert_eq!(r.hp_lost, hooks::modify_hp_lost(&state, r.unblocked, &ctx));
                }
            }
        }
    }
}

#[test]
#[allow(deprecated, clippy::disallowed_methods)] // I-D1 legacy card-source read (Phase 1.7)
fn card_source_reads_match_the_legacy_helpers() {
    let mut rng = Rng(0xCA1C_0007);
    for _ in 0..200 {
        let (state, _) = decorated_state(&mut rng);
        assert_eq!(
            CardSource::Resolving.uid(&state),
            crate::card_effects::resolving_card_uid(&state)
        );
        assert_eq!(
            CardSource::Resolving.inst(&state).map(|c| c.uid),
            crate::card_effects::resolving_card_inst(&state).map(|c| c.uid)
        );
        assert_eq!(CardSource::NoCard.uid(&state), None);
    }
}

/// `CalcMode` / `Src` / the queries have no `Default`; this is a compile-time
/// property, so the test only pins the sizes that ride the hot path.
#[test]
fn source_is_small() {
    assert!(std::mem::size_of::<CardSource>() <= 12);
    assert!(std::mem::size_of::<Src>() <= 24);
}
