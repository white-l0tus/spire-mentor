// HAND-MAINTAINED — edit directly.
//! What a card's face shows for its `{Calculated*}` placeholder right now.
//!
//! Some cards state a value they only know at play time: Ashen Strike is
//! `CalculationBase(6) + ExtraDamage(3) x <cards in your Exhaust Pile>`. The
//! game re-renders that number on the card as the board changes, so a player
//! reads the real total off the face before committing.
//!
//! C# computes it in [`CalculatedVar.Calculate`], which every such card owns a
//! subclass of:
//!
//! [decompiled C# omitted — see the cited path]
//!
//! Outside combat the multiplier is zero, which is why a card at rest reads its
//! plain base — the wiki manifest's `description_plain` already says that, and
//! this module deliberately says nothing there ([`calculated_value`] is only
//! ever called with a live [`CombatState`]).
//!
//! # Why the play handlers delegate here
//!
//! The multiplier is the card's *behaviour*. A preview that recomputed it
//! separately would be free to drift from what the card actually does, and a
//! confidently wrong number on the face is worse than no number at all. So each
//! card's formula lives exactly once, in a `preview_*` beside its `play_*`, and
//! the play handler calls it. The handler keeps the in-flight card implicit
//! (`resolving_card_inst`); the preview takes the card explicitly, because the
//! face being previewed is usually a card sitting in hand, not the one
//! resolving.
//!
//! # Targeting
//!
//! Five cards read the *target*: Bully's Vulnerable, Rend's debuffs, Time's Up
//! and No Escape's Doom, and Beat Into Shape's prior hits on that enemy. The
//! game re-renders those on hover and shows the untargeted value otherwise.
//! Display callers pass `None` and get exactly what the game shows before you
//! hover; the play handlers pass the real target.

use sts2_core::cards::{Card, CardId};
use sts2_core::hooks::CreatureRef;
use sts2_core::{CombatState, CreatureUid};

/// What kind of number a card's `{Calculated*}` placeholder is, which decides
/// which display hooks run over it.
///
/// C# gives `CalculatedVar` two hook-running subclasses and leaves the rest
/// bare: `CalculatedDamageVar.UpdateCardPreview` folds the value through
/// `Hook.ModifyDamage(... ModifyDamageHookType.All ...)` and then floors at
/// zero, `CalculatedBlockVar` folds through `Hook.ModifyBlock`, and the plain
/// `CalculatedVar` used for every count (`CalculatedHits`, `CalculatedCards`,
/// `CalculatedDoom`, …) just reports `Calculate(target)`.
///
/// This is why the face on a card in hand already shows your Strength and the
/// target's Vulnerable folded in — and why the shared `preview_*` formulas must
/// NOT apply them: the play path folds the same hooks itself inside
/// `deal_damage_*` / `gain_block_player`, so doing it twice would double-count.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ValueKind {
    /// `CalculatedDamage` dealt by the player.
    Damage,
    /// `CalculatedDamage` dealt by the Osty (C# `CalculatedDamageVar.FromOsty`).
    OstyDamage,
    /// `CalculatedBlock`.
    Block,
    /// `CalculatedHits`: an attack's hit count. Displayed exactly like
    /// [`Self::Count`]; kept apart so `cards::live` can tell a hit count from
    /// any other count.
    Hits,
    /// Any other plain count — cards, Doom, Energy, Focus, Forge, Shivs,
    /// Channels.
    Count,
}

/// A card's "what would this be right now" calculation.
///
/// Takes the card explicitly rather than reading the resolving card, so it can
/// be asked about any instance in any pile.
pub(crate) type PreviewFn = fn(&CombatState, &Card, Option<CreatureUid>) -> i32;

/// Run a `preview_*` against the card currently being played.
///
/// The bridge that lets a play handler reuse its own preview: it supplies the
/// in-flight card the handler's old `current_damage()` / `current_upgraded()`
/// reads were implicitly about. Returns 0 when nothing is resolving, matching
/// those helpers' own behaviour.
#[allow(deprecated, clippy::disallowed_methods)] // I-D1 legacy card-source read (Phase 1.7)
pub(crate) fn resolving_preview(
    state: &CombatState,
    f: PreviewFn,
    target: Option<CreatureUid>,
) -> i32 {
    sts2_core::card_effects::resolving_card_inst(state).map_or(0, |card| f(state, card, target))
}

/// The number `card`'s `{Calculated*}` placeholder resolves to on this board,
/// or `None` for the ~530 cards that state no runtime-calculated value.
///
/// `target` is the creature the player is currently aiming at, or `None` for an
/// untargeted render (see the module docs).
///
/// Display consumers must treat `None` as "this card has no such number",
/// **not** as zero: a card whose face says `(Hits 0 times)` reads as a fact,
/// and for these cards zero is never the truth on a live board.
#[must_use]
pub fn calculated_value(
    state: &CombatState,
    card: &Card,
    target: Option<CreatureUid>,
) -> Option<i32> {
    let (f, kind) = preview_of(card.card_id, state.game_version)?;
    let raw = f(state, card, target);
    Some(match kind {
        ValueKind::Damage => modified_damage(state, raw, CreatureRef::Player, target),
        // No living Osty means no hit at all, so the face shows nothing to fold.
        ValueKind::OstyDamage => match sts2_core::card_effects::osty_dealer_ref(state) {
            Some(dealer) => modified_damage(state, raw, dealer, target),
            None => raw.max(0),
        },
        ValueKind::Block => sts2_core::hooks::modify_block(
            // A face preview has no `cardPlay`: Stretch answers it unspent.
            sts2_core::fool::stretch_preview_state(state, card.uid)
                .as_ref()
                .unwrap_or(state),
            raw,
            &sts2_core::hooks::BlockCtx {
                target: CreatureRef::Player,
                props: sts2_core::hooks::ValueProps::MOVE,
                card_source: Some(card.uid),
            },
        ),
        ValueKind::Hits | ValueKind::Count => raw,
    })
}

/// [`calculated_value`] for a card-face preview stated as a calc source,
/// without the scratch clone the observation encoder used: the same number as
/// `calculated_value` on a clone of `state` whose `resolving_card` is
/// `card.uid` and whose copy of `card` has `energy_spent = spent` (`src` is
/// `Src::preview(card.uid, spent)`), with the Stretch preview folded in for a
/// `CalculatedBlock` (`calc::Overrides::stretch_preview`, which is what
/// `calculated_value` stages itself).
///
/// The `preview_*` formula receives `card` with `spent` applied (see
/// [`calculated_raw_src`], which also answers Helix Drill's "is this card
/// resolving" from `src`).
#[must_use]
pub fn calculated_value_src(
    state: &CombatState,
    card: &Card,
    target: Option<CreatureUid>,
    src: sts2_core::calc::Src,
) -> Option<i32> {
    use sts2_core::calc::{self, BlockQuery, CalcMode, DamageQuery, Overrides};
    let (f, kind) = preview_of(card.card_id, state.game_version)?;
    let raw = raw_src(f, state, card, target, src);
    let damage = |dealer: CreatureRef| {
        let q = DamageQuery {
            src: src.with_dealer(dealer),
            target: target.map_or_else(|| absent_creature(state), CreatureRef::Enemy),
            props: sts2_core::hooks::ValueProps::MOVE,
            mode: CalcMode::Preview,
        };
        calc::damage(state, raw, &q).max(0)
    };
    Some(match kind {
        ValueKind::Damage => damage(CreatureRef::Player),
        ValueKind::OstyDamage => match sts2_core::card_effects::osty_dealer_ref(state) {
            Some(dealer) => damage(dealer),
            None => raw.max(0),
        },
        ValueKind::Block => {
            let q = BlockQuery {
                src,
                target: CreatureRef::Player,
                props: sts2_core::hooks::ValueProps::MOVE,
                mode: CalcMode::Preview,
            };
            let ov = Overrides {
                stretch_preview: true,
                ..Overrides::NONE
            };
            calc::block_parts(state, &q, &ov).floor(raw)
        }
        ValueKind::Hits | ValueKind::Count => raw,
    })
}

/// The card's `{Calculated*}` value with no damage / block hooks folded in —
/// C# `CalculatedVar.Calculate(target)` (`CalculationBase + CalculationExtra x
/// multiplier`). `None` for a card without one.
#[must_use]
pub fn calculated_raw(
    state: &CombatState,
    card: &Card,
    target: Option<CreatureUid>,
) -> Option<i32> {
    let (f, _) = preview_of(card.card_id, state.game_version)?;
    Some(f(state, card, target))
}

/// [`calculated_raw`] for a card-face preview stated as a calc source: the
/// same number as `calculated_raw` on a clone of `state` whose
/// `resolving_card` is `card.uid` and whose copy of `card` has
/// `energy_spent = spent` (`src` is `Src::preview(card.uid, spent)`). The
/// `preview_*` formula receives `card` with `spent` applied; Helix Drill's
/// "is this card resolving" is read from `src`'s card source.
#[must_use]
pub fn calculated_raw_src(
    state: &CombatState,
    card: &Card,
    target: Option<CreatureUid>,
    src: sts2_core::calc::Src,
) -> Option<i32> {
    let (f, _) = preview_of(card.card_id, state.game_version)?;
    Some(raw_src(f, state, card, target, src))
}

/// `f(state, card, target)` as the source `src` would see it: `card` with
/// the source's spent energy, and Helix Drill keyed to `src`'s card.
fn raw_src(
    f: PreviewFn,
    state: &CombatState,
    card: &Card,
    target: Option<CreatureUid>,
    src: sts2_core::calc::Src,
) -> i32 {
    use sts2_core::calc::CardSource;
    let mut view = *card;
    if let CardSource::Card {
        energy_spent: Some(spent),
        ..
    } = src.card()
    {
        view.energy_spent = spent;
    }
    if card.card_id == CardId::HelixDrill {
        let is_source = src.card().uid(state) == Some(card.uid);
        return crate::cards::defect::helix_drill::helix_drill_hits(state, &view, is_source);
    }
    f(state, &view, target)
}

/// [`calculated_value`] for a card whose `{Calculated*}` placeholder is a
/// `CalculatedBlockVar` (Demonic Shield, Mirage, Sacrifice, Stack, Expect a
/// Fight on v0.111.0), `None` for every other card. The block those cards
/// would grant if played now, with the block hooks folded in.
#[must_use]
pub fn calculated_block(
    state: &CombatState,
    card: &Card,
    target: Option<CreatureUid>,
) -> Option<i32> {
    match preview_of(card.card_id, state.game_version) {
        Some((_, ValueKind::Block)) => calculated_value(state, card, target),
        _ => None,
    }
}

/// The shared `preview_*` behind `card_id`'s `{Calculated*}` placeholder and
/// what kind of number it is, or `None` for a card without one. The single
/// `CardId` → preview table: [`calculated_value`] and `cards::live` both read
/// it, so a card added here reaches both.
pub(crate) fn preview_of(
    card_id: CardId,
    version: sts2_core::GameVersion,
) -> Option<(PreviewFn, ValueKind)> {
    // Cards whose placeholder is `CalculatedDamage` (see `ValueKind`).
    Some(match card_id {
        CardId::AshenStrike => (
            crate::cards::ironclad::ashen_strike::preview_ashen_strike,
            ValueKind::Damage,
        ),
        CardId::BodySlam => (
            crate::cards::ironclad::body_slam::preview_body_slam,
            ValueKind::Damage,
        ),
        CardId::Bully => (
            crate::cards::ironclad::bully::preview_bully,
            ValueKind::Damage,
        ),
        CardId::CrescentSpear => (
            crate::cards::regent::crescent_spear::preview_crescent_spear,
            ValueKind::Damage,
        ),
        CardId::DeathMarch => (
            crate::cards::necrobinder::death_march::preview_death_march,
            ValueKind::Damage,
        ),
        CardId::GangUp => (
            crate::cards::colorless::gang_up::preview_gang_up,
            ValueKind::Damage,
        ),
        CardId::GoldAxe => (
            crate::cards::colorless::gold_axe::preview_gold_axe,
            ValueKind::Damage,
        ),
        CardId::MementoMori => (
            crate::cards::silent::memento_mori::preview_memento_mori,
            ValueKind::Damage,
        ),
        CardId::MindBlast => (
            crate::cards::colorless::mind_blast::preview_mind_blast,
            ValueKind::Damage,
        ),
        CardId::Murder => (
            crate::cards::silent::murder::preview_murder,
            ValueKind::Damage,
        ),
        CardId::PerfectedStrike => (
            crate::cards::ironclad::perfected_strike::preview_perfected_strike,
            ValueKind::Damage,
        ),
        CardId::PreciseCut => (
            crate::cards::silent::precise_cut::preview_precise_cut,
            ValueKind::Damage,
        ),
        CardId::Protector => (
            crate::cards::necrobinder::protector::preview_protector,
            ValueKind::OstyDamage,
        ),
        CardId::Rend => (
            crate::cards::colorless::rend::preview_rend,
            ValueKind::Damage,
        ),
        CardId::SoulStorm => (
            crate::cards::necrobinder::soul_storm::preview_soul_storm,
            ValueKind::Damage,
        ),
        CardId::Squeeze => (
            crate::cards::necrobinder::squeeze::preview_squeeze,
            ValueKind::OstyDamage,
        ),
        CardId::Supermassive => (
            crate::cards::regent::supermassive::preview_supermassive,
            ValueKind::Damage,
        ),
        CardId::TimesUp => (
            crate::cards::necrobinder::times_up::preview_times_up,
            ValueKind::Damage,
        ),
        CardId::Unleash => (
            crate::cards::necrobinder::unleash::preview_unleash,
            ValueKind::OstyDamage,
        ),
        // `CalculatedBlock`, `CalculatedHits` and the plain counts.
        CardId::Barrage => (
            crate::cards::defect::barrage::preview_barrage,
            ValueKind::Hits,
        ),
        CardId::BeatIntoShape => (
            crate::cards::regent::beat_into_shape::preview_beat_into_shape,
            ValueKind::Count,
        ),
        CardId::CompileDriver => (
            crate::cards::defect::compile_driver::preview_compile_driver,
            ValueKind::Count,
        ),
        CardId::DemonicShield => (
            crate::cards::ironclad::demonic_shield::preview_demonic_shield,
            ValueKind::Block,
        ),
        CardId::ExpectAFight => (
            crate::cards::ironclad::expect_a_fight::preview_expect_a_fight,
            // v0.111.0: the placeholder became a `CalculatedBlockVar`
            // (decomp ExpectAFight.cs:23); v0.107.1 counted Energy.
            if version >= sts2_core::GameVersion::V0_111_0 {
                ValueKind::Block
            } else {
                ValueKind::Count
            },
        ),
        CardId::Finisher => (
            crate::cards::silent::finisher::preview_finisher,
            ValueKind::Hits,
        ),
        CardId::FlakCannon => (
            crate::cards::defect::flak_cannon::preview_flak_cannon,
            ValueKind::Hits,
        ),
        CardId::Flechettes => (
            crate::cards::silent::flechettes::preview_flechettes,
            ValueKind::Hits,
        ),
        CardId::HelixDrill => (
            crate::cards::defect::helix_drill::preview_helix_drill,
            ValueKind::Hits,
        ),
        // The Fool's calculated cards (`cards::fool::preview`).
        CardId::RhythmStrike | CardId::MelodicShot => (
            crate::cards::fool::preview::preview_one_plus_melodies,
            ValueKind::Hits,
        ),
        CardId::SteadyCadence => (
            crate::cards::fool::preview::preview_steady_cadence,
            ValueKind::Count,
        ),
        CardId::HarmonicShield => (
            crate::cards::fool::preview::preview_harmonic_shield,
            // v0.115.0: `CalculatedBlockGains`, the number of gains.
            if version >= sts2_core::GameVersion::V0_115_0 {
                ValueKind::Count
            } else {
                ValueKind::Block
            },
        ),
        CardId::TheTower => (
            crate::cards::fool::preview::preview_the_tower,
            ValueKind::Damage,
        ),
        CardId::WahSymphony => (
            crate::cards::fool::preview::preview_wah_symphony,
            ValueKind::Damage,
        ),
        CardId::Anguish => (
            crate::cards::fool::preview::preview_anguish,
            ValueKind::Damage,
        ),
        CardId::MyShinies => (
            crate::cards::colorless::my_shinies::preview_my_shinies,
            ValueKind::Count,
        ),
        CardId::KnifeTrap => (
            crate::cards::silent::knife_trap::preview_knife_trap,
            ValueKind::Count,
        ),
        CardId::LunarBlast => (
            crate::cards::regent::lunar_blast::preview_lunar_blast,
            ValueKind::Hits,
        ),
        CardId::Mirage => (
            crate::cards::silent::mirage::preview_mirage,
            ValueKind::Block,
        ),
        CardId::NoEscape => (
            crate::cards::necrobinder::no_escape::preview_no_escape,
            ValueKind::Count,
        ),
        CardId::PullFromBelow => (
            crate::cards::necrobinder::pull_from_below::preview_pull_from_below,
            ValueKind::Hits,
        ),
        CardId::Radiate => (
            crate::cards::regent::radiate::preview_radiate,
            ValueKind::Hits,
        ),
        CardId::Rattle => (
            crate::cards::necrobinder::rattle::preview_rattle,
            ValueKind::Hits,
        ),
        CardId::Sacrifice => (
            crate::cards::necrobinder::sacrifice::preview_sacrifice,
            ValueKind::Block,
        ),
        CardId::Stack => (
            crate::cards::colorless::stack::preview_stack,
            ValueKind::Block,
        ),
        CardId::Synchronize => (
            crate::cards::defect::synchronize::preview_synchronize,
            ValueKind::Count,
        ),
        CardId::TearAsunder => (
            crate::cards::ironclad::tear_asunder::preview_tear_asunder,
            ValueKind::Hits,
        ),
        CardId::Voltaic => (
            crate::cards::defect::voltaic::preview_voltaic,
            ValueKind::Count,
        ),
        // `Normality.cs:27-31`: `CalculatedCards` = CalculationBase(3) +
        // CalculationExtra(-1) x min(3, card plays started this turn), so the
        // plays still allowed. Same on both builds.
        CardId::Normality => (preview_normality, ValueKind::Count),
        _ => return None,
    })
}
/// Fold a damage number through the outgoing/incoming modifier hooks the game
/// runs before painting it on the card — Strength and Vigor on your side, the
/// target's Vulnerable on theirs — then floor at zero.
///
/// C# `CalculatedDamageVar.UpdateCardPreview`:
///
/// [decompiled C# omitted — see the cited path]
///
/// C#'s `target` is `Creature?` and is null for an unhovered card, so the
/// target-side half of the fold has nothing to read and only the dealer's own
/// modifiers apply. `DamageCtx.target` is not optional here, so an untargeted
/// preview aims at [`absent_creature`] — a ref that matches no listener owner
/// and no power row, which is the same thing.
///
/// Naming the *dealer* instead (the obvious shortcut) silently reads the
/// player's own debuffs as the target's: `Tainted`, `Debilitate`, `HardToKill`
/// and the Vulnerable multiplier all gate on `owner == Some(ctx.target)`, and
/// the Intangible arm of `modify_damage_cap` caps at 1. A player carrying
/// Intangible would have read "Deal 1 damage." on a card about to deal 24.
fn modified_damage(
    state: &CombatState,
    raw: i32,
    dealer: CreatureRef,
    target: Option<CreatureUid>,
) -> i32 {
    let ctx = sts2_core::hooks::DamageCtx {
        dealer,
        target: target.map_or_else(|| absent_creature(state), CreatureRef::Enemy),
        props: sts2_core::hooks::ValueProps::MOVE,
    };
    sts2_core::hooks::modify_damage(state, raw, &ctx).max(0)
}

/// A [`CreatureRef`] that provably resolves to nobody in this arena — one past
/// the highest live creature id, so every `owner == Some(ctx.target)` compare
/// is false and every power lookup misses. The hook fold only ever *compares*
/// or *looks up* the target ref (never indexes with it), so an absent one is
/// safe; see [`modified_damage`] for why it is also the correct one.
fn absent_creature(state: &CombatState) -> CreatureRef {
    let free = state
        .creatures
        .iter()
        .map(|c| c.id.get())
        .max()
        .unwrap_or(0)
        .saturating_add(1);
    CreatureRef::Enemy(CreatureUid::new(free).expect("max id + 1 is non-zero"))
}

/// `Normality`'s `{CalculatedCards}`: plays still allowed this turn. Reads the
/// same counter as the `ShouldPlay` veto, `History.CardPlaysStarted`.
fn preview_normality(state: &CombatState, _card: &Card, _target: Option<CreatureUid>) -> i32 {
    let started = i32::try_from(state.player.card_plays_started_this_turn).unwrap_or(i32::MAX);
    3 - started.min(3)
}

#[cfg(test)]
mod tests {
    use super::{calculated_raw, calculated_raw_src, calculated_value, calculated_value_src};
    use std::num::NonZeroU32;
    use sts2_core::cards::{Card, CardId, CardTag, CardTags, CardType, EnchantmentId};
    use sts2_core::{CardUid, CombatState, CreatureUid, PowerKind, PowerUid};

    /// Every card in [`super::preview_of`].
    const PREVIEWED: &[CardId] = &[
        CardId::Anguish,
        CardId::AshenStrike,
        CardId::Barrage,
        CardId::BeatIntoShape,
        CardId::BodySlam,
        CardId::Bully,
        CardId::CompileDriver,
        CardId::CrescentSpear,
        CardId::DeathMarch,
        CardId::DemonicShield,
        CardId::ExpectAFight,
        CardId::Finisher,
        CardId::FlakCannon,
        CardId::Flechettes,
        CardId::GangUp,
        CardId::HelixDrill,
        CardId::GoldAxe,
        CardId::HarmonicShield,
        CardId::KnifeTrap,
        CardId::LunarBlast,
        CardId::MelodicShot,
        CardId::MementoMori,
        CardId::MindBlast,
        CardId::Mirage,
        CardId::Murder,
        CardId::MyShinies,
        CardId::NoEscape,
        CardId::Normality,
        CardId::PerfectedStrike,
        CardId::PreciseCut,
        CardId::Protector,
        CardId::PullFromBelow,
        CardId::Radiate,
        CardId::Rattle,
        CardId::Rend,
        CardId::Sacrifice,
        CardId::SoulStorm,
        CardId::Squeeze,
        CardId::Stack,
        CardId::SteadyCadence,
        CardId::Supermassive,
        CardId::Synchronize,
        CardId::TearAsunder,
        CardId::TheTower,
        CardId::TimesUp,
        CardId::Unleash,
        CardId::Voltaic,
        CardId::WahSymphony,
    ];

    fn push_power(state: &mut CombatState, kind: PowerKind, amount: i32) {
        let raw = u32::try_from(state.powers.len()).unwrap() + 1;
        let id = NonZeroU32::new(raw).unwrap();
        state.powers.push(sts2_core::Power {
            id,
            kind,
            amount,
            counter: 0,
            applier: None,
            skip_next_tick: false,
        });
        state.player.powers.push(PowerUid(id));
    }

    #[test]
    fn src_preview_equals_the_resolving_clone() {
        for version in [
            sts2_core::GameVersion::V0_107_1,
            sts2_core::GameVersion::V0_114_0,
            sts2_core::GameVersion::V0_115_0,
        ] {
            for stretch in [false, true] {
                let mut state = CombatState {
                    game_version: version,
                    ..CombatState::default()
                };
                state.player.current_hp = 50;
                state.player.max_hp = 50;
                state.player.block = 4;
                // Helix Drill's hits subtract its own spent energy when it is
                // the source.
                state.combat_log.energy_spent_this_turn = 5;
                state.init_player_creature();
                state.sync_player_creature();
                state.creatures.push(sts2_core::Creature {
                    id: NonZeroU32::new(50).unwrap(),
                    current_hp: 40,
                    max_hp: 40,
                    block: 3,
                    powers: smallvec::SmallVec::new(),
                    species: Some(sts2_core::MonsterKind::Nibbit),
                    intent: None,
                    intent_history: sts2_core::IntentHistory::default(),
                    monster_id: sts2_core::MonsterId("Nibbit"),
                    ai: None,
                });
                let enemy = CreatureUid::new(50).unwrap();
                state.enemy_uids.push(enemy);
                push_power(&mut state, PowerKind::Strength, 2);
                push_power(&mut state, PowerKind::Dexterity, 1);
                push_power(&mut state, PowerKind::OneForAll, 3);
                if stretch {
                    push_power(&mut state, PowerKind::Stretch, 2);
                }
                for (i, &id) in PREVIEWED.iter().enumerate() {
                    let uid = CardUid::new(u32::try_from(i).unwrap() + 1).unwrap();
                    let mut card = Card::pod_defaults();
                    card.uid = uid;
                    card.card_id = id;
                    card.card_type = CardType::Attack;
                    card.tags = CardTags::one(CardTag::Strike);
                    if i % 3 == 0 {
                        card.add_enchantment(EnchantmentId::Sharp, 2);
                    }
                    state.cards.push(card);
                    state.player.hand.push(uid);
                }
                for spent in [None, Some(0), Some(2)] {
                    for target in [None, Some(enemy)] {
                        for card in state.cards.clone() {
                            let mut scratch = state.clone();
                            scratch.resolving_card = Some(card.uid);
                            if let Some(spent) = spent {
                                scratch.cards[card.uid.0.get() as usize - 1].energy_spent = spent;
                            }
                            let scratch_card = scratch.cards[card.uid.0.get() as usize - 1];
                            let want = calculated_value(&scratch, &scratch_card, target);
                            let got = calculated_value_src(
                                &state,
                                &card,
                                target,
                                sts2_core::calc::Src::preview(card.uid, spent),
                            );
                            assert_eq!(
                                got, want,
                                "{:?} spent {spent:?} target {target:?}",
                                card.card_id
                            );
                            assert_eq!(
                                calculated_raw_src(
                                    &state,
                                    &card,
                                    target,
                                    sts2_core::calc::Src::preview(card.uid, spent),
                                ),
                                calculated_raw(&scratch, &scratch_card, target),
                                "raw {:?} spent {spent:?} target {target:?}",
                                card.card_id
                            );
                        }
                    }
                }
            }
        }
    }
}
