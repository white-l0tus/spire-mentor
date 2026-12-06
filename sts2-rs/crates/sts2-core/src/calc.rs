//! The read-only calculation kernel (refactoring plan §3.2.1, §3.5.2).
//!
//! One implementation of the damage / block / HP-loss modifier folds that both
//! the engine and the observation encoder call. The engine's per-hit paths
//! (`hooks::modify_damage*`, `hooks::modify_block`,
//! `card_effects::modify_player_block_move`, `hooks::modify_hp_lost`) are thin
//! wrappers over the same kernel functions this module exposes; nothing here
//! mutates the state.
//!
//! # Source
//!
//! C# threads `(dealer, cardSource, cardPlay)` through `Hook.ModifyDamage` /
//! `Hook.ModifyBlock`. The engine historically left the card half implicit and
//! every listener that needs it re-derived it from the state
//! ([`crate::card_effects::resolving_card_uid`]: `state.resolving_card`, else
//! the top of the Play pile, which bumps the I-D1 counter). [`Src`] makes the
//! card half an explicit value:
//!
//! - [`Src::legacy_resolving`] keeps the historical behaviour bit for bit:
//!   every listener arm still calls `resolving_card_uid` where it always did,
//!   so the fallback counter moves exactly as before.
//! - [`Src::preview`] answers "as if `card` were resolving with
//!   `energy_spent`" without cloning the state. It equals running the legacy
//!   fold on a clone whose `resolving_card = Some(card)` and whose copy of the
//!   card has `energy_spent = spent` (the observation encoder's old
//!   `preview_with` scratch state). The Play pile is NOT touched: arms that
//!   read the pile itself (DoubleDamage, Lethality, Pen Nib's
//!   `cardSource.Pile`) see the real pile in both.
//! - [`Src::play`], [`Src::power`], [`Src::relic`], [`Src::monster`] state the
//!   source outright.
//!
//! There is no `PlayId` yet (it arrives with `CardCx`/`AttackRec`, Phase 1.7),
//! so a play is identified by its card uid alone for now.
//!
//! None of [`Src`], [`DamageQuery`], [`BlockQuery`], [`CalcMode`] implements
//! `Default`: a query cannot be built without saying where it comes from.
//!
//! # What the kernel does not cover yet
//!
//! `hooks::HpLostCtx` carries no card source and no HP-loss listener reads
//! one, so [`hp_lost`] takes the plain triple. The engine's damage
//! application (`damage::apply_damage_with_final_impl`) interleaves block
//! absorption with hook dispatch and mutation (Osty owner block, Buffer
//! decrement), so it is not routed through [`hit_results`] yet; the
//! calculation it performs (`hooks::modify_hp_lost_pre_osty`) is the same
//! kernel fold.

use crate::cards::Card;
use crate::hooks::ValueProps;
use crate::hooks::{self, BlockCtx, CreatureRef, DamageCtx, DamageMul, DamageParts, HpLostCtx};
use crate::{CardUid, CombatState, CreatureUid, PowerKindSet};

/// The card half of a calculation's source, as the fold's listener arms read
/// it. Internal to the kernel's plumbing; callers build a [`Src`].
///
/// `Resolving` is the historical implicit source and the only variant any
/// pre-kernel call site produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CardSource {
    /// Re-derive the source at each read with
    /// [`crate::card_effects::resolving_card_uid`] (the legacy behaviour,
    /// including its I-D1 fallback counter).
    Resolving,
    /// No card source (C# `cardSource: null`).
    NoCard,
    /// This card is the source. `energy_spent` overrides the arena copy's
    /// [`Card::energy_spent`] for the listeners that read the play's spent
    /// energy (OneForAll); `None` reads the arena copy.
    Card {
        uid: CardUid,
        energy_spent: Option<i32>,
    },
}

impl CardSource {
    /// The source card's uid. For [`CardSource::Resolving`] this is exactly
    /// one [`crate::card_effects::resolving_card_uid`] call.
    #[inline]
    #[must_use]
    #[allow(deprecated, clippy::disallowed_methods)] // I-D1 legacy card-source read (Phase 1.7)
    pub fn uid(self, state: &CombatState) -> Option<CardUid> {
        match self {
            Self::Resolving => crate::card_effects::resolving_card_uid(state),
            Self::NoCard => None,
            Self::Card { uid, .. } => Some(uid),
        }
    }

    /// The source card's arena instance (the
    /// [`crate::card_effects::resolving_card_inst`] analogue).
    #[inline]
    #[must_use]
    pub fn inst(self, state: &CombatState) -> Option<&Card> {
        let uid = self.uid(state)?;
        state.cards.get(uid.0.get() as usize - 1)
    }

    /// The energy the source play spent, given its arena instance `card`.
    #[inline]
    #[must_use]
    pub fn energy_spent_of(self, card: &Card) -> i32 {
        match self {
            Self::Card {
                energy_spent: Some(spent),
                ..
            } => spent,
            _ => card.energy_spent,
        }
    }
}

/// Where a calculated amount comes from: the dealing (or block-gaining)
/// creature and the card source. No `Default` — see the module docs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Src {
    dealer: CreatureRef,
    card: CardSource,
}

impl Src {
    /// A card being played by the player: the card is the source and its
    /// arena copy's `energy_spent` is the play's. Use [`Self::with_dealer`]
    /// for a card attack dealt by the player's Osty (`FromOsty`).
    #[must_use]
    pub const fn play(card: CardUid) -> Self {
        Self {
            dealer: CreatureRef::Player,
            card: CardSource::Card {
                uid: card,
                energy_spent: None,
            },
        }
    }

    /// A card-face preview of `card` (usually in hand): the same result as
    /// the legacy fold on a clone with `resolving_card = Some(card)` and, when
    /// `energy_spent` is `Some`, that card's `energy_spent` set to it.
    #[must_use]
    pub const fn preview(card: CardUid, energy_spent: Option<i32>) -> Self {
        Self {
            dealer: CreatureRef::Player,
            card: CardSource::Card {
                uid: card,
                energy_spent,
            },
        }
    }

    /// A power's own effect (no card source); `owner` deals it.
    #[must_use]
    pub const fn power(owner: CreatureRef) -> Self {
        Self {
            dealer: owner,
            card: CardSource::NoCard,
        }
    }

    /// A relic's effect: dealt by the player, no card source.
    #[must_use]
    pub const fn relic() -> Self {
        Self {
            dealer: CreatureRef::Player,
            card: CardSource::NoCard,
        }
    }

    /// A monster move by `m`: no card source.
    #[must_use]
    pub const fn monster(m: CreatureUid) -> Self {
        Self {
            dealer: CreatureRef::Enemy(m),
            card: CardSource::NoCard,
        }
    }

    /// A listener that hands its trigger's `cardSource` on unchanged (C#
    /// passes the same `cardSource` / `cardPlay` it received).
    #[must_use]
    pub const fn forwarded(from: Self) -> Self {
        from
    }

    /// Transitional: the historical implicit source. Every listener arm reads
    /// [`crate::card_effects::resolving_card_uid`] where it always did (so the
    /// I-D1 fallback counter is unchanged); block resolves it once when the
    /// query is lowered to a [`BlockCtx`], as
    /// `card_effects::modify_player_block_move` always did.
    #[must_use]
    #[deprecated(
        note = "the implicit play.last()-inferred source (I-D1); state it with Src::play / \
                preview / power / relic / monster / forwarded"
    )]
    pub const fn legacy_resolving(dealer: CreatureRef) -> Self {
        Self {
            dealer,
            card: CardSource::Resolving,
        }
    }

    /// The same source with a different dealer (an Osty-dealt card attack,
    /// or C#'s `null` dealer as [`CreatureRef::Nobody`]).
    #[must_use]
    pub const fn with_dealer(self, dealer: CreatureRef) -> Self {
        Self {
            dealer,
            card: self.card,
        }
    }

    #[must_use]
    pub const fn dealer(&self) -> CreatureRef {
        self.dealer
    }

    #[must_use]
    pub const fn card(&self) -> CardSource {
        self.card
    }
}

/// Whether a value is being computed for execution or for display. Both modes
/// compute identically today; display-only differences are expressed through
/// [`Src::preview`] and [`Overrides`]. Kept so the C# `CardPreviewMode`
/// distinction has a place to land (Phase 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CalcMode {
    Exec,
    Preview,
}

/// A damage calculation: `src.dealer()` hits `target` with `props`.
/// `target` is [`CreatureRef::Nobody`] for C#'s `null` target (an untargeted
/// preview).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DamageQuery {
    pub src: Src,
    pub target: CreatureRef,
    pub props: ValueProps,
    pub mode: CalcMode,
}

/// A block calculation: `target` gains block with `props`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockQuery {
    pub src: Src,
    pub target: CreatureRef,
    pub props: ValueProps,
    pub mode: CalcMode,
}

/// Hypothetical-question knobs for observation queries (plan §3.5.2). The
/// engine always passes [`Overrides::NONE`]; the kernel monomorphises that case
/// so the override code is not even compiled into the execution path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Overrides {
    /// Powers of these kinds OWNED BY THE PLAYER are seen by every listener
    /// arm with `amount = 0` (the power stays present). Equals cloning the
    /// state and zeroing those powers' amounts, as far as the fold is
    /// concerned (`pd_no_aim`: Aim and Quietus).
    pub zero_player_powers: PowerKindSet,
    /// A card-face preview with no `cardPlay`: when Stretch is held and no
    /// play is latched, the source card answers as the latched play
    /// (`fool::stretch_preview_state` without the clone). Block only.
    pub stretch_preview: bool,
}

impl Overrides {
    /// No overrides: the execution path.
    pub const NONE: Self = Self {
        zero_player_powers: PowerKindSet::EMPTY,
        stretch_preview: false,
    };

    #[inline]
    #[must_use]
    pub fn is_none(&self) -> bool {
        *self == Self::NONE
    }
}

impl DamageQuery {
    /// The legacy hook context this query lowers to (the card source travels
    /// beside it, see [`CardSource`]).
    #[inline]
    #[must_use]
    pub fn ctx(&self) -> DamageCtx {
        DamageCtx {
            dealer: self.src.dealer,
            target: self.target,
            props: self.props,
        }
    }
}

impl BlockQuery {
    /// The legacy hook context: `card_source` resolved once from the source.
    #[inline]
    #[must_use]
    pub fn ctx(&self, state: &CombatState) -> BlockCtx {
        BlockCtx {
            target: self.target,
            props: self.props,
            card_source: self.src.card.uid(state),
        }
    }
}

/// The block fold before its base: the additive total (Dexterity, Fasten,
/// Stretch, the source card's enchantment) and the composed multiplier
/// (Frail, Unmovable, NoBlock, Shadowmeld, relics, co-op enemy scaling).
/// `floor((base + additive) * mul)`, clamped at 0, is the block gained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockParts {
    pub additive: i32,
    /// Unreduced rational, as composed. `num == 0` means the block is zeroed
    /// (NoBlock).
    pub mul: DamageMul,
}

impl BlockParts {
    /// The un-floored block for `base` as `(num, den)`, `den > 0`.
    #[must_use]
    pub fn value_frac(&self, base: i32) -> (i64, i64) {
        let after_add = i64::from(base.saturating_add(self.additive));
        (after_add * self.mul.num, self.mul.den)
    }

    /// The un-floored block for `base` as a float (C#'s decimal preview,
    /// clamped at 0).
    #[must_use]
    pub fn value_f64(&self, base: i32) -> f64 {
        let (n, d) = self.value_frac(base);
        (n as f64 / d as f64).max(0.0)
    }

    /// The block gained for `base`: [`hooks::modify_block`]'s result.
    #[must_use]
    pub fn floor(&self, base: i32) -> i32 {
        self.mul.apply(base.saturating_add(self.additive)).max(0)
    }

    /// C#'s un-floored `Hook.ModifyBlock` result is above zero
    /// ([`hooks::modify_block_is_positive`]).
    #[must_use]
    pub fn is_positive(&self, base: i32) -> bool {
        base.saturating_add(self.additive) > 0 && self.mul.num > 0 && self.mul.den > 0
    }
}

/// Block absorption and HP loss for one hit (the pure half of C#
/// `CreatureCmd.Damage` / `GetDamageResultsPreview`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HitResults {
    /// Damage the target's block absorbed (0 for `Unblockable`).
    pub blocked: i32,
    /// The rest, before the HP-loss modifiers.
    pub unblocked: i32,
    /// `unblocked` through [`hp_lost`] (Buffer, Intangible, Hardened Shell,
    /// Slippery, Hard to Kill). Relic HP-loss listeners (Tungsten Rod, The
    /// Boot) are not folded: they run in the engine's application stage.
    pub hp_lost: i32,
}

// ---------------------------------------------------------------------------
// Damage
// ---------------------------------------------------------------------------

/// The damage fold's accumulators for `q` (no base): additive, composed
/// multiplier, cap, and the source card's enchantment stage. The relic
/// `ModifyDamageAdditive` registry (Strike Dummy, Miniature Cannon, ...) is not
/// included: it depends on the base, see [`relic_damage_additive`].
#[must_use]
pub fn damage_parts(st: &CombatState, q: &DamageQuery, ov: &Overrides) -> DamageParts {
    let ctx = q.ctx();
    if ov.is_none() {
        hooks::damage_parts_kernel::<false>(st, &ctx, q.src.card, ov)
    } else {
        hooks::damage_parts_kernel::<true>(st, &ctx, q.src.card, ov)
    }
}

/// `floor(parts.value(base))`, capped and clamped at 0: [`hooks::modify_damage`]'s
/// result for the same source.
#[must_use]
pub fn damage(st: &CombatState, base: i32, q: &DamageQuery) -> i32 {
    damage_with_relic_additive(st, base, 0, q, &Overrides::NONE)
}

/// [`damage`] with the relic additive registry's sum (see
/// [`relic_damage_additive`]) joined to the "other additive" term, as
/// [`hooks::modify_damage_with_relic_additive`] does.
#[must_use]
pub fn damage_with_relic_additive(
    st: &CombatState,
    base: i32,
    relic_additive: i32,
    q: &DamageQuery,
    ov: &Overrides,
) -> i32 {
    let mut parts = damage_parts(st, q, ov);
    parts.additive = parts.additive.saturating_add(relic_additive);
    hooks::damage_parts_apply(&parts, base)
}

/// The relic `ModifyDamageAdditive` registry's sum for `base` dealt to `target`
/// (C# folds it with every other listener; the engine passes the card id and
/// instance of the hit's source). `target` must be a creature (C#'s relic
/// listeners need one); the observation encoder picks a stand-in when it has
/// none.
#[must_use]
pub fn relic_damage_additive(
    st: &CombatState,
    base: i32,
    q: &DamageQuery,
    target: CreatureUid,
) -> i32 {
    let card = q.src.card.inst(st);
    crate::relic_effects::dispatch_modify_damage_additive(
        st,
        &crate::relic_effects::ModifyDamageCtx {
            dealer: q.src.dealer.to_creature_uid(st),
            target,
            base_damage: base,
            props: q.props,
            card: card.map(|c| c.card_id),
            card_uid: card.map(|c| c.uid),
        },
    )
}

// ---------------------------------------------------------------------------
// Block
// ---------------------------------------------------------------------------

/// The block fold's accumulators for `q` (no base).
#[must_use]
pub fn block_parts(st: &CombatState, q: &BlockQuery, ov: &Overrides) -> BlockParts {
    let ctx = q.ctx(st);
    block_parts_of_ctx(st, &ctx, ov)
}

/// [`block_parts`] for an already-lowered context.
#[must_use]
pub fn block_parts_of_ctx(st: &CombatState, ctx: &BlockCtx, ov: &Overrides) -> BlockParts {
    if ov.is_none() {
        hooks::block_parts_kernel::<false>(st, ctx, ov)
    } else {
        hooks::block_parts_kernel::<true>(st, ctx, ov)
    }
}

/// The block `q.target` gains from `base`: [`hooks::modify_block`]'s result.
#[must_use]
pub fn block(st: &CombatState, base: i32, q: &BlockQuery) -> i32 {
    block_parts(st, q, &Overrides::NONE).floor(base)
}

// ---------------------------------------------------------------------------
// HP loss
// ---------------------------------------------------------------------------

/// `amount` of HP loss `dealer` inflicts on `target` after the HP-loss power
/// fold (Buffer included): [`hooks::modify_hp_lost`].
#[must_use]
pub fn hp_lost(
    st: &CombatState,
    amount: i32,
    dealer: CreatureRef,
    target: CreatureRef,
    props: ValueProps,
) -> i32 {
    hooks::modify_hp_lost(
        st,
        amount,
        &HpLostCtx {
            dealer,
            target,
            props,
        },
    )
}

/// One hit of `amount` (already through the damage fold) on `q.target`: block
/// absorption, then [`hp_lost`] on the rest. `None` when the target is not a
/// living creature (a dead or missing enemy, [`CreatureRef::Nobody`]).
#[must_use]
pub fn hit_results(st: &CombatState, q: &DamageQuery, amount: i32) -> Option<HitResults> {
    let (block, hp) = match q.target {
        CreatureRef::Player => (st.player.block, st.player.current_hp),
        CreatureRef::Enemy(uid) => {
            let c = crate::creature_by_id(&st.creatures, uid.0)?;
            (c.block, c.current_hp)
        }
        CreatureRef::Ally(i) => {
            let a = st.allies.get(usize::from(i))?;
            (a.block, a.current_hp)
        }
        CreatureRef::Nobody => return None,
    };
    if hp <= 0 {
        return None;
    }
    let blocked = if q.props.contains(ValueProps::UNBLOCKABLE) {
        0
    } else {
        block.min(amount).max(0)
    };
    let unblocked = amount - blocked;
    let hp_lost = hp_lost(st, unblocked, q.src.dealer, q.target, q.props);
    Some(HitResults {
        blocked,
        unblocked,
        hp_lost,
    })
}

#[cfg(test)]
mod tests;
