//! `CardCx`: the context a card's on-play body runs in (refactoring plan
//! `experiments/parity/fable_rust_sim_refactoring_plan_20261206.md` §3.2.1).
//!
//! A card body used to take `&mut CombatState` and re-derive "which card is
//! resolving" at every read ([`crate::card_effects::resolving_card_uid`]:
//! `state.resolving_card`, else the top of the Play pile — the I-D1
//! fallback). [`CardCx`] carries the play's [`Src`] instead, so its helpers
//! ([`CardCx::damage`], [`CardCx::block`], [`CardCx::attack`],
//! [`CardCx::attack_scope`], …) state the source rather than infer it.
//!
//! # Migration
//!
//! `CardCx` implements `Deref` / `DerefMut` to [`CombatState`], so a body
//! whose signature changes from `state: &mut CombatState` to
//! `state: &mut CardCx<'_>` keeps compiling: field reads go through the
//! deref and `&mut CardCx` coerces to `&mut CombatState` at every call of an
//! existing engine helper. The registry still stores
//! [`crate::card_effects::PlayCardFn`]; a body taking `CardCx` is registered
//! through a shim that builds the context from the dispatch's stated card
//! ([`CardCx::resolving`], see `sts2-content`'s `cx_handler!`). The context is
//! a reference plus a `Copy` source of a few bytes; every method is inline.
//!
//! Phase 1.7 converts the Fool's card bodies; the rest keep `&mut
//! CombatState` (the dispatcher hands them the state directly).

use core::ops::{Deref, DerefMut};

use crate::attack::{Attack, AttackKind};
use crate::calc::{CardSource, Src};
use crate::cards::{Card, CardId};
use crate::damage::DamageOutcome;
use crate::hooks::{CreatureRef, ValueProps};
use crate::parity_counters::{bump, Counter};
use crate::{CardUid, CombatState, CreatureUid, PowerKind};

/// The context of one card play's on-play body.
#[allow(missing_debug_implementations)]
pub struct CardCx<'a> {
    st: &'a mut CombatState,
    src: Src,
}

impl Deref for CardCx<'_> {
    type Target = CombatState;

    #[inline]
    fn deref(&self) -> &CombatState {
        self.st
    }
}

impl DerefMut for CardCx<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut CombatState {
        self.st
    }
}

impl<'a> CardCx<'a> {
    /// A body run for `src` (usually [`Src::play`] of the card being played).
    #[inline]
    pub fn new(st: &'a mut CombatState, src: Src) -> Self {
        Self { st, src }
    }

    /// The context of the play [`crate::card_effects::dispatch_for_card`]
    /// is resolving (`state.resolving_card`). A bare
    /// [`crate::card_effects::dispatch`] (tests, card-less callers) states
    /// no card; its context keeps the legacy resolving source.
    #[inline]
    #[allow(deprecated, clippy::disallowed_methods)]
    pub fn resolving(st: &'a mut CombatState) -> Self {
        let src = match st.resolving_card {
            Some(uid) => Src::play(uid),
            None => Src::legacy_resolving(CreatureRef::Player),
        };
        Self { st, src }
    }

    /// The play's source.
    #[inline]
    #[must_use]
    pub const fn src(&self) -> Src {
        self.src
    }

    /// The card half of [`Self::src`].
    #[inline]
    #[must_use]
    pub const fn card_source(&self) -> CardSource {
        self.src.card()
    }

    /// The card being played.
    #[inline]
    #[must_use]
    pub fn card_uid(&self) -> Option<CardUid> {
        self.src.card().uid(self.st)
    }

    /// The arena instance of the card being played.
    #[inline]
    #[must_use]
    pub fn card(&self) -> Option<&Card> {
        self.src.card().inst(self.st)
    }

    /// The card's id (C# `cardSource` for a hit's `CardId` argument).
    #[inline]
    #[must_use]
    pub fn card_id(&self) -> Option<CardId> {
        self.card().map(|c| c.card_id)
    }

    /// `DamageVar.BaseValue` of the card (0 with no card).
    #[inline]
    #[must_use]
    pub fn base_damage(&self) -> i32 {
        self.card().map_or(0, |c| c.base_damage)
    }

    /// `BlockVar.BaseValue` of the card (0 with no card).
    #[inline]
    #[must_use]
    pub fn base_block(&self) -> i32 {
        self.card().map_or(0, |c| c.base_block)
    }

    /// Whether the card is upgraded.
    #[inline]
    #[must_use]
    pub fn upgraded(&self) -> bool {
        self.card().is_some_and(|c| c.upgraded)
    }

    /// `up` when the card is upgraded, else `base`.
    #[inline]
    #[must_use]
    pub fn var(&self, base: i32, up: i32) -> i32 {
        if self.upgraded() {
            up
        } else {
            base
        }
    }

    /// The X value of an X-cost card (`ResolveEnergyXValue`: its captured
    /// spend through the relic `ModifyXValue` chain).
    #[inline]
    #[must_use]
    pub fn x_value(&self) -> i32 {
        let captured = self
            .card()
            .map_or(0, |c| self.src.card().energy_spent_of(c));
        crate::relic_effects::dispatch_modify_x_value(self.st, captured)
    }

    /// `Hook.ModifyAttackHitCount` on one attack command of `hits` hits from
    /// this card.
    #[inline]
    #[must_use]
    pub fn attack_hits(&self, hits: u32) -> u32 {
        let card_type = self.card().map(|c| c.card_type);
        let n = crate::card_effects::modify_attack_hit_count(
            self.st,
            card_type,
            i32::try_from(hits).unwrap_or(i32::MAX),
        );
        u32::try_from(n).unwrap_or(0)
    }

    /// The whole state (for helpers that take it explicitly).
    #[inline]
    pub fn state(&mut self) -> &mut CombatState {
        self.st
    }

    /// One `Move` hit of `amount` from the player on `target` (the card's
    /// own single-hit `DamageCmd.Attack`, legacy per-hit path). Returns the
    /// HP loss.
    #[inline]
    pub fn damage(&mut self, target: CreatureUid, amount: i32) -> i32 {
        let card = self.card_id();
        crate::damage::apply_damage(
            self.st,
            CreatureRef::Player,
            target,
            amount,
            ValueProps::MOVE,
            card,
        )
    }

    /// `CreatureCmd.GainBlock(amount)` for the player (the `ModifyBlock`
    /// chain runs). Returns the block gained.
    #[inline]
    pub fn block(&mut self, amount: i32) -> i32 {
        crate::card_effects::gain_block_player(self.st, amount)
    }

    /// `CardPileCmd.Draw(n)` (the engine draw; a content-side `DrawThen`
    /// tail, if the body has one, follows it). Returns the cards drawn.
    #[inline]
    pub fn draw(&mut self, n: i32) -> usize {
        crate::cards::draw_via_state(self.st, n)
    }

    /// `PowerCmd.Apply<kind>(target, amount)` on an enemy.
    #[inline]
    pub fn apply_power(&mut self, target: CreatureUid, kind: PowerKind, amount: i32) {
        crate::card_effects::apply_power_to_enemy(self.st, target, kind, amount);
    }

    /// `PowerCmd.Apply<kind>(Owner.Creature, amount)` (no-op for `amount <= 0`).
    #[inline]
    pub fn apply_power_to_self(&mut self, kind: PowerKind, amount: i32) {
        if amount <= 0 {
            return;
        }
        if let Some(uid) = self.st.player.creature_uid {
            crate::card_effects::apply_power_to_creature(self.st, uid, kind, amount);
        }
    }

    /// Run `atk` as one attack command and return the HP loss it dealt.
    ///
    /// * [`AttackKind::Arrow`]: an [`crate::attack::AttackRec`] opens
    ///   (`BeforeAttack`: Aim / Quietus latch), the hits land while the target
    ///   lives, the record retires (`AfterAttack` spend).
    /// * [`AttackKind::Card`]: the hits land through the legacy per-hit path
    ///   while the target lives; no record yet (Phase 2.5).
    pub fn attack(&mut self, atk: Attack) -> i32 {
        match atk.kind {
            AttackKind::Arrow => crate::fool::arrow_attack_from(
                self.st,
                atk.target,
                atk.per_hit,
                atk.hits,
                self.src.card(),
            ),
            AttackKind::Card => {
                // Frame drive (Phase 2.5): `Frame::Attack`, one hit per step,
                // the card read live per hit as `Self::damage` does.
                if self.st.host.drive.frames() {
                    if let Some(total) = crate::exec::attack_framed(
                        self.st,
                        atk,
                        crate::exec::HitCard::Live(self.src.card()),
                    ) {
                        return total;
                    }
                }
                let mut total = 0;
                for _ in 0..atk.hits {
                    if !crate::fool::is_alive(self.st, atk.target) {
                        break;
                    }
                    total += self.damage(atk.target, atk.per_hit);
                }
                total
            }
        }
    }

    /// `ArrowCmd.ShootArrowAtTarget(target, player, attack)`: shoot the next
    /// arrow and, if one was shot, run `atk` as its arrow attack command and
    /// impale. Returns whether an arrow was shot (`false`: dead target or
    /// empty quiver; then no attack command and no record).
    pub fn shoot(&mut self, atk: Attack) -> bool {
        let src = self.src.card();
        crate::fool::shoot_arrow_at_target_from(self.st, atk.target, atk.per_hit, atk.hits, src)
    }

    /// `ArrowCmd.TryShootArrow` at a living `target`, before a body-written
    /// attack command ([`Self::attack_scope`]): the arrow's slot, or `None`
    /// (dead target or empty quiver; the play's attack is then skipped).
    #[inline]
    pub fn try_shoot(&mut self, target: CreatureUid) -> Option<usize> {
        crate::fool::try_shoot_at_living_target_from(self.st, target, self.src.card())
    }

    /// The play issues no attack command after all (see
    /// [`crate::fool::attack_skipped`]).
    #[inline]
    pub fn attack_skipped(&mut self) {
        crate::fool::attack_skipped_from(self.st, self.src.card());
    }

    /// Open one arrow attack command whose body the card writes itself (C#
    /// `AttackContext` around several commands: BlossomShot's attack and
    /// Stretch, RainShot's hit, splash and impale). Close it with
    /// [`AttackScope::finish`]; a scope dropped unclosed retires its record
    /// and counts I-B1 ([`Counter::AttackScopeUnfinished`]).
    #[inline]
    pub fn attack_scope(&mut self) -> AttackScope<'_, 'a> {
        crate::fool::begin_arrow_attack_from(self.st, self.src.card());
        AttackScope {
            cx: self,
            open: true,
        }
    }
}

/// An open arrow attack command ([`CardCx::attack_scope`]). Derefs to the
/// state for the body's other effects inside the command.
#[must_use = "close the attack command with finish()"]
#[allow(missing_debug_implementations)]
pub struct AttackScope<'c, 'a> {
    cx: &'c mut CardCx<'a>,
    open: bool,
}

impl AttackScope<'_, '_> {
    /// One `Move | FromArrow` hit of `amount` on `target` inside the command
    /// (`CreatureCmd.Damage` in the attack context), with its full outcome.
    pub fn hit(&mut self, target: CreatureUid, amount: i32) -> DamageOutcome {
        let card = self.cx.card_id();
        crate::damage::apply_damage_full(
            self.cx.st,
            CreatureRef::Player,
            target,
            amount,
            AttackKind::Arrow.props(),
            card,
        )
    }

    /// `ArrowCmd.ImpaleTarget`'s tail for the arrow in `slot`.
    pub fn impale(&mut self, target: CreatureUid, slot: usize) {
        crate::fool::impale(self.cx.st, target, slot);
    }

    /// `AfterAttack`: close the command (the outermost one spends Aim /
    /// Quietus and retires the record).
    pub fn finish(mut self) {
        self.open = false;
        crate::fool::end_arrow_attack(self.cx.st);
    }
}

impl Deref for AttackScope<'_, '_> {
    type Target = CombatState;

    #[inline]
    fn deref(&self) -> &CombatState {
        self.cx.st
    }
}

impl DerefMut for AttackScope<'_, '_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut CombatState {
        self.cx.st
    }
}

impl Drop for AttackScope<'_, '_> {
    fn drop(&mut self) {
        if self.open {
            bump(Counter::AttackScopeUnfinished);
            crate::fool::end_arrow_attack(self.cx.st);
        }
    }
}
