//! The Fool's combat mechanics (v0.113.0): arrows, `ImpaledPower`, the
//! `AimPower` / `QuietusPower` attack latch, and melody (`Wah` / `Cho` /
//! `Ki`) tracking.
//!
//! Source of truth (decomp `v0.113.0`): `Commands/ArrowCmd.cs`,
//! `Commands/MelodyCmd.cs`, `Entities.FoolArrows/*`,
//! `Models.Powers/{Impaled,Aim,Quietus,Yah,ExplosiveArrows}Power.cs`,
//! `Models.Relics/Twine.cs`, `Models.Cards/{WhistlingArrows,EpicRetrieval}.cs`.
//!
//! Everything lives in [`crate::PlayerCombatState::fool`], an
//! `Option<Box<FoolState>>` that stays `None` until a Fool mechanic first
//! touches it — so builds before v0.113.0, and v0.113.0 combats that never
//! see a Fool card, keep their exact state, size and hash.
//!
//! ## Arrows
//! A player owns `ArrowSlot`s (`PlayerCombatState._arrows`): the Fool starts
//! with `BaseArrowSlotCount` = 1, and any character gains one when a
//! `Shoot`-tagged card enters a combat pile while it has none
//! (`CardPile.AddInternal`). The next arrow to shoot is the LAST available
//! (`Retrieved`) one. Shooting marks it `Away`; impaling an enemy pushes it
//! onto that enemy's FIFO arrow list (the `ImpaledPower` instance whose
//! applier is the player — one per enemy in single player); dislodging pops
//! the FIRST arrow and retrieves it (or, for a Quietus arrow marked
//! `DestroyAfterImpaled`, destroys it).
//!
//! ## Melody
//! `MelodyCmd` scans `History.CardPlaysStarted` / `CardPlaysFinished` for
//! entries that `HappenedThisTurn` (same `RoundNumber` and `CurrentSide`).
//! [`note_play_started`] / [`note_play_finished`] mirror those two history
//! records at the engine's play chokepoints; the per-turn tallies reset
//! lazily whenever the `(player turn number, side)` stamp moves.
//!
//! From v0.115.0 the player can also LOSE their melodies mid-turn
//! (`MelodyCmd.LoseAll`, [`lose_all_melodies`]): `MelodyCmd.Walk` clears the
//! held set at every `MelodiesLostEntry` and counts it. [`MelodyTurn::lost`]
//! keeps what a play that started before such an entry still has to be judged
//! by; with no loss this turn every answer is the v0.114.0 one.

use smallvec::SmallVec;

use crate::cards::{CardId, CardTag, CardTags};
use crate::hooks::{CreatureRef, ValueProps};
use crate::{CardUid, CombatState, CreatureUid, PowerKind, Side};

/// `ImpaledPower.HitCounter` start value (`DynamicVar("HitCounter", 3m)`).
pub const IMPALED_HITS: i32 = 3;

/// C# `ArrowStatus`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArrowStatus {
    /// In the quiver, ready to shoot (`IsAvailable`).
    Retrieved,
    /// Shot, sitting in an enemy (or in flight).
    Away,
    /// Gone for the combat (a Quietus arrow after impaling).
    Destroyed,
}

/// C# `ArrowSlot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ArrowSlot {
    pub status: ArrowStatus,
    pub destroy_after_impaled: bool,
}

impl ArrowSlot {
    const NEW: Self = Self {
        status: ArrowStatus::Retrieved,
        destroy_after_impaled: false,
    };
}

/// Per-turn melody tallies, valid while `stamp` equals the live
/// `(player turn number, side)`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct MelodyTurn {
    /// `(player turn number, side == Player)` the tallies belong to; `None` = empty.
    pub stamp: Option<(crate::TurnStamp, bool)>,
    /// Finished plays this turn per note, index [`note_index`].
    pub finished: [u8; 3],
    /// Finished plays this turn carrying any note.
    pub melody_cards_finished: u8,
    /// Started plays this turn per note.
    pub started: [u8; 3],
    /// Play sequence number of the FIRST started play this turn per note
    /// (0 = none) — `MelodyCmd.IsFirstPlayThisTurn`'s `FirstOrDefault`.
    pub first_started_seq: [u32; 3],
    /// v0.115.0: the melody runs the player lost this turn
    /// (`MelodiesLostEntry`), oldest first. Its length is `MelodyWalk.Resets`
    /// of a full walk. The tallies above restart at each one.
    pub lost: SmallVec<[LostMelodies; 1]>,
}

/// One run of melodies ended by a `MelodiesLostEntry` (v0.115.0
/// `MelodyCmd.LoseAll`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LostMelodies {
    /// [`MelodyTurn::first_started_seq`] of the run.
    pub first_started_seq: [u32; 3],
    /// The last play sequence started before the loss: plays numbered up to
    /// it belong to this run (or an older one).
    pub end_seq: u32,
}

/// A `ShowOffPower` that saw a Shot (v0.115.0 `ShowOffPower.Data`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShowOffShot {
    /// The power instance.
    pub power: core::num::NonZeroU32,
    /// `shotSource`: the card that shot the arrow.
    pub source: CardUid,
    /// `shotCommand`: the command depth ([`crate::attack::AttackTable::depth`])
    /// of that card's attack, 0 until it begins.
    pub command_depth: u8,
}

/// The Fool mechanics' combat state (see the module docs).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct FoolState {
    /// `PlayerCombatState.Arrows`, in gain order.
    pub arrows: SmallVec<[ArrowSlot; 4]>,
    /// Impaled enemies: `(enemy, FIFO of arrow-slot indices)`, the
    /// `ImpaledPower.arrowSources` list of the player's instance.
    pub impaled: SmallVec<[(CreatureUid, SmallVec<[u8; 4]>); 2]>,
    /// Melody tallies for the current turn.
    pub melody: MelodyTurn,
    /// Monotone card-play sequence (one per `CardPlayStarted`).
    pub play_seq: u32,
    /// Open plays, innermost last: `(seq, card)`.
    pub open_plays: SmallVec<[(u32, CardUid); 4]>,
    // Phase 1.7: the attack-command latches `aim_latch` (`AimPower`
    // `amountWhenAttackStarted`), `aim_source` (the latched command's
    // `ModelSource`), `quietus_latched` and `arrow_attack_depth` moved to the
    // attack record's latch table, `CombatState::attacks`
    // (`crate::attack::AttackLatches`).
    /// An `AimPower` instance that outlived its latched attack (Aim gained
    /// during it): `(power id, the attack's card, amountWhenAttackStarted)`.
    /// C# never clears `Data.commandToModify`, so that instance latches no
    /// other attack and boosts only arrow damage from the same card
    /// (`AimPower.cs` `BeforeAttack` / `ModifyDamageAdditive`). Stale once the
    /// instance is gone (LS08367).
    pub aim_spent: Option<(core::num::NonZeroU32, Option<CardUid>, i32)>,
    /// `StretchPower` latch: `(card, amountWhenCardStarted, gaveBonusBlock)`
    /// for the block card whose play it boosts.
    pub stretch_latch: Option<(CardUid, i32, bool)>,
    /// `StretchPower.Data.amountWhenCardStarted` as it stands after the
    /// latched play ends: C# never clears it, so the power keeps showing the
    /// amount the last block card started with. Observation only.
    pub stretch_last_start: i32,
    /// `EncorePower` plays counted since it was applied
    /// (`numberOfCardsPlayedSinceApplied + cardsBeingPlayed.Count`).
    pub encore_plays: u32,
    /// Sequence number of the play that finished last: the `cardPlay` the
    /// `AfterCardPlayed` listeners see.
    pub last_finished_seq: u32,
    /// `LullabyPower.ProccdThisTurn`, as the player turn it fired in.
    pub lullaby_turn: Option<crate::TurnStamp>,
    /// v0.115.0 `LullabyPower.Data.paidCompletions`: bit `n` = the three-note
    /// completion after `n` losses has paid. Valid in [`Self::lullaby_turn`].
    pub lullaby_paid: u32,
    /// v0.115.0: the `ShowOffPower` instances whose Shot is under way.
    pub show_off: SmallVec<[ShowOffShot; 1]>,
    /// The card whose current play has begun an arrow attack command (see
    /// [`attack_skipped`]); cleared at every play start.
    pub attacked_card: Option<CardUid>,
}

/// Index of a melody note in the per-note arrays.
#[must_use]
pub const fn note_index(tag: CardTag) -> Option<usize> {
    match tag {
        CardTag::Wah => Some(0),
        CardTag::Cho => Some(1),
        CardTag::Ki => Some(2),
        _ => None,
    }
}

/// Whether the v0.113.0 Fool mechanics run in this combat.
#[inline]
#[must_use]
pub fn enabled(state: &CombatState) -> bool {
    state.game_version >= crate::GameVersion::V0_113_0
}

/// The Fool state, if any mechanic has created it.
#[inline]
#[must_use]
pub fn fool(state: &CombatState) -> Option<&FoolState> {
    state.player.fool.as_deref()
}

/// The Fool state, created on first use.
pub fn fool_mut(state: &mut CombatState) -> &mut FoolState {
    state.player.fool.get_or_insert_with(Box::default)
}

// ───────────────────────────── arrows ─────────────────────────────

/// `ArrowCmd.GainArrowSlot` / `PlayerCombatState.GainArrow`.
pub fn gain_arrow_slot(state: &mut CombatState) {
    fool_mut(state).arrows.push(ArrowSlot::NEW);
}

fn arrow_slot_count_raw(state: &CombatState) -> usize {
    fool(state).map_or(0, |f| f.arrows.len())
}

/// `PlayerCombatState.Arrows.Count` (every status).
#[must_use]
pub fn arrow_slot_count(state: &CombatState) -> usize {
    arrow_slot_count_raw(state) + usize::from(shoot_slot_pending(state))
}

/// `ArrowCmd.GetAvailableArrowCount`.
#[must_use]
pub fn available_arrow_count(state: &CombatState) -> i32 {
    let pending = i32::from(shoot_slot_pending(state));
    pending
        + fool(state).map_or(0, |f| {
            f.arrows
                .iter()
                .filter(|a| a.status == ArrowStatus::Retrieved)
                .count() as i32
        })
}

/// `ArrowCmd.PlayerHasAnyArrows`.
#[must_use]
pub fn player_has_any_arrows(state: &CombatState) -> bool {
    shoot_slot_pending(state) || next_arrow(state).is_some()
}

/// `ArrowCmd.TryGetNextArrowToShoot`: the LAST available arrow.
#[must_use]
pub fn next_arrow(state: &CombatState) -> Option<usize> {
    fool(state)?
        .arrows
        .iter()
        .rposition(|a| a.status == ArrowStatus::Retrieved)
}

/// The player's `ImpaledPower` uid on `creature`, if it is impaled.
#[must_use]
pub fn impaled_power_uid(state: &CombatState, creature: CreatureUid) -> Option<crate::PowerUid> {
    let c = crate::creature_by_id(&state.creatures, creature.0)?;
    c.powers.iter().copied().find(|u| {
        state
            .powers
            .get_by_id(u.0)
            .is_some_and(|p| p.kind == PowerKind::Impaled)
    })
}

/// `ArrowCmd.CreatureIsImpaledByArrow` (and, in single player,
/// `CreatureIsImpaledByPlayersArrow`).
#[must_use]
pub fn creature_is_impaled(state: &CombatState, creature: CreatureUid) -> bool {
    impaled_power_uid(state, creature).is_some()
}

/// `ImpaledPower.HitCounter` of the player's instance on `creature`.
#[must_use]
pub fn impaled_hit_counter(state: &CombatState, creature: CreatureUid) -> Option<i32> {
    let uid = impaled_power_uid(state, creature)?;
    state.powers.get_by_id(uid.0).map(|p| p.counter)
}

/// Arrows currently stuck in `creature` (`ImpaledPower.Arrows.Count`).
#[must_use]
pub fn arrows_in(state: &CombatState, creature: CreatureUid) -> usize {
    fool(state)
        .and_then(|f| f.impaled.iter().find(|(c, _)| *c == creature))
        .map_or(0, |(_, a)| a.len())
}

pub(crate) fn is_alive(state: &CombatState, creature: CreatureUid) -> bool {
    crate::creature_by_id(&state.creatures, creature.0).is_some_and(|c| c.current_hp > 0)
}

/// `ArrowCmd.TryShootArrow`: mark the next arrow `Away` and run
/// `Hook.AfterArrowShot` (which fires even when there is no arrow).
/// `from_card` is whether the shot has a card source. Returns the slot.
pub fn try_shoot_arrow(state: &mut CombatState, from_card: bool) -> Option<usize> {
    let source = if from_card {
        crate::calc::CardSource::Resolving.uid(state)
    } else {
        None
    };
    try_shoot_arrow_from(state, from_card, source)
}

/// [`try_shoot_arrow`] with the shooting card stated.
fn try_shoot_arrow_from(
    state: &mut CombatState,
    from_card: bool,
    source: Option<CardUid>,
) -> Option<usize> {
    sync_shoot_slot(state);
    let slot = next_arrow(state);
    if let Some(i) = slot {
        fool_mut(state).arrows[i].status = ArrowStatus::Away;
        if crate::event_log::armed(state) {
            crate::event_log::record(state, crate::event_log::EventLogEntry::ArrowShot);
        }
    }
    after_arrow_shot(state, slot, from_card);
    if let (Some(_), Some(card)) = (slot, source) {
        show_off_after_arrow_shot(state, card);
    }
    slot
}

/// One arrow attack command's damage: `hits` hits of `base` from the player
/// to `target` with `Move | FromArrow`, wrapped in the Aim / Quietus
/// `BeforeAttack` latch and `AfterAttack` spend. Returns the total HP loss.
pub fn arrow_attack(state: &mut CombatState, target: CreatureUid, base: i32, hits: u32) -> i32 {
    arrow_attack_from(state, target, base, hits, crate::calc::CardSource::Resolving)
}

/// [`arrow_attack`] for a command whose card source is stated (`src`).
pub fn arrow_attack_from(
    state: &mut CombatState,
    target: CreatureUid,
    base: i32,
    hits: u32,
    src: crate::calc::CardSource,
) -> i32 {
    begin_arrow_attack_from(state, src);
    let dislike = latch_dislike_you(state, target);
    let card = src.inst(state).map(|c| c.card_id);
    // Frame drive (Phase 2.5): the hits through `Frame::Attack`.
    if state.host.drive.frames() {
        let atk = crate::attack::Attack::single(target)
            .per_hit(base)
            .hits(hits)
            .arrow();
        if let Some(total) =
            crate::exec::attack_framed(state, atk, crate::exec::HitCard::Fixed(card))
        {
            end_arrow_attack(state);
            spend_dislike_you(state, dislike);
            return total;
        }
    }
    let mut total = 0;
    for _ in 0..hits {
        if !is_alive(state, target) {
            break;
        }
        total += crate::damage::apply_damage(
            state,
            CreatureRef::Player,
            target,
            base,
            ValueProps::MOVE.union(ValueProps::FROM_ARROW),
            card,
        );
    }
    end_arrow_attack(state);
    spend_dislike_you(state, dislike);
    total
}

/// v0.115.0 `DislikeYouPower.BeforeAttack`: the power on `target` latches the
/// first powered `FromArrow` command aimed at its owner alone
/// (`command.SingleTarget == Owner`). Returns the latched instance for
/// [`spend_dislike_you`]. A command at several enemies or at a random one
/// takes the multiplier (`ModifyDamageMultiplicative` never asks which
/// command it is) and latches nothing. Before v0.115.0 the power never
/// watched attacks and left at the end of the player's turn.
#[must_use]
pub fn latch_dislike_you(state: &CombatState, target: CreatureUid) -> Option<crate::PowerUid> {
    if state.game_version < crate::GameVersion::V0_115_0 {
        return None;
    }
    let c = crate::creature_by_id(&state.creatures, target.0)?;
    c.powers.iter().copied().find(|u| {
        state
            .powers
            .get_by_id(u.0)
            .is_some_and(|p| p.kind == PowerKind::DislikeYou)
    })
}

/// v0.115.0 `DislikeYouPower.AfterAttack` of the latched command: the power
/// removes itself.
pub fn spend_dislike_you(state: &mut CombatState, latched: Option<crate::PowerUid>) {
    if let Some(uid) = latched {
        if state.powers.get_by_id(uid.0).is_some() {
            state.drop_power(uid.0);
        }
    }
}

/// `AimPower.BeforeAttack` / `QuietusPower.BeforeAttack` for a player
/// `Move | FromArrow` attack command. Call [`end_arrow_attack`] after it.
/// Card-lane attacks that carry `FromArrow` without going through
/// [`shoot_arrow_at_target`] (BlossomShot, RainShot, ...) bracket their
/// damage with this pair too.
pub fn begin_arrow_attack(state: &mut CombatState) {
    begin_arrow_attack_from(state, crate::calc::CardSource::Resolving);
}

/// [`begin_arrow_attack`] for a command whose card source is stated
/// (`src`; a card body's [`crate::card_cx::CardCx`]). Opens the command's
/// [`crate::attack::AttackRec`] (or joins the open one as a nested command)
/// and takes its latches: Aim's start amount and source when no command is
/// latched and no spent Aim instance stands, and Quietus.
pub fn begin_arrow_attack_from(state: &mut CombatState, src: crate::calc::CardSource) {
    let aim = player_power_amount(state, PowerKind::Aim);
    let quietus = player_power_amount(state, PowerKind::Quietus) > 0;
    let card = src.uid(state);
    let spent_live = live_aim_spent(state);
    let f = fool_mut(state);
    if card.is_some() {
        f.attacked_card = card;
    }
    let t = &mut state.attacks;
    let _ = t.open(card);
    // v0.115.0 `ShowOffPower.BeforeAttack`: the shooting card's first command.
    let depth = t.depth();
    if let Some(f) = state.player.fool.as_deref_mut() {
        for s in &mut f.show_off {
            if s.command_depth == 0 && card == Some(s.source) {
                s.command_depth = depth;
            }
        }
    }
    let t = &mut state.attacks;
    if t.latches().aim.is_none() && aim > 0 && spent_live.is_none() {
        t.latch_aim(aim, card);
    }
    if quietus {
        t.latch_quietus();
    }
    t.begin_hits();
}

/// The resolving Attack card's play issues no `AttackCommand` after all
/// (Nail on a target without an arrow in it; `ShootArrowAtTarget` on a dead
/// target or with an empty quiver). Rust latches Vigor and Gigantification at
/// play start (`hooks::latch_vigor_at_play_start`), but C# latches them in
/// `BeforeAttack`, which never runs here, so the latches are released
/// unspent — unless this play already began an arrow attack, whose latch
/// stands.
pub fn attack_skipped(state: &mut CombatState) {
    attack_skipped_from(state, crate::calc::CardSource::Resolving);
}

/// [`attack_skipped`] for a play whose card source is stated (`src`).
pub fn attack_skipped_from(state: &mut CombatState, src: crate::calc::CardSource) {
    let Some(card) = src.uid(state) else {
        return;
    };
    if fool(state).is_some_and(|f| f.attacked_card == Some(card)) {
        return;
    }
    state.player.attack_command_suppressed_this_play = true;
    if state.player.vigor_latch_card == Some(card) {
        state.player.vigor_latch_card = None;
        let vigor: SmallVec<[crate::PowerUid; 2]> = state
            .player_power_uids()
            .into_iter()
            .filter(|u| {
                state
                    .powers
                    .get_by_id(u.0)
                    .is_some_and(|p| p.kind == PowerKind::Vigor)
            })
            .collect();
        for u in vigor {
            if let Some(p) = state.powers.get_mut_by_id(u.0) {
                p.counter = 0;
            }
        }
    }
    let card_i32 = i32::try_from(card.0.get()).unwrap_or(i32::MAX);
    let giants: SmallVec<[crate::PowerUid; 2]> = state.player_power_uids().into_iter().collect();
    for u in giants {
        if let Some(p) = state.powers.get_mut_by_id(u.0) {
            if p.kind == PowerKind::Gigantification && p.counter == card_i32 {
                p.counter = 0;
            }
        }
    }
}

/// `AimPower.ModifyDamageAdditive`'s source guard: while a command is
/// latched, damage whose card source (the resolving card) is not the latched
/// command's `ModelSource` gets no Aim (`commandToModify != null &&
/// cardSource != null && cardSource != commandToModify.ModelSource`).
#[must_use]
pub fn aim_blocked_for_source(state: &CombatState) -> bool {
    aim_blocked_for_card_source(state, crate::calc::CardSource::Resolving)
}

/// [`aim_blocked_for_source`] for an explicit card source `src` (the damage
/// fold's [`crate::calc::CardSource`]); the source is read at the same points.
#[must_use]
pub fn aim_blocked_for_card_source(state: &CombatState, src: crate::calc::CardSource) -> bool {
    if fool(state).is_none() {
        return false;
    }
    if let Some((_, source, _)) = live_aim_spent(state) {
        return match src.uid(state) {
            Some(card) => source != Some(card),
            None => false,
        };
    }
    let latch = state.attacks.latches();
    if latch.aim.is_none() {
        return false;
    }
    match src.uid(state) {
        Some(source) => latch.aim_source != Some(source),
        None => false,
    }
}

/// The player's Aim power instance id.
fn aim_power_id(state: &CombatState) -> Option<core::num::NonZeroU32> {
    state
        .player_power_uids()
        .into_iter()
        .find(|u| {
            state
                .powers
                .get_by_id(u.0)
                .is_some_and(|p| p.kind == PowerKind::Aim)
        })
        .map(|u| u.0)
}

/// [`FoolState::aim_spent`] while its Aim instance still stands.
#[must_use]
pub fn live_aim_spent(
    state: &CombatState,
) -> Option<(core::num::NonZeroU32, Option<CardUid>, i32)> {
    let spent = fool(state)?.aim_spent?;
    (aim_power_id(state) == Some(spent.0)).then_some(spent)
}

/// `AimPower.AfterAttack` (spend the latched start amount) and
/// `QuietusPower.AfterAttack` (remove itself) for the latched command.
pub fn end_arrow_attack(state: &mut CombatState) {
    let _ = fool_mut(state);
    show_off_after_attack(state);
    // The outermost command retires its record and hands the latches out.
    let Some(latches) = state.attacks.close() else {
        return;
    };
    let source = latches.aim_source;
    let quietus = latches.quietus;
    if let Some(spent) = latches.aim {
        let id = aim_power_id(state);
        reduce_player_power(state, PowerKind::Aim, spent);
        // Aim gained during the attack keeps the instance alive with its
        // latch still set (C# never clears `commandToModify`).
        if id.is_some() && aim_power_id(state) == id {
            fool_mut(state).aim_spent = id.map(|id| (id, source, spent));
        }
    }
    if quietus {
        remove_player_power(state, PowerKind::Quietus);
    }
}

/// `ArrowCmd.ShootArrowAtTarget(target, player, attackCommand, ctx)`: shoot
/// the next arrow and, if there was one, run the attack and impale.
/// Returns whether an arrow was shot (`false`: dead target or empty quiver,
/// and then NO attack happens).
pub fn shoot_arrow_at_target(
    state: &mut CombatState,
    target: CreatureUid,
    base: i32,
    hits: u32,
) -> bool {
    shoot_arrow_at_target_from(state, target, base, hits, crate::calc::CardSource::Resolving)
}

/// [`shoot_arrow_at_target`] for a shot whose card source is stated (`src`).
pub fn shoot_arrow_at_target_from(
    state: &mut CombatState,
    target: CreatureUid,
    base: i32,
    hits: u32,
    src: crate::calc::CardSource,
) -> bool {
    let Some(slot) = try_shoot_at_living_target_from(state, target, src) else {
        return false;
    };
    arrow_attack_from(state, target, base, hits, src);
    crate::hooks::grant_latched_skittish(state);
    impale(state, target, slot);
    true
}

/// `ArrowCmd.ShootArrowAtTarget(target, player, ctx, card, actionToPerform)`:
/// like [`shoot_arrow_at_target`] with an arbitrary action in place of the
/// attack (run between the shot and the impale).
pub fn shoot_arrow_at_target_with(
    state: &mut CombatState,
    target: CreatureUid,
    action: impl FnOnce(&mut CombatState),
) -> bool {
    let Some(slot) = try_shoot_at_living_target(state, target) else {
        return false;
    };
    action(state);
    // `ArrowCmd.ImpaleTarget` awaits `attackCommand.Execute` first, whose
    // `Hook.AfterAttack` grants Skittish's block before `AfterArrowImpaled`
    // (Explosive Arrows) hits (lockstep seed LS00608, Phantasmal Gardener).
    crate::hooks::grant_latched_skittish(state);
    impale(state, target, slot);
    true
}

/// Start a targeted shot and record a skipped attack when no shot can be made.
pub fn try_shoot_at_living_target(state: &mut CombatState, target: CreatureUid) -> Option<usize> {
    try_shoot_at_living_target_from(state, target, crate::calc::CardSource::Resolving)
}

/// [`try_shoot_at_living_target`] for a shot whose card source is stated.
pub fn try_shoot_at_living_target_from(
    state: &mut CombatState,
    target: CreatureUid,
    src: crate::calc::CardSource,
) -> Option<usize> {
    if !enabled(state) || !is_alive(state, target) {
        attack_skipped_from(state, src);
        return None;
    }
    let source = src.uid(state);
    let slot = try_shoot_arrow_from(state, source.is_some(), source);
    if slot.is_none() {
        attack_skipped_from(state, src);
    }
    slot
}

/// The tail of `ArrowCmd.ImpaleTarget` after the attack: ensure the
/// player's `ImpaledPower` (amount 1, `HitCounter` 3), add the arrow, run
/// `Hook.AfterArrowImpaled`, then destroy a Quietus arrow or — if the attack
/// killed the target — dislodge it right back.
pub fn impale(state: &mut CombatState, target: CreatureUid, slot: usize) {
    let alive = is_alive(state, target);
    if alive && impaled_power_uid(state, target).is_none() {
        crate::card_effects::apply_power_to_creature_with_applier(
            state,
            target,
            PowerKind::Impaled,
            1,
            state.player.creature_uid,
        );
        if let Some(uid) = impaled_power_uid(state, target) {
            if let Some(p) = state.powers.get_mut_by_id(uid.0) {
                p.counter = IMPALED_HITS;
            }
        }
    }
    {
        let f = fool_mut(state);
        let slot_u8 = slot as u8;
        if let Some((_, list)) = f.impaled.iter_mut().find(|(c, _)| *c == target) {
            list.push(slot_u8);
        } else {
            let mut list = SmallVec::new();
            list.push(slot_u8);
            f.impaled.push((target, list));
        }
    }
    after_arrow_impaled(state);
    let destroy = fool(state).is_some_and(|f| f.arrows[slot].destroy_after_impaled);
    if destroy {
        // `DestroyArrow`: a live target drops it (`ForceRemoveArrow`, which
        // removes the power once empty); the slot is destroyed either way.
        // On a dead target C# skips `ForceRemoveArrow`, but there the arrow
        // only ever sat in an `ImpaledPower` that `PowerCmd.Apply` could not
        // attach (`CanReceivePowers`), so nothing is left in the corpse.
        if fool(state).is_some_and(|f| f.arrows[slot].status != ArrowStatus::Destroyed) {
            remove_arrow_from(state, target, slot);
            if is_alive(state, target) {
                remove_impaled_if_no_arrows(state, target);
            }
            fool_mut(state).arrows[slot].status = ArrowStatus::Destroyed;
        }
    } else if !is_alive(state, target)
        && fool(state).is_some_and(|f| {
            f.impaled
                .iter()
                .any(|(c, l)| *c == target && l.contains(&(slot as u8)))
        })
    {
        dislodge_first(state, target);
    }
}

fn remove_arrow_from(state: &mut CombatState, target: CreatureUid, slot: usize) {
    let f = fool_mut(state);
    if let Some(i) = f.impaled.iter().position(|(c, _)| *c == target) {
        f.impaled[i].1.retain(|s| usize::from(*s) != slot);
        if f.impaled[i].1.is_empty() {
            f.impaled.remove(i);
        }
    }
}

/// `ImpaledPower.RemoveIfNoArrows`.
fn remove_impaled_if_no_arrows(state: &mut CombatState, target: CreatureUid) {
    if arrows_in(state, target) == 0 {
        if let Some(uid) = impaled_power_uid(state, target) {
            state.drop_power(uid.0);
        }
    }
}

/// `ArrowCmd.DislodgeArrow(combatState, impaled, ...)`: pop the FIRST arrow
/// stuck in `target`. A `DestroyAfterImpaled` arrow is destroyed silently;
/// otherwise `Hook.AfterArrowDislodged` runs and the arrow is retrieved.
/// Does NOT remove an emptied `ImpaledPower` (callers do, as in C#).
#[allow(deprecated, clippy::disallowed_methods)] // I-D1 legacy card-source read (Phase 1.7)
pub fn dislodge_first(state: &mut CombatState, target: CreatureUid) {
    dislodge_first_from(state, target, crate::card_effects::resolving_card_uid(state));
}

fn dislodge_first_from(state: &mut CombatState, target: CreatureUid, source: Option<CardUid>) {
    let slot = {
        let f = fool_mut(state);
        let Some(i) = f.impaled.iter().position(|(c, _)| *c == target) else {
            return;
        };
        let slot = usize::from(f.impaled[i].1.remove(0));
        if f.impaled[i].1.is_empty() {
            f.impaled.remove(i);
        }
        slot
    };
    if fool(state).is_some_and(|f| f.arrows[slot].destroy_after_impaled) {
        fool_mut(state).arrows[slot].status = ArrowStatus::Destroyed;
        return;
    }
    after_arrow_dislodged(state, source);
    let a = &mut fool_mut(state).arrows[slot];
    a.status = ArrowStatus::Retrieved;
    a.destroy_after_impaled = false;
}

/// `ArrowCmd.DislodgeArrow(target, player, ...)` (the card-facing form):
/// dislodge one arrow, then drop the emptied `ImpaledPower`.
pub fn dislodge_arrow(state: &mut CombatState, target: CreatureUid) {
    if arrows_in(state, target) == 0 {
        return;
    }
    dislodge_first(state, target);
    remove_impaled_if_no_arrows(state, target);
}

/// `ImpaledPower.DislodgeAllArrows` + `PowerCmd.Remove`.
#[allow(deprecated, clippy::disallowed_methods)] // I-D1 legacy card-source read (Phase 1.7)
pub fn dislodge_all(state: &mut CombatState, target: CreatureUid) {
    dislodge_all_from(state, target, crate::card_effects::resolving_card_uid(state));
}

fn dislodge_all_from(state: &mut CombatState, target: CreatureUid, source: Option<CardUid>) {
    while arrows_in(state, target) > 0 {
        dislodge_first_from(state, target, source);
    }
    if let Some(uid) = impaled_power_uid(state, target) {
        state.drop_power(uid.0);
    }
}

/// `ImpaledPower.AfterDamageReceived`: a powered attack hit from the
/// applier (the player) on the impaled creature ticks `HitCounter`; at 0 it
/// resets to 3, dislodges one arrow and drops an emptied power.
#[allow(deprecated, clippy::disallowed_methods)] // I-D1 legacy card-source read (Phase 1.7)
pub fn on_damage_received(
    state: &mut CombatState,
    target: CreatureUid,
    dealer: CreatureRef,
    props: ValueProps,
) {
    // `source.Owner.Creature == Applier`: the card's owner, so the Osty's
    // card attacks (`AttackCommand.FromOsty(osty, card)`) count too (LS11458:
    // Poke).
    let osty_card = matches!(dealer, CreatureRef::Enemy(u) if state.player.pet_uid == Some(u))
        && crate::card_effects::resolving_card_uid(state).is_some();
    if (dealer != CreatureRef::Player && !osty_card) || !props.is_powered() {
        return;
    }
    let Some(uid) = impaled_power_uid(state, target) else {
        return;
    };
    let fire = match state.powers.get_mut_by_id(uid.0) {
        Some(p) => {
            p.counter -= 1;
            if p.counter <= 0 {
                p.counter = IMPALED_HITS;
                true
            } else {
                false
            }
        }
        None => false,
    };
    if fire {
        dislodge_first(state, target);
        remove_impaled_if_no_arrows(state, target);
    }
}

/// `ImpaledPower.AfterDeath`: the impaled creature died while the player
/// lives → every arrow comes back and the power goes.
pub fn on_creature_death(state: &mut CombatState, dead: CreatureUid, source: Option<CardUid>) {
    if fool(state).is_none() || state.player.current_hp <= 0 {
        return;
    }
    if arrows_in(state, dead) > 0 || impaled_power_uid(state, dead).is_some() {
        dislodge_all_from(state, dead, source);
    }
}

/// `CreatureCmd.Escape` dislodges every arrow from the fleeing creature.
pub fn on_creature_escape(state: &mut CombatState, fled: CreatureUid) {
    if fool(state).is_some() && arrows_in(state, fled) > 0 {
        dislodge_all(state, fled);
    }
}

/// `CardPile.AddInternal`: a `Shoot` card entering a combat pile gives a
/// character with no base arrow slots and no arrows its first slot. Every
/// combat card lives in the card arena from the moment it enters a pile, so
/// "a Shoot card was ever added" is "the arena holds a Shoot card"; the slot
/// is granted lazily here (and read virtually by the getters) instead of at
/// each of the engine's many card-creation sites.
#[must_use]
///
/// The Fool's own `BaseArrowSlotCount` (1) slot, which `PlayerCombatState`
/// builds when combat starts, is likewise granted on first use.
pub fn shoot_slot_pending(state: &CombatState) -> bool {
    enabled(state)
        && arrow_slot_count_raw(state) == 0
        && (state.player.character == Some(crate::potions::CharacterId::Fool)
            || state.cards.holds_shoot_tag())
}

/// Materialise a pending [`shoot_slot_pending`] slot.
pub fn sync_shoot_slot(state: &mut CombatState) {
    if shoot_slot_pending(state) {
        gain_arrow_slot(state);
    }
}

// ───────────────────────────── arrow hooks ─────────────────────────────

/// `Hook.AfterArrowShot`: player powers (Quietus), then cards
/// (WhistlingArrows in the discard pile returns to hand).
fn after_arrow_shot(state: &mut CombatState, slot: Option<usize>, from_card: bool) {
    // `CoveringFirePower.AfterArrowShot`: a shot of the owner's with a card
    // source gives every OTHER living player Amount block, Unpowered. It
    // never reads `arrow`, so a shot with no arrow left still gives it.
    if from_card {
        let block = player_power_amount(state, PowerKind::CoveringFire);
        if block > 0 {
            crate::coop::each_other_player(state, |state| {
                let _ = crate::card_effects::gain_block_player_unpowered(state, block);
            });
        }
    }
    let Some(slot) = slot else {
        return;
    };
    // v0.114.0 removed `QuietusPower.AfterArrowShot`: arrows are no longer
    // destroyed.
    if from_card
        && state.game_version < crate::GameVersion::V0_114_0
        && player_power_amount(state, PowerKind::Quietus) > 0
    {
        fool_mut(state).arrows[slot].destroy_after_impaled = true;
    }
    let whistling: SmallVec<[CardUid; 2]> = state
        .player
        .discard
        .iter()
        .copied()
        .filter(|u| card_id_of(state, *u) == Some(CardId::WhistlingArrows))
        .collect();
    for uid in whistling {
        state.move_card_to_hand(uid);
    }
}

/// `Hook.AfterArrowImpaled`: ExplosiveArrows deals its Amount, Unpowered, to
/// every hittable enemy.
fn after_arrow_impaled(state: &mut CombatState) {
    let amount = player_power_amount(state, PowerKind::ExplosiveArrows);
    if amount > 0 {
        // The explosion has no card source, so a `ShowOffPower` still inside
        // its Shot's command (RainShot impales before its `AttackContext`
        // closes) does not count these kills (`source == shotSource`).
        let shots = core::mem::take(&mut fool_mut(state).show_off);
        crate::card_effects::deal_damage_to_all_alive_enemies(
            state,
            amount,
            ValueProps::UNPOWERED,
            None,
        );
        fool_mut(state).show_off = shots;
    }
}

/// `EpicRetrieval` `EnergyVar(3)` (v0.113.0 `Cards/EpicRetrieval.cs`): the
/// energy its `AfterArrowDislodged` gains when it is the dislodging source
/// (4 upgraded).
pub const EPIC_RETRIEVAL_ENERGY: i32 = 3;

/// `Hook.AfterArrowDislodged` for a player arrow: Yah (energy; once per turn
/// before v0.115.0), Twine (block), EpicRetrieval (energy when it is the source).
fn after_arrow_dislodged(state: &mut CombatState, source: Option<CardUid>) {
    // YahPower: `triggeredThisTurn` lives in the instance's counter as the
    // player turn it fired. `BeforeSideTurnStart` resets it on every player
    // turn, an extra one included, which bumps `TurnNumber` but not the round
    // (LS04869 step 733: after a Pael's Eye turn Yah paid no energy).
    let round = i32::from(state.turn_number());
    // v0.115.0 dropped `triggeredThisTurn`: every dislodged arrow pays.
    let every_time = state.game_version >= crate::GameVersion::V0_115_0;
    let mut yah_energy = 0;
    for uid in state.player_power_uids() {
        if let Some(p) = state.powers.get_mut_by_id(uid.0) {
            if p.kind == PowerKind::Yah && p.amount > 0 && every_time {
                yah_energy += p.amount;
            } else if p.kind == PowerKind::Yah && p.amount > 0 && p.counter != round {
                p.counter = round;
                yah_energy += p.amount;
            }
        }
    }
    if yah_energy > 0 {
        state.gain_energy(yah_energy);
    }
    if crate::relic_effects::helpers::player_owns_relic(state, crate::RelicKind::Twine) {
        crate::card_effects::gain_block_player_unpowered(state, 4);
    }
    if let Some(uid) = source {
        if let Some(c) = state.cards.get(uid.0.get() as usize - 1) {
            if c.card_id == CardId::EpicRetrieval {
                // `EpicRetrieval.cs`: `EnergyVar(3)`, `OnUpgrade` +1.
                let energy = if c.upgraded {
                    EPIC_RETRIEVAL_ENERGY + 1
                } else {
                    EPIC_RETRIEVAL_ENERGY
                };
                state.gain_energy(energy);
            }
        }
    }
}

// ───────────────────────────── melody ─────────────────────────────

fn turn_stamp(state: &CombatState) -> (crate::TurnStamp, bool) {
    (state.turn_stamp(), state.side == Side::Player)
}

fn melody_now(state: &CombatState) -> Option<&MelodyTurn> {
    let m = &fool(state)?.melody;
    (m.stamp == Some(turn_stamp(state))).then_some(m)
}

fn melody_now_mut(state: &mut CombatState) -> &mut MelodyTurn {
    let stamp = turn_stamp(state);
    let m = &mut fool_mut(state).melody;
    if m.stamp != Some(stamp) {
        *m = MelodyTurn {
            stamp: Some(stamp),
            ..MelodyTurn::default()
        };
    }
    m
}

fn card_tags_of(state: &CombatState, uid: CardUid) -> CardTags {
    state
        .cards
        .get(uid.0.get() as usize - 1)
        .map_or(CardTags::NONE, |c| c.tags)
}

pub(crate) fn card_id_of(state: &CombatState, uid: CardUid) -> Option<CardId> {
    state.cards.get(uid.0.get() as usize - 1).map(|c| c.card_id)
}

/// `History.CardPlayStarted` for one play iteration of `card`.
#[inline]
pub fn note_play_started(state: &mut CombatState, card: CardUid) {
    // Inline guard: the body's own opening early return, tested here so the
    // common no-op skips the out-of-line call. The body still tests it.
    if enabled(state) {
        note_play_started_body(state, card);
    }
}

#[inline(never)]
fn note_play_started_body(state: &mut CombatState, card: CardUid) {
    if !enabled(state) {
        return;
    }
    if let Some(f) = state.player.fool.as_deref_mut() {
        f.attacked_card = None;
    }
    let tags = card_tags_of(state, card);
    sync_shoot_slot(state);
    // `EncorePower.BeforeCardPlayed` counts the plays that start while it is
    // on the owner; with no Encore the count restarts.
    let encore = state.player_power_amount(PowerKind::Encore) > 0;
    if !tags.has_melody() && state.player.fool.is_none() && !encore {
        return;
    }
    let f = fool_mut(state);
    f.encore_plays = if encore {
        f.encore_plays.saturating_add(1)
    } else {
        0
    };
    f.play_seq = f.play_seq.wrapping_add(1).max(1);
    let seq = f.play_seq;
    f.open_plays.push((seq, card));
    if tags.has_melody() {
        let m = melody_now_mut(state);
        for tag in CardTag::MELODY {
            if tags.contains(tag) {
                let i = note_index(tag).unwrap_or(0);
                m.started[i] = m.started[i].saturating_add(1);
                if m.first_started_seq[i] == 0 {
                    m.first_started_seq[i] = seq;
                }
            }
        }
    }
}

/// `History.CardPlayFinished` for one play iteration of `card`.
#[inline]
pub fn note_play_finished(state: &mut CombatState, card: CardUid) {
    // Inline guard: the body's own opening early return, tested here so the
    // common no-op skips the out-of-line call. The body still tests it.
    if enabled(state) && state.player.fool.is_some() {
        note_play_finished_body(state, card);
    }
}

#[inline(never)]
fn note_play_finished_body(state: &mut CombatState, card: CardUid) {
    if !enabled(state) || state.player.fool.is_none() {
        return;
    }
    let tags = card_tags_of(state, card);
    {
        let f = fool_mut(state);
        if let Some(i) = f.open_plays.iter().rposition(|(_, c)| *c == card) {
            f.last_finished_seq = f.open_plays.remove(i).0;
        }
    }
    let seq = fool(state).map_or(0, |f| f.last_finished_seq);
    show_off_after_card_played(state, card);
    // A play that started before a loss belongs to the lost run.
    let lost = melody_now(state)
        .and_then(|m| m.lost.last())
        .is_some_and(|l| seq != 0 && seq <= l.end_seq);
    if tags.has_melody() && !lost {
        let m = melody_now_mut(state);
        m.melody_cards_finished = m.melody_cards_finished.saturating_add(1);
        for tag in CardTag::MELODY {
            if tags.contains(tag) {
                let i = note_index(tag).unwrap_or(0);
                m.finished[i] = m.finished[i].saturating_add(1);
            }
        }
    }
}

/// v0.115.0 `MelodyCmd.LoseAll(player)`: a `MelodiesLostEntry` in the
/// history. The player holds no note afterwards, and the next completion of
/// all three is a new one.
pub fn lose_all_melodies(state: &mut CombatState) {
    if !enabled(state) {
        return;
    }
    let end_seq = fool_mut(state).play_seq;
    let m = melody_now_mut(state);
    let run = LostMelodies {
        first_started_seq: m.first_started_seq,
        end_seq,
    };
    m.lost.push(run);
    m.finished = [0; 3];
    m.melody_cards_finished = 0;
    m.started = [0; 3];
    m.first_started_seq = [0; 3];
}

/// `MelodyWalk.Resets` of a full walk: how many times the player lost their
/// melodies this turn.
#[must_use]
pub fn melody_resets(state: &CombatState) -> u32 {
    melody_now(state).map_or(0, |m| m.lost.len() as u32)
}

/// v0.115.0 `MelodyCmd.AllMelodiesCompletion`: which completion of all three
/// notes this is (the number of losses before it), or `None` while a note is
/// missing. `seq` is the `cardPlay` the caller is judging: the notes held
/// before it plus its own. `seq` 0 (no play) walks the whole turn, the
/// `AllMelodiesCompletion(Player)` overload.
#[must_use]
pub fn all_melodies_completion(state: &CombatState, seq: u32) -> Option<u32> {
    let m = melody_now(state)?;
    let current = (m.lost.len(), m.first_started_seq);
    let (resets, firsts) = if seq == 0 {
        current
    } else {
        m.lost
            .iter()
            .position(|l| seq <= l.end_seq)
            .map_or(current, |i| (i, m.lost[i].first_started_seq))
    };
    firsts
        .iter()
        .all(|&f| f != 0 && (seq == 0 || f <= seq))
        .then_some(resets as u32)
}

/// The bit of completion `resets` in a paid-completions mask
/// ([`FoolState::lullaby_paid`], the Conductor's Baton's relic counter).
#[must_use]
pub const fn completion_bit(resets: u32) -> u32 {
    1 << if resets < 30 { resets } else { 30 }
}

/// `MelodyCmd.PlayedThisTurn(player, tag)`: finished plays through v0.113,
/// STARTED plays from v0.114.0 (`MelodyCmd.cs:40` reads
/// `History.CardPlaysStarted`), so a card in flight counts.
#[must_use]
pub fn played_this_turn(state: &CombatState, tag: CardTag) -> bool {
    let Some(i) = note_index(tag) else {
        return false;
    };
    let started = state.game_version >= crate::GameVersion::V0_114_0;
    melody_now(state).is_some_and(|m| {
        if started {
            m.started[i] > 0
        } else {
            m.finished[i] > 0
        }
    })
}

/// Finished plays this turn carrying `tag` (`History.CardPlaysFinished`
/// count); 0 for a tag that is not a note. The e2e tokenizer's MELODY token.
#[must_use]
pub fn finished_this_turn(state: &CombatState, tag: CardTag) -> i32 {
    let Some(i) = note_index(tag) else {
        return 0;
    };
    melody_now(state).map_or(0, |m| i32::from(m.finished[i]))
}

/// `MelodyCmd.MelodiesThisTurn`: distinct notes finished this turn.
#[must_use]
pub fn melodies_this_turn(state: &CombatState) -> i32 {
    CardTag::MELODY
        .iter()
        .filter(|t| played_this_turn(state, **t))
        .count() as i32
}

/// `MelodyCmd.MelodyCardsPlayedThisTurn`.
#[must_use]
pub fn melody_cards_played_this_turn(state: &CombatState) -> i32 {
    melody_now(state).map_or(0, |m| i32::from(m.melody_cards_finished))
}

/// Started plays this turn carrying `tag` (`History.CardPlaysStarted`
/// count, as LostLute / Motif read it).
#[must_use]
pub fn started_this_turn(state: &CombatState, tag: CardTag) -> i32 {
    let Some(i) = note_index(tag) else {
        return 0;
    };
    melody_now(state).map_or(0, |m| i32::from(m.started[i]))
}

/// `MelodyCmd.IsFirstPlayThisTurn(cardPlay, tag)` for the innermost open
/// play (the card currently resolving).
#[must_use]
pub fn is_first_play_this_turn(state: &CombatState, tag: CardTag) -> bool {
    let Some(i) = note_index(tag) else {
        return false;
    };
    let Some(f) = fool(state) else {
        return false;
    };
    let Some(&(seq, _)) = f.open_plays.last() else {
        return false;
    };
    melody_now(state).is_some_and(|m| first_in_run(m, i, seq))
}

/// Whether play `seq` is the first of note `i` in its melody run: the turn's
/// only run before v0.115.0.
fn first_in_run(m: &MelodyTurn, i: usize, seq: u32) -> bool {
    m.first_started_seq[i] == seq || m.lost.iter().any(|l| l.first_started_seq[i] == seq)
}

/// Sequence number of the innermost open play, if any.
#[must_use]
pub fn current_play_seq(state: &CombatState) -> Option<u32> {
    fool(state)?.open_plays.last().map(|(s, _)| *s)
}

// ───────────────────────────── power helpers ─────────────────────────────

/// The player's total amount of `kind` (0 when absent).
#[must_use]
pub fn player_power_amount(state: &CombatState, kind: PowerKind) -> i32 {
    state.player_power_amount(kind)
}

/// `PowerCmd.ModifyAmount(power, -by)` on the player's `kind`, removing it
/// at 0.
pub fn reduce_player_power(state: &mut CombatState, kind: PowerKind, by: i32) {
    let mut drop = None;
    for uid in state.player_power_uids() {
        if let Some(p) = state.powers.get_mut_by_id(uid.0) {
            if p.kind == kind {
                p.amount = p.amount.saturating_sub(by);
                if p.amount <= 0 {
                    drop = Some(uid.0);
                }
                break;
            }
        }
    }
    if let Some(pid) = drop {
        state.drop_power(pid);
    }
}

/// `PowerCmd.Remove` on the player's `kind`.
pub fn remove_player_power(state: &mut CombatState, kind: PowerKind) {
    let pids: SmallVec<[core::num::NonZeroU32; 2]> = state
        .player_power_uids()
        .into_iter()
        .filter(|u| state.powers.get_by_id(u.0).is_some_and(|p| p.kind == kind))
        .map(|u| u.0)
        .collect();
    for pid in pids {
        state.drop_power(pid);
    }
}

/// Apply `amount` of `kind` to the player (stacking).
pub fn apply_to_player(state: &mut CombatState, kind: PowerKind, amount: i32) {
    if amount == 0 {
        return;
    }
    if let Some(uid) = state.player.creature_uid {
        crate::card_effects::apply_power_to_creature(state, uid, kind, amount);
    }
}

/// Fold the Fool state into a hasher (MCTS transposition table). Called
/// only when the state exists, so non-Fool hashes are unchanged. The play
/// sequence numbers are bookkeeping, not game state, and are left out
/// (only whether a note's first play happened is folded).
///
/// `latches` is the attack record's latch table
/// ([`crate::attack::AttackTable::latches`]), folded where the `FoolState`
/// fields it replaced were, so hashes are unchanged.
pub fn hash_into<H: core::hash::Hasher>(
    f: &FoolState,
    latches: crate::attack::AttackLatches,
    h: &mut H,
) {
    hash_play_state(f, latches, h, false);
}

pub(crate) fn hash_play_state<H: core::hash::Hasher>(
    f: &FoolState,
    latches: crate::attack::AttackLatches,
    h: &mut H,
    normalize_closed: bool,
) {
    use core::hash::Hash;
    f.arrows.hash(h);
    f.impaled.hash(h);
    let m = &f.melody;
    m.stamp.hash(h);
    m.finished.hash(h);
    m.melody_cards_finished.hash(h);
    m.started.hash(h);
    m.first_started_seq.map(|s| s != 0).hash(h);
    latches.aim.hash(h);
    latches.aim_source.hash(h);
    f.aim_spent.hash(h);
    latches.quietus.hash(h);
    f.stretch_latch.hash(h);
    f.encore_plays.hash(h);
    f.lullaby_turn.hash(h);
    // v0.115.0 state, folded only when a loss, a paid completion or a Shot
    // under ShowOff put something there, so older builds' hashes stand.
    if !m.lost.is_empty() || f.lullaby_paid != 0 || !f.show_off.is_empty() {
        m.lost.len().hash(h);
        if !f.open_plays.is_empty() {
            for l in &m.lost {
                l.first_started_seq.map(|s| s != 0).hash(h);
            }
        }
        f.lullaby_paid.hash(h);
        f.show_off.hash(h);
    }
    (if normalize_closed && f.open_plays.is_empty() {
        None
    } else {
        f.attacked_card
    })
    .hash(h);
}

fn generate_into_hand(state: &mut CombatState, id: CardId, upgraded: bool) {
    if let Some(card) = crate::lookup_card_factory().and_then(|f| f(id, upgraded)) {
        let _ = crate::card_effects::spawn_card_into_hand_with_origin(state, card, true);
    }
}

/// v0.113.0 `GodByrdPower.AfterPlayerTurnStart` (`GodByrdPower.cs`): for
/// the owning player, when `AmountOnTurnStart != 0`, deal `Amount` Unpowered
/// to every hittable enemy, then `PowerCmd.Remove(this)`. The turn-start
/// walk iterates the snapshot taken before the cluster ran, so a GodByrd
/// played this turn (`AmountOnTurnStart == 0`) waits for the next turn.
/// Not a Fool power — any character can evolve Byrdpip — but it lives with
/// the other v0.113.0 turn-start powers.
pub fn god_byrd_after_player_turn_start(
    state: &mut CombatState,
    uid: crate::PowerUid,
    amount: i32,
) {
    if amount == 0 {
        return;
    }
    crate::card_effects::deal_damage_to_all_alive_enemies(
        state,
        amount,
        ValueProps::UNPOWERED,
        None,
    );
    state.drop_power(uid.0);
}

/// `EcstasyPower.AfterPlayerTurnStart`: up to `amount` of the Sadness in
/// hand (`StableShuffle` on `CombatCardSelection`) transform into Joy.
pub fn ecstasy_after_player_turn_start(state: &mut CombatState, amount: i32) {
    if !enabled(state) || amount <= 0 {
        return;
    }
    let mut sad: SmallVec<[CardUid; 10]> = state
        .player
        .hand
        .iter()
        .copied()
        .filter(|u| {
            state
                .cards
                .get(u.0.get() as usize - 1)
                .is_some_and(|c| c.card_id == CardId::Sadness)
        })
        .collect();
    if sad.is_empty() {
        return;
    }
    // Every Sadness sorts equal, and the .NET sort of <= 16 ties keeps them
    // in hand order before the shuffle.
    let version = state.game_version;
    state
        .run_rng
        .combat_card_selection
        .shuffle_for(version, sad.as_mut_slice());
    let take = usize::try_from(amount).unwrap_or(0).min(sad.len());
    for old in sad.into_iter().take(take) {
        if let Some(joy) = crate::lookup_card_factory().and_then(|f| f(CardId::Joy, false)) {
            let _ = crate::card_effects::transform_card_in_place(state, old, joy);
        }
    }
}

/// `TarotCards.All`, in decomp order. All 22 are allowed in a single-player
/// standard run.
pub const TAROT_CARDS: [CardId; 22] = [
    CardId::Judgement,
    CardId::TheFool,
    CardId::TheHighPriestess,
    CardId::TheEmperor,
    CardId::TheEmpress,
    CardId::TheHangedMan,
    CardId::TheHierophant,
    CardId::TheChariot,
    CardId::Justice,
    CardId::TheMagician,
    CardId::TheMoon,
    CardId::TheTower,
    CardId::StrengthCard,
    CardId::Death,
    CardId::Temperance,
    CardId::TheDevil,
    CardId::TheHermit,
    CardId::TheLovers,
    CardId::TheStar,
    CardId::TheSun,
    CardId::TheWorld,
    CardId::WheelOfFortune,
];

/// `EnnuiPower.BeforeHandDraw`: its `Cards` var (the power's `counter`, +1
/// per Ennui card played) of Sadness into hand.
pub fn ennui_before_hand_draw(state: &mut CombatState, sadness: i32) {
    for _ in 0..sadness.max(0) {
        generate_into_hand(state, CardId::Sadness, false);
    }
}

/// `MythicFormPower.BeforeHandDraw`: `amount` random tarots
/// (`CombatCardSelection.NextItem`), the first `upgraded` (its `Upgraded`
/// var, the power's `counter`) of them upgraded.
pub fn mythic_form_before_hand_draw(state: &mut CombatState, amount: i32, upgraded: i32) {
    // v0.114.0 `MythicFormPower`: no `Upgraded` var; the tarots never upgrade.
    let upgraded = if state.game_version >= crate::GameVersion::V0_114_0 {
        0
    } else {
        upgraded
    };
    for i in 0..amount.max(0) {
        let idx = state
            .run_rng
            .combat_card_selection
            .next_int_exclusive(0, TAROT_CARDS.len() as i32) as usize;
        generate_into_hand(state, TAROT_CARDS[idx], i < upgraded);
    }
}

/// `MelodyCmd.IsFirstPlayThisTurn(cardPlay, tag)` for the play that just
/// finished (the `cardPlay` of `AfterCardPlayed`).
#[must_use]
pub fn finished_play_was_first(state: &CombatState, tag: CardTag) -> bool {
    play_was_first(state, tag, fool(state).map_or(0, |f| f.last_finished_seq))
}

fn play_was_first(state: &CombatState, tag: CardTag, seq: u32) -> bool {
    let Some(i) = note_index(tag) else {
        return false;
    };
    seq != 0 && melody_now(state).is_some_and(|m| first_in_run(m, i, seq))
}

/// LostLute / Motif: how many of the card's melody notes count as new.
/// Before v0.115.0, those with exactly one started play this turn
/// (`History.CardPlaysStarted.Count(..) == 1`); since, those this play is the
/// first of (`MelodyCmd.IsFirstPlayOfMelody`).
fn first_note_count(state: &CombatState, tags: crate::cards::CardTags, seq: u32) -> i32 {
    let by_play = state.game_version >= crate::GameVersion::V0_115_0;
    CardTag::MELODY
        .iter()
        .filter(|t| {
            tags.contains(**t)
                && if by_play {
                    play_was_first(state, **t, seq)
                } else {
                    started_this_turn(state, **t) == 1
                }
        })
        .count() as i32
}

/// The Fool power kinds [`after_card_played_power`] has an arm for.
pub const AFTER_CARD_PLAYED_KINDS: [PowerKind; 6] = [
    PowerKind::SongPath,
    PowerKind::ViolentChord,
    PowerKind::Lullaby,
    PowerKind::Motif,
    PowerKind::LostLute,
    // v0.114.0 only (`TunePower.AfterCardPlayed`); a no-op arm before.
    PowerKind::Tune,
];

/// The listeners a surfaced Lost Lute / Motif select holds back. C#
/// `Hook.AfterCardPlayed` awaits each listener in `IterateHookListeners`
/// order, so every seated-player power after the one that opened the select
/// waits for the answer: the Fool powers, Calamity, Stretch, Serpent Form,
/// Panache, and (audit A-3) Storm, Haunt, Juggling, Black Hole, Tender and
/// the player lanes' Rage, Afterimage, Monologue, Devour Life, Subroutine,
/// Pale Blue Dot and Master Planner (each `AfterCardPlayed` in v0.114.0).
#[must_use]
pub fn walk_defers(kind: PowerKind) -> bool {
    AFTER_CARD_PLAYED_KINDS.contains(&kind) || walk_defers_extra(kind) || lane_defers(kind)
}

fn walk_defers_extra(kind: PowerKind) -> bool {
    matches!(
        kind,
        PowerKind::Calamity
            | PowerKind::Stretch
            | PowerKind::SerpentForm
            | PowerKind::Panache
            | PowerKind::Storm
            | PowerKind::Haunt
            | PowerKind::Juggling
            | PowerKind::BlackHole
            | PowerKind::Tender
    )
}

/// The player-lane kinds ([`crate::hooks::dispatch_after_card_played_player_lanes`])
/// a parked walk holds back. Vigor / Gigantification (`AfterAttack`), Rupture's
/// Strength flush and Smoggy stay in their lanes.
#[must_use]
pub fn lane_defers(kind: PowerKind) -> bool {
    matches!(
        kind,
        PowerKind::Rage
            | PowerKind::Afterimage
            | PowerKind::Monologue
            | PowerKind::DevourLifePower
            | PowerKind::Subroutine
            | PowerKind::PaleBlueDot
            | PowerKind::MasterPlanner
    )
}

/// Take the per-play amounts the deferred listeners `uids` own out of their
/// arming, as their lanes would have spent them now: Storm's and Subroutine's
/// `BeforeCardPlayed` stack snapshot (a Power card's only), Afterimage's share
/// of the summed snapshots, one of Monologue's armed plays (as 1) and the
/// Black Hole stars this play spent. C# keys these by card
/// (`amountsForPlayedCards`); the auto-played card that surfaced the select
/// keeps its own entry: Afterimage leaves its share in the sum, and Monologue's
/// armed count keeps that card's play for its own lanes.
pub fn take_walk_snapshots(
    state: &mut CombatState,
    uids: &[std::num::NonZeroU32],
    is_power: bool,
) -> SmallVec<[(std::num::NonZeroU32, i32); 2]> {
    let mut out = SmallVec::new();
    for &uid in uids {
        if state.powers.get_by_id(uid).is_some_and(|p| p.kind == PowerKind::Monologue) {
            let owned = i32::from(state.monologue_take_arm(uid));
            out.push((uid, owned));
            continue;
        }
        let Some(p) = state.powers.get_mut_by_id(uid) else {
            continue;
        };
        let owned = match p.kind {
            PowerKind::Storm | PowerKind::Subroutine if is_power => std::mem::take(&mut p.counter),
            PowerKind::Afterimage if p.counter > 0 => {
                let grant = if p.counter > p.amount.max(1) { p.amount.max(1) } else { p.counter };
                p.counter -= grant;
                grant
            }
            PowerKind::BlackHole => std::mem::take(&mut state.combat_log.black_hole_stars_spent_on_play),
            _ => continue,
        };
        out.push((uid, owned));
    }
    out
}

/// Whether `kind`'s `AfterCardPlayed` just surfaced an auto-played card's
/// select (`surfaced_before`: a choice was already open). Only Lost Lute
/// auto-plays.
#[must_use]
pub fn walk_suspended(state: &CombatState, kind: PowerKind, surfaced_before: bool) -> bool {
    // Either a collected card's select (`pending_autoplay_resume`) or a
    // reshuffle select while collecting (`pending_collect_resume`, Stratagem).
    !surfaced_before && state.pending_choice.is_some() && match kind {
        PowerKind::LostLute => state.pending_autoplay_resume.is_some() || state.pending_collect_resume.is_some(),
        PowerKind::Motif => state.pending_draw_resume.is_some(),
        _ => false,
    }
}

/// The `AfterCardPlayed` kinds C# v0.114.0 overrides on a power
/// (`sts2-wiki/decompiled/v0.114.0`, every `*Power.cs` with
/// `override Task AfterCardPlayed(`, test-only `MockCloneCardsOnPlayPower`
/// excluded). A parked walk holds back only those of them that
/// [`walk_defers`] lists; the rest run in their lanes before the select is
/// answered (audit A-3, ledger candidate). [`count_walk_defer_gap`] counts
/// them.
pub const CS_AFTER_CARD_PLAYED_KINDS: [PowerKind; 39] = [
    PowerKind::Afterimage,
    PowerKind::BlackHole,
    PowerKind::Calamity,
    PowerKind::CurlUp,
    PowerKind::DevourLifePower,
    PowerKind::EchoForm,
    PowerKind::Encore,
    PowerKind::Enrage,
    PowerKind::Ensemble,
    PowerKind::Galvanic,
    PowerKind::Gravity,
    PowerKind::Haunt,
    PowerKind::ImitationLearning,
    PowerKind::Juggling,
    PowerKind::LostLute,
    PowerKind::Lullaby,
    PowerKind::MasterPlanner,
    PowerKind::Monologue,
    PowerKind::Motif,
    PowerKind::Oblivion,
    PowerKind::PaleBlueDot,
    PowerKind::Panache,
    PowerKind::Rage,
    PowerKind::Rupture,
    PowerKind::SerpentForm,
    PowerKind::Slow,
    PowerKind::Smoggy,
    PowerKind::Sneaky,
    PowerKind::SongPath,
    PowerKind::Storm,
    PowerKind::Strangle,
    PowerKind::Stretch,
    PowerKind::Subroutine,
    PowerKind::Tender,
    PowerKind::Tune,
    PowerKind::ViolentChord,
    PowerKind::VitalSpark,
    PowerKind::VoidForm,
    PowerKind::WitheringPresence,
];

/// Count the walk-order listeners `after` a surfaced select that C# would
/// hold back (a [`CS_AFTER_CARD_PLAYED_KINDS`] power) but this walk does not
/// park (outside [`walk_defers`], or a lane kind when lanes do not defer).
/// A meter for the ledger candidate (Phase 2.2); it changes nothing.
pub fn count_walk_defer_gap(
    state: &CombatState,
    after: &[std::num::NonZeroU32],
    defer_lanes: bool,
) {
    for &uid in after {
        let Some(kind) = state.powers.get_by_id(uid).map(|p| p.kind) else {
            continue;
        };
        let parked = walk_defers(kind) && (defer_lanes || !lane_defers(kind));
        if !parked && CS_AFTER_CARD_PLAYED_KINDS.contains(&kind) {
            crate::parity_counters::bump(crate::parity_counters::Counter::WalkDeferGap);
        }
    }
}

/// Park an `AfterCardPlayed` walk with listener snapshot `slots` on the exec
/// stack ([`crate::exec::ExecStack::park_walk`]). Before Phase 2.2 the walk
/// lived on `FoolState::deferred_walks`; the Fool state is still created
/// here, as that push did.
pub fn park_after_card_played(
    state: &mut CombatState,
    ev: crate::exec::CardPlayEv,
    slots: &[crate::exec::ListenerRef],
) {
    let _ = fool_mut(state);
    state
        .exec
        .park_walk(crate::exec::HookId::AfterCardPlayed, ev, slots);
}

/// Run the Fool `AfterCardPlayed` walks a surfaced Lost Lute auto-play
/// deferred, innermost first. Returns `true` when one surfaced again (the
/// rest stays owed).
pub fn run_deferred_walks(state: &mut CombatState) -> bool {
    // Innermost play first: a nested auto-play's walk can park before the
    // play that auto-played it, so the order is by play sequence.
    while let Some((walk, slots)) = state.exec.take_innermost_walk() {
        if run_walk(state, walk, &slots) {
            return true;
        }
    }
    false
}

/// Run the parked walk of the play with sequence `seq`, if any: an
/// auto-played card's tail resuming (`TailResume::AfterPlayedWalk`). Returns
/// `true` when it surfaced again.
pub fn run_deferred_walk_of(state: &mut CombatState, seq: u32) -> bool {
    state
        .exec
        .take_walk_of(seq)
        .is_some_and(|(walk, slots)| run_walk(state, walk, &slots))
}

/// Walk `slots` (one step function, two drivers): the inline loop, or
/// `Frame::HookWalk` under the frame drive.
fn run_walk(
    state: &mut CombatState,
    walk: crate::exec::HookWalk,
    slots: &[crate::exec::ListenerRef],
) -> bool {
    if state.host.drive.frames() {
        return crate::exec::walk_framed(state, walk, slots);
    }
    for (i, &slot) in slots.iter().enumerate() {
        if walk_listener_step(state, &walk.ev, slot) {
            park_after_card_played(state, walk.ev, &slots[i + 1..]);
            return true;
        }
    }
    false
}

/// One listener of a resumed walk. Returns `true` when it surfaced a select
/// (the caller parks the listeners after it).
pub(crate) fn walk_listener_step(
    state: &mut CombatState,
    ev: &crate::exec::CardPlayEv,
    slot: crate::exec::ListenerRef,
) -> bool {
    let uid = slot.uid;
    let Some((kind, amount)) = state.powers.get_by_id(uid).map(|p| (p.kind, p.amount)) else {
        return false;
    };
    let before = state.pending_choice.is_some();
    match kind {
        PowerKind::Calamity => crate::hooks::calamity_after_card_played(state, uid, ev.is_attack),
        PowerKind::Stretch => release_stretch(state, ev.card),
        PowerKind::SerpentForm => crate::hooks::serpent_after_card_played(state, uid),
        PowerKind::Panache => crate::hooks::panache_after_card_played(state, uid),
        k if walk_defers_extra(k) || lane_defers(k) => crate::hooks::deferred_after_card_played(
            state,
            crate::hooks::DeferredListener {
                uid,
                kind: k,
                amount,
                owned: slot.owned,
                is_attack: ev.is_attack,
                is_soul: ev.is_soul,
                card: ev.card,
                card_type: ev.card_type,
            },
        ),
        _ => after_card_played_power_for(state, kind, amount, ev.tags, ev.seq),
    }
    walk_suspended(state, kind, before)
}

/// One Fool power's `AfterCardPlayed`, for the owner's play of a card with
/// `tags`, in the player-power walk order.
pub fn after_card_played_power(
    state: &mut CombatState,
    kind: PowerKind,
    amount: i32,
    tags: crate::cards::CardTags,
) {
    let seq = fool(state).map_or(0, |f| f.last_finished_seq);
    after_card_played_power_for(state, kind, amount, tags, seq);
}

pub(crate) fn after_card_played_power_for(
    state: &mut CombatState,
    kind: PowerKind,
    amount: i32,
    tags: crate::cards::CardTags,
    seq: u32,
) {
    if amount <= 0 || !enabled(state) {
        return;
    }
    match kind {
        // `SongPathPower`: the turn's first Cho play → Amount block.
        PowerKind::SongPath if tags.contains(CardTag::Cho) => {
            if play_was_first(state, CardTag::Cho, seq) {
                crate::card_effects::gain_block_player_unpowered(state, amount);
            }
        }
        // v0.115.0 `ViolentChordPower`: the first Wah of a melody → Amount
        // unpowered damage to ONE hittable enemy drawn from `CombatTargets`
        // (nobody to hit: no draw, no damage).
        PowerKind::ViolentChord
            if tags.contains(CardTag::Wah)
                && state.game_version >= crate::GameVersion::V0_115_0 =>
        {
            if play_was_first(state, CardTag::Wah, seq) {
                if let Some(target) = crate::card_effects::pick_random_alive_enemy(state) {
                    crate::damage::apply_damage(
                        state,
                        crate::hooks::CreatureRef::Player,
                        target,
                        amount,
                        crate::hooks::ValueProps::UNPOWERED,
                        None,
                    );
                }
            }
        }
        // `ViolentChordPower` before v0.115.0: the turn's first Wah play →
        // Amount unpowered damage to every hittable enemy (one multi-target
        // command).
        PowerKind::ViolentChord if tags.contains(CardTag::Wah) => {
            if play_was_first(state, CardTag::Wah, seq) {
                let targets: SmallVec<[CreatureUid; 4]> = state
                    .enemy_uids
                    .iter()
                    .copied()
                    .filter(|u| {
                        state
                            .creatures
                            .iter()
                            .any(|c| c.id == u.0 && c.current_hp > 0)
                    })
                    .collect();
                crate::damage::with_deferred_enemy_deaths(state, |state| {
                    for t in targets {
                        crate::damage::apply_damage(
                            state,
                            crate::hooks::CreatureRef::Player,
                            t,
                            amount,
                            crate::hooks::ValueProps::UNPOWERED,
                            None,
                        );
                    }
                });
            }
        }
        // v0.115.0 `LullabyPower`: once per completion of all three notes →
        // Amount unpowered block.
        PowerKind::Lullaby if state.game_version >= crate::GameVersion::V0_115_0 => {
            if !state.is_over {
                if let Some(n) = all_melodies_completion(state, seq) {
                    if pay_lullaby_completion(state, n) {
                        crate::card_effects::gain_block_player_unpowered(state, amount);
                    }
                }
            }
        }
        // `LullabyPower` before v0.115.0: once per turn, after all three notes were played →
        // Amount unpowered block.
        PowerKind::Lullaby => {
            let turn = state.turn_stamp();
            if !state.is_over
                && fool(state).is_some_and(|f| f.lullaby_turn != Some(turn))
                && melodies_this_turn(state) == 3
            {
                fool_mut(state).lullaby_turn = Some(turn);
                crate::card_effects::gain_block_player_unpowered(state, amount);
            }
        }
        // `MotifPower`: draw Amount per note the card is the turn's only
        // started play of.
        PowerKind::Motif => {
            let n = first_note_count(state, tags, seq);
            if n > 0 {
                state.draw_into_hand_card_effect(n * amount);
            }
        }
        // v0.115.0 `TunePower.AfterCardPlayed`: the first Ki of a melody →
        // `Apply<AimPower>(Amount)`.
        PowerKind::Tune
            if state.game_version >= crate::GameVersion::V0_115_0 && tags.contains(CardTag::Ki) =>
        {
            if play_was_first(state, CardTag::Ki, seq) {
                apply_to_player(state, PowerKind::Aim, amount);
            }
        }
        // v0.114.0 `TunePower.AfterCardPlayed`: the turn's first Ki play →
        // `Hand.Where(IsUpgradable).TakeRandom(Amount, CombatCardSelection)`
        // (an `UnstableShuffle` of every upgradable hand card), each upgraded.
        PowerKind::Tune
            if state.game_version >= crate::GameVersion::V0_114_0 && tags.contains(CardTag::Ki) =>
        {
            if play_was_first(state, CardTag::Ki, seq) {
                let mut pool: SmallVec<[CardUid; 10]> = state
                    .player
                    .hand
                    .iter()
                    .copied()
                    .filter(|u| {
                        state
                            .cards
                            .get(u.0.get() as usize - 1)
                            .is_some_and(crate::cards::Card::is_upgradable)
                    })
                    .collect();
                let version = state.game_version;
                state
                    .run_rng
                    .combat_card_selection
                    .shuffle_for(version, pool.as_mut_slice());
                pool.truncate(usize::try_from(amount).unwrap_or(0));
                for uid in pool {
                    let _ = crate::card_effects::upgrade_card_uid(state, uid);
                }
            }
        }
        // `LostLutePower`: auto-play Amount from the draw pile per such note.
        PowerKind::LostLute => {
            let n = first_note_count(state, tags, seq);
            if n > 0 {
                crate::combat_loop::auto_play_n_from_draw_top(state, n * amount, false);
            }
        }
        _ => {}
    }
}

/// `paidCompletions.Add(resets)`: whether the completion had not paid yet.
/// `BeforeSideTurnStart` clears the set, which the turn stamp stands for.
fn pay_lullaby_completion(state: &mut CombatState, resets: u32) -> bool {
    let turn = state.turn_stamp();
    let f = fool_mut(state);
    if f.lullaby_turn != Some(turn) {
        f.lullaby_turn = Some(turn);
        f.lullaby_paid = 0;
    }
    let bit = completion_bit(resets);
    let new = f.lullaby_paid & bit == 0;
    f.lullaby_paid |= bit;
    new
}

/// `LullabyPower.AfterApplied`: applied after all three notes were already
/// played this turn, it counts as having fired (from v0.115.0 for that
/// completion alone).
pub fn lullaby_after_applied(state: &mut CombatState) {
    if state.game_version >= crate::GameVersion::V0_115_0 {
        if let Some(n) = all_melodies_completion(state, 0) {
            let _ = pay_lullaby_completion(state, n);
        }
        return;
    }
    if enabled(state) && melodies_this_turn(state) == 3 {
        let turn = state.turn_stamp();
        fool_mut(state).lullaby_turn = Some(turn);
    }
}

/// `EncorePower.ShouldPlay`: no further owned plays once `Amount` have
/// started since it was applied.
#[must_use]
pub fn encore_blocks(state: &CombatState) -> bool {
    let amount = state.player_power_amount(PowerKind::Encore);
    amount > 0
        && state.player.fool.as_ref().map_or(0, |f| f.encore_plays)
            >= u32::try_from(amount).unwrap_or(0)
}

// ── StretchPower ───────────────────────────────────────────────────────

/// `StretchPower.GainsBlock` (v0.113.1): the card gains Block, or its
/// enchantment does. Adroit is the one enchantment that does
/// (`Adroit.GainsBlock => true`; `EnchantmentModel.GainsBlock` is false), so
/// Adroit on Ki Hop now takes the Stretch bonus. v0.113.0 checked
/// `card.GainsBlock` alone; the engine's `V0_113_0` follows the v0.113.1
/// hotfix, which replaced v0.113.0 on Steam.
///
/// [decompiled C# omitted — see the cited path]
fn stretch_counts_block(state: &CombatState, card: CardUid) -> bool {
    let version = state.game_version;
    state.cards.get(card.0.get() as usize - 1).is_some_and(|c| {
        c.gains_block_for(version)
            || c.has_enchantment(crate::cards::EnchantmentId::Adroit)
            // `SovereignBlade.GainsBlock => GetOwnerParryAmount(this) > 0`:
            // its Parry block takes the Stretch bonus (LS09932).
            || (c.card_id == CardId::SovereignBlade && state.player_power_amount(PowerKind::Parry) > 0)
    })
}

/// `StretchPower.BeforeCardPlayed`: an owned card that gains Block
/// ([`stretch_counts_block`]) latches the play and the Stretch amount when
/// it started (first latch wins).
#[inline]
pub fn latch_stretch_at_play_start(state: &mut CombatState, card: CardUid) {
    // Inline guard: the body's own opening early return, tested here so the
    // common no-op skips the out-of-line call. The body still tests it.
    if enabled(state) {
        latch_stretch_at_play_start_body(state, card);
    }
}

#[inline(never)]
fn latch_stretch_at_play_start_body(state: &mut CombatState, card: CardUid) {
    if !enabled(state) || fool(state).is_some_and(|f| f.stretch_latch.is_some()) {
        return;
    }
    let amount = state.player_power_amount(PowerKind::Stretch);
    if amount <= 0 {
        return;
    }
    if stretch_counts_block(state, card) {
        let f = fool_mut(state);
        f.stretch_latch = Some((card, amount, false));
        f.stretch_last_start = amount;
    }
}

/// `StretchPower.ModifyBlockAdditive`: the Stretch amount for powered
/// card block (`IsPoweredCardOrMonsterMoveBlock`) of the latched play.
#[must_use]
pub fn stretch_block_bonus(
    state: &CombatState,
    amount: i32,
    props: crate::hooks::ValueProps,
    card_source: Option<CardUid>,
) -> i32 {
    stretch_block_bonus_with_latch(
        state,
        amount,
        props,
        card_source,
        fool(state).and_then(|f| f.stretch_latch),
    )
}

/// [`stretch_block_bonus`] against an explicit `latch` instead of the state's
/// `stretch_latch` (the observation kernel's Stretch preview, see
/// [`stretch_preview_latch`]).
#[must_use]
pub fn stretch_block_bonus_with_latch(
    state: &CombatState,
    amount: i32,
    props: crate::hooks::ValueProps,
    card_source: Option<CardUid>,
    latch: Option<(CardUid, i32, bool)>,
) -> i32 {
    use crate::hooks::ValueProps;
    let Some(card) = card_source else {
        return 0;
    };
    if !props.contains(ValueProps::MOVE) || props.contains(ValueProps::UNPOWERED) {
        return 0;
    }
    match latch {
        // v0.114.0 `StretchPower.ModifyBlockAdditive` returns
        // `amountWhenCardStarted` (the latch), not the live `Amount`.
        Some((latched, started, _)) if latched == card => {
            if state.game_version >= crate::GameVersion::V0_114_0 {
                started
            } else {
                amount
            }
        }
        _ => 0,
    }
}

/// `StretchPower.ModifyBlockAdditive` with `cardPlay == null`: a card-face
/// preview (`BlockVar` / `CalculatedBlockVar` run `Hook.ModifyBlock(...,
/// card, null)`) gets the Stretch `Amount`, unspent, whenever no play is
/// latched and the card gains Block ([`stretch_counts_block`], v0.113.1:
/// `return GainsBlock(cardSource) ? base.Amount : 0;`), and 0 otherwise. Gameplay block always carries its play
/// (`GainBlock` passes `cardPlay?.Card` as the source), so this arm is
/// preview-only and [`stretch_block_bonus`] keeps the play semantics.
///
/// Returns the state to fold `card`'s preview against: `None` means `state`
/// itself; `Some` is a clone where `card` stands in as the latched play, so
/// the shared bonus yields `Amount` — cloned only when Stretch is held and
/// nothing is latched.
#[must_use]
pub fn stretch_preview_state(state: &CombatState, card: CardUid) -> Option<CombatState> {
    let latch = stretch_preview_latch(state, card)?;
    let mut staged = state.clone();
    fool_mut(&mut staged).stretch_latch = Some(latch);
    Some(staged)
}

/// The latch [`stretch_preview_state`] would stage for `card`'s preview, or
/// `None` when it would not stage one (no Stretch, a play already latched, or
/// `card` gains no Block). Lets the calc kernel answer the preview without
/// the clone ([`crate::calc::Overrides::stretch_preview`]).
#[must_use]
pub fn stretch_preview_latch(state: &CombatState, card: CardUid) -> Option<(CardUid, i32, bool)> {
    let amount = state.player_power_amount(PowerKind::Stretch);
    if amount <= 0
        || fool(state).is_some_and(|f| f.stretch_latch.is_some())
        || !stretch_counts_block(state, card)
    {
        return None;
    }
    Some((card, amount, false))
}

/// Record that the latched play's block took the Stretch bonus
/// (`gaveBonusBlock = true`).
pub fn note_stretch_block(
    state: &mut CombatState,
    props: crate::hooks::ValueProps,
    card_source: Option<CardUid>,
) {
    let amount = state.player_power_amount(PowerKind::Stretch);
    if amount > 0 && stretch_block_bonus(state, amount, props, card_source) != 0 {
        if let Some(latch) = state
            .player
            .fool
            .as_mut()
            .and_then(|f| f.stretch_latch.as_mut())
        {
            latch.2 = true;
        }
    }
}

/// `StretchPower.AfterCardPlayed` for the latched play: release the latch
/// and, if the play took the bonus, spend the start amount.
pub fn release_stretch(state: &mut CombatState, card: Option<CardUid>) {
    let Some(f) = state.player.fool.as_mut() else {
        return;
    };
    match f.stretch_latch {
        Some((latched, start, gave)) if Some(latched) == card => {
            f.stretch_latch = None;
            if gave {
                reduce_player_power(state, PowerKind::Stretch, start);
                // Spent to 0 the power is removed; a later Stretch is a new
                // instance whose `amountWhenCardStarted` starts at 0.
                if state.player_power_amount(PowerKind::Stretch) <= 0 {
                    fool_mut(state).stretch_last_start = 0;
                }
            }
        }
        _ => {}
    }
}

/// The pick step of `KiChant.cs`: `FromCombatPile(Draw, 1, top count)` to
/// hand, then `CardCmd.Discard` the other top cards still in the draw pile
/// (the select's [`crate::PostChoiceEffect::DiscardUnpickedFromDraw`]). A
/// single top card is taken without a screen (`cards.Count <= MinSelect`);
/// the grid sorts by `(Rarity, Id)` like every Draw-pile select. Runs at the
/// end of the card's `OnPlay`, or after the Stratagem pick its shuffle
/// opened ([`crate::PostChoiceEffect::KiChantPick`]).
pub fn ki_chant_pick(state: &mut CombatState, count: usize) {
    let mut top: SmallVec<[crate::CardUid; 4]> =
        state.player.draw.iter().take(count).copied().collect();
    match top.len() {
        0 => {}
        1 => {
            let uid = top[0];
            if let Some(pos) = state.player.draw.iter().position(|&u| u == uid) {
                state.player.draw.remove(pos);
                crate::cards::unpin(&mut state.player, uid);
                let _ = crate::cards::try_add_to_hand(&mut state.player, uid);
            }
        }
        _ => {
            let rank = crate::lookup_card_rarity_rank();
            let version = state.game_version;
            let rarity = |state: &CombatState, uid: crate::CardUid| {
                let id = state.cards[uid.0.get() as usize - 1].card_id;
                rank.map_or(0, |f| f(id, version))
            };
            top.sort_by(|a, b| {
                rarity(state, *a)
                    .cmp(&rarity(state, *b))
                    .then_with(|| crate::cards::draw_select_tiebreak(&state.cards, *a, *b, version))
            });
            let options: Vec<crate::ChoiceOption> = top
                .iter()
                .map(|&uid| {
                    let c = &state.cards[uid.0.get() as usize - 1];
                    crate::ChoiceOption {
                        card_id: c.card_id,
                        upgraded: c.upgraded,
                        card_uid: Some(uid),
                        source_pile: Some(crate::cards::PileKind::Draw),
                    }
                })
                .collect();
            state.open_hand_choice(crate::PendingChoice {
                kind: crate::ChoiceKind::AddFromDrawByType,
                // `KiChant.cs`: `FromCombatPile(Draw, prefs(SelectionScreenPrompt, 1))`.
                origin: crate::ChoiceOrigin::card(
                    crate::cards::CardId::KiChant,
                    crate::SelectMode::FromCombatPile,
                    crate::PromptKey::Own,
                ),
                options,
                min_select: 1,
                max_select: 1,
                can_skip: false,
                post_effect: Some(crate::PostChoiceEffect::DiscardUnpickedFromDraw),
                picked: SmallVec::new(),
            });
        }
    }
}

/// `ShowOffPower.AfterDeath` for an enemy death before v0.115.0: each
/// instance raises its ShowOff card's Aim ([`show_off_increase_aim`]) and
/// removes itself.
pub fn show_off_after_death(state: &mut CombatState) {
    let jobs: SmallVec<[core::num::NonZeroU32; 2]> = state
        .player_power_uids()
        .into_iter()
        .filter(|u| {
            state
                .powers
                .get_by_id(u.0)
                .is_some_and(|p| p.kind == PowerKind::ShowOff)
        })
        .map(|u| u.0)
        .collect();
    for pid in jobs {
        show_off_increase_aim(state, pid);
        state.drop_power(pid);
    }
}

/// `ShowOff.IncreaseAim(Amount)` on the card that applied the power `pid`:
/// its `IncreasedAim` (the card's `VarKey::Generic`; the card uid sits in the
/// power's `counter`) goes up by the power's Amount. The C# also raises the
/// deck version's: the run bridge folds the var back onto the master-deck
/// card when the combat ends.
fn show_off_increase_aim(state: &mut CombatState, pid: core::num::NonZeroU32) {
    let Some((amount, card)) = state.powers.get_by_id(pid).map(|p| (p.amount, p.counter)) else {
        return;
    };
    let idx = usize::try_from(card).ok().filter(|i| *i > 0).map(|i| i - 1);
    if let Some(c) = idx.and_then(|i| state.cards.get_mut(i)) {
        let key = crate::cards::VarKey::Generic;
        let v = c.combat_var(key).saturating_add(amount);
        c.set_combat_var(key, v);
    }
}

/// v0.115.0 `ShowOffPower.AfterArrowShot`: every instance that has not seen a
/// Shot yet takes this one's card as its `shotSource`.
fn show_off_after_arrow_shot(state: &mut CombatState, source: CardUid) {
    if state.game_version < crate::GameVersion::V0_115_0
        || !state.powers.present_kinds().contains(PowerKind::ShowOff)
    {
        return;
    }
    for uid in state.player_power_uids() {
        if state
            .powers
            .get_by_id(uid.0)
            .is_some_and(|p| p.kind == PowerKind::ShowOff)
        {
            let shots = &mut fool_mut(state).show_off;
            if shots.iter().all(|s| s.power != uid.0) {
                shots.push(ShowOffShot {
                    power: uid.0,
                    source,
                    command_depth: 0,
                });
            }
        }
    }
}

/// Take the [`FoolState::show_off`] entries `pick` accepts, in order.
fn take_show_off_shots(
    state: &mut CombatState,
    pick: impl Fn(&ShowOffShot) -> bool,
) -> SmallVec<[core::num::NonZeroU32; 2]> {
    let Some(f) = state.player.fool.as_deref_mut() else {
        return SmallVec::new();
    };
    if f.show_off.is_empty() {
        return SmallVec::new();
    }
    let taken = f.show_off.iter().filter(|s| pick(s)).map(|s| s.power).collect();
    f.show_off.retain(|s| !pick(s));
    taken
}

/// v0.115.0 `ShowOffPower.AfterDeath`: `source`'s Shot command killed the
/// enemy `dead` ([`show_off_counts_as_kill`]) → raise the card's Aim and
/// remove the power.
pub fn show_off_after_shot_kill(
    state: &mut CombatState,
    dead: CreatureUid,
    source: Option<CardUid>,
) {
    if fool(state).is_none_or(|f| f.show_off.is_empty()) || !show_off_counts_as_kill(state, dead) {
        return;
    }
    for pid in take_show_off_shots(state, |s| s.command_depth > 0 && source == Some(s.source)) {
        show_off_increase_aim(state, pid);
        if state.powers.get_by_id(pid).is_some() {
            state.drop_power(pid);
        }
    }
}

/// v0.115.0 `ShowOffPower.CountsAsKill`: not an Illusion, and every power the
/// creature holds is a `MinionPower` or lets its owner's death trigger Fatal.
/// So a Minion counts and a Decimillipede segment does while no other stands.
fn show_off_counts_as_kill(state: &CombatState, dead: CreatureUid) -> bool {
    let Some(c) = crate::creature_by_id(&state.creatures, dead.0) else {
        return false;
    };
    let holds = |kind: PowerKind| {
        c.powers
            .iter()
            .filter_map(|u| state.powers.get_by_id(u.0))
            .any(|p| p.kind == kind)
    };
    !holds(PowerKind::Illusion)
        && (!holds(PowerKind::Reattach)
            || crate::card_effects::all_other_reattach_segments_dead(state, dead))
}

/// v0.115.0 `ShowOffPower.AfterAttack` of the Shot's command: no kill came,
/// and the power is gone.
fn show_off_after_attack(state: &mut CombatState) {
    let depth = state.attacks.depth();
    for pid in take_show_off_shots(state, |s| s.command_depth > 0 && s.command_depth == depth) {
        if state.powers.get_by_id(pid).is_some() {
            state.drop_power(pid);
        }
    }
}

/// v0.115.0 `ShowOffPower.AfterCardPlayed`: the card that shot is done
/// without its attack having settled the power.
fn show_off_after_card_played(state: &mut CombatState, card: CardUid) {
    for pid in take_show_off_shots(state, |s| s.source == card) {
        if state.powers.get_by_id(pid).is_some() {
            state.drop_power(pid);
        }
    }
}
