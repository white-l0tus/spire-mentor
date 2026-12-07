//! Does line B dominate line A? The engine-proven comparison later policy
//! rules (lethal check, reorder / retarget, veto wasted actions, free
//! actions, overblock) build on. Pure: nothing here changes the advice.
//!
//! A *line* is a sequence of this-turn engine moves ([`Taken`]) from the
//! rebuilt fight: plays, potions and in-fight choices; the end of turn
//! follows it. A is the model's line, B a candidate alternative.
//!
//! # What is checked
//!
//! 1. **Worlds.** Both lines are played on clones of the same fight in the
//!    same *world*: the draw pile's top cards forced by identity, and,
//!    when a line touches an in-turn RNG stream, the same reseed on every
//!    stream of both clones. A move that draws nothing and touches no
//!    stream is the deterministic prefix: it plays the same in every
//!    world.
//! 2. **Random events, coupled.**
//!    * *Draws*: the pile's top is forced the same in both lines, and the
//!      worlds enumerate every ordered draw by identity
//!      ([`crate::replay::outcomes`]): a world whose lines drew more cards
//!      than it forced is expanded one card deeper (every identity the
//!      pile still holds), so an N-card draw becomes the ordered N-card
//!      picks, and a later draw of the continuation is enumerated as well.
//!      A draw past the pile (a reshuffle) is not proven; so is any use of
//!      the shuffle stream. A card taken off the top without a draw (C#
//!      `CardPileCmd.AutoPlayFromDrawPile`: Lost Lute, Mayhem, Havoc ...)
//!      counts as drawn ([`crate::replay::TopMark`]): `cards_drawn` does
//!      not move for it, and the line would otherwise play in the one world
//!      whose top card is the rebuild's.
//!    * *Random targets, generation, transforms, upgrades*: every stream of
//!      [`sts2_core::run_rng_set::RunRngSet`] (and the legacy `rng`) is
//!      reseeded identically in both lines. The coupling is keyed by
//!      stream and call ordinal: the k-th draw from `combat_targets` in A
//!      and in B is the same number, whatever else happened between, and
//!      events of different streams never shift each other. The worlds
//!      are searched seed by seed, keyed by the *pair* of end states,
//!      until [`Opts::rng_saturate`] seeds in a row add no new pair
//!      (enumerated: a random target over two enemies gives its two
//!      worlds) or [`Opts::max_rng_worlds`] is reached (sampled: the
//!      verdict says so).
//!    * Caps: more than [`Opts::max_outcomes_per_event`] draw outcomes, or
//!      [`Opts::max_outcomes`] worlds in all, is not proven.
//! 3. **Continuation.** In each world A goes on with the model's greedy
//!    moves until it ends the turn ([`Continuation::Model`], the host's
//!    candidates and the model's argmax as `backend::plan_rollout` takes
//!    them; model calls on A's side only), or with moves the caller gives
//!    ([`Continuation::Moves`]). B copies A's continuation move for move,
//!    mapped by semantic key: the same card uid, else a hand card of the
//!    same identity; the same belt slot holding the same potion, else one
//!    holding it; the same choice option card, else one of its identity;
//!    the enemy index unchanged. A copied move B cannot play is "not
//!    dominant". [`BContinuation::Moves`] gives B's continuation instead.
//! 4. **Enemy turn.** Each line's end of turn and enemy turn run on the
//!    engine (`combat_loop::end_turn_phase`, phases `end_player_turn_phase_one`
//!    through `enemy_turn_end`), stopping before `start_player_turn`: after
//!    the enemies acted, before the block clear and the draw. Every stream
//!    is reseeded first, the same seed in both lines; the enemy seeds are
//!    searched like the RNG worlds ([`Opts::enemy_seeds`] at least,
//!    [`Opts::max_enemy_seeds`] at most).
//! 5. **Two checkpoints**, for every world and enemy seed (table below).
//!    Dominant: every comparison passes everywhere and one is strictly
//!    better somewhere. Equal everywhere is not dominant ([`EQUAL`]; one
//!    rule takes it as a tie-break, [`crate::rule_noop_select`]).
//! 6. **Threshold guard** (below): what the simulated enemy turn cannot
//!    show is not proven.
//!
//! # The comparison
//!
//! Checkpoint 1, A's and B's fights when each ends its turn:
//!
//! | field | rule | why |
//! |---|---|---|
//! | energy | B ≥ A while unspent energy outlives the turn, else ignored | `CombatManager.cs` `SetupPlayerTurn` resets it unless `Relics/IceCream.cs` (`ShouldResetEnergy`); `Relics/PaelsTears.cs` reads it in `BeforeSideTurnEnd`. Otherwise a wasted energy is worth nothing ([`Opts::energy_always`] compares it always) |
//! | melodies (Wah / Cho / Ki played this turn) | ignored | every reader of `Commands/MelodyCmd.cs` is an in-turn hook: `Relics/ConductorsBaton.cs`, `Powers/{Lullaby,ViolentChord,Tune,SongPath}Power.cs` (`AfterCardPlayed`, `AfterApplied`) and the cards' own play and cost hooks (Coda, Cho Limbs, the melody payoffs). At the end of the turn the plan has no play left for them to price or trigger, and what they already did is in the compared state. A mid-turn comparison (draw-first, where plays follow) still compares them |
//!
//! Checkpoint 2, after the enemy turn, before the next turn's start:
//!
//! | field | rule | why |
//! |---|---|---|
//! | player HP, max HP | B ≥ A | the ask; see the guard for HP readers |
//! | player block | B ≥ A while block outlives the turn start, else ignored | cleared at `start_player_turn` unless `Powers/{Barricade,Blur}Power.cs`, `Relics/SturdyClamp.cs` (`ShouldClearBlock`) |
//! | each enemy's HP (dead = 0), by creature id | B ≤ A | |
//! | each enemy's block (dead = 0) | B ≤ A | an enemy's block lasts through the player's next turn |
//! | potions (kinds on the belt) | B ⊇ A as a multiset (the rock excepted: below) | |
//! | an enemy dead in B (whether or not dead in A) | its record, AI, powers and the arrows stuck in it are not compared (a kill A does not make is strictly better) | a dead creature acts no more; `Powers/ImpaledPower.cs` `AfterDeath` dislodges its arrows back to the quiver. Its death's effects on the rest of the fight are compared (Ravenous's Strength and stun land on the survivors) |
//! | this turn's tallies (`TurnEvents::reset_per_turn`'s fields, the player's per-turn counters, the melodies, the play sequence) | ignored | `start_player_turn` resets them before anything reads them (`combat_loop.rs` `reset_seat_for_turn`); a reader in the end of turn or the enemy turn left its effect in the compared state |
//! | the player's HP-losing hits this combat (`unblocked_damage_received_this_combat`) | ignored unless Tear Asunder is in the fight, then equal | it follows the player's HP; `Cards/TearAsunder.cs` is its only reader (`CalculatedHits`) |
//! | the combat's play counts (`player_card_plays_this_combat`, `ethereal_cards_played_this_combat`), the last turn's finished plays, the Fool's last finished play | ignored unless a reader is in the fight (Gold Axe; Banshee's Cry, Pull From Below; Pale Blue Dot before v0.111.0); the last finished play is read only by that play's own listeners | |
//! | the event log, the workbench play log, `energy_wasted` | ignored | display records and a run statistic: no rule reads them (`event_log::EventLog`'s `PartialEq`) |
//! | discard order, last Attack/Skill | as draw-first: compared only when a reader exists | `sts2_mcts::dominance::order_is_observable` |
//! | the enemies' AI state | equal | compared as well, though `Creature`'s `PartialEq` leaves it out |
//! | everything else | equal | derived `==` on the whole [`CombatState`] after the normalization of [`crate::replay::canon`]: powers per holder with amounts and order, every pile, arrows and impaled lists, relic counters and flags, intents, cards, RNG cursors (reseeded the same at the end of turn, so equal when the enemy turn rolled the same) |
//!
//! # The threshold guard
//!
//! The enemy turn is simulated, so what an enemy does about its HP this
//! round is seen. What it does later is not: if, in some world, B pushes
//! an enemy past a point A does not and something in the fight reacts to
//! that point, the verdict is "not proven" (decompiled v0.114.0):
//!
//! * HP thresholds, when B's HP is under the threshold and A's is not:
//!   `Monsters/FrogKnight.cs` (below half: its move branch).
//! * Being hit, when B dealt the enemy more damage (HP or block) than A:
//!   `Powers/{Asleep,CurlUp,Flutter,HardenedShell,Plow,Slippery,Shriek,
//!   Slumber,PersonalHive,HardToKill,Burrowed}Power.cs`.
//!   (`Monsters/LagavulinMatriarch.cs` `AfterDamageReceived` only latches
//!   `IsShellAwake` at half HP, which nothing but that latch reads: a
//!   display state, not guarded. Its sleep is `Powers/AsleepPower.cs`.)
//! * Death, when B killed an enemy A did not: `Powers/{Adaptable,CrabRage,
//!   Covered,Heist,Illusion,Dampen,MagicBomb,PossessStrength,PossessSpeed,
//!   Guarded,DieForYou,Reattach,Infested,SteamEruption,Swipe,Surprise,
//!   Stock,Ravenous,Shrink,Surrounded,Explosive}Power.cs` on any enemy;
//!   the monsters whose own code reacts to a death or to the living count:
//!   `Monsters/{DecimillipedeSegment,TestSubject,Queen,KinPriest,
//!   WaterfallGiant,Nibbit,LivingShield,Toadpole,Fabricator,Ovicopter,
//!   TwoTailedRat}.cs`.
//! * The player's HP, when it differs and crosses a threshold:
//!   `Relics/RedSkull.cs`, `Relics/MeatOnTheBone.cs` (50%).
//! * Dark orbs with two living enemies and any enemy HP different
//!   (`Orbs/DarkOrb.cs` evokes on the lowest).
//!
//! Player-side kill payoffs (`Cards/Feed.cs` and kin) are not guarded: the
//! card's own kill is simulated in the line that plays it.
//!
//! # Three exceptions (agreed with the user)
//!
//! * **The regenerating potion.** While `Relics/PetrifiedToad.cs` is held,
//!   Potion-Shaped Rock is left out of every potion comparison: the relic
//!   procures one into an open slot at `BeforeCombatStartLate`, and
//!   `PotionPools/TokenPotionPool.cs` says the rock comes from nowhere
//!   else, so using it is never a loss. Without the relic it is a potion
//!   like any other.
//! * **A line that ends the fight** (every enemy dead, the fight won, in
//!   the player's turn) is compared at the fight's end, on what outlives
//!   the fight ([`persistent`]): what `sts2_content::run_bridge::exit_combat`
//!   carries back to the run.
//!
//!   | field | rule |
//!   |---|---|
//!   | player HP, max HP | B ≥ A |
//!   | potions (kinds) | B ⊇ A as a multiset, the rock left out as above |
//!   | gold | B ≥ A: `gold` plus what killing a thief handed back (`heist_recovered_gold`); for a line still fighting, plus the gold a living thief still holds (`stolen_gold_outstanding`, `Powers/ThieveryPower.cs`, `Powers/HeistPower.cs`) |
//!   | the deck (`master_deck`), stolen cards (`swipe_stolen`) | equal; a card B leaves stolen while A's fight goes on is not proven (`Powers/SwipePower.cs`) |
//!   | the deck cards that grow for the run | equal: the run-scaling cards, Show Off, Goopy's enchantment (`exit_combat`'s `propagate_*`) |
//!   | persistent relic counters | equal: the relics whose C# class keeps the counter as a `[SavedProperty]` ([`PERSISTENT_RELICS`]: Pen Nib, Iron Club, Joss Paper, Nunchaku, Tuning Fork ...); every relic's wax / melted flags |
//!   | the run-end payouts | equal: Forbidden Grimoire, Royalties, Improvement's amounts; fled enemies B ≤ A (`CombatRoom.GoldProportion`) |
//!   | everything else | ignored: combat-scoped (arrows, Aim, Stretch, powers, piles, generated or retained cards, energy, block, the enemies, the RNG cursors) |
//!
//!   B ending the fight against an A that does not is compared with A
//!   after its enemy turn (and A must not have ended the fight there), and
//!   the fight won is what B does better. A that ends it against a B that
//!   does not is not dominant; both ending it compare as above. With
//!   `Relics/MeatOnTheBone.cs` (a heal at the fight's end below half HP) a
//!   still-fighting A at or below half is not proven.
//! * **Ethereal cards.** A card with Ethereal that one line played (to the
//!   discard pile) and the other left to the end of turn (exhausted) is
//!   not a pile difference: the card is taken out of both lines' piles
//!   (its record with it: an X card's `energy_spent`; a non-X card's is
//!   normalized for every card by [`crate::replay::canon`]), and the
//!   combat's exhaust count with it unless Midnight (its only reader,
//!   `Cards/Midnight.cs`) is in the fight. What counts exhausts
//!   for the run (Joss Paper's counter) or reads the play (Banshee's Cry,
//!   Spirit of Ash) is still compared where it lives.
//!
//! # Continuation details
//!
//! * A copied move of a card B already played in its own line (B is a
//!   reorder that takes a later move earlier) is skipped, with the choice
//!   it opened; so is a potion B already drank from that slot.
//! * A copied play of a card in [`Opts::b_skip`] is skipped the same way
//!   (a card only A's line took into its hand).
//! * A copied play aimed at an enemy B has already killed is aimed where
//!   the model aims that card on B's own fight (B's line replayed on the
//!   host, the model's best-scored candidate playing that card), when the
//!   check has the model; without it, it is "not dominant".
//! * [`Opts::deadline`]: past it, the check stops "not proven: budget".

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::num::NonZeroU32;
use std::panic::AssertUnwindSafe;
use std::time::Instant;

use fool_alphadefect_adapter::Host;
use sts2_core::dotnet_rng::Rng;
use sts2_core::run_manager::{RunAction, RunManager};
use sts2_core::{CardUid, CombatState, PotionKind, PowerKind, RelicKind, StepResult};

use crate::model::Model;
use crate::replay::{self, card_key, kind_of, pile_keys, stacked, Taken};

/// The draw outcomes one check enumerates at most; more is "not proven".
pub const MAX_OUTCOMES_PER_EVENT: usize = 256;
/// The worlds (draw outcomes times RNG worlds) one check plays at most.
pub const MAX_OUTCOMES: usize = 768;

/// A's moves after its line.
#[derive(Clone, Debug)]
pub enum Continuation {
    /// The model's greedy moves until it ends the turn (needs
    /// [`Ctx::model`]).
    Model,
    /// These moves, then the end of turn (empty: end the turn now).
    Moves(Vec<Taken>),
}

/// B's moves after its line.
#[derive(Clone, Debug)]
pub enum BContinuation {
    /// A's continuation, mapped move for move.
    CopyA,
    /// These moves, then the end of turn.
    Moves(Vec<Taken>),
}

/// The check's knobs.
#[derive(Clone, Debug)]
pub struct Opts {
    pub a_continuation: Continuation,
    pub b_continuation: BContinuation,
    /// Enemy-turn seeds checked at least.
    pub enemy_seeds: usize,
    /// Enemy-turn seeds checked at most (the search stops sooner once
    /// [`Self::enemy_seeds`] in a row add no new pair of end states).
    pub max_enemy_seeds: usize,
    /// RNG worlds in a row that add no new pair of end states before the
    /// in-turn RNG is taken as enumerated.
    pub rng_saturate: usize,
    /// RNG worlds per draw outcome at most (past it: sampled).
    pub max_rng_worlds: usize,
    pub max_outcomes_per_event: usize,
    pub max_outcomes: usize,
    /// A's continuation moves at most.
    pub max_continuation: usize,
    /// The base of every reseed.
    pub seed: u64,
    /// Compare energy at checkpoint 1 even when the end of turn throws it
    /// away.
    pub energy_always: bool,
    /// Stop "not proven: budget" past this instant.
    pub deadline: Option<Instant>,
    /// Cards whose plays in A's continuation B's copy leaves out (with the
    /// choice each opened), as it does a card B already played: the cards
    /// only A took into its hand ([`crate::rule_noop_select`]).
    pub b_skip: Vec<CardUid>,
    /// After the enemy turn, an outcome whose checkpoint 2 fails on an
    /// enemy's HP alone is proven instead by B's kill at the start of its
    /// next turn ([`crate::rule_next_lethal`]'s proof, [`next_turn_kill`]).
    pub next_lethal: Option<NextLethal>,
}

/// The next-turn kill's search caps ([`Opts::next_lethal`]).
#[derive(Clone, Debug)]
pub struct NextLethal {
    pub nodes: usize,
    pub soft_ms: f64,
    pub hard_ms: f64,
}

impl Default for Opts {
    fn default() -> Self {
        Self {
            a_continuation: Continuation::Model,
            b_continuation: BContinuation::CopyA,
            enemy_seeds: 4,
            max_enemy_seeds: 32,
            rng_saturate: 12,
            max_rng_worlds: 48,
            max_outcomes_per_event: MAX_OUTCOMES_PER_EVENT,
            max_outcomes: MAX_OUTCOMES,
            max_continuation: 24,
            seed: 0x5EED_D0D0,
            energy_always: false,
            deadline: None,
            b_skip: Vec::new(),
            next_lethal: None,
        }
    }
}

/// The model and the run behind the fight, for A's continuation.
pub struct ModelCtx<'a> {
    pub model: &'a Model,
    /// The host as it observed `rm` (its candidates are `rm`'s).
    pub host: &'a Host,
    pub rm: &'a RunManager,
}

/// The fight both lines start from.
pub struct Ctx<'a> {
    pub start: &'a CombatState,
    pub model: Option<ModelCtx<'a>>,
}

impl<'a> Ctx<'a> {
    /// The fight of `rm`, with the model for A's continuation.
    ///
    /// # Panics
    ///
    /// `rm` is not in a fight.
    #[must_use]
    pub fn with_model(model: &'a Model, host: &'a Host, rm: &'a RunManager) -> Self {
        Self {
            start: rm.combat.as_ref().expect("a fight"),
            model: Some(ModelCtx { model, host, rm }),
        }
    }
}

/// What the check found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// B is at least as good everywhere and better somewhere: what was
    /// better, with how many of the checked outcomes it was better in.
    Dominant {
        margin: String,
    },
    NotDominant {
        reason: String,
    },
    NotProven {
        reason: String,
    },
}

impl Verdict {
    #[must_use]
    pub fn is_dominant(&self) -> bool {
        matches!(self, Self::Dominant { .. })
    }

    /// Every comparison passed everywhere and none was strictly better:
    /// "not dominant" for every rule but the one tie-break that takes it
    /// ([`crate::rule_noop_select`]).
    #[must_use]
    pub fn is_equal(&self) -> bool {
        matches!(self, Self::NotDominant { reason } if reason == EQUAL)
    }
}

/// [`Verdict::NotDominant`]'s reason when the lines are equal everywhere.
pub const EQUAL: &str = "equal: nothing is strictly better";

/// What the check cost.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stats {
    /// Outcomes compared (world × enemy seed).
    pub outcomes: usize,
    /// Worlds played (draw outcome × RNG world).
    pub worlds: usize,
    /// Draw outcomes enumerated.
    pub draw_outcomes: usize,
    /// Distinct pairs of in-turn end states over the RNG worlds of a draw
    /// outcome, most over the draw outcomes (1: the turn is deterministic).
    pub rng_classes: usize,
    /// The in-turn RNG worlds hit [`Opts::max_rng_worlds`] without
    /// saturating, or the enemy seeds hit [`Opts::max_enemy_seeds`].
    pub sampled: bool,
    pub model_calls: usize,
    /// Outcomes in which A, B ended the fight (won).
    pub a_ends: usize,
    pub b_ends: usize,
    pub ms: f64,
}

/// A verdict and its stats.
#[derive(Clone, Debug)]
pub struct Check {
    pub verdict: Verdict,
    pub stats: Stats,
}

enum Fail {
    NotDominant(String),
    NotProven(String),
}

type Res<T> = Result<T, Fail>;

fn nd<T>(why: impl Into<String>) -> Res<T> {
    Err(Fail::NotDominant(why.into()))
}

fn np<T>(why: impl Into<String>) -> Res<T> {
    Err(Fail::NotProven(why.into()))
}

/// Does `line_b` dominate `line_a` from `ctx.start`? See the module doc.
#[must_use]
pub fn dominates(ctx: &Ctx<'_>, line_a: &[Taken], line_b: &[Taken], opts: &Opts) -> Check {
    let t0 = Instant::now();
    let mut stats = Stats::default();
    let got = std::panic::catch_unwind(AssertUnwindSafe(|| {
        check(ctx, line_a, line_b, opts, &mut stats)
    }));
    let verdict = match got {
        Ok(Ok(margin)) => margin,
        Ok(Err(Fail::NotDominant(reason))) => Verdict::NotDominant { reason },
        Ok(Err(Fail::NotProven(reason))) => Verdict::NotProven { reason },
        Err(_) => Verdict::NotProven {
            reason: "the engine panicked".into(),
        },
    };
    stats.ms = t0.elapsed().as_secs_f64() * 1000.0;
    Check { verdict, stats }
}

/// A world: the draw pile's top forced by identity, the in-turn streams
/// reseeded (or left as the rebuild has them).
#[derive(Clone, Debug)]
struct World {
    draw: Vec<usize>,
    seed: Option<u64>,
}

/// A line played through its turn.
struct Played {
    end: CombatState,
    /// Cards taken off the draw pile's top during the turn: drawn, or
    /// auto-played from it with no draw ([`replay::TopMark`]).
    drew: usize,
    /// Each stream's calls during the turn.
    calls: Vec<u32>,
}

/// Better-than tallies over the outcomes, by what was better.
#[derive(Default)]
struct Tally {
    better: BTreeMap<String, usize>,
    outcomes: usize,
}

fn check(
    ctx: &Ctx<'_>,
    line_a: &[Taken],
    line_b: &[Taken],
    opts: &Opts,
    stats: &mut Stats,
) -> Res<Verdict> {
    if matches!(opts.a_continuation, Continuation::Model) && ctx.model.is_none() {
        return np("the model's continuation needs the model");
    }
    let start = ctx.start;
    if start.is_over || start.pending_choice.is_some() {
        return np("the fight is not at a play");
    }
    let pile = pile_keys(start);
    let (kinds, count) = replay::kinds(&pile);
    let base = kind_of(&kinds, pile.clone());
    let relax = !sts2_mcts::dominance::order_is_observable(start);
    let mut tally = Tally::default();
    // The draw tree: a world forcing `seq` that drew more is replaced by
    // its children one card deeper.
    let mut queue: Vec<Vec<usize>> = vec![Vec::new()];
    let mut leaves = 0usize;
    while let Some(seq) = queue.pop() {
        let world = World {
            draw: seq.clone(),
            seed: None,
        };
        let (a, b) = play_world(ctx, &base, line_a, line_b, opts, &world, stats)?;
        let need = a.drew.max(b.drew);
        if need > seq.len() {
            if need > pile.len() {
                return np("a draw would reshuffle");
            }
            let mut left = count.clone();
            for &k in &seq {
                left[k] -= 1;
            }
            for (k, &n) in left.iter().enumerate().rev() {
                if n > 0 {
                    let mut child = seq.clone();
                    child.push(k);
                    queue.push(child);
                }
            }
            if leaves + queue.len() > opts.max_outcomes_per_event {
                return np(format!(
                    "more than {} draw outcomes",
                    opts.max_outcomes_per_event
                ));
            }
            continue;
        }
        leaves += 1;
        stats.draw_outcomes = leaves;
        rng_worlds(
            ctx,
            &base,
            line_a,
            line_b,
            opts,
            seq,
            (a, b),
            relax,
            stats,
            &mut tally,
        )?;
    }
    stats.outcomes = tally.outcomes;
    if tally.better.is_empty() {
        return nd(EQUAL);
    }
    let margin = tally
        .better
        .iter()
        .map(|(k, n)| format!("{k} ({n}/{})", tally.outcomes))
        .collect::<Vec<_>>()
        .join(", ");
    let margin = if stats.sampled {
        format!("{margin} [sampled]")
    } else {
        margin
    };
    Ok(Verdict::Dominant { margin })
}

/// The worlds of one draw outcome: the rebuild's own RNG, then, if a line
/// touched an in-turn stream, reseeds until the pairs of end states
/// saturate. Each is compared.
#[allow(clippy::too_many_arguments)]
fn rng_worlds(
    ctx: &Ctx<'_>,
    base: &[(CardUid, Option<usize>)],
    line_a: &[Taken],
    line_b: &[Taken],
    opts: &Opts,
    seq: Vec<usize>,
    first: (Played, Played),
    relax: bool,
    stats: &mut Stats,
    tally: &mut Tally,
) -> Res<()> {
    let shuffle = stream_index("shuffle");
    let touched = |p: &Played| {
        p.calls
            .iter()
            .enumerate()
            .any(|(i, &n)| n > 0 && i != shuffle)
    };
    for p in [&first.0, &first.1] {
        if p.calls[shuffle] > 0 {
            return np("the shuffle stream is used (a reshuffle)");
        }
    }
    let random = touched(&first.0) || touched(&first.1);
    compare_world(&first.0, &first.1, relax, opts, stats, tally)?;
    let mut classes = std::collections::HashSet::new();
    classes.insert(pair_key(&first.0.end, &first.1.end, relax));
    if random {
        let mut quiet = 0;
        let mut s = 0u64;
        while quiet < opts.rng_saturate {
            if usize::try_from(s).unwrap_or(usize::MAX) >= opts.max_rng_worlds {
                stats.sampled = true;
                break;
            }
            s += 1;
            let world = World {
                draw: seq.clone(),
                seed: Some(mix(opts.seed, s)),
            };
            let (a, b) = play_world(ctx, base, line_a, line_b, opts, &world, stats)?;
            if a.drew.max(b.drew) > seq.len() {
                // This world's lines draw deeper than the outcome forced:
                // the draw then rests on the pile's order below it, which
                // the world fixed, and the outcome is no longer enumerated.
                return np("a reseeded world draws past the forced cards");
            }
            for p in [&a, &b] {
                if p.calls[shuffle] > 0 {
                    return np("the shuffle stream is used (a reshuffle)");
                }
            }
            compare_world(&a, &b, relax, opts, stats, tally)?;
            if classes.insert(pair_key(&a.end, &b.end, relax)) {
                quiet = 0;
            } else {
                quiet += 1;
            }
        }
    }
    stats.rng_classes = stats.rng_classes.max(classes.len());
    Ok(())
}

/// The reason a check past [`Opts::deadline`] gives.
pub const BUDGET: &str = "budget";

fn over_budget(opts: &Opts) -> bool {
    opts.deadline.is_some_and(|d| Instant::now() > d)
}

/// The fight is over and won.
fn won(st: &CombatState) -> bool {
    st.is_over && st.player_won
}

/// Play `moves` on `st`, stopping once the fight is won.
fn run_until_won(st: &mut CombatState, moves: &[Taken]) -> Result<(), String> {
    for &t in moves {
        if won(st) {
            return Ok(());
        }
        replay::exec(st, t)?;
    }
    Ok(())
}

/// The cards and belt slots `line_b` plays that `line_a` does not: B took
/// those moves earlier, so its copy of A's continuation skips them.
fn b_extra(line_a: &[Taken], line_b: &[Taken]) -> (Vec<CardUid>, Vec<u8>) {
    let mut cards = Vec::new();
    let mut belts = Vec::new();
    for t in line_b {
        match *t {
            Taken::Play { uid, .. }
                if !line_a
                    .iter()
                    .any(|x| matches!(x, Taken::Play { uid: u, .. } if *u == uid)) =>
            {
                cards.push(uid);
            }
            Taken::Potion { belt, .. }
                if !line_a
                    .iter()
                    .any(|x| matches!(x, Taken::Potion { belt: s, .. } if *s == belt)) =>
            {
                belts.push(belt);
            }
            _ => {}
        }
    }
    (cards, belts)
}

/// The enemy at `enemy_uids[i]` is alive in `st`.
fn alive_at(st: &CombatState, i: u8) -> bool {
    st.enemy_uids
        .get(usize::from(i))
        .and_then(|u| creature(st, u.0))
        .is_some_and(|c| c.current_hp > 0)
}

/// Play both lines in `world`.
fn play_world(
    ctx: &Ctx<'_>,
    base: &[(CardUid, Option<usize>)],
    line_a: &[Taken],
    line_b: &[Taken],
    opts: &Opts,
    world: &World,
    stats: &mut Stats,
) -> Res<(Played, Played)> {
    if over_budget(opts) {
        return np(BUDGET);
    }
    stats.worlds += 1;
    if stats.worlds > opts.max_outcomes {
        return np(format!("more than {} worlds", opts.max_outcomes));
    }
    let mut start = ctx.start.clone();
    let Some(top) = stacked(base, &world.draw) else {
        return np("the pile lacks a forced card");
    };
    replay::force(&mut start, top);
    if let Some(s) = world.seed {
        reseed(&mut start, s);
    }
    let calls0 = counters(&start);
    // What each line took off the pile's top: its draws, and the cards an
    // auto-play took without a draw (Lost Lute, Mayhem, Havoc ...).
    let top0 = replay::TopMark::of(&start);
    // A, recording its continuation for B.
    let (a_end, cont) = match (&opts.a_continuation, &ctx.model) {
        (Continuation::Model, Some(m)) => play_hosted(m, start.clone(), line_a, opts, stats)?,
        (Continuation::Moves(moves), _) => {
            let mut st = start.clone();
            run_until_won(&mut st, line_a)
                .or_else(|e| np(format!("line A does not replay: {e}")))?;
            let mut cont = Vec::new();
            for &t in moves {
                if st.is_over {
                    break;
                }
                cont.push(Copied::of(&st, t));
                replay::exec(&mut st, t)
                    .or_else(|e| np(format!("A's continuation does not replay: {e}")))?;
            }
            (st, cont)
        }
        (Continuation::Model, None) => return np("no model"),
    };
    let mut b = start.clone();
    run_until_won(&mut b, line_b).or_else(|e| nd(format!("line B does not replay: {e}")))?;
    match &opts.b_continuation {
        BContinuation::CopyA => {
            let (mut cards, mut belts) = b_extra(line_a, line_b);
            let mut done: Vec<Taken> = line_b.to_vec();
            let mut skipping = false;
            for c in &cont {
                if b.is_over {
                    break;
                }
                match c.t {
                    Taken::Play { uid, .. } if cards.contains(&uid) => {
                        cards.retain(|&u| u != uid);
                        skipping = true;
                        continue;
                    }
                    Taken::Play { uid, .. } if opts.b_skip.contains(&uid) => {
                        skipping = true;
                        continue;
                    }
                    Taken::Potion { belt, .. } if belts.contains(&belt) => {
                        belts.retain(|&s| s != belt);
                        skipping = true;
                        continue;
                    }
                    Taken::Pick(_) | Taken::PickAt(_) if skipping && b.pending_choice.is_none() => {
                        continue;
                    }
                    _ => skipping = false,
                }
                let Some(mut t) = c.on(&b) else {
                    return nd(format!("B cannot copy A's {:?}", c.t));
                };
                if let Taken::Play {
                    uid,
                    target: Some(e),
                } = t
                {
                    if !alive_at(&b, e) {
                        // Aimed at an enemy B has killed: where the model aims
                        // the card on B's fight.
                        let Some(m) = &ctx.model else {
                            return nd(format!("B cannot copy A's {:?}: its target is dead", c.t));
                        };
                        let Some(e2) = model_target(m, &start, &done, uid, stats)? else {
                            return nd(format!("B cannot retarget A's {:?}", c.t));
                        };
                        t = Taken::Play {
                            uid,
                            target: Some(e2),
                        };
                    }
                }
                replay::exec(&mut b, t)
                    .or_else(|e| nd(format!("B cannot copy A's {:?}: {e}", c.t)))?;
                done.push(t);
            }
        }
        BContinuation::Moves(moves) => {
            run_until_won(&mut b, moves)
                .or_else(|e| nd(format!("B's continuation does not replay: {e}")))?;
        }
    }
    for (who, st) in [("A", &a_end), ("B", &b)] {
        if st.is_over {
            continue;
        }
        if st.pending_choice.is_some() {
            return np(format!("line {who} ends on an open choice"));
        }
    }
    let played = |end: CombatState| {
        let calls = counters(&end)
            .iter()
            .zip(&calls0)
            .map(|(n, n0)| n.saturating_sub(*n0))
            .collect();
        Played {
            drew: top0.took(&end),
            calls,
            end,
        }
    };
    Ok((played(a_end), played(b)))
}

/// The enemy seeds of one world: `f(seed)` compares one and returns the
/// key of its pair of end states; the search stops once
/// [`Opts::enemy_seeds`] in a row add no new pair.
fn over_seeds(
    opts: &Opts,
    stats: &mut Stats,
    mut f: impl FnMut(u64, &mut Stats) -> Res<u64>,
) -> Res<()> {
    let mut seen = std::collections::HashSet::new();
    let mut quiet = 0;
    let mut e = 0u64;
    loop {
        let enough = usize::try_from(e).unwrap_or(usize::MAX) >= opts.enemy_seeds;
        if enough && quiet >= opts.enemy_seeds {
            break;
        }
        if usize::try_from(e).unwrap_or(usize::MAX) >= opts.max_enemy_seeds {
            stats.sampled = true;
            break;
        }
        if over_budget(opts) {
            return np(BUDGET);
        }
        let seed = mix(opts.seed ^ 0xE7E7_0000, e);
        e += 1;
        if seen.insert(f(seed, stats)?) {
            quiet = 0;
        } else {
            quiet += 1;
        }
    }
    Ok(())
}

fn count(tally: &mut Tally, better: Vec<String>) {
    tally.outcomes += 1;
    for k in better {
        *tally.better.entry(k).or_default() += 1;
    }
}

/// Checkpoint 1, the enemy turn over the seeds, checkpoint 2, and the
/// guard, for one world; a line that ended the fight is compared on what
/// outlives it ([`persistent`]).
fn compare_world(
    a: &Played,
    b: &Played,
    relax: bool,
    opts: &Opts,
    stats: &mut Stats,
    tally: &mut Tally,
) -> Res<()> {
    if b.end.is_over && !b.end.player_won {
        return nd("B loses the fight");
    }
    if a.end.is_over && !a.end.player_won {
        return np("A loses the fight in its turn");
    }
    match (won(&a.end), won(&b.end)) {
        (true, false) => return nd("A ends the fight, B does not"),
        (true, true) => {
            stats.a_ends += 1;
            stats.b_ends += 1;
            let better = persistent(&a.end, &b.end, true)?;
            count(tally, better);
            return Ok(());
        }
        (false, true) => {
            if a.end.relics.owns(RelicKind::MeatOnTheBone) {
                // Its heal at the fight's end (below half HP) is still ahead of A.
                return np("Meat on the Bone heals A at a fight's end B already had");
            }
            return over_seeds(opts, stats, |seed, stats| {
                let mut a2 = a.end.clone();
                let ended = enemy_turn_ending(&mut a2, seed, "A")?;
                let better = match ended {
                    Ended::No => {
                        stats.b_ends += 1;
                        let mut better = persistent(&a2, &b.end, false)?;
                        better.push("fight won".into());
                        better
                    }
                    Ended::Won => {
                        stats.a_ends += 1;
                        stats.b_ends += 1;
                        persistent(&a2, &b.end, true)?
                    }
                    Ended::Lost => {
                        stats.b_ends += 1;
                        vec!["A dies".into()]
                    }
                };
                count(tally, better);
                Ok(pair_key(&a2, &b.end, relax))
            });
        }
        (false, false) => {}
    }
    let better1 = checkpoint1(&a.end, &b.end, opts)?;
    guard(&a.end, &b.end)?;
    over_seeds(opts, stats, |seed, _| {
        let (mut a2, mut b2) = (a.end.clone(), b.end.clone());
        enemy_turn(&mut a2, seed, "A")?;
        enemy_turn(&mut b2, seed, "B")?;
        let mut better = better1.clone();
        match (checkpoint2(&a2, &b2, relax), &opts.next_lethal) {
            (Ok(b), _) => better.extend(b),
            (Err(Fail::NotDominant(r)), Some(nl)) if is_enemy_hp(&r) => {
                better.extend(next_turn_kill(&a2, &b2, nl, opts)?);
            }
            (Err(e), _) => return Err(e),
        }
        guard(&a2, &b2)?;
        count(tally, better);
        Ok(pair_key(&a2, &b2, relax))
    })
}

/// How an enemy turn ended.
enum Ended {
    No,
    Won,
    Lost,
}

/// [`enemy_turn`], the fight's end in it an outcome rather than a failure.
fn enemy_turn_ending(st: &mut CombatState, seed: u64, who: &str) -> Res<Ended> {
    reseed(st, seed);
    for phase in 0..sts2_core::combat_loop::END_TURN_PHASE_COUNT - 1 {
        match sts2_core::combat_loop::end_turn_phase(st, phase) {
            StepResult::Advanced => {}
            StepResult::PendingChoice => {
                return np(format!("a choice opens in {who}'s end of turn"));
            }
            _ if st.is_over => break,
            other => {
                return np(format!("{who}'s enemy turn stops ({other:?})"));
            }
        }
        if st.is_over {
            break;
        }
    }
    Ok(match (st.is_over, st.player_won) {
        (false, _) => Ended::No,
        (true, true) => Ended::Won,
        (true, false) => Ended::Lost,
    })
}

/// The end of the turn and the enemy turn, stopping before
/// `start_player_turn`, every stream reseeded with `seed` first.
fn enemy_turn(st: &mut CombatState, seed: u64, who: &str) -> Res<()> {
    match enemy_turn_ending(st, seed, who)? {
        Ended::No => Ok(()),
        _ => np(format!("the fight ends in {who}'s enemy turn")),
    }
}

// ─────────────────────────────── checkpoints ───────────────────────────────

/// Unspent energy outlives the turn (module doc).
pub(crate) fn energy_carries(st: &CombatState) -> bool {
    st.relics.owns(RelicKind::IceCream) || st.relics.owns(RelicKind::PaelsTears)
}

/// Checkpoint 1: what B has more of.
fn checkpoint1(a: &CombatState, b: &CombatState, opts: &Opts) -> Res<Vec<String>> {
    let mut better = Vec::new();
    if opts.energy_always || energy_carries(a) {
        let (ea, eb) = (a.player.energy, b.player.energy);
        if eb < ea {
            return nd(format!("energy at the end of the turn: B {eb} < A {ea}"));
        }
        if eb > ea {
            better.push("energy left".into());
        }
    }
    // This turn's melodies are not compared (module doc): every reader
    // is an in-turn hook, and the plan is over.
    Ok(better)
}

fn creature(st: &CombatState, id: NonZeroU32) -> Option<&sts2_core::Creature> {
    st.creatures.iter().find(|c| c.id == id)
}

fn creature_mut(st: &mut CombatState, id: NonZeroU32) -> Option<&mut sts2_core::Creature> {
    st.creatures.iter_mut().find(|c| c.id == id)
}

/// HP and block as compared: a dead creature's are 0.
fn hp_block(c: &sts2_core::Creature) -> (i32, i32) {
    if c.current_hp <= 0 {
        (0, 0)
    } else {
        (c.current_hp, c.block)
    }
}

/// Block outlives the next turn's start (module doc).
pub(crate) fn block_carries(st: &CombatState) -> bool {
    st.player_power_amount(PowerKind::Barricade) > 0
        || st.player_power_amount(PowerKind::Blur) > 0
        || st.relics.owns(RelicKind::SturdyClamp)
}

/// S-9(`front::s9_keep`): 적 턴 뒤 상태 `b`가 `a` 이상인가(checkpoint 2 그대로:
/// 플레이어 HP·최대 HP ≥, 이월 방어도 ≥, 적 HP·방어도 ≤, 포션 ⊇, 나머지 같음).
pub(crate) fn post_turn_ge(a: &CombatState, b: &CombatState, relax: bool) -> bool {
    checkpoint2(a, b, relax).is_ok()
}

/// S-9: 오라클(`compare_world`)이 턴 종료·적 턴 뒤에 거는 가드(맞으면 반응하는 적을
/// 더 때림, 처치 반응, HP 경계, 어둠 구체)를 통과하나.
pub(crate) fn oracle_guard(a: &CombatState, b: &CombatState) -> bool {
    guard(a, b).is_ok()
}

/// Checkpoint 2: what B has more of, or why B is worse or merely different.
#[allow(clippy::too_many_lines)]
fn checkpoint2(a: &CombatState, b: &CombatState, relax: bool) -> Res<Vec<String>> {
    let mut better = Vec::new();
    let mut ge = |what: &str, va: i32, vb: i32| -> Res<()> {
        if vb < va {
            return nd(format!("{what}: B {vb} < A {va}"));
        }
        if vb > va {
            better.push(what.to_string());
        }
        Ok(())
    };
    ge("player HP", a.player.current_hp, b.player.current_hp)?;
    ge("player max HP", a.player.max_hp, b.player.max_hp)?;
    if block_carries(a) {
        ge("player block", a.player.block, b.player.block)?;
    }
    if a.enemy_uids != b.enemy_uids {
        return nd("the enemies differ");
    }
    let mut killed: Vec<NonZeroU32> = Vec::new();
    for (i, u) in a.enemy_uids.iter().enumerate() {
        let (Some(ca), Some(cb)) = (creature(a, u.0), creature(b, u.0)) else {
            return nd("an enemy is missing");
        };
        let ((ha, ba), (hb, bb)) = (hp_block(ca), hp_block(cb));
        let n = i + 1;
        if ca.current_hp <= 0 && cb.current_hp > 0 {
            return nd(format!("enemy #{n} dies in A only"));
        }
        if hb > ha {
            return nd(format!("enemy #{n} HP: B {hb} > A {ha}"));
        }
        if bb > ba {
            return nd(format!("enemy #{n} block: B {bb} > A {ba}"));
        }
        if cb.current_hp <= 0 {
            // Dead in B (in A too, or not): only its HP is compared.
            killed.push(u.0);
            if ca.current_hp > 0 {
                better.push(format!("enemy #{n} killed"));
            }
        } else if hb < ha {
            better.push(format!("enemy #{n} HP"));
        }
        if bb < ba && !killed.contains(&u.0) {
            better.push(format!("enemy #{n} block"));
        }
    }
    potions_superset(a, b, &mut better)?;
    // The rest: equal.
    let (mut na, mut nb) = (canon2(a, relax), canon2(b, relax));
    fold_ethereal(a, b, &mut na, &mut nb);
    nb.player.current_hp = na.player.current_hp;
    nb.player.max_hp = na.player.max_hp;
    nb.player.block = na.player.block;
    nb.player.energy = na.player.energy;
    nb.player.potions.clone_from(&na.player.potions);
    nb.player
        .potion_slot_indices
        .clone_from(&na.player.potion_slot_indices);
    if let Some(p) = na.player.creature_uid {
        if let (Some(x), Some(y)) = (creature(&na, p.0).cloned(), creature_mut(&mut nb, p.0)) {
            y.current_hp = x.current_hp;
            y.max_hp = x.max_hp;
            y.block = x.block;
        }
    }
    for u in &na.enemy_uids {
        let Some(x) = creature(&na, u.0).cloned() else {
            continue;
        };
        if killed.contains(&u.0) {
            // B's dead creature against A's live one: the whole record.
            if let Some(y) = creature_mut(&mut nb, u.0) {
                *y = x;
            }
        } else if let Some(y) = creature_mut(&mut nb, u.0) {
            y.current_hp = x.current_hp;
            y.block = x.block;
        }
    }
    if !killed.is_empty() {
        // The arrows stuck in an enemy B killed: back in B's quiver.
        let stuck: Vec<u8> = na
            .player
            .fool
            .as_deref()
            .map(|f| {
                f.impaled
                    .iter()
                    .filter(|(c, _)| killed.contains(&c.0))
                    .flat_map(|(_, s)| s.iter().copied())
                    .collect()
            })
            .unwrap_or_default();
        if let (Some(fa), Some(fb)) = (na.player.fool.as_deref_mut(), nb.player.fool.as_deref_mut())
        {
            fa.impaled.retain(|(c, _)| !killed.contains(&c.0));
            for s in stuck {
                let s = usize::from(s);
                if let (Some(x), Some(y)) = (fa.arrows.get_mut(s), fb.arrows.get(s)) {
                    if y.status == sts2_core::fool::ArrowStatus::Retrieved {
                        *x = *y;
                    }
                }
            }
        }
    }
    if na != nb {
        return nd(format!("differs: {}", replay::difference(&na, &nb)));
    }
    let ai = |s: &CombatState| -> Vec<String> {
        s.enemy_uids
            .iter()
            .filter(|u| !killed.contains(&u.0))
            .filter_map(|u| creature(s, u.0))
            .map(|c| format!("{:?}", c.ai))
            .collect()
    };
    if ai(a) != ai(b) {
        return nd("differs: the enemies' AI state");
    }
    let (va, vb) = (
        replay::power_view_without(a, &killed),
        replay::power_view_without(b, &killed),
    );
    if va != vb {
        if replay::debug() {
            eprintln!("DOMINANCE powers\n  a {va}\n  b {vb}");
        }
        return nd("differs: powers");
    }
    Ok(better)
}

/// The potions a comparison counts: Potion-Shaped Rock is left out while
/// Petrified Toad is held (module doc).
pub(crate) fn counted_potions(st: &CombatState) -> Vec<String> {
    let toad = st.relics.owns(RelicKind::PetrifiedToad);
    st.player
        .potions
        .iter()
        .filter(|&&k| !(toad && k == PotionKind::PotionShapedRock))
        .map(|k| format!("{k:?}"))
        .collect()
}

/// B's potions a multiset superset of A's ([`counted_potions`]).
fn potions_superset(a: &CombatState, b: &CombatState, better: &mut Vec<String>) -> Res<()> {
    let mut pa = counted_potions(a);
    for k in counted_potions(b) {
        if let Some(i) = pa.iter().position(|x| *x == k) {
            pa.remove(i);
        } else {
            better.push(format!("potion {k} kept"));
        }
    }
    if let Some(k) = pa.first() {
        return nd(format!("B lacks A's potion {k}"));
    }
    Ok(())
}

/// An Ethereal card one line played and the other let exhaust at the end
/// of the turn: out of both lines' piles, and out of the exhaust count
/// unless Midnight reads it (module doc).
fn fold_ethereal(a: &CombatState, b: &CombatState, na: &mut CombatState, nb: &mut CombatState) {
    let ethereal = |s: &CombatState, u: CardUid| {
        sts2_core::card_by_uid(&s.cards, u)
            .is_some_and(|c| sts2_core::combat_loop::card_is_ethereal_at_play(s, c))
    };
    let split = |x: &CombatState, y: &CombatState| -> Vec<CardUid> {
        x.player
            .exhaust
            .iter()
            .copied()
            .filter(|&u| y.player.discard.contains(&u) && (ethereal(x, u) || ethereal(y, u)))
            .collect()
    };
    let mut fold = split(a, b);
    fold.extend(split(b, a));
    if fold.is_empty() {
        return;
    }
    for n in [&mut *na, &mut *nb] {
        n.player.exhaust.retain(|u| !fold.contains(u));
        n.player.discard.retain(|u| !fold.contains(u));
    }
    // The play's own record on the card goes with it (an X card's
    // `energy_spent`; a non-X card's the canon already zeroed:
    // `replay::canon`).
    for &u in &fold {
        if let (Some(x), Some(y)) = (
            sts2_core::card_by_uid(&na.cards, u).copied(),
            sts2_core::card_by_uid_mut(&mut nb.cards, u),
        ) {
            *y = x;
        }
    }
    let midnight = a
        .cards
        .iter()
        .any(|c| c.card_id == sts2_core::cards::CardId::Midnight);
    if !midnight {
        nb.combat_log.cards_exhausted_this_combat = na.combat_log.cards_exhausted_this_combat;
    }
}

/// The relics whose C# class keeps its counter for the run, a
/// `[SavedProperty]` (decompiled v0.114.0 `Models.Relics/*.cs`); every
/// other relic's counter is the fight's own.
pub const PERSISTENT_RELICS: &[RelicKind] = &[
    RelicKind::ArchaicTooth,
    RelicKind::BathRobes,
    RelicKind::BookOfFiveRings,
    RelicKind::BoneTea,
    RelicKind::Byrdine,
    RelicKind::Byrdpip,
    RelicKind::DustyTome,
    RelicKind::EmberTea,
    RelicKind::FakeHappyFlower,
    RelicKind::FakeVenerableTeaSet,
    RelicKind::FishingRod,
    RelicKind::FurCoat,
    RelicKind::GalacticDust,
    RelicKind::Girya,
    RelicKind::GoldenCompass,
    RelicKind::HappyFlower,
    RelicKind::IronClub,
    RelicKind::JossPaper,
    RelicKind::LastingCandy,
    RelicKind::LavaLamp,
    RelicKind::LavaRock,
    RelicKind::LizardTail,
    RelicKind::MawBank,
    RelicKind::Nunchaku,
    RelicKind::PaelsLegion,
    RelicKind::PaelsTooth,
    RelicKind::PaelsWing,
    RelicKind::PenNib,
    RelicKind::Pendulum,
    RelicKind::PollinousCore,
    RelicKind::PumpkinCandle,
    RelicKind::SeaGlass,
    RelicKind::SilkenTress,
    RelicKind::SilverCrucible,
    RelicKind::SwordOfStone,
    RelicKind::TeaOfDiscourtesy,
    RelicKind::TouchOfOrobas,
    RelicKind::ToyBox,
    RelicKind::TuningFork,
    RelicKind::VenerableTeaSet,
    RelicKind::WingedBoots,
    RelicKind::WongosMysteryTicket,
    RelicKind::Wuppy,
];

/// A relic as the run keeps it: kind, wax, melted, a persistent counter.
type RunRelic = (RelicKind, bool, bool, Option<i32>);

/// The persistent relics whose counter moves only as a fight ends won, by
/// one step, in that direction (decompiled v0.114.0 `Models.Relics/*.cs`):
///
/// - Sword of Stone, `ElitesDefeated++` in `AfterCombatVictory` in an elite
///   room; the engine counts the elites left, down (`listener_sword_of_stone`).
/// - Fishing Rod (`CombatsSeen`), Toy Box (`CombatsSeen`) and Wongo's
///   Mystery Ticket (`CombatsFinished`), up in `AfterCombatEnd`; Lasting
///   Candy (`CombatRewardsSeen`), up in `BeforeCombatRewardOffered`. The
///   engine keeps these run-side, so a fight's mirror does not move them
///   today; listed so that one that does is read the same way.
///
/// A line still fighting reaches the step only by ending the fight too, so
/// a line that won it, one step ahead, is no worse. Every other persistent
/// counter must be equal.
const VICTORY_COUNTERS: &[(RelicKind, i32)] = &[
    (RelicKind::SwordOfStone, -1),
    (RelicKind::FishingRod, 1),
    (RelicKind::ToyBox, 1),
    (RelicKind::WongosMysteryTicket, 1),
    (RelicKind::LastingCandy, 1),
];

/// B's counter `cb` is A's `ca` or one fight's win further ([`VICTORY_COUNTERS`]).
fn victory_step(kind: RelicKind, ca: i32, cb: i32) -> bool {
    VICTORY_COUNTERS
        .iter()
        .any(|&(k, step)| k == kind && (cb == ca || cb == ca + step))
}

/// The relics as the run keeps them: every relic's kind and wax / melted
/// flags, and a persistent relic's counter.
fn run_relics(st: &CombatState) -> Vec<RunRelic> {
    st.relics
        .iter()
        .map(|r| {
            let counter = PERSISTENT_RELICS.contains(&r.kind).then_some(r.counter);
            (r.kind, r.is_wax, r.is_melted, counter)
        })
        .collect()
}

/// The fight's cards that grow for the run (`exit_combat`'s
/// `propagate_*`): the run-scaling cards, Show Off, Goopy-enchanted cards.
fn run_cards(st: &CombatState) -> Vec<String> {
    use sts2_core::cards::{run_persistent_scaled_stat, CardId, EnchantmentId};
    st.cards
        .iter()
        .filter(|c| {
            run_persistent_scaled_stat(c.card_id).is_some()
                || c.card_id == CardId::ShowOffCard
                || c.has_enchantment(EnchantmentId::Goopy)
        })
        .map(|c| format!("{c:?}"))
        .collect()
}

/// What outlives the fight (module doc), B against A: what B has more of,
/// or why B is worse or merely different. `a_ended`: A's fight is over
/// too (else A is still fighting, and what it may yet win back counts for
/// it).
fn persistent(a: &CombatState, b: &CombatState, a_ended: bool) -> Res<Vec<String>> {
    let mut better = Vec::new();
    let mut ge = |what: &str, va: i32, vb: i32| -> Res<()> {
        if vb < va {
            return nd(format!("{what}: B {vb} < A {va}"));
        }
        if vb > va {
            better.push(what.to_string());
        }
        Ok(())
    };
    ge("player HP", a.player.current_hp, b.player.current_hp)?;
    ge("player max HP", a.player.max_hp, b.player.max_hp)?;
    let gold = |s: &CombatState, ended: bool| {
        let held = if ended {
            0
        } else {
            sts2_core::stolen_gold_outstanding(s)
        };
        s.gold + s.heist_recovered_gold.max(0) + held
    };
    ge("gold", gold(a, a_ended), gold(b, true))?;
    potions_superset(a, b, &mut better)?;
    let (ra, rb) = (run_relics(a), run_relics(b));
    let same = |x: &RunRelic, y: &RunRelic| {
        x == y
            || (x.0, x.1, x.2) == (y.0, y.1, y.2)
                && matches!((x.3, y.3), (Some(ca), Some(cb)) if victory_step(x.0, ca, cb))
    };
    if ra.len() != rb.len() || ra.iter().zip(&rb).any(|(x, y)| !same(x, y)) {
        let which = ra
            .iter()
            .zip(&rb)
            .find(|(x, y)| !same(x, y))
            .map_or_else(|| "?".to_string(), |(x, _)| format!("{:?}", x.0));
        return nd(format!("a relic's run-long counter differs: {which}"));
    }
    if a.master_deck != b.master_deck {
        return nd("the deck differs");
    }
    if run_cards(a) != run_cards(b) {
        return nd("a deck card's run-long growth differs");
    }
    let stolen = |s: &CombatState| s.swipe_stolen.iter().filter(|x| !x.reclaimed).count();
    if stolen(b) > 0 && (!a_ended || stolen(b) > stolen(a)) {
        return np("B leaves a stolen card with the thief");
    }
    if b.escaped_creatures > a.escaped_creatures {
        return nd("more enemies fled in B");
    }
    for k in [
        PowerKind::ForbiddenGrimoire,
        PowerKind::Royalties,
        PowerKind::Improvement,
    ] {
        if a.player_power_amount(k) != b.player_power_amount(k) {
            return nd(format!("{k:?} differs"));
        }
    }
    if a.event_combat_timed_out != b.event_combat_timed_out {
        return nd("the event fight's timer differs");
    }
    Ok(better)
}

/// [`persistent`] for two fights over and won: B's what-outlives-the-fight
/// at least A's, and what B has more of.
///
/// # Errors
///
/// Why B is worse, merely different, or not proven.
pub fn persistent_ge(a: &CombatState, b: &CombatState) -> Result<Vec<String>, String> {
    persistent(a, b, true).map_err(|f| match f {
        Fail::NotDominant(r) | Fail::NotProven(r) => r,
    })
}

// ─────────────────────────────── next-turn kill ───────────────────────────────

/// A checkpoint-2 reason that is an enemy's HP alone (B left it higher):
/// what the next-turn kill ([`next_turn_kill`]) can make up for.
#[must_use]
pub fn is_enemy_hp(reason: &str) -> bool {
    reason.starts_with("enemy #") && reason.contains(" HP: B ")
}

/// Cards whose presence in the hand, once drawn, can stop or weaken a
/// kill the guaranteed cards make (decompiled v0.114.0): `Cards/Void.cs`
/// (`AfterCardDrawn`: energy lost), `Cards/Normality.cs` and
/// `Cards/Enthralled.cs` (`ShouldPlay`: plays refused). A card with an
/// affliction (`Powers/{Ringing,Smoggy,ChainsOfBinding}Power.cs` refuse
/// the plays of the afflicted ones) or `Enchantments/Slither.cs` counts as
/// well.
pub const HARMFUL_DRAWS: &[sts2_core::cards::CardId] = &[
    sts2_core::cards::CardId::Void,
    sts2_core::cards::CardId::Normality,
    sts2_core::cards::CardId::Enthralled,
];

/// Player powers whose `AfterCardDrawn` reads the drawn card's identity
/// (decompiled v0.114.0 `Powers/{Hellraiser,Iteration,Pagestorm}Power.cs`:
/// Strike tag, Status type, Ethereal): with them, which card a random
/// draw brings matters beyond what it can play.
pub const DRAW_READERS: &[PowerKind] = &[
    PowerKind::Hellraiser,
    PowerKind::Iteration,
    PowerKind::Pagestorm,
];

/// Enemy powers that act at the player's turn start (decompiled v0.114.0
/// `Powers/RampartPower.cs`, `AfterSideTurnStart` on the player's side:
/// the turret operators' block; `Powers/HardenedShellPower.cs`, its
/// per-turn damage tally reset). The proof leaves such a fight alone.
pub const TURN_START_REACTORS: &[PowerKind] = &[PowerKind::Rampart, PowerKind::HardenedShell];

fn harmful_draw(st: &CombatState, uid: CardUid) -> Option<String> {
    let c = sts2_core::card_by_uid(&st.cards, uid)?;
    let bad = HARMFUL_DRAWS.contains(&c.card_id)
        || c.affliction.is_some()
        || c.has_enchantment(sts2_core::cards::EnchantmentId::Slither);
    bad.then(|| c.card_id.to_python_name().to_string())
}

/// The living enemies as the player's turn start may change them.
fn enemy_view(st: &CombatState) -> Vec<(NonZeroU32, i32, i32, Vec<String>)> {
    st.enemy_uids
        .iter()
        .filter_map(|u| creature(st, u.0))
        .filter(|c| c.current_hp > 0)
        .map(|c| {
            (
                c.id,
                c.current_hp,
                c.block,
                replay::power_list(st, &c.powers),
            )
        })
        .collect()
}

/// The living enemies' HP and block, summed: what a kill must take off.
fn enemy_total(st: &CombatState) -> i32 {
    st.enemy_uids
        .iter()
        .filter_map(|u| creature(st, u.0))
        .map(|c| {
            let (h, b) = hp_block(c);
            h + b
        })
        .sum()
}

/// The next turn's hand split by what it surely holds: `b` after the enemy
/// turn, `n` after the next turn's start, `drawn` the cards its start drew.
/// Sure: the cards kept in hand (Retain), the draw pile when the start drew
/// all of it, the pinned top cards it drew, the cards the start made.
/// Unsure: the rest of the hand, and every card a random draw could have
/// brought instead (the draw pile when it drew part of it, the discard
/// pile when it reshuffled).
fn next_hand(b: &CombatState, n: &CombatState, drawn: usize) -> (Vec<CardUid>, Vec<CardUid>) {
    let p = &b.player;
    let pile_all = drawn >= p.draw.len();
    let pinned: Vec<CardUid> = p.pinned_top.iter().take(drawn).copied().collect();
    let made = |u: CardUid| usize::try_from(u.0.get()).unwrap_or(usize::MAX) > b.cards.len();
    let (mut sure, mut unsure) = (Vec::new(), Vec::new());
    for &u in &n.player.hand {
        if p.hand.contains(&u)
            || (pile_all && p.draw.contains(&u))
            || pinned.contains(&u)
            || made(u)
        {
            sure.push(u);
        } else {
            unsure.push(u);
        }
    }
    if !pile_all {
        unsure.extend(p.draw.iter().filter(|u| !pinned.contains(u)));
    }
    if drawn > p.draw.len() {
        unsure.extend(p.discard.iter().copied());
    }
    (sure, unsure)
}

/// The one-play kills of the sure cards at the next turn's energy, then
/// (none found) an optimistic bound: each sure card's best single-play
/// damage at any energy, doubled for what one play can add to another
/// (Vulnerable is 1.5x); a sure card that is not an Attack, or a rock to
/// throw, lifts the bound. `Err`: the bound falls short.
fn quick_bounds(n: &CombatState, sure: &[CardUid]) -> Result<Vec<Taken>, String> {
    use sts2_core::cards::CardType;
    let need = enemy_total(n);
    let toad = n.relics.owns(RelicKind::PetrifiedToad);
    let rock = toad && n.player.potions.contains(&PotionKind::PotionShapedRock);
    let mut kills = Vec::new();
    let mut rich = n.clone();
    rich.player.energy = 99;
    let mut best: BTreeMap<CardUid, i32> = BTreeMap::new();
    let mut bounded = !rock;
    for (st, real) in [(n, true), (&rich, false)] {
        for a in sts2_core::legal_actions(st) {
            let sts2_core::Action::PlayCard { hand_index, target } = a else {
                continue;
            };
            let Some(&uid) = st.player.hand.get(usize::from(hand_index)) else {
                continue;
            };
            if !sure.contains(&uid) {
                continue;
            }
            let t = Taken::Play { uid, target };
            let mut s = st.clone();
            if replay::exec(&mut s, t).is_err() {
                continue;
            }
            if real {
                if won(&s) {
                    kills.push(t);
                }
                continue;
            }
            let is_attack = sts2_core::card_by_uid(&st.cards, uid)
                .is_some_and(|c| c.card_type == CardType::Attack);
            if !is_attack {
                bounded = false;
            }
            let dealt = need - enemy_total(&s);
            let e = best.entry(uid).or_insert(0);
            *e = (*e).max(dealt);
        }
        if !kills.is_empty() {
            return Ok(kills);
        }
    }
    let top: i32 = best.values().map(|&d| d.max(0)).sum::<i32>() * 2;
    if bounded && top < need {
        return Err(format!(
            "next turn: the guaranteed cards deal at most {top} < {need}"
        ));
    }
    Ok(Vec::new())
}

/// B's kill at the start of its next turn, for one outcome after the enemy
/// turn (`a`, `b`), whose checkpoint 2 failed on an enemy's HP alone
/// ([`crate::rule_next_lethal`]'s module doc has the argument). What B has
/// more of, or why it is not proven.
#[allow(clippy::too_many_lines)]
fn next_turn_kill(
    a: &CombatState,
    b: &CombatState,
    nl: &NextLethal,
    opts: &Opts,
) -> Res<Vec<String>> {
    let (ha, hb) = (a.player.current_hp, b.player.current_hp);
    if hb <= ha {
        return nd(format!(
            "next turn: player HP after the enemy turn: B {hb} is not above A {ha}"
        ));
    }
    if b.relics.owns(RelicKind::MeatOnTheBone) {
        return np("next turn: Meat on the Bone heals at a fight's end");
    }
    for u in &b.enemy_uids {
        if let Some(c) = creature(b, u.0).filter(|c| c.current_hp > 0) {
            if let Some(k) = TURN_START_REACTORS.iter().find(|&&k| has_power(b, c, &[k])) {
                return np(format!(
                    "next turn: an enemy reacts at the player's turn start ({k:?})"
                ));
            }
        }
    }
    // The next turn's start.
    let mut n = b.clone();
    let calls0 = counters(&n);
    let drawn0 = n.cards_drawn;
    let top0 = replay::TopMark::of(&n);
    let enemies0 = enemy_view(&n);
    match sts2_core::combat_loop::end_turn_phase(
        &mut n,
        sts2_core::combat_loop::END_TURN_PHASE_COUNT - 1,
    ) {
        StepResult::Advanced => {}
        StepResult::PendingChoice => return np("next turn: a choice opens at its start"),
        _ if n.is_over => {}
        other => return np(format!("next turn: its start stops ({other:?})")),
    }
    if n.is_over && !n.player_won {
        return nd("next turn: B dies at its start");
    }
    let shuffle = stream_index("shuffle");
    let rolled = counters(&n)
        .iter()
        .zip(&calls0)
        .enumerate()
        .any(|(i, (x, y))| i != shuffle && x != y);
    if rolled {
        return np("next turn: its start rolls");
    }
    let mut lines: Vec<(Vec<Taken>, CombatState)> = Vec::new();
    if n.is_over {
        lines.push((Vec::new(), n.clone()));
    } else {
        if enemy_view(&n) != enemies0 {
            return np("next turn: an enemy changes at the player's turn start");
        }
        if n.player.hand.len() >= sts2_core::cards::HAND_LIMIT {
            return np("next turn: the hand is full");
        }
        let drawn = usize::from(n.cards_drawn.saturating_sub(drawn0));
        if top0.took(&n) > drawn {
            // Mayhem's turn-start auto-play: the hand does not hold every
            // card the start took off the pile.
            return np("next turn: its start takes from the draw pile without drawing");
        }
        let (sure, unsure) = next_hand(b, &n, drawn);
        if let Some(bad) = unsure.iter().find_map(|&u| harmful_draw(&n, u)) {
            return np(format!("next turn: a card it may draw is harmful ({bad})"));
        }
        if !unsure.is_empty() {
            if let Some(k) = DRAW_READERS
                .iter()
                .find(|&&k| n.player_power_amount(k) != 0)
            {
                return np(format!("next turn: {k:?} reads the cards it draws"));
            }
        }
        let quick = quick_bounds(&n, &sure).or_else(np)?;
        let top_n = replay::TopMark::of(&n);
        let deterministic =
            |end: &CombatState| top_n.took(end) == 0 && !touches_rng(&n, end) && won(end);
        for t in quick {
            let mut s = n.clone();
            if replay::exec(&mut s, t).is_ok() && deterministic(&s) {
                lines.push((vec![t], s));
            }
        }
        if lines.is_empty() {
            let cfg = crate::rules::Cfg {
                lethal_nodes: nl.nodes,
                lethal_soft_ms: nl.soft_ms,
                lethal_hard_ms: nl.hard_ms,
                ..crate::rules::Cfg::default()
            };
            let deadline = opts
                .deadline
                .unwrap_or_else(|| Instant::now() + std::time::Duration::from_secs(3600));
            let found = crate::rules::search_lethal_among(&n, &sure, &cfg, deadline).found;
            if found.is_empty() {
                return np("next turn: the guaranteed cards find no kill");
            }
            if found.iter().all(|f| f.potions > 0) {
                return np("next turn: the kill needs a potion");
            }
            for f in found {
                if f.potions == 0 && deterministic(&f.end) {
                    lines.push((f.moves, f.end));
                }
            }
            if lines.is_empty() {
                return np("next turn: every kill draws or rolls");
            }
        }
    }
    lines.sort_by_key(|(m, e)| (std::cmp::Reverse(e.player.current_hp), m.len()));
    // What outlives the fight, B's kill against A after its enemy turn.
    let same = |x: &RunRelic, y: &RunRelic| {
        x == y
            || (x.0, x.1, x.2) == (y.0, y.1, y.2)
                && matches!((x.3, y.3), (Some(ca), Some(cb)) if victory_step(x.0, ca, cb))
    };
    let mut why = Fail::NotProven("next turn: no kill kept".into());
    for (_, end) in &lines {
        let (rn, re) = (run_relics(&n), run_relics(end));
        if rn.len() != re.len() || rn.iter().zip(&re).any(|(x, y)| !same(x, y)) {
            why = Fail::NotProven("next turn: the kill moves a run-long relic counter".into());
            continue;
        }
        // The turn start's own counter steps (A's next turn takes them as
        // well) are left out: B's relics as its enemy turn left them.
        let mut cmp = end.clone();
        cmp.relics.clone_from(&b.relics);
        match persistent(a, &cmp, false) {
            Ok(mut better) if better.iter().any(|k| k == "player HP") => {
                better.push("next-turn kill".into());
                return Ok(better);
            }
            Ok(_) => {
                why = Fail::NotDominant("next turn: B's HP after the kill is not above A's".into());
            }
            Err(e) => why = e,
        }
    }
    Err(why)
}

/// [`replay::canon`] and the checkpoint-2 normalization (module doc).
pub(crate) fn canon2(s: &CombatState, relax: bool) -> CombatState {
    let mut c = replay::canon(s, relax);
    c.combat_log.card_play_log.clear();
    c.combat_log.reset_per_turn();
    // `reset_per_turn` snapshots this turn's finished plays as the last
    // turn's; only Pale Blue Dot before v0.111.0 reads that
    // (`hooks.rs`, `PowerKind::PaleBlueDot`).
    if s.game_version >= sts2_core::GameVersion::V0_111_0 {
        c.combat_log.card_plays_finished_last_player_turn = 0;
    }
    c.energy_wasted = 0;
    // The player's hits that lost HP this combat: it follows the player's HP
    // (compared above), and only Tear Asunder reads it
    // (`Cards/TearAsunder.cs` `CalculatedHits`).
    if !s
        .cards
        .iter()
        .any(|k| k.card_id == sts2_core::cards::CardId::TearAsunder)
    {
        c.combat_log.unblocked_damage_received_this_combat = 0;
    }
    // The combat's play counts, each compared only when its reader is in
    // the fight: Gold Axe (`Cards/GoldAxe.cs`) the plays, Banshee's Cry and
    // Pull From Below (`Cards/BansheesCry.cs`, `Cards/PullFromBelow.cs`)
    // the Ethereal plays. (`check_for_empty_hand` reads the play count only
    // within one call.)
    let holds = |id: sts2_core::cards::CardId| s.cards.iter().any(|k| k.card_id == id);
    if !holds(sts2_core::cards::CardId::GoldAxe) {
        c.combat_log.player_card_plays_this_combat = 0;
    }
    if !holds(sts2_core::cards::CardId::BansheesCry)
        && !holds(sts2_core::cards::CardId::PullFromBelow)
    {
        c.combat_log.ethereal_cards_played_this_combat = 0;
    }
    // `reset_seat_for_turn`'s player fields.
    let p = &mut c.player;
    p.shivs_played_this_turn = 0;
    p.cards_played_this_turn = [0; 6];
    p.card_plays_started_this_turn = 0;
    p.stars_gained_this_turn = 0;
    p.powered_hits_this_turn = 0;
    p.powered_hits_by_target_this_turn.clear();
    p.skills_played_this_turn = 0;
    p.request_end_turn_after_play = false;
    p.cards_first_in_series_this_turn = 0;
    if let Some(f) = p.fool.as_deref_mut() {
        // Compared at checkpoint 1; reset lazily by the turn stamp.
        f.melody = sts2_core::fool::MelodyTurn::default();
        // Only ever compared against this turn's melody records.
        f.play_seq = 0;
        // The play that finished last: set as a play finishes, read only by
        // that play's `AfterCardPlayed` listeners (`fool::finished_play_was_first`,
        // `fool::after_card_played_power`).
        f.last_finished_seq = 0;
    }
    c
}

// ───────────────────────────────── guard ─────────────────────────────────

use crate::turn_context::{ON_DEATH_MONSTERS, ON_DEATH_POWERS, ON_HIT_POWERS};

/// `(monster, below)`: the HP threshold events; `below(hp, max)` is true
/// past the threshold.
/// `below(hp, max_hp)`: past the threshold.
type Below = fn(i32, i32) -> bool;

const THRESHOLD_MONSTERS: &[(&str, Below)] = &[("FrogKnight", |hp, max| hp < max / 2)];

fn has_power(st: &CombatState, c: &sts2_core::Creature, kinds: &[PowerKind]) -> bool {
    c.powers.iter().any(|p| {
        st.powers
            .get_by_id(p.0)
            .is_some_and(|w| kinds.contains(&w.kind))
    })
}

/// The threshold guard (module doc).
fn guard(a: &CombatState, b: &CombatState) -> Res<()> {
    let mut any_hp_diff = false;
    let mut b_kills = false;
    for u in &a.enemy_uids {
        let (Some(ca), Some(cb)) = (creature(a, u.0), creature(b, u.0)) else {
            continue;
        };
        let name = ca.monster_id.0;
        let ((ha, ba), (hb, bb)) = (hp_block(ca), hp_block(cb));
        any_hp_diff |= ha != hb;
        if ca.current_hp > 0 && cb.current_hp <= 0 {
            b_kills = true;
        }
        for (m, below) in THRESHOLD_MONSTERS {
            if *m == name && below(hb, cb.max_hp) && !below(ha, ca.max_hp) {
                return np(format!("B pushes {name} past its HP threshold"));
            }
        }
        let hit_more = hb < ha || (hb == ha && bb < ba);
        let on_hit = has_power(a, ca, ON_HIT_POWERS) || has_power(b, cb, ON_HIT_POWERS);
        if hit_more && on_hit {
            return np(format!("B hits {name} harder, and it reacts to hits"));
        }
    }
    if b_kills {
        let reacts = |s: &CombatState| {
            s.player_power_amount(PowerKind::Hex) > 0 || s.enemy_uids
                .iter()
                .filter_map(|u| creature(s, u.0))
                .any(|c| {
                    ON_DEATH_MONSTERS.contains(&c.monster_id.0) || has_power(s, c, ON_DEATH_POWERS)
                })
        };
        if reacts(a) || reacts(b) {
            return np("B kills an enemy A does not, and the fight reacts to deaths");
        }
    }
    let (pa, pb) = (a.player.current_hp, b.player.current_hp);
    if pa != pb && (a.relics.owns(RelicKind::RedSkull) || a.relics.owns(RelicKind::MeatOnTheBone)) {
        let half = |s: &CombatState, hp: i32| hp * 2 <= s.player.max_hp;
        if half(a, pa) != half(b, pb) {
            return np("the player's HP crosses a relic's threshold");
        }
    }
    if any_hp_diff
        && a.player
            .orbs
            .slots
            .iter()
            .any(|o| matches!(o, sts2_core::Orb::Dark { .. }))
        && a.enemy_uids
            .iter()
            .filter_map(|u| creature(a, u.0))
            .filter(|c| c.current_hp > 0)
            .count()
            > 1
    {
        return np("a Dark orb evokes on the lowest-HP enemy");
    }
    Ok(())
}

// ─────────────────────────────── RNG streams ───────────────────────────────

const STREAMS: &[&str] = &[
    "rng",
    "up_front",
    "shuffle",
    "unknown_map_point",
    "combat_card_generation",
    "combat_potion_generation",
    "combat_card_selection",
    "combat_energy_costs",
    "combat_targets",
    "monster_ai",
    "niche",
    "combat_orbs",
    "treasure_room",
    "run_manager",
    "rewards",
    "shops",
    "transformations",
    "non_combat_generation",
];

fn stream_index(name: &str) -> usize {
    STREAMS.iter().position(|s| *s == name).expect("a stream")
}

pub(crate) fn streams(st: &mut CombatState) -> [&mut Rng; 18] {
    let r = &mut st.run_rng;
    [
        &mut st.rng,
        &mut r.up_front,
        &mut r.shuffle,
        &mut r.unknown_map_point,
        &mut r.combat_card_generation,
        &mut r.combat_potion_generation,
        &mut r.combat_card_selection,
        &mut r.combat_energy_costs,
        &mut r.combat_targets,
        &mut r.monster_ai,
        &mut r.niche,
        &mut r.combat_orbs,
        &mut r.treasure_room,
        &mut r.run_manager,
        &mut r.rewards,
        &mut r.shops,
        &mut r.transformations,
        &mut r.non_combat_generation,
    ]
}

fn counters(st: &CombatState) -> Vec<u32> {
    let mut c = st.clone();
    streams(&mut c).iter().map(|r| r.counter()).collect()
}

/// Every stream of `st` reseeded from `seed`, each its own.
pub(crate) fn reseed(st: &mut CombatState, seed: u64) {
    for (i, r) in streams(st).into_iter().enumerate() {
        *r = Rng::from_search_seed(mix(seed, i as u64 + 1));
    }
}

pub(crate) fn mix(seed: u64, n: u64) -> u64 {
    sts2_core::run_rng_set::splitmix64(seed ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// The pair of states as the class search tells worlds apart: the
/// comparison's normalization, the RNG cursors left out, the card uids
/// relabelled.
fn pair_key(a: &CombatState, b: &CombatState, relax: bool) -> u64 {
    // Up to which identical card is which ([`crate::symmetry::key`]): worlds
    // whose random pick fell on another of several identical cards are one
    // class.
    let mut h = std::collections::hash_map::DefaultHasher::new();
    crate::symmetry::key(a, relax, false).hash(&mut h);
    crate::symmetry::key(b, relax, false).hash(&mut h);
    h.finish()
}

// ─────────────────────────────── continuation ───────────────────────────────

/// A move of A's continuation, with the identity of what it acted on in
/// A, for B's copy.
#[derive(Clone, Debug)]
struct Copied {
    t: Taken,
    ident: Option<String>,
}

fn option_ident(st: &CombatState, i: usize) -> Option<String> {
    let o = st.pending_choice.as_ref()?.options.get(i)?;
    Some(match o.card_uid {
        Some(u) => card_key(st, u),
        None => format!("{:?}", (o.card_id, o.upgraded)),
    })
}

impl Copied {
    fn of(st: &CombatState, t: Taken) -> Self {
        let ident = match t {
            Taken::Play { uid, .. } | Taken::Pick(Some(uid)) => Some(card_key(st, uid)),
            Taken::Potion { belt, .. } => replay::belt_index(st, belt)
                .and_then(|j| st.player.potions.get(usize::from(j)))
                .map(|k| format!("{k:?}")),
            Taken::PickAt(i) => option_ident(st, usize::from(i)),
            Taken::Pick(None) => None,
        };
        Self { t, ident }
    }

    /// The same move on `b`: by uid first, else by identity.
    fn on(&self, b: &CombatState) -> Option<Taken> {
        let id = self.ident.as_deref();
        match self.t {
            Taken::Play { uid, target } => {
                if b.player.hand.contains(&uid) {
                    return Some(self.t);
                }
                let u = b
                    .player
                    .hand
                    .iter()
                    .copied()
                    .find(|&u| Some(card_key(b, u).as_str()) == id)?;
                Some(Taken::Play { uid: u, target })
            }
            Taken::Potion { belt, target } => {
                let kind_at = |s: u8| {
                    replay::belt_index(b, s)
                        .and_then(|j| b.player.potions.get(usize::from(j)))
                        .map(|k| format!("{k:?}"))
                };
                if kind_at(belt).as_deref() == id {
                    return Some(self.t);
                }
                let slots: Vec<u8> = if b.player.potion_slot_indices.len() == b.player.potions.len()
                {
                    b.player.potion_slot_indices.to_vec()
                } else {
                    (0..u8::try_from(b.player.potions.len()).ok()?).collect()
                };
                let s = slots.into_iter().find(|&s| kind_at(s).as_deref() == id)?;
                Some(Taken::Potion { belt: s, target })
            }
            Taken::Pick(None) => Some(self.t),
            Taken::Pick(Some(uid)) => {
                let pc = b.pending_choice.as_ref()?;
                if pc.options.iter().any(|o| o.card_uid == Some(uid)) {
                    return Some(self.t);
                }
                let o = pc.options.iter().find(|o| {
                    o.card_uid
                        .is_some_and(|u| Some(card_key(b, u).as_str()) == id)
                })?;
                Some(Taken::Pick(o.card_uid))
            }
            Taken::PickAt(i) => {
                if option_ident(b, usize::from(i)).as_deref() == id {
                    return Some(self.t);
                }
                let n = b.pending_choice.as_ref()?.options.len();
                let j = (0..n).find(|&j| option_ident(b, j).as_deref() == id)?;
                Some(Taken::PickAt(u8::try_from(j).ok()?))
            }
        }
    }
}

/// What host candidate `a` does at `rm`, as a move; `None` for the end of
/// turn (or anything that is no move).
fn move_of(rm: &RunManager, a: RunAction) -> Option<Taken> {
    if let RunAction::CombatResolveChoice { option } = a {
        let Some(i) = option else {
            return Some(Taken::Pick(None));
        };
        let st = rm.combat.as_ref()?;
        let o = st.pending_choice.as_ref()?.options.get(i)?;
        return Some(match o.card_uid {
            Some(u) => Taken::Pick(Some(u)),
            None => Taken::PickAt(u8::try_from(i).ok()?),
        });
    }
    crate::backend::taken_of(rm, a)
}

/// Step move `t` on the host; `Ok(None)` when the fight is over after it,
/// else the next frame.
fn host_step(
    h: &mut Host,
    sim: &mut RunManager,
    t: Taken,
) -> Res<Option<fool_alphadefect_adapter::obs::Frame>> {
    let fail = |e: String| Fail::NotProven(format!("the host: {e}"));
    let i = h
        .actions()
        .iter()
        .position(|&a| move_of(sim, a) == Some(t))
        .ok_or_else(|| Fail::NotProven(format!("the host offers no {t:?}")))?;
    h.step(sim, i).map_err(fail)?;
    if sim.combat.as_ref().is_none_or(|c| c.is_over) {
        return Ok(None);
    }
    h.observe(sim, true).map(|f| Some(f.frame)).map_err(fail)
}

/// A on the host: its line, then the model's greedy moves until it ends
/// the turn (or the fight). The fight it ends on, and the continuation's
/// moves.
fn play_hosted(
    m: &ModelCtx<'_>,
    start: CombatState,
    line: &[Taken],
    opts: &Opts,
    stats: &mut Stats,
) -> Res<(CombatState, Vec<Copied>)> {
    let mut sim = m.rm.clone();
    sim.combat = Some(start);
    let mut h = m.host.clone();
    let fail = |e: String| Fail::NotProven(format!("the host: {e}"));
    let mut frame = None;
    let ended = |sim: &mut RunManager, cont: Vec<Copied>| -> Res<(CombatState, Vec<Copied>)> {
        Ok((sim.combat.take().expect("a fight"), cont))
    };
    for &t in line {
        match host_step(&mut h, &mut sim, t)? {
            Some(f) => frame = Some(f),
            None => return ended(&mut sim, Vec::new()),
        }
    }
    let mut cont = Vec::new();
    for _ in 0..opts.max_continuation {
        if over_budget(opts) {
            return np(BUDGET);
        }
        let f = match frame.take() {
            Some(f) => f,
            None => h.observe(&mut sim, false).map(|f| f.frame).map_err(fail)?,
        };
        stats.model_calls += 1;
        let i = m.model.eval(&f).map_err(fail)?.argmax();
        let Some(&a) = h.actions().get(i) else {
            return np("the model picks outside the host's candidates");
        };
        if a == RunAction::EndTurn {
            if replay::debug() {
                eprintln!(
                    "DOMINANCE A continues {:?}",
                    cont.iter().map(|c: &Copied| c.t).collect::<Vec<_>>()
                );
            }
            return ended(&mut sim, cont);
        }
        let Some(t) = move_of(&sim, a) else {
            return np(format!("the model's {a:?} is no move"));
        };
        cont.push(Copied::of(sim.combat.as_ref().expect("a fight"), t));
        match host_step(&mut h, &mut sim, t)? {
            Some(f) => frame = Some(f),
            None => return ended(&mut sim, cont),
        }
    }
    np("A's continuation does not end the turn")
}

/// The cards the model's greedy continuation plays after `line` on the
/// fight as it starts (its own draws and rolls; empty without the model or
/// when it does not replay): what B's copy of A's continuation would skip
/// if B played one of them first ([`b_extra`]).
#[must_use]
pub fn continuation_cards(ctx: &Ctx<'_>, line: &[Taken], opts: &Opts) -> Vec<CardUid> {
    let Some(m) = &ctx.model else {
        return Vec::new();
    };
    let mut stats = Stats::default();
    play_hosted(m, ctx.start.clone(), line, opts, &mut stats).map_or_else(
        |_| Vec::new(),
        |(_, cont)| {
            cont.iter()
                .filter_map(|c| match c.t {
                    Taken::Play { uid, .. } => Some(uid),
                    _ => None,
                })
                .collect()
        },
    )
}

/// Where the model aims card `uid` on the fight `start` after `done`
/// (replayed on the host): the target of its best-scored candidate that
/// plays the card; `None` when it offers none.
fn model_target(
    m: &ModelCtx<'_>,
    start: &CombatState,
    done: &[Taken],
    uid: CardUid,
    stats: &mut Stats,
) -> Res<Option<u8>> {
    let mut sim = m.rm.clone();
    sim.combat = Some(start.clone());
    let mut h = m.host.clone();
    let fail = |e: String| Fail::NotProven(format!("the host: {e}"));
    let mut frame = None;
    for &t in done {
        match host_step(&mut h, &mut sim, t)? {
            Some(f) => frame = Some(f),
            None => return Ok(None),
        }
    }
    let f = match frame {
        Some(f) => f,
        None => h.observe(&mut sim, false).map(|f| f.frame).map_err(fail)?,
    };
    stats.model_calls += 1;
    let out = m.model.eval(&f).map_err(fail)?;
    let mut best: Option<(Option<u8>, f32)> = None;
    for (i, &a) in h.actions().iter().enumerate() {
        if let Some(Taken::Play { uid: u, target }) = move_of(&sim, a) {
            let l = out.logits.get(i).copied().unwrap_or(f32::NEG_INFINITY);
            if u == uid && best.is_none_or(|(_, b)| l > b) {
                best = Some((target, l));
            }
        }
    }
    Ok(best.and_then(|(t, _)| t))
}

/// Does `line` win the fight from `start` in every world: each ordered
/// draw by identity, and, when it touches an in-turn stream, reseeds until
/// [`Opts::rng_saturate`] in a row add no new end state? The worlds
/// checked, or why not.
///
/// # Errors
///
/// A world in which the line does not win, does not replay, reshuffles or
/// passes a cap or the deadline.
pub fn wins_everywhere(start: &CombatState, line: &[Taken], opts: &Opts) -> Result<usize, String> {
    let got = std::panic::catch_unwind(AssertUnwindSafe(|| {
        wins_everywhere_inner(start, line, opts)
    }));
    got.unwrap_or_else(|_| Err("the engine panicked".into()))
}

fn wins_everywhere_inner(
    start: &CombatState,
    line: &[Taken],
    opts: &Opts,
) -> Result<usize, String> {
    let pile = pile_keys(start);
    let (kinds, count) = replay::kinds(&pile);
    let base = kind_of(&kinds, pile.clone());
    let shuffle = stream_index("shuffle");
    let mut worlds = 0usize;
    let play =
        |seq: &[usize], seed: Option<u64>| -> Result<(CombatState, usize, Vec<u32>), String> {
            let mut st = start.clone();
            let top = stacked(&base, seq).ok_or("the pile lacks a forced card")?;
            replay::force(&mut st, top);
            if let Some(s) = seed {
                reseed(&mut st, s);
            }
            let calls0 = counters(&st);
            let top0 = replay::TopMark::of(&st);
            run_until_won(&mut st, line).map_err(|e| format!("the line does not replay: {e}"))?;
            let calls = counters(&st)
                .iter()
                .zip(&calls0)
                .map(|(n, n0)| n.saturating_sub(*n0))
                .collect();
            let drew = top0.took(&st);
            Ok((st, drew, calls))
        };
    let mut queue: Vec<Vec<usize>> = vec![Vec::new()];
    while let Some(seq) = queue.pop() {
        if over_budget(opts) {
            return Err(BUDGET.into());
        }
        worlds += 1;
        if worlds > opts.max_outcomes {
            return Err(format!("more than {} worlds", opts.max_outcomes));
        }
        let (st, drew, calls) = play(&seq, None)?;
        if drew > seq.len() {
            if drew > pile.len() {
                return Err("a draw would reshuffle".into());
            }
            let mut left = count.clone();
            for &k in &seq {
                left[k] -= 1;
            }
            for (k, &n) in left.iter().enumerate().rev() {
                if n > 0 {
                    let mut child = seq.clone();
                    child.push(k);
                    queue.push(child);
                }
            }
            if queue.len() > opts.max_outcomes_per_event {
                return Err(format!(
                    "more than {} draw outcomes",
                    opts.max_outcomes_per_event
                ));
            }
            continue;
        }
        if calls[shuffle] > 0 {
            return Err("the shuffle stream is used (a reshuffle)".into());
        }
        if !won(&st) {
            return Err("a world the line does not win".into());
        }
        let random = calls
            .iter()
            .enumerate()
            .any(|(i, &n)| n > 0 && i != shuffle);
        if !random {
            continue;
        }
        let mut classes = std::collections::HashSet::new();
        classes.insert(pair_key(&st, &st, true));
        let mut quiet = 0;
        let mut s = 0u64;
        while quiet < opts.rng_saturate {
            if usize::try_from(s).unwrap_or(usize::MAX) >= opts.max_rng_worlds {
                break;
            }
            if over_budget(opts) {
                return Err(BUDGET.into());
            }
            s += 1;
            worlds += 1;
            let (st, drew, calls) = play(&seq, Some(mix(opts.seed, s)))?;
            if drew > seq.len() {
                return Err("a reseeded world draws past the forced cards".into());
            }
            if calls[shuffle] > 0 {
                return Err("the shuffle stream is used (a reshuffle)".into());
            }
            if !won(&st) {
                return Err("a world the line does not win".into());
            }
            if classes.insert(pair_key(&st, &st, true)) {
                quiet = 0;
            } else {
                quiet += 1;
            }
        }
    }
    Ok(worlds)
}

/// The model's greedy moves on the host after `line`, from the fight
/// `rm` stands on: at most `max` of them, ending at its end of turn or the
/// fight's end (the host's and the encoder's state put back after).
///
/// # Errors
///
/// The host cannot replay the line, the model fails, or `deadline` passed.
pub fn greedy_moves(
    m: &ModelCtx<'_>,
    line: &[Taken],
    max: usize,
    deadline: Option<Instant>,
) -> Result<Vec<Taken>, String> {
    let got = std::panic::catch_unwind(AssertUnwindSafe(|| -> Res<Vec<Taken>> {
        let mut sim = m.rm.clone();
        let mut h = m.host.clone();
        let fail = |e: String| Fail::NotProven(format!("the host: {e}"));
        let mut frame = None;
        for &t in line {
            match host_step(&mut h, &mut sim, t)? {
                Some(f) => frame = Some(f),
                None => return Ok(Vec::new()),
            }
        }
        let mut out = Vec::new();
        while out.len() < max {
            if deadline.is_some_and(|d| Instant::now() > d) {
                return np(BUDGET);
            }
            let f = match frame.take() {
                Some(f) => f,
                None => h.observe(&mut sim, false).map(|f| f.frame).map_err(fail)?,
            };
            let i = m.model.eval(&f).map_err(fail)?.argmax();
            let Some(&a) = h.actions().get(i) else {
                break;
            };
            let Some(t) = (a != RunAction::EndTurn)
                .then(|| move_of(&sim, a))
                .flatten()
            else {
                break;
            };
            out.push(t);
            match host_step(&mut h, &mut sim, t)? {
                Some(f) => frame = Some(f),
                None => break,
            }
        }
        Ok(out)
    }));
    match got {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(Fail::NotDominant(r) | Fail::NotProven(r))) => Err(r),
        Err(_) => Err("the engine panicked".into()),
    }
}

/// The in-turn RNG streams' calls between two states of one fight: does a
/// move between them touch a stream (the shuffle's included)?
#[must_use]
pub fn touches_rng(before: &CombatState, after: &CombatState) -> bool {
    counters(after)
        .iter()
        .zip(counters(before))
        .any(|(n, n0)| *n > n0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_streams_are_all_listed() {
        let mut st = CombatState::default();
        assert_eq!(streams(&mut st).len(), STREAMS.len());
        let before = counters(&st);
        st.run_rng.combat_targets.next_int(0, 1);
        let after = counters(&st);
        let moved: Vec<usize> = (0..STREAMS.len())
            .filter(|&i| after[i] != before[i])
            .collect();
        assert_eq!(moved, vec![stream_index("combat_targets")]);
    }

    #[test]
    fn a_reseed_is_the_same_in_both_lines_and_new_per_seed() {
        let (mut a, mut b) = (CombatState::default(), CombatState::default());
        a.run_rng.combat_targets.next_int(0, 9);
        reseed(&mut a, 7);
        reseed(&mut b, 7);
        assert_eq!(a.run_rng, b.run_rng);
        assert_eq!(a.rng, b.rng);
        reseed(&mut b, 8);
        assert_ne!(a.run_rng.combat_targets, b.run_rng.combat_targets);
    }

    #[test]
    fn checkpoint_1_does_not_compare_the_turns_melodies() {
        use sts2_core::cards::CardTag;
        let fight = || CombatState {
            game_version: sts2_core::GameVersion::V0_114_0,
            side: sts2_core::Side::Player,
            ..CombatState::default()
        };
        // A played a Wah and a Cho this turn, B none.
        let mut a = fight();
        let stamp = (a.turn_stamp(), true);
        let f = sts2_core::fool::fool_mut(&mut a);
        f.melody.stamp = Some(stamp);
        f.melody.started = [1, 1, 0];
        f.melody.finished = [1, 1, 0];
        assert!(sts2_core::fool::played_this_turn(&a, CardTag::Wah));
        let b = fight();
        assert!(!sts2_core::fool::played_this_turn(&b, CardTag::Wah));
        let opts = Opts::default();
        assert_eq!(checkpoint1(&a, &b, &opts).ok(), Some(Vec::new()));
        assert_eq!(checkpoint1(&b, &a, &opts).ok(), Some(Vec::new()));
    }

    // ───────── a card off the pile's top with no draw (Lost Lute) ─────────

    mod auto_play_from_draw_pile {
        use super::*;
        use crate::draw_first::Line;
        use sts2_core::{cards::CardId as C, CombatPhase, MonsterKind as M};

        fn scope() -> sts2_e2e::build::Scope {
            sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0)
        }

        fn card(id: C) -> sts2_core::cards::Card {
            let v = sts2_core::GameVersion::V0_114_0;
            let spec = sts2_content::cards::spec_index::spec_for_card_id(id).expect("spec");
            let spec = sts2_content::cards::v0111::spec_for(spec, v);
            let mut c = sts2_content::cards::status::card_from_spec(&spec);
            c.normalize_for_version(v);
            c
        }

        /// The Fool's starter deck against `roster` (an elite room), round
        /// 1's play phase, hand `hand`, no relics or potions.
        fn fool_vs(roster: &[(M, i32)], hand: &[C], energy: i32) -> CombatState {
            use sts2_content::monster_dispatch::MonsterSpawnArgs;
            sts2_advisor::serve::install_engine();
            let mut rs = sts2_core::RunState {
                current_hp: 40,
                max_hp: 80,
                rng: sts2_core::run_rng_set::RunRngSet::new(19),
                character_id: sts2_core::potions::CharacterId::Fool,
                game_version: sts2_core::GameVersion::V0_114_0,
                ..sts2_core::RunState::default()
            };
            sts2_content::run_callbacks::populate_starter_deck(
                &mut rs,
                sts2_core::potions::CharacterId::Fool,
            );
            let roster: Vec<_> = roster
                .iter()
                .map(|&(k, hp)| (k, MonsterSpawnArgs::None, hp))
                .collect();
            let mut s = sts2_content::run_bridge::enter_combat_from_roster(
                &rs,
                &roster,
                sts2_core::RoomType::Elite,
            );
            assert_eq!(s.phase, CombatPhase::PlayerPlayPhase);
            let old = std::mem::take(&mut s.player.hand);
            s.player.draw.extend(old);
            for &id in hand {
                sts2_core::card_effects::spawn_card_into_hand(&mut s, card(id));
            }
            s.relics.clear();
            s.player.potions.clear();
            s.player.potion_slot_indices.clear();
            s.player.energy = energy;
            sts2_core::fool::sync_shoot_slot(&mut s);
            sts2_core::fool::fool_mut(&mut s);
            s
        }

        fn is(s: &CombatState, u: CardUid, id: C) -> bool {
            sts2_core::card_by_uid(&s.cards, u).is_some_and(|c| c.card_id == id)
        }

        fn play(s: &CombatState, id: C) -> Taken {
            let uid = s
                .player
                .hand
                .iter()
                .copied()
                .find(|&u| is(s, u, id))
                .expect("in hand");
            Taken::Play { uid, target: None }
        }

        /// The fight the live advisor misread (Lost Lute, Cho Ready and a
        /// Defend in hand), its draw pile `pile` from the top (the rest of
        /// the deck exhausted), and the block before any play set so that
        /// Cho Ready with the pile's Defend auto-played blocks the enemy's
        /// attack exactly. Returns the fight, Cho Ready's and the Defend's
        /// plays, and the attack.
        fn fight(pile: &[C]) -> (CombatState, Taken, Taken, i32) {
            let mut s = fool_vs(
                &[(M::PhantasmalGardener, 28)],
                &[C::ChoReady, C::DefendFool],
                2,
            );
            let me = s.player.creature_uid.expect("the player");
            sts2_core::card_effects::apply_power_to_creature(&mut s, me, PowerKind::LostLute, 1);
            assert_eq!(s.player_power_amount(PowerKind::LostLute), 1);
            let mut deck: Vec<CardUid> = s.player.draw.to_vec();
            let mut top = Vec::new();
            for &id in pile {
                let i = deck
                    .iter()
                    .position(|&u| is(&s, u, id))
                    .expect("in the deck");
                top.push(deck.remove(i));
            }
            s.player.exhaust.extend(deck);
            replay::force(&mut s, top);
            let cho = play(&s, C::ChoReady);
            let defend = play(&s, C::DefendFool);
            // Cho Ready, the Defend on top auto-played.
            assert!(is(&s, s.player.draw[0], C::DefendFool), "a Defend on top");
            let mut defended = s.clone();
            replay::exec(&mut defended, cho).expect("Cho Ready plays");
            let block = defended.player.block - s.player.block;
            // The attack (the enemy turn on no block), Strength added until
            // it reaches that block.
            let attack_of = |s: &CombatState| {
                let mut probe = s.clone();
                probe.player.block = 0;
                let hp0 = probe.player.current_hp;
                assert!(
                    enemy_turn(&mut probe, 1, "probe").is_ok(),
                    "the enemy turn runs"
                );
                hp0 - probe.player.current_hp
            };
            let enemy = s.enemy_uids[0];
            let mut attack = attack_of(&s);
            assert!(attack > 0, "the enemy attacks");
            for _ in 0..30 {
                if attack >= block {
                    break;
                }
                sts2_core::card_effects::apply_power_to_creature(
                    &mut s,
                    enemy,
                    PowerKind::Strength,
                    1,
                );
                attack = attack_of(&s);
            }
            assert!(
                attack >= block,
                "the attack ({attack}) reaches past Cho Ready and a Defend ({block})"
            );
            s.player.block = attack - block;
            (s, cho, defend, attack)
        }

        /// Lost Lute auto-plays the pile's top card when Cho Ready starts
        /// its note: the card leaves the pile and `cards_drawn` stays put.
        /// The turn took it off the top all the same.
        #[test]
        fn an_auto_play_from_the_top_counts_as_a_draw() {
            let _s = scope();
            let (s, cho, _, _) = fight(&[C::DefendFool, C::StrikeFool]);
            let top = s.player.draw[0];
            let mut after = s.clone();
            replay::exec(&mut after, cho).expect("Cho Ready plays");
            assert!(
                !after.player.draw.contains(&top),
                "Lost Lute played the top card"
            );
            assert_eq!(after.cards_drawn, s.cards_drawn, "with no draw");
            assert_eq!(replay::took_from_top(&s, &after), 1);
            let line = Line::from_moves(&s, &[cho]).expect("replays");
            assert_eq!(line.units[0].drew, 1, "the draw-first unit sees it");
            // Nothing taken: nothing counted.
            assert_eq!(replay::took_from_top(&s, &s), 0);
        }

        /// The live bug: with a Defend on the pile's top, Cho Ready (Lost
        /// Lute auto-playing that Defend) blocks the attack exactly, so the
        /// Defend in hand changes nothing, and the fewest-steps pass dropped
        /// it. With a Strike on top it is the Defend in hand that blocks.
        /// The check enumerates both top cards and keeps the Defend.
        #[test]
        fn lost_lute_with_cho_ready_does_not_drop_the_defend() {
            let _s = scope();
            let (s, cho, defend, attack) = fight(&[C::DefendFool, C::StrikeFool]);
            assert!(attack > 0, "the enemy attacks");
            let ctx = Ctx {
                start: &s,
                model: None,
            };
            let opts = Opts {
                a_continuation: Continuation::Moves(Vec::new()),
                b_continuation: BContinuation::Moves(Vec::new()),
                ..crate::rule_veto::rule_opts()
            };
            // The line against itself: equal, in both top cards' worlds.
            let same = dominates(&ctx, &[cho, defend], &[cho, defend], &opts);
            assert!(same.verdict.is_equal(), "{:?}", same.verdict);
            assert_eq!(
                same.stats.draw_outcomes, 2,
                "the auto-played top card is enumerated: Defend, Strike"
            );
            // Leaving the Defend out loses HP when a Strike was on top.
            let without = dominates(&ctx, &[cho, defend], &[cho], &opts);
            assert!(
                !without.verdict.is_dominant() && !without.verdict.is_equal(),
                "{:?}",
                without.verdict
            );
            // The fewest-steps pass keeps it.
            let line = Line::from_moves(&s, &[cho, defend]).expect("replays");
            let cfg = crate::rule_noop_select::Cfg {
                budget_ms: 60_000.0,
                ..crate::rule_noop_select::Cfg::default()
            };
            let out = crate::rule_noop_select::shorten(&s, &line, &cfg);
            assert_eq!(out.stop, None);
            assert_eq!(out.tried.len(), 1, "{:?}", out.tried);
            assert!(
                out.dropped.is_empty(),
                "the Defend is dropped: {:?}",
                out.tried
            );
        }

        /// The same fight with a Defend under the top one as well: whatever
        /// the top, Lost Lute auto-plays a Defend, the Defend in hand is
        /// wasted in every world, and the pass drops it.
        #[test]
        fn a_defend_wasted_in_every_world_is_still_dropped() {
            let _s = scope();
            let (s, cho, defend, _) = fight(&[C::DefendFool, C::DefendFool]);
            let line = Line::from_moves(&s, &[cho, defend]).expect("replays");
            let cfg = crate::rule_noop_select::Cfg {
                budget_ms: 60_000.0,
                ..crate::rule_noop_select::Cfg::default()
            };
            let out = crate::rule_noop_select::shorten(&s, &line, &cfg);
            assert_eq!(out.stop, None);
            assert_eq!(out.dropped, [1], "{:?}", out.tried);
        }
    }
}
