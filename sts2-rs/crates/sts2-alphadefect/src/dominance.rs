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
//!      the shuffle stream.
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
//!    better somewhere. Equal everywhere is not dominant.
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
//! | melodies (Wah / Cho / Ki played this turn) | B ⊇ A | `Commands/MelodyCmd.cs` scans this turn's plays: Coda, Cho Limbs and the melody payoffs read them |
//!
//! Checkpoint 2, after the enemy turn, before the next turn's start:
//!
//! | field | rule | why |
//! |---|---|---|
//! | player HP, max HP | B ≥ A | the ask; see the guard for HP readers |
//! | player block | B ≥ A while block outlives the turn start, else ignored | cleared at `start_player_turn` unless `Powers/{Barricade,Blur}Power.cs`, `Relics/SturdyClamp.cs` (`ShouldClearBlock`) |
//! | each enemy's HP (dead = 0), by creature id | B ≤ A | |
//! | each enemy's block (dead = 0) | B ≤ A | an enemy's block lasts through the player's next turn |
//! | an enemy dead in B (whether or not dead in A) | its record, AI, powers and the arrows stuck in it are not compared (a kill A does not make is strictly better) | a dead creature acts no more; `Powers/ImpaledPower.cs` `AfterDeath` dislodges its arrows back to the quiver. Its death's effects on the rest of the fight are compared (Ravenous's Strength and stun land on the survivors) |
//! | potions (kinds on the belt) | B ⊇ A as a multiset | |
//! | this turn's tallies (`TurnEvents::reset_per_turn`'s fields, the player's per-turn counters, the melodies, the play sequence) | ignored | `start_player_turn` resets them before anything reads them (`combat_loop.rs` `reset_seat_for_turn`); a reader in the end of turn or the enemy turn left its effect in the compared state |
//! | the player's HP-losing hits this combat (`unblocked_damage_received_this_combat`) | ignored unless Tear Asunder is in the fight, then equal | it follows the player's HP; `Cards/TearAsunder.cs` is its only reader (`CalculatedHits`) |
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
//!   `Monsters/FrogKnight.cs` (below half: its move branch),
//!   `Monsters/LagavulinMatriarch.cs` (at or below half: the shell wakes).
//! * Being hit, when B dealt the enemy more damage (HP or block) than A:
//!   `Powers/{Asleep,CurlUp,Flutter,HardenedShell,Plow,Slippery,Shriek,
//!   Slumber,PersonalHive,HardToKill,Burrowed}Power.cs` and
//!   `Monsters/LagavulinMatriarch.cs` (`AfterDamageReceived`).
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

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::num::NonZeroU32;
use std::panic::AssertUnwindSafe;
use std::time::Instant;

use fool_alphadefect_adapter::obs::Globals;
use fool_alphadefect_adapter::Host;
use sts2_core::dotnet_rng::Rng;
use sts2_core::run_manager::{RunAction, RunManager};
use sts2_core::{CardUid, CombatState, PowerKind, RelicKind, StepResult};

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
}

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
    let saved = Globals::save();
    let got = std::panic::catch_unwind(AssertUnwindSafe(|| {
        check(ctx, line_a, line_b, opts, &mut stats)
    }));
    saved.restore();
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
    /// Cards drawn during the turn.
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
        return nd("equal: nothing is strictly better");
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
    let drawn0 = start.cards_drawn;
    // A, recording its continuation for B.
    let (a_end, cont) = match (&opts.a_continuation, &ctx.model) {
        (Continuation::Model, Some(m)) => play_hosted(m, start.clone(), line_a, opts, stats)?,
        (Continuation::Moves(moves), _) => {
            let mut st = start.clone();
            replay::run(&mut st, line_a).or_else(|e| np(format!("line A does not replay: {e}")))?;
            let mut cont = Vec::new();
            for &t in moves {
                cont.push(Copied::of(&st, t));
                replay::exec(&mut st, t)
                    .or_else(|e| np(format!("A's continuation does not replay: {e}")))?;
            }
            (st, cont)
        }
        (Continuation::Model, None) => return np("no model"),
    };
    let mut b = start.clone();
    replay::run(&mut b, line_b).or_else(|e| nd(format!("line B does not replay: {e}")))?;
    match &opts.b_continuation {
        BContinuation::CopyA => {
            for c in &cont {
                let Some(t) = c.on(&b) else {
                    return nd(format!("B cannot copy A's {:?}", c.t));
                };
                replay::exec(&mut b, t)
                    .or_else(|e| nd(format!("B cannot copy A's {:?}: {e}", c.t)))?;
            }
        }
        BContinuation::Moves(moves) => {
            replay::run(&mut b, moves)
                .or_else(|e| nd(format!("B's continuation does not replay: {e}")))?;
        }
    }
    for (who, st) in [("A", &a_end), ("B", &b)] {
        if st.is_over {
            return np(format!(
                "the fight ends in line {who} (a lethal is not compared here)"
            ));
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
            drew: usize::from(end.cards_drawn.saturating_sub(drawn0)),
            calls,
            end,
        }
    };
    Ok((played(a_end), played(b)))
}

/// Checkpoint 1, the enemy turn over the seeds, checkpoint 2, and the
/// guard, for one world.
fn compare_world(
    a: &Played,
    b: &Played,
    relax: bool,
    opts: &Opts,
    stats: &mut Stats,
    tally: &mut Tally,
) -> Res<()> {
    let better1 = checkpoint1(&a.end, &b.end, opts)?;
    guard(&a.end, &b.end)?;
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
        let seed = mix(opts.seed ^ 0xE7E7_0000, e);
        e += 1;
        let (mut a2, mut b2) = (a.end.clone(), b.end.clone());
        enemy_turn(&mut a2, seed, "A")?;
        enemy_turn(&mut b2, seed, "B")?;
        let mut better = better1.clone();
        better.extend(checkpoint2(&a2, &b2, relax)?);
        guard(&a2, &b2)?;
        tally.outcomes += 1;
        for k in better {
            *tally.better.entry(k).or_default() += 1;
        }
        if seen.insert(pair_key(&a2, &b2, relax)) {
            quiet = 0;
        } else {
            quiet += 1;
        }
    }
    Ok(())
}

/// The end of the turn and the enemy turn, stopping before
/// `start_player_turn`, every stream reseeded with `seed` first.
fn enemy_turn(st: &mut CombatState, seed: u64, who: &str) -> Res<()> {
    reseed(st, seed);
    for phase in 0..sts2_core::combat_loop::END_TURN_PHASE_COUNT - 1 {
        match sts2_core::combat_loop::end_turn_phase(st, phase) {
            StepResult::Advanced => {}
            StepResult::PendingChoice => {
                return np(format!("a choice opens in {who}'s end of turn"));
            }
            other => {
                return np(format!("the fight ends in {who}'s enemy turn ({other:?})"));
            }
        }
        if st.is_over {
            return np(format!("the fight ends in {who}'s enemy turn"));
        }
    }
    Ok(())
}

// ─────────────────────────────── checkpoints ───────────────────────────────

fn melodies(st: &CombatState) -> [bool; 3] {
    use sts2_core::cards::CardTag;
    [CardTag::Wah, CardTag::Cho, CardTag::Ki].map(|t| sts2_core::fool::played_this_turn(st, t))
}

/// Unspent energy outlives the turn (module doc).
fn energy_carries(st: &CombatState) -> bool {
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
    let (ma, mb) = (melodies(a), melodies(b));
    for (i, name) in ["Wah", "Cho", "Ki"].iter().enumerate() {
        if ma[i] && !mb[i] {
            return nd(format!("B plays no {name} this turn"));
        }
        if mb[i] && !ma[i] {
            better.push(format!("{name} played"));
        }
    }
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
fn block_carries(st: &CombatState) -> bool {
    st.player_power_amount(PowerKind::Barricade) > 0
        || st.player_power_amount(PowerKind::Blur) > 0
        || st.relics.owns(RelicKind::SturdyClamp)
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
    // Potions: a multiset superset.
    let mut pa: Vec<String> = a.player.potions.iter().map(|k| format!("{k:?}")).collect();
    let pb: Vec<String> = b.player.potions.iter().map(|k| format!("{k:?}")).collect();
    for k in &pb {
        if let Some(i) = pa.iter().position(|x| x == k) {
            pa.remove(i);
        } else {
            better.push(format!("potion {k} kept"));
        }
    }
    if let Some(k) = pa.first() {
        return nd(format!("B lacks A's potion {k}"));
    }
    // The rest: equal.
    let (na, mut nb) = (canon2(a, relax), canon2(b, relax));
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
    let mut na = na;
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

/// [`replay::canon`] and the checkpoint-2 normalization (module doc).
fn canon2(s: &CombatState, relax: bool) -> CombatState {
    let mut c = replay::canon(s, relax);
    c.combat_log.card_play_log.clear();
    c.combat_log.reset_per_turn();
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
    }
    c
}

// ───────────────────────────────── guard ─────────────────────────────────

const ON_HIT_POWERS: &[PowerKind] = &[
    PowerKind::Asleep,
    PowerKind::CurlUp,
    PowerKind::Flutter,
    PowerKind::HardenedShell,
    PowerKind::Plow,
    PowerKind::Slippery,
    PowerKind::Shriek,
    PowerKind::Slumber,
    PowerKind::PersonalHive,
    PowerKind::HardToKill,
    PowerKind::Burrowed,
];

const ON_DEATH_POWERS: &[PowerKind] = &[
    PowerKind::Adaptable,
    PowerKind::CrabRage,
    PowerKind::Covered,
    PowerKind::Heist,
    PowerKind::Illusion,
    PowerKind::Dampen,
    PowerKind::MagicBomb,
    PowerKind::PossessStrength,
    PowerKind::PossessSpeed,
    PowerKind::Guarded,
    PowerKind::DieForYou,
    PowerKind::Reattach,
    PowerKind::Infested,
    PowerKind::SteamEruption,
    PowerKind::Swipe,
    PowerKind::Surprise,
    PowerKind::Stock,
    PowerKind::Ravenous,
    PowerKind::Shrink,
    PowerKind::Surrounded,
    PowerKind::Explosive,
];

/// Monsters whose own code reacts to a death or to the living count.
const ON_DEATH_MONSTERS: &[&str] = &[
    "DecimillipedeSegment",
    "TestSubject",
    "Queen",
    "KinPriest",
    "WaterfallGiant",
    "Nibbit",
    "LivingShield",
    "Toadpole",
    "Fabricator",
    "Ovicopter",
    "TwoTailedRat",
];

/// `(monster, below)`: the HP threshold events; `below(hp, max)` is true
/// past the threshold.
/// `below(hp, max_hp)`: past the threshold.
type Below = fn(i32, i32) -> bool;

const THRESHOLD_MONSTERS: &[(&str, Below)] = &[
    ("FrogKnight", |hp, max| hp < max / 2),
    ("LagavulinMatriarch", |hp, max| hp <= max / 2),
];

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
        let on_hit = has_power(a, ca, ON_HIT_POWERS)
            || has_power(b, cb, ON_HIT_POWERS)
            || name == "LagavulinMatriarch";
        if hit_more && on_hit {
            return np(format!("B hits {name} harder, and it reacts to hits"));
        }
    }
    if b_kills {
        let reacts = |s: &CombatState| {
            s.enemy_uids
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

fn streams(st: &mut CombatState) -> [&mut Rng; 18] {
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
fn reseed(st: &mut CombatState, seed: u64) {
    for (i, r) in streams(st).into_iter().enumerate() {
        *r = Rng::from_search_seed(mix(seed, i as u64 + 1));
    }
}

fn mix(seed: u64, n: u64) -> u64 {
    sts2_core::run_rng_set::splitmix64(seed ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// The pair of states as the class search tells worlds apart: the
/// comparison's normalization, the RNG cursors left out.
fn pair_key(a: &CombatState, b: &CombatState, relax: bool) -> u64 {
    let key = |s: &CombatState| {
        let mut c = replay::canon(s, relax);
        c.combat_log.card_play_log.clear();
        let _ = streams(&mut c)
            .into_iter()
            .map(|r| *r = Rng::placeholder())
            .count();
        format!("{c:?}{}", replay::power_view(s))
    };
    let mut h = std::collections::hash_map::DefaultHasher::new();
    key(a).hash(&mut h);
    key(b).hash(&mut h);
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

/// A on the host: its line, then the model's greedy moves until it ends
/// the turn. The fight it ends on, and the continuation's moves.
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
    let step = |h: &mut Host, sim: &mut RunManager, t: Taken| -> Res<_> {
        let i = h
            .actions()
            .iter()
            .position(|&a| move_of(sim, a) == Some(t))
            .ok_or_else(|| Fail::NotProven(format!("the host offers no {t:?}")))?;
        h.step(sim, i).map_err(fail)?;
        if sim.combat.as_ref().is_none_or(|c| c.is_over) {
            return np("the fight ends in line A (a lethal is not compared here)");
        }
        h.observe(sim, true).map(|f| f.frame).map_err(fail)
    };
    for &t in line {
        frame = Some(step(&mut h, &mut sim, t)?);
    }
    let mut cont = Vec::new();
    for _ in 0..opts.max_continuation {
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
            let st = sim.combat.take().expect("a fight");
            return Ok((st, cont));
        }
        let Some(t) = move_of(&sim, a) else {
            return np(format!("the model's {a:?} is no move"));
        };
        cont.push(Copied::of(sim.combat.as_ref().expect("a fight"), t));
        frame = Some(step(&mut h, &mut sim, t)?);
    }
    np("A's continuation does not end the turn")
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
}
