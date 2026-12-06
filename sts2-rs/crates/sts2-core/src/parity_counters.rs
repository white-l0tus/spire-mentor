//! Phase 0 structural-invariant counters and the decision-boundary census
//! (refactoring plan `experiments/parity/fable_rust_sim_refactoring_plan_20261206.md`
//! §5.1 and §6.2 Phase 0.3).
//!
//! Two parts, neither of which changes engine behaviour:
//!
//! * **Always-on counters** ([`Counter`]): thread-local `Cell<u64>` bumps at
//!   the few sites where an invariant can break mid-flow and the evidence is
//!   gone at the next decision. A bump sits only on the violating branch, so
//!   a run that keeps the invariant pays nothing but the branch it already
//!   had. Release builds count; read them with [`snapshot`].
//!   - I-D1 [`Counter::SrcFallbackPlayLast`]: a card-source read
//!     ([`crate::card_effects::resolving_card_uid`]) found no explicit
//!     [`crate::CombatState::resolving_card`] and inferred the source from
//!     the top of the Play pile.
//!   - I-A3 [`Counter::UncapturedEnemySideSelect`]: a player select opened in
//!     the enemy side while no capture was armed (the condition the enemy
//!     side's `debug_assert!` guards). [`Counter::UncapturedActionSelect`]:
//!     the player-action half (Phase 1.4), an ON_HIT / ON_KILL listener draw
//!     about to reshuffle into Stratagem's grid mid-action under an in-place
//!     host with no capture armed.
//!   - I-B1 (Phase 1.7, [`crate::attack`]): [`Counter::AttackCloseUnopened`]
//!     (an `AfterAttack` with no open attack record) and
//!     [`Counter::AttackScopeUnfinished`] (an attack scope dropped unclosed);
//!     the meters [`Counter::AttackOpened`] / [`Counter::AttackCleanedUp`]
//!     (records that reached `Cleanup`) must match at rest.
//!   - P-6 cost meters (not invariants, [`Counter::is_invariant`]): capture
//!     snapshot clones and selects captured.
//! * **Boundary census** ([`BoundaryCensus`]): a pure check a harness runs on
//!   each combat decision state (the engine never calls it). It counts I-A1
//!   (follow-up effects parked past a handed-out select that the host would
//!   not await), I-A2 (resume slots still set at rest), the hand-made
//!   continuations a select is carried by (the transitional metric P-6: what
//!   Phase 2 frames replace) and the suspend-potential gate of plan §3.1.3:
//!   the share of states where a listener that can open a select mid-flow is
//!   present ([`suspend_sources`]), overall and inside an action
//!   ([`suspend_in_action`]).
//!
//! Threading: counters are per thread, like [`crate::damage_trace`]. A
//! harness that fans out across threads reads each worker's own counts.

use std::cell::Cell;

pub use crate::suspender_sets_generated::*;
use crate::suspend_potential::{opener_potential, suspend_potential, SuspendStages};
use crate::CombatState;

/// An always-on invariant counter. See the module docs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Counter {
    /// I-D1: card source inferred from `play.last()`.
    SrcFallbackPlayLast,
    /// I-A3: player select opened in the enemy side without capture.
    UncapturedEnemySideSelect,
    /// I-A3 (player action half, Phase 1.4): an ON_HIT / ON_KILL draw
    /// listener reshuffles into a live SHUFFLE opener in the middle of a
    /// player action while no capture is armed. Counted under every profile;
    /// a violation under an in-place host (the census and Z-1 run one).
    UncapturedActionSelect,
    /// P-6 (not an invariant): a player action armed an in-place capture
    /// (one whole-state snapshot clone).
    CaptureCloneAction,
    /// P-6: an enemy side armed its capture (one snapshot clone).
    CaptureCloneEnemySide,
    /// P-6: a capture caught an open select (one more whole-state clone).
    CaptureSelect,
    /// I-B1 (Phase 1.7): an `AfterAttack` closed an attack command with no
    /// open [`crate::attack::AttackRec`] (an After without its Before).
    AttackCloseUnopened,
    /// I-B1: a [`crate::card_cx::AttackScope`] was dropped without
    /// `finish()` (its record was retired by the drop).
    AttackScopeUnfinished,
    /// I-B1 meter (not an invariant): an outermost attack record opened
    /// (`BeforeAttack`).
    AttackOpened,
    /// I-B1 meter: an attack record reached `Cleanup` (`AfterAttack`). Over a
    /// run that ends at rest it equals [`Self::AttackOpened`].
    AttackCleanedUp,
    /// I-A4 (Phase 2.1, fuzzer Z-2): stopping the frame drive at a frame
    /// boundary and resuming on a clone differed from not stopping.
    ExecResumeMismatch,
    /// I-X1 (Phase 2.1, fuzzer Z-6): the inline drive and the frame drive of
    /// one command reached different states.
    ExecPathMismatch,
    /// Phase 2.2 meter (not an invariant; a ledger candidate): a listener
    /// after a parked `AfterCardPlayed` walk's select that C# would hold back
    /// but the walk allowlist lets run now (`fool::count_walk_defer_gap`).
    WalkDeferGap,
}

impl Counter {
    /// Every counter, in index order.
    pub const ALL: [Counter; 13] = [
        Counter::SrcFallbackPlayLast,
        Counter::UncapturedEnemySideSelect,
        Counter::UncapturedActionSelect,
        Counter::CaptureCloneAction,
        Counter::CaptureCloneEnemySide,
        Counter::CaptureSelect,
        Counter::AttackCloseUnopened,
        Counter::AttackScopeUnfinished,
        Counter::AttackOpened,
        Counter::AttackCleanedUp,
        Counter::ExecResumeMismatch,
        Counter::ExecPathMismatch,
        Counter::WalkDeferGap,
    ];

    /// An invariant counter (I-*: should stay at its baseline), as opposed
    /// to a P-6 cost meter.
    #[must_use]
    pub const fn is_invariant(self) -> bool {
        matches!(
            self,
            Counter::SrcFallbackPlayLast
                | Counter::UncapturedEnemySideSelect
                | Counter::UncapturedActionSelect
                | Counter::AttackCloseUnopened
                | Counter::AttackScopeUnfinished
                | Counter::ExecResumeMismatch
                | Counter::ExecPathMismatch
        )
    }

    /// Stable report name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Counter::SrcFallbackPlayLast => "id1_src_fallback_play_last",
            Counter::UncapturedEnemySideSelect => "ia3_uncaptured_enemy_side_select",
            Counter::UncapturedActionSelect => "ia3_uncaptured_action_select",
            Counter::CaptureCloneAction => "p6_capture_clone_action",
            Counter::CaptureCloneEnemySide => "p6_capture_clone_enemy_side",
            Counter::CaptureSelect => "p6_capture_select",
            Counter::AttackCloseUnopened => "ib1_attack_close_unopened",
            Counter::AttackScopeUnfinished => "ib1_attack_scope_unfinished",
            Counter::AttackOpened => "ib1_attack_opened",
            Counter::AttackCleanedUp => "ib1_attack_cleaned_up",
            Counter::ExecResumeMismatch => "ia4_exec_resume_mismatch",
            Counter::ExecPathMismatch => "ix1_exec_path_mismatch",
            Counter::WalkDeferGap => "l_walk_defer_gap",
        }
    }
}

const N: usize = Counter::ALL.len();

thread_local! {
    static COUNTS: [Cell<u64>; N] = const { [const { Cell::new(0) }; N] };
}

/// Count one occurrence of `c` on this thread.
#[inline]
pub fn bump(c: Counter) {
    COUNTS.with(|a| {
        let x = &a[c as usize];
        x.set(x.get().wrapping_add(1));
    });
}

/// This thread's counts, by [`Counter::name`].
#[must_use]
pub fn snapshot() -> [(&'static str, u64); N] {
    COUNTS.with(|a| Counter::ALL.map(|c| (c.name(), a[c as usize].get())))
}

/// I-B1: this thread's attack records opened and retired disagree.
#[must_use]
pub fn attack_meters_unbalanced() -> bool {
    COUNTS.with(|a| {
        a[Counter::AttackOpened as usize].get() != a[Counter::AttackCleanedUp as usize].get()
    })
}

/// This thread's raw counts, for [`restore`]: a fuzzer that drives cloned
/// states saves them first so its probes do not count as the run's.
#[must_use]
pub fn save() -> [u64; N] {
    COUNTS.with(|a| core::array::from_fn(|i| a[i].get()))
}

/// Put back counts taken by [`save`].
pub fn restore(saved: [u64; N]) {
    COUNTS.with(|a| a.iter().zip(saved).for_each(|(x, v)| x.set(v)));
}

/// Zero this thread's counts.
pub fn reset() {
    COUNTS.with(|a| a.iter().for_each(|x| x.set(0)));
    #[cfg(feature = "src-fallback-trace")]
    fallback_callers::reset();
}

/// I-D1 caller tally (feature `src-fallback-trace`, default off): which call
/// chains reach the `play.last()` card-source fallback. Diagnosis only.
#[cfg(feature = "src-fallback-trace")]
pub mod fallback_callers {
    use std::cell::RefCell;
    use std::collections::HashMap;

    thread_local! {
        #[allow(clippy::disallowed_methods)] // diagnosis-only, unbounded keys
        static CALLERS: RefCell<HashMap<String, u64>> = RefCell::new(HashMap::new());
    }

    /// Frames kept per chain.
    const DEPTH: usize = 14;

    /// Record the current call chain (engine and adapter frames only).
    pub fn record() {
        let bt = std::backtrace::Backtrace::force_capture().to_string();
        let mut frames: Vec<String> = Vec::new();
        let mut sym = "";
        for l in bt.lines() {
            let t = l.trim_start();
            if let Some(at) = t.strip_prefix("at ") {
                // Engine and adapter frames only, past the fallback itself.
                let Some((_, file)) = at
                    .split_once("/crates/")
                    .or_else(|| at.split_once("rust-adapter/"))
                else {
                    continue;
                };
                if file.contains("parity_counters.rs")
                    || sym == "resolving_card_uid"
                    || sym.starts_with("{closure")
                {
                    continue;
                }
                frames.push(format!("{sym} @{file}"));
                if frames.len() == DEPTH {
                    break;
                }
            } else if let Some((_, s)) = t.split_once(": ") {
                sym = s;
            }
        }
        let key = frames.join("\n    <- ");
        CALLERS.with(|m| *m.borrow_mut().entry(key).or_insert(0) += 1);
    }

    /// This thread's tally, most frequent first.
    #[must_use]
    pub fn snapshot() -> Vec<(String, u64)> {
        let mut v: Vec<_> = CALLERS.with(|m| m.borrow().iter().map(|(k, n)| (k.clone(), *n)).collect());
        v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        v
    }

    /// Zero this thread's tally.
    pub fn reset() {
        CALLERS.with(|m| m.borrow_mut().clear());
    }
}

/// Which listener families make a select possible inside a flow (plan
/// §3.1.3 `SuspendPotential`). Bits: [`Self::POWER`], [`Self::RELIC`],
/// [`Self::MONSTER`], [`Self::CARD`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SuspendSources(pub u8);

impl SuspendSources {
    /// A live power of a [`SUSPENDER_POWERS`] kind (any creature).
    pub const POWER: u8 = 1;
    /// An owned, unmelted relic of a [`SUSPENDER_RELICS`] kind.
    pub const RELIC: u8 = 2;
    /// A living monster of a [`SUSPENDER_MONSTERS`] species.
    pub const MONSTER: u8 = 4;
    /// A card of [`SUSPENDER_CARDS`] or with a [`SUSPENDER_ENCHANTMENTS`]
    /// enchantment in the hand, draw, discard or play pile.
    pub const CARD: u8 = 8;

    /// Some family is present.
    #[must_use]
    pub const fn any(self) -> bool {
        self.0 != 0
    }

    /// The plan's one-intersection gate: a power or relic bit is present.
    #[must_use]
    pub const fn bitmask(self) -> bool {
        self.0 & (Self::POWER | Self::RELIC) != 0
    }
}

/// The listener families present in `state` (see [`SuspendSources`]).
#[must_use]
pub fn suspend_sources(state: &CombatState) -> SuspendSources {
    let mut bits = 0;
    if state.powers.present_kinds().intersects(&SUSPENDER_POWERS) {
        bits |= SuspendSources::POWER;
    }
    if state.relics.owned_kinds().intersects(&SUSPENDER_RELICS) {
        bits |= SuspendSources::RELIC;
    }
    if state
        .creatures
        .iter()
        .any(|c| c.current_hp > 0 && c.species.is_some_and(|s| SUSPENDER_MONSTERS.contains(&s)))
    {
        bits |= SuspendSources::MONSTER;
    }
    let p = &state.player;
    let listener = |uid: &crate::CardUid| {
        crate::card_by_uid(&state.cards, *uid).is_some_and(|c| {
            SUSPENDER_CARDS.contains(&c.card_id)
                || SUSPENDER_ENCHANTMENTS
                    .iter()
                    .any(|e| c.enchantments.keys().contains(e))
        })
    };
    if p.hand
        .iter()
        .chain(&p.draw)
        .chain(&p.discard)
        .chain(&p.play)
        .any(listener)
    {
        bits |= SuspendSources::CARD;
    }
    SuspendSources(bits)
}

/// Resume slots that must be empty at rest (I-A2), by name.
fn rest_slots(state: &CombatState) -> [(&'static str, bool); 22] {
    let log = &state.combat_log;
    [
        // Phase 2.1: the frame stack is empty whenever control is back with
        // the caller ([`crate::exec`], transition rule). Phase 3: the whole
        // stack is idle at rest — no frame, buffer, return value or parked
        // walk ([`crate::exec::ExecStack::is_idle`]; a parked walk also
        // shows under `deferred_walks`).
        ("exec_frames", !state.exec.is_idle()),
        ("pending_play", state.pending_play.is_some()),
        ("pending_turn_setup_resume", state.pending_turn_setup_resume),
        ("pending_curse_choice", state.pending_curse_choice.is_some()),
        (
            "pending_potion_hook_resume",
            state.pending_potion_hook_resume.is_some(),
        ),
        (
            "pending_enemy_exec_resume",
            state.pending_enemy_exec_resume.is_some(),
        ),
        ("enemy_side_capture", state.enemy_side_capture.is_some()),
        ("enemy_side_replay", state.enemy_side_replay.is_some()),
        ("pending_draw_resume", state.pending_draw_resume.is_some()),
        (
            "pending_snecko_cost_randomize",
            state.pending_snecko_cost_randomize,
        ),
        (
            "pending_cluster_resume",
            state.pending_cluster_resume.is_some(),
        ),
        (
            "pending_collect_resume",
            state.pending_collect_resume.is_some(),
        ),
        (
            "pending_play_phase_tail",
            state.pending_play_phase_tail.is_some(),
        ),
        (
            "pending_hand_draw_resume",
            state.pending_hand_draw_resume.is_some(),
        ),
        (
            "pending_relic_hand_draw_resume",
            state.pending_relic_hand_draw_resume.is_some(),
        ),
        ("pending_wlp_retain_resume", state.pending_wlp_retain_resume),
        (
            "pending_end_turn_resume",
            state.pending_end_turn_resume.is_some(),
        ),
        (
            "pending_autoplay_resume",
            state.pending_autoplay_resume.is_some(),
        ),
        ("card_death_capture", log.card_death_capture.is_some()),
        ("parked_hook_choices", log.parked_hook_choices.is_some()),
        // I-B1 / I-A2 (Phase 1.7): every attack record reached Cleanup.
        ("attack_rec", state.attacks.is_open()),
        ("deferred_walks", state.exec.has_parked_walks()),
    ]
}

/// Follow-up effects parked past an open select that the AlphaDefect host
/// would not await there (I-A1), by name: a select a non-blocking hook walk
/// queued behind the flow (C# `HookPlayerChoiceContext`, real-game
/// semantics), a multi-target hit's after-hit tails, or a select handed out
/// from inside a non-blocking walk. Under the host profile all should be
/// empty when the player is asked: the host awaits every select in place.
fn parked_at_choice(state: &CombatState) -> [(&'static str, bool); 3] {
    let log = &state.combat_log;
    [
        ("parked_hook_choices", log.parked_hook_choices.is_some()),
        ("deferred_hit_tails", log.deferred_hit_tails.is_some()),
        ("nonblocking_hook_depth", log.nonblocking_hook_depth != 0),
    ]
}

/// Awaited continuations an open select is carried by: the rest of the flow
/// C# runs once the select is answered, held in a hand-made slot (plan
/// §2.3). Not a violation; Phase 2's frame stack replaces each of them.
fn awaited_at_choice(state: &CombatState) -> [(&'static str, bool); 22] {
    let mut out = [(
        "after_shuffle_relics_deferred",
        state.combat_log.after_shuffle_relics_deferred.is_some(),
    ); 22];
    // Every rest slot but `parked_hook_choices`, which I-A1 counts.
    for (o, slot) in out[1..].iter_mut().zip(
        rest_slots(state)
            .into_iter()
            .filter(|s| s.0 != "parked_hook_choices"),
    ) {
        *o = slot;
    }
    out
}

/// Every stage but the turn boundaries.
const NON_TURN_BOUNDARY: u8 = SuspendStages::ALL.0 & !SuspendStages::TURN_BOUNDARY.0;
const IN_ACTION_POWERS: crate::PowerKindSet =
    crate::suspend_potential::powers_in(&SUSPENDER_POWERS_BY_STAGE, NON_TURN_BOUNDARY);
const IN_ACTION_RELICS: crate::RelicKindSet =
    crate::suspend_potential::relics_in(&SUSPENDER_RELICS_BY_STAGE, NON_TURN_BOUNDARY);

/// Some listener that can open a select inside a card play, a potion or an
/// enemy move is present: a power or relic listener with a hook outside the
/// turn-boundary stage (a once-per-combat relic only before it fires,
/// [`crate::suspend_potential::relic_listener_spent`]), a monster or a card
/// listener. Turn-boundary-only listeners (Gambling Chip, Toasty Mittens,
/// Entropy, …) are left out. The Phase 0 census metric, kept as defined
/// then; [`crate::suspend_potential::suspend_potential`] is the per-stage
/// view.
#[must_use]
pub fn suspend_in_action(state: &CombatState, src: SuspendSources) -> bool {
    if src.0 & (SuspendSources::MONSTER | SuspendSources::CARD) != 0
        || state.powers.present_kinds().intersects(&IN_ACTION_POWERS)
    {
        return true;
    }
    let owned = state.relics.owned_kinds();
    owned.intersects(&IN_ACTION_RELICS)
        && SUSPENDER_RELIC_LIST.iter().any(|&k| {
            IN_ACTION_RELICS.contains(k)
                && owned.contains(k)
                && !crate::suspend_potential::relic_listener_spent(state, k)
        })
}

/// Counts over a set of combat decision states. Feed each state the player
/// is asked to act on to [`Self::observe`].
#[derive(Clone, Debug, Default)]
pub struct BoundaryCensus {
    /// States observed.
    pub states: u64,
    /// States with an open select (`pending_choice`).
    pub choice_states: u64,
    /// I-A1: select states with any non-awaited parked follow-up effect.
    pub ia1_any: u64,
    /// I-A1 by follow-up kind.
    pub ia1_by_kind: Vec<(&'static str, u64)>,
    /// Select states carried by some hand-made awaited continuation.
    pub awaited_any: u64,
    /// Awaited continuations by slot.
    pub awaited_by_slot: Vec<(&'static str, u64)>,
    /// States at rest (no open select, combat not over).
    pub rest_states: u64,
    /// I-A2: rest states with any resume slot set.
    pub ia2_any: u64,
    /// I-A2 by slot.
    pub ia2_by_slot: Vec<(&'static str, u64)>,
    /// Suspend potential: any listener family present.
    pub suspend_any: u64,
    /// Suspend potential by the plan's power/relic bitmask alone.
    pub suspend_bitmask: u64,
    /// Suspend potential inside an action ([`suspend_in_action`]).
    pub suspend_in_action: u64,
    /// Suspend potential by family: power, relic, monster, card.
    pub suspend_power: u64,
    pub suspend_relic: u64,
    pub suspend_monster: u64,
    pub suspend_card: u64,
    /// The capture gates at the state (Phase 1.4: built on the generated
    /// per-stage sets, [`crate::suspend_potential::ENEMY_SIDE_CAPTURE`] and
    /// [`crate::suspend_potential::ACTION_CAPTURE`]).
    pub gate_enemy_side: u64,
    pub gate_action_capture: u64,
    /// Select states where no listener family was present: the select came
    /// from the action body itself (or from a listener outside the sets).
    pub choice_without_suspend: u64,
    /// Combats seen ([`Self::begin_combat`]), and those with a state of
    /// suspend potential (any / inside an action).
    pub combats: u64,
    pub combats_suspend_any: u64,
    pub combats_suspend_in_action: u64,
    /// Whether the current combat has had such a state yet.
    cur_any: bool,
    cur_in_action: bool,
    /// Phase 1.4 per-stage suspend potential: states where some listener
    /// (any role / openers only) of stage `i` is present
    /// ([`suspend_potential`], [`opener_potential`], card listeners included).
    pub stage_listener: [u64; SUSPEND_STAGE_COUNT],
    pub stage_opener: [u64; SUSPEND_STAGE_COUNT],
    /// States with a listener at a stage a player action runs
    /// ([`SuspendStages::PLAYER_ACTION`]), any role / openers only.
    pub player_action_listener: u64,
    pub player_action_opener: u64,
    /// States per present suspender power / relic kind.
    pub by_power: Vec<(crate::PowerKind, u64)>,
    pub by_relic: Vec<(crate::RelicKind, u64)>,
    /// I-B1 (Phase 1.7): rest states reached while this thread's
    /// [`Counter::AttackOpened`] and [`Counter::AttackCleanedUp`] meters
    /// disagree — an attack record opened since the run began that never
    /// reached `Cleanup` (a `BeforeAttack` without its `AfterAttack`).
    pub ib1_unbalanced_at_rest: u64,
}

impl BoundaryCensus {
    /// Mark the start of a new combat: later states count toward it.
    pub fn begin_combat(&mut self) {
        self.combats += 1;
        self.cur_any = false;
        self.cur_in_action = false;
    }

    /// Count `state`.
    pub fn observe(&mut self, state: &CombatState) {
        if self.ia1_by_kind.is_empty() {
            self.ia1_by_kind = parked_at_choice(state).map(|(n, _)| (n, 0)).to_vec();
            self.awaited_by_slot = awaited_at_choice(state).map(|(n, _)| (n, 0)).to_vec();
            self.ia2_by_slot = rest_slots(state).map(|(n, _)| (n, 0)).to_vec();
            self.by_power = SUSPENDER_POWER_LIST.iter().map(|&k| (k, 0)).collect();
            self.by_relic = SUSPENDER_RELIC_LIST.iter().map(|&k| (k, 0)).collect();
        }
        self.states += 1;
        let src = suspend_sources(state);
        let choice = state.pending_choice.is_some();
        if choice {
            self.choice_states += 1;
            let parked = parked_at_choice(state);
            self.ia1_any += u64::from(parked.iter().any(|p| p.1));
            for (acc, p) in self.ia1_by_kind.iter_mut().zip(parked) {
                acc.1 += u64::from(p.1);
            }
            let awaited = awaited_at_choice(state);
            self.awaited_any += u64::from(awaited.iter().any(|p| p.1));
            for (acc, p) in self.awaited_by_slot.iter_mut().zip(awaited) {
                acc.1 += u64::from(p.1);
            }
            self.choice_without_suspend += u64::from(!src.any());
        } else if !state.is_over {
            self.rest_states += 1;
            let slots = rest_slots(state);
            self.ia2_any += u64::from(slots.iter().any(|s| s.1));
            self.ib1_unbalanced_at_rest += u64::from(attack_meters_unbalanced());
            for (acc, s) in self.ia2_by_slot.iter_mut().zip(slots) {
                acc.1 += u64::from(s.1);
            }
        }
        self.suspend_any += u64::from(src.any());
        self.suspend_bitmask += u64::from(src.bitmask());
        let in_action = suspend_in_action(state, src);
        self.suspend_in_action += u64::from(in_action);
        if src.any() && !self.cur_any {
            self.cur_any = true;
            self.combats_suspend_any += 1;
        }
        if in_action && !self.cur_in_action {
            self.cur_in_action = true;
            self.combats_suspend_in_action += 1;
        }
        let cards = if src.0 & SuspendSources::CARD != 0 {
            SuspendStages::CARD_LISTENERS
        } else {
            SuspendStages::NONE
        };
        let st = suspend_potential(state).union(cards);
        let op = opener_potential(state).union(cards);
        for i in 0..SUSPEND_STAGE_COUNT {
            self.stage_listener[i] += u64::from(st.has_index(i));
            self.stage_opener[i] += u64::from(op.has_index(i));
        }
        self.player_action_listener += u64::from(st.intersects(SuspendStages::PLAYER_ACTION));
        self.player_action_opener += u64::from(op.intersects(SuspendStages::PLAYER_ACTION));
        self.suspend_power += u64::from(src.0 & SuspendSources::POWER != 0);
        self.suspend_relic += u64::from(src.0 & SuspendSources::RELIC != 0);
        self.suspend_monster += u64::from(src.0 & SuspendSources::MONSTER != 0);
        self.suspend_card += u64::from(src.0 & SuspendSources::CARD != 0);
        self.gate_enemy_side += u64::from(crate::combat_loop::enemy_side_select_possible(state));
        self.gate_action_capture += u64::from(crate::combat_loop::action_capture_possible(state));
        if src.0 & SuspendSources::POWER != 0 {
            let present = state.powers.present_kinds();
            for (k, n) in &mut self.by_power {
                *n += u64::from(present.contains(*k));
            }
        }
        if src.0 & SuspendSources::RELIC != 0 {
            for (k, n) in &mut self.by_relic {
                *n += u64::from(state.relics.owns(*k));
            }
        }
    }

    /// Add `other`'s counts to these.
    pub fn merge(&mut self, other: &BoundaryCensus) {
        if self.ia1_by_kind.is_empty() {
            *self = other.clone();
            return;
        }
        if other.ia1_by_kind.is_empty() {
            return;
        }
        self.states += other.states;
        self.choice_states += other.choice_states;
        self.ia1_any += other.ia1_any;
        self.rest_states += other.rest_states;
        self.ia2_any += other.ia2_any;
        self.suspend_any += other.suspend_any;
        self.suspend_bitmask += other.suspend_bitmask;
        self.suspend_in_action += other.suspend_in_action;
        self.combats += other.combats;
        self.combats_suspend_any += other.combats_suspend_any;
        self.combats_suspend_in_action += other.combats_suspend_in_action;
        self.awaited_any += other.awaited_any;
        self.suspend_power += other.suspend_power;
        self.suspend_relic += other.suspend_relic;
        self.suspend_monster += other.suspend_monster;
        self.suspend_card += other.suspend_card;
        self.gate_enemy_side += other.gate_enemy_side;
        self.gate_action_capture += other.gate_action_capture;
        self.choice_without_suspend += other.choice_without_suspend;
        self.ib1_unbalanced_at_rest += other.ib1_unbalanced_at_rest;
        for i in 0..SUSPEND_STAGE_COUNT {
            self.stage_listener[i] += other.stage_listener[i];
            self.stage_opener[i] += other.stage_opener[i];
        }
        self.player_action_listener += other.player_action_listener;
        self.player_action_opener += other.player_action_opener;
        for (a, b) in self.ia1_by_kind.iter_mut().zip(&other.ia1_by_kind) {
            a.1 += b.1;
        }
        for (a, b) in self.awaited_by_slot.iter_mut().zip(&other.awaited_by_slot) {
            a.1 += b.1;
        }
        for (a, b) in self.ia2_by_slot.iter_mut().zip(&other.ia2_by_slot) {
            a.1 += b.1;
        }
        for (a, b) in self.by_power.iter_mut().zip(&other.by_power) {
            a.1 += b.1;
        }
        for (a, b) in self.by_relic.iter_mut().zip(&other.by_relic) {
            a.1 += b.1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counters_bump_snapshot_reset() {
        reset();
        bump(Counter::SrcFallbackPlayLast);
        bump(Counter::SrcFallbackPlayLast);
        bump(Counter::UncapturedEnemySideSelect);
        assert_eq!(
            snapshot(),
            [
                ("id1_src_fallback_play_last", 2),
                ("ia3_uncaptured_enemy_side_select", 1),
                ("ia3_uncaptured_action_select", 0),
                ("p6_capture_clone_action", 0),
                ("p6_capture_clone_enemy_side", 0),
                ("p6_capture_select", 0),
                ("ib1_attack_close_unopened", 0),
                ("ib1_attack_scope_unfinished", 0),
                ("ib1_attack_opened", 0),
                ("ib1_attack_cleaned_up", 0),
                ("ia4_exec_resume_mismatch", 0),
                ("ix1_exec_path_mismatch", 0),
                ("l_walk_defer_gap", 0),
            ]
        );
        reset();
        assert!(snapshot().iter().all(|(_, n)| *n == 0));
    }

    #[test]
    fn suspender_masks_match_lists() {
        for &k in SUSPENDER_POWER_LIST {
            assert!(SUSPENDER_POWERS.contains(k), "{k:?}");
        }
        for &k in SUSPENDER_RELIC_LIST {
            assert!(
                SUSPENDER_RELICS.intersects(&crate::RelicKindSet::from_kinds(&[k])),
                "{k:?}"
            );
        }
        // The hand-written capture gates are subsets of the generated sets.
        assert!(SUSPENDER_POWERS.contains(crate::PowerKind::Stratagem));
        assert!(SUSPENDER_POWERS.contains(crate::PowerKind::Hellraiser));
        assert!(SUSPENDER_RELIC_LIST.contains(&crate::RelicKind::GremlinHorn));
        assert!(SUSPENDER_RELIC_LIST.contains(&crate::RelicKind::CentennialPuzzle));
    }
}
