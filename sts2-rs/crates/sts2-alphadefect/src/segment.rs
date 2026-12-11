//! Segment search (`experiments/advisor/plan_segment_search.md`): the parts
//! that tie the engine's combat actions to the AlphaDefect host.
//!
//! The walk expands a segment with the engine's own `legal_actions` and
//! `apply` on a fight state. The move it settles on, and the lines its
//! leaves stand for, are played through the host: [`host_index`] finds an
//! engine action among the host's candidates (the host lists the actions
//! the reference game offers, reordered and filtered; an engine action it
//! does not list is not a move the player has), and [`replay`] plays a line
//! on copies of the host and run, giving the leaf's real decision frame
//! (the host's own per-run records included).

use fool_alphadefect_adapter::host::HostFrame;
use fool_alphadefect_adapter::Host;
use sts2_core::run_manager::{RunAction, RunManager};
use sts2_core::{Action, CombatState};

/// The run-level action the engine's combat action `a` is.
#[must_use]
pub fn run_action(a: &Action) -> Option<RunAction> {
    Some(match a {
        Action::PlayCard { hand_index, target } => RunAction::PlayCard {
            hand_idx: usize::from(*hand_index),
            target: target.map(u32::from),
        },
        Action::EndTurn => RunAction::EndTurn,
        Action::ResolveChoice { selection } => match selection.as_slice() {
            [] => RunAction::CombatResolveChoice { option: None },
            [i] => RunAction::CombatResolveChoice {
                option: Some(usize::from(*i)),
            },
            _ => return None,
        },
        Action::DrinkPotion {
            potion_slot,
            target,
        } => RunAction::DrinkPotion {
            potion_slot: usize::from(*potion_slot),
            target: target.map(u32::from),
        },
        Action::UsePotion { slot, target } => RunAction::DrinkPotion {
            potion_slot: usize::from(*slot),
            target: target.map(u32::from),
        },
        _ => return None,
    })
}

/// The index of `a` among the host's current candidates, if it is one.
#[must_use]
pub fn host_index(host: &Host, a: &Action) -> Option<usize> {
    let ra = run_action(a)?;
    host.actions().iter().position(|x| *x == ra)
}

/// `line` played from the host's current decision on copies of `host` and
/// `rm`: the copies after it and the frame they stand on (the copied host
/// carries its own encoder latches; `host` is left as it was).
///
/// # Errors
///
/// A move of the line is not among the host's candidates where it comes, or
/// the host refuses it.
pub fn replay(
    host: &Host,
    rm: &RunManager,
    line: &[Action],
) -> Result<(Host, RunManager, Option<HostFrame>), String> {
    let out = (|| {
        let mut h = host.clone();
        let mut r = rm.clone();
        let mut last = None;
        for (n, a) in line.iter().enumerate() {
            let i = host_index(&h, a)
                .ok_or_else(|| format!("move {n} ({a:?}) is not a host candidate"))?;
            h.step(&mut r, i)?;
            last = Some(h.observe(&mut r, true)?);
        }
        Ok((h, r, last))
    })();
    out
}

// ── what a leaf is: its group, its outcome features, what led to it ──

/// The parts of an end state the dominance front does not compare
/// numerically: the cards in each pile (as multisets, uids left out), the
/// orbs, the potions left. Only end states with equal keys are compared.
pub fn group_key(s: &CombatState) -> u64 {
    use std::hash::{Hash, Hasher};
    let pile = |uids: &[sts2_core::CardUid]| -> Vec<u64> {
        let mut v: Vec<u64> = uids
            .iter()
            .filter_map(|&u| sts2_core::card_by_uid(&s.cards, u).copied())
            .map(|mut c| {
                c.uid = sts2_core::CardUid::new(1).expect("uid");
                let mut h = std::collections::hash_map::DefaultHasher::new();
                c.hash(&mut h);
                h.finish()
            })
            .collect();
        v.sort_unstable();
        v
    };
    let mut h = std::collections::hash_map::DefaultHasher::new();
    pile(&s.player.hand).hash(&mut h);
    pile(&s.player.draw).hash(&mut h);
    pile(&s.player.discard).hash(&mut h);
    pile(&s.player.exhaust).hash(&mut h);
    s.player.orbs.slots.as_slice().hash(&mut h);
    let mut pots: Vec<String> = s.player.potions.iter().map(|k| format!("{k:?}")).collect();
    pots.sort();
    pots.hash(&mut h);
    h.finish()
}


/// What `a` plays at `s`, uids left out (the same card, potion or pick from
/// two states is the same key).
pub fn action_key(s: &CombatState, a: &Action) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    match a {
        Action::PlayCard { hand_index, target } => {
            (
                0u8,
                card_fp(s, s.player.hand.get(usize::from(*hand_index)).copied()),
                *target,
            )
                .hash(&mut h);
        }
        Action::ResolveChoice { selection } => {
            let pc = s.pending_choice.as_ref();
            let picks: Vec<Option<u64>> = selection
                .iter()
                .map(|&i| {
                    card_fp(
                        s,
                        pc.and_then(|p| p.options.get(usize::from(i)))
                            .and_then(|o| o.card_uid),
                    )
                })
                .collect();
            (1u8, picks).hash(&mut h);
        }
        Action::DrinkPotion { target, .. } | Action::UsePotion { target, .. } => {
            (2u8, crate::potion_order::potion_of(s, a), target).hash(&mut h)
        }
        Action::DrinkPotionAtAlly { ally, .. } => {
            (4u8, crate::potion_order::potion_of(s, a), ally).hash(&mut h)
        }
        _ => (3u8, format!("{a:?}")).hash(&mut h),
    }
    h.finish()
}

/// What a turn's end state is worth, each component "higher is better", for
/// the dominance check (an end state the pruning drops is covered when a kept
/// one is at least as good in every component).
pub fn features(s: &CombatState) -> Vec<i32> {
    use sts2_core::PowerKind as P;
    let enemy = |k: Option<P>| -> i32 {
        s.enemy_uids
            .iter()
            .filter_map(|&u| sts2_core::creature_by_id(&s.creatures, u.0))
            .filter(|c| c.current_hp > 0)
            .map(|c| match k {
                None => c.current_hp,
                Some(k) => c
                    .powers
                    .iter()
                    .filter_map(|&p| {
                        s.powers
                            .get_by_id(p.0)
                            .filter(|p| p.kind == k)
                            .map(|p| p.amount)
                    })
                    .sum(),
            })
            .sum()
    };
    let alive = s
        .enemy_uids
        .iter()
        .filter_map(|&u| sts2_core::creature_by_id(&s.creatures, u.0))
        .filter(|c| c.current_hp > 0)
        .count() as i32;
    let enemy_block: i32 = s
        .enemy_uids
        .iter()
        .filter_map(|&u| sts2_core::creature_by_id(&s.creatures, u.0))
        .filter(|c| c.current_hp > 0)
        .map(|c| c.block)
        .sum();
    let mut v = vec![
        -enemy(None),
        -alive,
        -enemy(Some(P::Strength)),
        -enemy_block,
    ];
    for k in [
        P::Vulnerable,
        P::Weak,
        P::Poison,
        P::Doom,
        P::Demise,
        P::Shrink,
    ] {
        v.push(enemy(Some(k)));
    }
    v.extend([
        s.player.current_hp,
        s.player.block,
        s.player.potions.len() as i32,
        i32::from(s.player.stars),
        i32::from(s.player.orbs.capacity),
    ]);
    for k in [
        P::Strength,
        P::Dexterity,
        P::Focus,
        P::Plating,
        P::Thorns,
        P::Regen,
        P::Intangible,
        P::Buffer,
        P::Ritual,
        P::Metallicize,
    ] {
        v.push(s.player_power_amount(k));
    }
    v
}


// ── the search ──

use std::collections::BTreeMap;
#[cfg(test)]
use std::collections::BTreeSet;

use crate::ad_search::{hdr, Eval, FightCtx, PathAcc, Rewards};
use crate::potion_order::{Phase, PotionRules};
use fool_alphadefect_adapter::obs::Frame;
use sts2_core::{CombatPhase, StepResult};

/// The search's budgets.
#[derive(Clone, Debug)]
pub struct SegCfg {
    /// Distinct (state, phase) nodes walked before giving up (the caller
    /// falls back).
    pub node_cap: usize,
    /// Leaves valued once (the greedy line's always among them); `None`
    /// values every leaf of the front.
    pub screen: Option<usize>,
    /// Leaves re-valued over `worlds` worlds.
    pub refine: usize,
    pub worlds: u32,
    /// The best leaf replaces the greedy one only when its paired mean gain
    /// is above `z` standard errors.
    pub z: f64,
    /// Which dominance front prunes the leaves.
    pub front: FrontMode,
}

impl Default for SegCfg {
    fn default() -> Self {
        Self {
            node_cap: 50_000,
            screen: Some(64),
            refine: 8,
            worlds: 8,
            z: 2.0,
            front: FrontMode::default(),
        }
    }
}

/// One move of a line: the engine action, and for a pick on a selection
/// screen the card it picks (option indices are matched by card in another
/// world, whose pile order may differ).
#[derive(Clone, Debug, PartialEq)]
pub struct Move {
    pub action: Action,
    pub card: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafKind {
    /// The turn ends (the line's last move ends it).
    End,
    /// The line's last move rolls something the player cannot foresee.
    Chance,
    /// The line wins the fight.
    Won,
}

#[derive(Clone, Debug)]
pub struct Leaf {
    pub line: Vec<Move>,
    pub kind: LeafKind,
    group: u64,
    feats: Vec<i32>,
    /// The fight state the leaf is valued from (the search on the fight net,
    /// [`search_net`]): an `End` leaf's state before its turn-ending move
    /// (after it when the move ended the turn itself, `auto`), a `Chance`
    /// leaf's state before the roll (its last move is the roll), a `Won`
    /// leaf's state after the winning move.
    pub(crate) state: std::sync::Arc<CombatState>,
    /// The last move ended the turn by itself (`state` is after it).
    pub(crate) auto: bool,
    /// How the leaf compares in the Wave 2 front ([`crate::front`]).
    pub(crate) shape: Shape,
}

/// What the search decided.
#[derive(Clone, Debug, Default)]
pub struct SegOut {
    /// The host candidate to take, and the greedy one.
    pub best: usize,
    pub greedy: usize,
    pub changed: bool,
    /// The walk hit `node_cap` (`best` is then the greedy move).
    pub capped: bool,
    pub nodes: usize,
    pub leaves: usize,
    pub front: usize,
    pub screened: usize,
    pub evals: usize,
    pub won_line: bool,
    /// S-7: a line wins now without a potion, and it alone was kept.
    pub sure_win: bool,
    pub ms: f64,
    /// The line the search settled on (its first move is `best`); empty when
    /// it fell back to the greedy move.
    pub line: Vec<Move>,
}

pub(crate) fn card_fp(s: &CombatState, uid: Option<sts2_core::CardUid>) -> Option<u64> {
    use std::hash::{Hash, Hasher};
    let mut c = sts2_core::card_by_uid(&s.cards, uid?).copied()?;
    c.energy_spent = sts2_core::cards::observational_energy_spent(&c);
    c.uid = sts2_core::CardUid::new(1)?;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    c.hash(&mut h);
    Some(h.finish())
}

fn move_at(s: &CombatState, a: &Action) -> Move {
    let card = match (a, s.pending_choice.as_ref()) {
        (Action::ResolveChoice { selection }, Some(pc)) => match selection.as_slice() {
            [i] => pc.options.get(usize::from(*i)).and_then(|o| card_fp(s, o.card_uid)),
            _ => None,
        },
        _ => None,
    };
    Move { action: a.clone(), card }
}

use crate::front::{self, Basis, FrontCtx, FrontMode, Shape};
use crate::turn_context::{exchangeable, por_ctx, PorCtx, Pure, TurnContext};

/// S-11: 순수 공격 뒤의 제한. 모든 순수 수비 키(< 2^63)를 막고 공격은 막지 않는다.
const AFTER_ATTACK: u64 = 1 << 63;

/// S-11 표준 순서 키. 순수 수비는 턴 안에서 변하지 않는 내용(카드 종류·강화·기본
/// 방어도·비용)의 해시 하위 63비트, 순수 공격은 [`AFTER_ATTACK`](공격은 서로 교환하지
/// 않으므로 공격끼리는 막지 않는다). 카드 전체 지문(`card_fp`)은 턴 중 상태(표시용
/// 수치 등)에 따라 노드마다 달라질 수 있어 순서 키로 쓰면 같은 카드의 키가 바뀐다
/// (W1 감사에서 "수비→수비" 국면이 빠짐). 키가 같은 두 카드 사이에는 제한이 없으므로
/// 이 키가 거칠어도 건전하다. S-2 대표(`card_fp` 동일)는 키도 같다.
fn por_key(s: &CombatState, uid: sts2_core::CardUid, kind: Pure) -> u64 {
    use std::hash::{Hash, Hasher};
    match kind {
        Pure::Attack => AFTER_ATTACK,
        Pure::Block => {
            let Some(c) = sts2_core::card_by_uid(&s.cards, uid) else { return 0 };
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (c.card_id, c.upgraded, c.extra_upgrades, c.base_block, c.base_damage, format!("{:?}", c.cost)).hash(&mut h);
            h.finish() >> 1
        }
    }
}

/// S-11 안전망: 루트에서 제한이 막을 수 있는 모든 순수 카드 쌍(공격→수비,
/// 큰 키 수비→작은 키 수비)을 두 순서로 실제로 내 보고, 둘 다 결정론적으로
/// 플레이 단계에 남으며 같은 국면 키에 닿는지 확인한다(에너지는 넉넉히).
/// 가드 비트가 놓친 반응(가시 등)을 잡는다. 어긋난 쌍의 교환 종류(공격↔수비,
/// 수비↔수비)는 이 결정에서 끈다. 앞 카드가 단독으로 전투를 끝내거나 확률
/// 간선이면 막힐 경로가 애초에 없으므로 넘어간다.
fn por_verified(root: &CombatState, ctx: &FrontCtx) -> PorCtx {
    enum Out {
        At(Box<CombatState>),
        Won,
        Chance,
        Bad,
    }
    let mut pc = por_ctx(root);
    if !pc.any() {
        return pc;
    }
    let mut probe = root.clone();
    probe.player.energy = probe.player.energy.max(20);
    let fp = sts2_mcts::values::rng_fingerprint(&probe);
    let mut cards: Vec<(Pure, u64, sts2_core::CardUid, Option<u8>)> = Vec::new();
    for a in sts2_core::legal_actions(&probe) {
        let Action::PlayCard { hand_index, target } = a else { continue };
        let Some(&u) = probe.player.hand.get(usize::from(hand_index)) else { continue };
        let Some(c) = sts2_core::card_by_uid(&probe.cards, u) else { continue };
        let Some(kind) = crate::turn_context::pure_card(c) else { continue };
        let k = por_key(&probe, u, kind);
        if !cards.iter().any(|&(kk, k2, _, t)| kk == kind && k2 == k && t == target) {
            cards.push((kind, k, u, target));
        }
    }
    let play = |s: &CombatState, uid: sts2_core::CardUid, target: Option<u8>| -> Out {
        let Some(i) = s.player.hand.iter().position(|&x| x == uid) else { return Out::Bad };
        let Ok(hand_index) = u8::try_from(i) else { return Out::Bad };
        let mut c = s.clone();
        let a = Action::PlayCard { hand_index, target };
        let Ok(r) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sts2_core::apply(&mut c, a))) else {
            return Out::Bad;
        };
        if sts2_mcts::values::rng_fingerprint(&c) != fp {
            return Out::Chance;
        }
        match r {
            StepResult::CombatWon => Out::Won,
            StepResult::Advanced if c.phase == CombatPhase::PlayerPlayPhase && c.pending_choice.is_none() => {
                Out::At(Box::new(c))
            }
            _ => Out::Bad,
        }
    };
    for &(xk, xkey, xu, tx) in &cards {
        for &(ck, ckey, cu, tc) in &cards {
            if xu == cu || ck != Pure::Block || (xk == Pure::Block && ckey >= xkey) {
                continue;
            }
            let on = if xk == Pure::Attack { pc.attack } else { pc.block };
            if !on {
                continue;
            }
            let one = match play(&probe, xu, tx) {
                Out::Won | Out::Chance => continue,
                Out::Bad => Out::Bad,
                Out::At(s) => play(&s, cu, tc),
            };
            let two = match play(&probe, cu, tc) {
                Out::At(s) => play(&s, xu, tx),
                _ => Out::Bad,
            };
            let ok = match (one, two) {
                (Out::At(a), Out::At(b)) => position_key_of(ctx, &a, true) == position_key_of(ctx, &b, true),
                (Out::Won, Out::Won) => true,
                _ => false,
            };
            if !ok {
                if xk == Pure::Attack {
                    pc.attack = false;
                } else {
                    pc.block = false;
                }
            }
        }
    }
    pc
}

/// 전개의 국면 키(`Walk::position_key`). `content`가 거짓이면 내용 기반 키를 쓰지 않는다.
fn position_key_of(ctx: &FrontCtx, s: &CombatState, content: bool) -> u64 {
    use std::hash::{Hash, Hasher};
    use crate::turn_context::{HAND_ORDER_READER, ORDER_OBSERVABLE};
    let hand_order = ctx.has(HAND_ORDER_READER) || TurnContext::hand_order_reader(s);
    let discard_order = ctx.has(ORDER_OBSERVABLE) || sts2_mcts::dominance::order_is_observable(s);
    let content = content && !hand_order && !discard_order && s.allies.is_empty()
        && s.pending_choice.is_none() && !crate::turn_context::external_reference(s, None);
    if content {
        let mut h = std::hash::DefaultHasher::new();
        (sts2_core::hashing::segment_tt_hash(s), TurnContext::key_of(s)).hash(&mut h);
        h.finish()
    } else if hand_order || discard_order {
        // 기존 uid 더미 해시는 순서에 무관하므로 관측되는 순서도 보존한다.
        let mut h = std::hash::DefaultHasher::new();
        (transition_key(s), hand_order.then_some(&s.player.hand),
            discard_order.then_some(&s.player.discard)).hash(&mut h);
        h.finish()
    } else {
        transition_key(s)
    }
}

fn transition_key(s: &CombatState) -> u64 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut h = DefaultHasher::new();
    (sts2_core::hashing::segment_tt_hash(s), TurnContext::key_of(s)).hash(&mut h);
    h.finish()
}

/// 단독 대상 선택은 RNG 커서를 전진시키지만 선택 결과는 하나다.
pub(crate) fn chance_edge(
    before: &CombatState,
    after: &CombatState,
    fp: [u32; sts2_mcts::values::RNG_FINGERPRINT_LEN],
) -> bool {
    let mut advanced = sts2_mcts::values::rng_fingerprint(after);
    if advanced == fp {
        return false;
    }
    // combat_counter_fingerprint의 세 번째 스트림이 combat_targets다.
    advanced[2] = fp[2];
    advanced != fp
        || !before.allies.is_empty()
        || before.enemy_uids != after.enemy_uids
        || before
            .enemy_uids
            .iter()
            .filter(|&&u| before.is_hittable_enemy(u))
            .count()
            != 1
        || after
            .enemy_uids
            .iter()
            .any(|&u| after.is_hittable_enemy(u) && !before.is_hittable_enemy(u))
}

fn moot_potion(ctx: &FrontCtx, s: &CombatState, a: &Action) -> bool {
    use sts2_core::potions::PotionKind as K;
    if ctx.has(crate::turn_context::POTION_REACTOR)
        || !s.allies.is_empty()
        || s.player.potions.contains(&K::EntropicBrew)
    {
        return false;
    }
    match crate::potion_order::potion_of(s, a) {
        Some(K::Fortifier) => s.player.block == 0,
        Some(K::BloodPotion) => s.player.current_hp == s.player.max_hp,
        Some(K::SwiftPotion) => s.player.draw.is_empty() && s.player.discard.is_empty(),
        _ => false,
    }
}

/// 슬롯별 기록까지 같은 앞선 생존 대상만 대표로 쓴다.
pub(crate) fn equivalent_enemy(s: &CombatState, a: sts2_core::CreatureUid, b: sts2_core::CreatureUid) -> bool {
    let (Some(x), Some(y)) = (
        sts2_core::creature_by_id(&s.creatures, a.0),
        sts2_core::creature_by_id(&s.creatures, b.0),
    ) else {
        return false;
    };
    if x.current_hp <= 0
        || x.current_hp != y.current_hp
        || x.max_hp != y.max_hp
        || x.block != y.block
        || x.monster_id != y.monster_id
        || x.species != y.species
        || x.intent != y.intent
        || x.intent_history != y.intent_history
        || x.powers.len() != y.powers.len()
    {
        return false;
    }
    // 외부 파워의 시전자나 화살이 특정 개체를 가리키면 병합하지 않는다.
    if s.powers
        .iter()
        .any(|p| p.applier == Some(a) || p.applier == Some(b))
        || [a, b].iter().any(|&u| sts2_core::fool::arrows_in(s, u) > 0)
        || !s.player.powered_hits_by_target_this_turn.is_empty()
        || !s
            .combat_log
            .osty_powered_hits_by_target_this_turn
            .is_empty()
    {
        return false;
    }
    let power = |id: &sts2_core::PowerUid| {
        s.powers.get_by_id(id.0).copied().map(|mut p| {
            p.id = std::num::NonZeroU32::MIN;
            p
        })
    };
    if !x.powers.iter().map(power).eq(y.powers.iter().map(power)) {
        return false;
    }
    if [x, y].iter().any(|c| {
        c.ai.as_ref()
            .and_then(|ai| ai.owner_uid())
            .is_some_and(|u| u.0 != c.id)
    }) {
        return false;
    }
    let ai = |c: &sts2_core::Creature| {
        c.ai.clone().map(|mut ai| {
            if ai.owner_uid() == Some(sts2_core::CreatureUid(c.id)) {
                ai.set_owner(a);
            }
            format!("{ai:?}")
        })
    };
    ai(x) == ai(y)
}

struct Walk {
    #[cfg(test)]
    reduce_copies: bool,
    #[cfg(test)]
    content_key: bool,
    ctx: FrontCtx,
    /// Compute the Wave 2 shapes (projection) for every leaf.
    exact: bool,
    /// (국면, 단계) → 그 국면을 펼칠 때 걸려 있던 가장 느슨한 S-11 제한
    /// (0이면 모든 수를 펼쳤다). 더 느슨한 제한으로 다시 오면 그 사이에
    /// 막혔던 순수 수비만 더 펼친다(sleep set + 국면 병합의 건전한 형태).
    seen: BTreeMap<u64, u64>,
    /// S-11을 이 전개에서 쓴다(루트 가드 + 루트 실측 교환 확인 통과), 교환 종류별.
    por: PorCtx,
    /// `walk` 호출 수(병합으로 돌아간 방문 포함).
    visits: usize,
    /// 엔진 `apply` 호출 수(간선).
    applies: usize,
    rules: PotionRules,
    ends: BTreeMap<u64, Leaf>,
    chances: BTreeMap<(u64, u64), Leaf>,
    won: Vec<Leaf>,
    path: Vec<Move>,
    free_cap: Option<u8>,
    cap: usize,
    capped: bool,
}

impl Walk {
    fn new(root: &CombatState, ctx: FrontCtx, cap: usize, exact: bool) -> Self {
        Self {
            #[cfg(test)]
            reduce_copies: true,
            #[cfg(test)]
            content_key: true,
            por: if ctx.partial_order { por_verified(root, &ctx) } else { PorCtx::default() },
            ctx,
            exact,
            seen: BTreeMap::new(),
            visits: 0,
            applies: 0,
            rules: PotionRules::for_state(root),
            ends: BTreeMap::new(),
            chances: BTreeMap::new(),
            won: Vec::new(),
            path: Vec::new(),
            free_cap: None,
            cap,
            capped: false,
        }
    }

    fn run(root: &CombatState, ctx: FrontCtx, cap: usize, exact: bool) -> (Self, usize) {
        let mut walk = Self::new(root, ctx, cap, exact);
        walk.walk(root, Phase::default(), 0);
        let mut nodes = walk.seen.len();
        if walk.capped && !root.player.potions.is_empty() {
            let ctx = walk.ctx.clone();
            let (visits, applies) = (walk.visits, walk.applies);
            drop(walk);
            walk = Self::new(root, ctx, cap, exact);
            walk.free_cap = Some(1);
            walk.visits = visits;
            walk.applies = applies;
            walk.walk(root, Phase::default(), 0);
            nodes += walk.seen.len();
        }
        (walk, nodes)
    }

    fn leaf(&self, last: Move, kind: LeafKind, s: &CombatState, at: &CombatState, auto: bool) -> Leaf {
        let mut line = self.path.clone();
        line.push(last);
        Leaf {
            line,
            kind,
            group: group_key(s),
            feats: features(s),
            state: std::sync::Arc::new(at.clone()),
            auto,
            shape: if self.exact {
                front::shape(&self.ctx, s, basis_of(kind, auto))
            } else {
                Shape::default()
            },
        }
    }

    fn position_key(&self, s: &CombatState) -> u64 {
        #[cfg(test)]
        let content = self.content_key;
        #[cfg(not(test))]
        let content = true;
        position_key_of(&self.ctx, s, content)
    }

    /// `restrict`: S-11 제한(0이면 없음). 부모에서 순수 카드를 내고 왔을 때만
    /// 0이 아니며, 이 국면에서 키가 그보다 작은 순수 수비를 건너뛴다.
    #[allow(clippy::too_many_lines)]
    fn walk(&mut self, s: &CombatState, ph: Phase, restrict: u64) {
        use std::hash::{Hash, Hasher};
        self.visits += 1;
        let sh = self.position_key(s);
        let mut hk = std::collections::hash_map::DefaultHasher::new();
        (sh, ph).hash(&mut hk);
        let key = hk.finish();
        // S-11 문맥: 제한이 걸려 왔거나 이 국면에서 순수 카드를 낼 때만 계산한다.
        let mut por: Option<PorCtx> = None;
        let mut por_at = |s: &CombatState| *por.get_or_insert_with(|| por_ctx(s));
        let restrict = if restrict == 0 || ph.attack_latch {
            0
        } else if restrict == AFTER_ATTACK {
            if self.por.attack && por_at(s).attack { restrict } else { 0 }
        } else if self.por.block && por_at(s).block {
            restrict
        } else {
            0
        };
        // 이미 펼친 국면이면, 그때 막혔던 순수 수비 [restrict, old)만 더 펼친다.
        let window_hi = match self.seen.get(&key) {
            None => {
                self.seen.insert(key, restrict);
                u64::MAX
            }
            Some(&old) if old <= restrict => return,
            Some(&old) => {
                self.seen.insert(key, restrict);
                old
            }
        };
        let revisit = window_hi != u64::MAX;
        if self.seen.len() > self.cap {
            self.capped = true;
            return;
        }
        let fp = sts2_mcts::values::rng_fingerprint(s);
        let mut representatives = Vec::new();
        let hand_order_reader = TurnContext::hand_order_reader(s);
        let mut duplicate_slots = Vec::new();
        if s.enemy_uids.len() > 1 && s.allies.is_empty() && !self.ctx.has(crate::turn_context::ENEMY_POSITIONAL)
            && TurnContext::at_root(s).flags & (crate::turn_context::ENEMY_POSITIONAL | crate::turn_context::ENEMY_SPAWN_ON_DEATH) == 0
            && !s.player.orbs.slots.iter().any(|o| matches!(o, sts2_core::Orb::Dark { .. })) {
            for (i, &target) in s.enemy_uids.iter().enumerate().skip(1) {
                if s.enemy_uids[..i].iter().any(|&k| equivalent_enemy(s, k, target)) {
                    duplicate_slots.push(i);
                }
            }
        }
        for a in sts2_core::legal_actions(s) {
            if self.capped {
                return;
            }
            if !crate::choice_order::allowed(s, &a) {
                continue;
            }
            if matches!(&a, Action::PlayCard { target: Some(i), .. } | Action::DrinkPotion { target: Some(i), .. }
                if duplicate_slots.contains(&usize::from(*i))) || moot_potion(&self.ctx, s, &a) || crate::turn_context::spent_quietus(s, &a) { continue; }
            // S-11: 이 수의 순수 부류와 표준 순서 키.
            let pure = match &a {
                Action::PlayCard { hand_index, .. } if self.por.any() => s
                    .player
                    .hand
                    .get(usize::from(*hand_index))
                    .and_then(|&u| sts2_core::card_by_uid(&s.cards, u))
                    .and_then(|c| crate::turn_context::pure_card(c).map(|k| (k, por_key(s, c.uid, k)))),
                _ => None,
            };
            if revisit {
                // 다시 온 국면: 전에 막혔던 순수 수비만.
                match pure {
                    Some((Pure::Block, k)) if k >= restrict && k < window_hi => {}
                    _ => continue,
                }
            } else if matches!(pure, Some((Pure::Block, k)) if k < restrict) {
                continue;
            }
            let Some(next) = ph.step(&self.rules, s, &a, self.free_cap) else {
                continue;
            };
            let symmetric = match &a {
                Action::PlayCard { hand_index, .. } if !hand_order_reader =>
                    s.player.hand.get(usize::from(*hand_index)).is_some_and(|&u| exchangeable(s, u)),
                Action::DrinkPotion { .. } | Action::DrinkPotionAtAlly { .. } => true,
                _ => false,
            };
            #[cfg(test)]
            let symmetric = symmetric && self.reduce_copies;
            if symmetric {
                let key = action_key(s, &a);
                if representatives.contains(&key) { continue; }
                representatives.push(key);
            }
            let m = move_at(s, &a);
            if a == Action::EndTurn {
                if !self.ends.contains_key(&sh) {
                    let l = self.leaf(m, LeafKind::End, s, s, false);
                    self.ends.insert(sh, l);
                }
                continue;
            }
            let mut c = s.clone();
            self.applies += 1;
            let Ok(r) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sts2_core::apply(&mut c, a.clone()))) else {
                continue;
            };
            if !matches!(r, StepResult::CombatWon | StepResult::Advanced | StepResult::PendingChoice) {
                continue;
            }
            if chance_edge(s, &c, fp) {
                let mut ak = action_key(s, &a);
                if let Action::PlayCard { hand_index, .. } = a {
                    let uid = s.player.hand[usize::from(hand_index)];
                    if hand_order_reader || !exchangeable(s, uid) {
                        let mut h = std::hash::DefaultHasher::new();
                        (ak, hand_index, uid).hash(&mut h);
                        ak = h.finish();
                    }
                }
                let key = (sh, ak);
                if !self.chances.contains_key(&key) {
                    // grouped and compared by the state BEFORE the roll
                    let l = self.leaf(m, LeafKind::Chance, s, s, false);
                    self.chances.insert(key, l);
                }
                continue;
            }
            if r == StepResult::CombatWon {
                let l = self.leaf(m, LeafKind::Won, &c, &c, false);
                self.won.push(l);
                continue;
            }
            if c.phase != CombatPhase::PlayerPlayPhase && c.pending_choice.is_none() {
                let ch = transition_key(&c);
                if !self.ends.contains_key(&ch) {
                    let l = self.leaf(m, LeafKind::End, &c, &c, true);
                    self.ends.insert(ch, l);
                }
                continue;
            }
            self.path.push(m);
            // 복제액은 모든 카드가 소비한다. 활력은 포션 사용으로 새로 얻은
            // 경우에만 미룰 수 있다(루트에 있던 활력은 그대로 둔다).
            let mut next = next;
            if crate::potion_order::potion_of(s, &a).is_some_and(|k| self.rules.class(k) == crate::potion_order::Class::Free)
                && c.player_power_amount(sts2_core::PowerKind::Vigor) > s.player_power_amount(sts2_core::PowerKind::Vigor) {
                next.attack_latch = true;
            }
            // S-11: 순수 카드 뒤에는 표준 순서를 강제한다(방어끼리는 키 오름차순,
            // 공격 뒤에는 수비 없음). 부모 단계가 래치·생성 포션 대기 중이면 끈다.
            let child_restrict = match pure {
                Some((kind, k))
                    if !ph.attack_latch && !next.attack_latch && !next.generator_before =>
                {
                    let ctx = por_at(s);
                    match kind {
                        Pure::Block if self.por.block && ctx.block => k,
                        Pure::Attack if self.por.attack && ctx.attack => AFTER_ATTACK,
                        _ => 0,
                    }
                }
                _ => 0,
            };
            self.walk(&c, next, child_restrict);
            self.path.pop();
        }
    }
}

/// The leaves of `items` no other leaf of the same group dominates (at
/// least as good in every feature; of equals, the first).
fn front_leaves(items: Vec<(u64, Leaf)>) -> Vec<Leaf> {
    let mut groups: BTreeMap<u64, Vec<Leaf>> = BTreeMap::new();
    for (g, l) in items {
        groups.entry(g).or_default().push(l);
    }
    let mut out = Vec::new();
    for g in groups.into_values() {
        if g.len() > 5000 {
            out.extend(g);
            continue;
        }
        for (i, l) in g.iter().enumerate() {
            let dominated = g.iter().enumerate().any(|(j, o)| {
                j != i && o.feats.iter().zip(&l.feats).all(|(a, b)| a >= b) && (o.feats != l.feats || j < i)
            });
            if !dominated {
                out.push(l.clone());
            }
        }
    }
    out
}

/// What a leaf's state is compared as: an `End` leaf before its turn-ending
/// move on the end-of-turn projection (S-3).
fn basis_of(kind: LeafKind, auto: bool) -> Basis {
    match kind {
        LeafKind::End if auto => Basis::EndRaw,
        LeafKind::End => Basis::Projected,
        LeafKind::Chance => Basis::Chance,
        LeafKind::Won => Basis::Won,
    }
}

/// The Wave 2 front of `items` grouped by `groups` ([`front::exact_front`]).
fn exact_front_of(ctx: &FrontCtx, items: &[Leaf], groups: &[u64]) -> Vec<Leaf> {
    let shapes: Vec<&Shape> = items.iter().map(|l| &l.shape).collect();
    let keep = front::exact_front(ctx, &shapes, groups, &|i| items[i].state.clone());
    keep.into_iter().map(|i| items[i].clone()).collect()
}

/// The walk's leaves after the front: the `End` and `Chance` leaves left, the
/// won leaf standing for the won ones, and whether S-7 kept that one alone.
fn prune(ctx: &FrontCtx, mode: FrontMode, w: &Walk) -> (Vec<Leaf>, Option<Leaf>, bool) {
    let (leaves, won, sure, _) = prune_s9(ctx, mode, w);
    (leaves, won, sure)
}

/// S-9 한 번의 결과: 기록과 (버린 잎, 지배한 잎) 쌍.
#[derive(Default)]
struct S9Report {
    stats: front::S9Stats,
    pairs: Vec<(Leaf, Leaf)>,
}

/// S-9: Wave 2 종료 앞면(`ends`)이 하한을 넘으면 적 턴 CRN 2단계 비교로 더 줄인다.
fn s9_front(ctx: &FrontCtx, ends: Vec<Leaf>) -> (Vec<Leaf>, S9Report) {
    let shapes: Vec<&Shape> = ends.iter().map(|l| &l.shape).collect();
    let (keep, stats) = front::s9_keep(ctx, &shapes, &|i| ends[i].state.clone());
    let pairs = stats
        .drops
        .iter()
        .map(|&(i, j)| (ends[i].clone(), ends[j].clone()))
        .collect();
    let out = keep.into_iter().map(|i| ends[i].clone()).collect();
    (out, S9Report { stats, pairs })
}

/// [`prune`]와 S-9 기록.
fn prune_s9(ctx: &FrontCtx, mode: FrontMode, w: &Walk) -> (Vec<Leaf>, Option<Leaf>, bool, S9Report) {
    use std::hash::{Hash, Hasher};
    let fold = |g: u64, ak: u64| {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (g, ak).hash(&mut h);
        h.finish()
    };
    let mut report = S9Report::default();
    let (leaves, won, sure) = match mode {
        FrontMode::Legacy => {
            let mut leaves = front_leaves(w.ends.values().map(|l| (l.group, l.clone())).collect());
            leaves.extend(front_leaves(
                w.chances
                    .iter()
                    .map(|((_, ak), l)| (fold(l.group, *ak), l.clone()))
                    .collect(),
            ));
            // the one keeping the most potions, then HP (features 12 and 10)
            let won = w.won.iter().max_by_key(|l| (l.feats[12], l.feats[10])).cloned();
            (leaves, won, false)
        }
        FrontMode::Exact | FrontMode::Hybrid => {
            if let Some(i) = front::sure_win(ctx, w.won.iter().map(|l| &l.shape)) {
                return (Vec::new(), Some(w.won[i].clone()), true, report);
            }
            let ends: Vec<Leaf> = w.ends.values().cloned().collect();
            let groups: Vec<u64> = ends.iter().map(|l| l.shape.group).collect();
            let mut leaves = exact_front_of(ctx, &ends, &groups);
            if ctx.s9 {
                let (kept, r) = s9_front(ctx, leaves);
                leaves = kept;
                report = r;
            }
            if mode == FrontMode::Hybrid {
                leaves.extend(front_leaves(
                    w.chances
                        .iter()
                        .map(|((_, ak), l)| (fold(l.group, *ak), l.clone()))
                        .collect(),
                ));
            } else {
                let chances: Vec<Leaf> = w.chances.values().cloned().collect();
                let groups: Vec<u64> = w
                    .chances
                    .iter()
                    .map(|((_, ak), l)| fold(l.shape.group, *ak))
                    .collect();
                leaves.extend(exact_front_of(ctx, &chances, &groups));
            }
            let won = w
                .won
                .iter()
                .max_by_key(|l| (l.shape.pots.len(), l.shape.hp))
                .cloned();
            (leaves, won, false)
        }
    };
    (leaves, won, sure, report)
}

/// Front sizes of one turn, the Wave 1 front against the Wave 2 one, on the
/// walk the search does (`turn_space --front-compare`). Nothing it computes
/// feeds a decision.
#[derive(Clone, Debug, Default)]
pub struct FrontCompare {
    pub retried: bool,
    pub nodes: usize,
    /// `walk` 호출(병합 포함)과 엔진 `apply` 호출(S-11이 줄이는 간선).
    pub visits: usize,
    pub applies: usize,
    /// S-11이 이 결정에서 켜졌다.
    pub partial_order: bool,
    /// 루트에서 S-11을 막는 `TurnContext` 비트(`S11_BLOCKERS`와의 교집합).
    pub por_blockers: u64,
    /// 루트의 S-11 문맥(방어끼리, 방어 대 공격).
    pub por_block: bool,
    pub por_attack: bool,
    /// 이 결정의 전개에서 실제로 켜진 교환 종류(루트 가드 + 루트 실측 확인).
    pub por_on_block: bool,
    pub por_on_attack: bool,
    /// 루트 S-11 문맥이 꺼진 이유(진단).
    pub por_why: String,
    /// 예전 단일 차단 마스크(`S11_LEGACY_BLOCKERS`)와의 교집합(비교용).
    pub por_legacy_blockers: u64,
    /// S-11 전수 감사(`STS2_SEG_S11_AUDIT=1`): S-11을 끈 전개와 국면·잎·앞면이
    /// 같은가(`None`: 감사 안 함), 감사 전개의 `apply` 수.
    pub por_audit_ok: Option<bool>,
    /// 대표 상태의 앞면 모양(그룹·성분·포션)까지 같은가(엄격; 같은 국면의 대표가
    /// 펼친 순서에 따라 달라지면 거짓일 수 있다).
    pub por_audit_strict: Option<bool>,
    /// 중간 노드 `(국면, 포션 단계)` 집합까지 같은가(참고).
    pub por_audit_seen: Option<bool>,
    pub por_audit_applies: usize,
    /// S-9: 종료 앞면 크기(전·후), 버린 잎, 지연(ms), 오라클 위반 수(감사 시).
    pub s9_in: usize,
    pub s9_out: usize,
    pub s9_ms: f64,
    pub s9_oracle_checked: usize,
    pub s9_oracle_fail: usize,
    pub capped: bool,
    pub ends: usize,
    pub chances: usize,
    pub won: usize,
    /// End leaves whose projection held (S-3).
    pub projected: usize,
    pub legacy_end: usize,
    pub legacy_chance: usize,
    pub legacy_front: usize,
    pub exact_end: usize,
    pub exact_chance: usize,
    pub exact_front: usize,
    /// [`FrontMode::Hybrid`]: the exact end front plus the legacy chance one.
    pub hybrid_front: usize,
    pub sure_win: bool,
    pub walk_ms: f64,
    pub legacy_ms: f64,
    pub exact_ms: f64,
}

fn env_on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v == "1" || v == "on")
}

/// S-11 전수 감사: 같은 루트를 S-11 없이 펼쳐 국면·종료 잎·확률 잎·승리 잎 수와
/// Wave 2 앞면(성분·포션·그룹)이 모두 같은지 본다.
fn por_audit(belief: &CombatState, ctx: &FrontCtx, node_cap: usize, red: &Walk, out: &mut FrontCompare) {
    let mut off = ctx.clone();
    off.partial_order = false;
    off.s9 = false;
    let (full, _) = Walk::run(belief, off.clone(), node_cap, true);
    out.por_audit_applies = full.applies;
    let mut on = ctx.clone();
    on.s9 = false;
    let shapes = |w: &Walk, c: &FrontCtx| {
        let (leaves, won, _) = prune(c, FrontMode::Exact, w);
        let mut v: Vec<_> = leaves
            .iter()
            .chain(won.as_ref())
            .map(|l| (l.kind as u8, l.shape.group, l.shape.feats.clone(), l.shape.pots.clone()))
            .collect();
        v.sort();
        v
    };
    // 앞면에 남은 잎을 국면 키(종료: 국면, 확률: (국면, 행동))로: 같은 국면에 합쳐진
    // 대표 상태는 펼친 순서에 따라 다를 수 있어(버린 더미 순서 등) 국면 단위로 비교한다.
    let kept_keys = |w: &Walk, c: &FrontCtx| {
        let (leaves, won, _) = prune(c, FrontMode::Exact, w);
        let mut v: Vec<(u8, u64, u64)> = leaves
            .iter()
            .filter_map(|l| match l.kind {
                LeafKind::End => w.ends.iter().find(|(_, x)| x.line == l.line).map(|(k, _)| (0, *k, 0)),
                _ => w.chances.iter().find(|(_, x)| x.line == l.line).map(|(k, _)| (1, k.0, k.1)),
            })
            .collect();
        v.sort_unstable();
        (v, leaves.len(), won.is_some())
    };
    // 중간 노드 키 `(국면, 포션 단계)`는 비교하지 않는다: `Phase::generator_before`가
    // 직전 카드에 따라 정해져(경로 의존) 같은 국면이 다른 단계로 기록될 수 있다.
    // 잎(종료·확률·승리)과 앞면에 남는 국면이 같으면 탐색이 보는 것은 같다.
    out.por_audit_seen = Some(
        full.seen.keys().collect::<std::collections::BTreeSet<_>>()
            == red.seen.keys().collect::<std::collections::BTreeSet<_>>(),
    );
    let reach = full.capped == red.capped
        && (full.capped
            || (full.ends.keys().eq(red.ends.keys())
                && full.chances.keys().eq(red.chances.keys())
                && full.won.len() == red.won.len()));
    let same = reach && (full.capped || kept_keys(&full, &off) == kept_keys(red, &on));
    out.por_audit_ok = Some(same);
    out.por_audit_strict = Some(reach && (full.capped || shapes(&full, &off) == shapes(red, &on)));
    if !same && env_on("STS2_SEG_S11_AUDIT_LOG") {
        let name = |st: &CombatState, u: sts2_core::CardUid| {
            sts2_core::card_by_uid(&st.cards, u).map_or("?".to_string(), |c| format!("{:?}{}", c.card_id, if c.upgraded { "+" } else { "" }))
        };
        let line = |l: &Leaf| {
            let mut st = belief.clone();
            let mut v = Vec::new();
            for m in &l.line {
                if let Action::PlayCard { hand_index, target } = m.action {
                    v.push(format!("{}>{:?}", st.player.hand.get(usize::from(hand_index)).map_or("?".into(), |&u| name(&st, u)), target));
                } else {
                    v.push(format!("{:?}", m.action));
                }
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sts2_core::apply(&mut st, m.action.clone())));
            }
            v.join(" ")
        };
        let relics: Vec<_> = belief.relics.iter().map(|r| format!("{:?}={}", r.kind, r.counter)).collect();
        let pp: Vec<_> = belief.player_power_uids().into_iter().filter_map(|u| belief.powers.get_by_id(u.0)).map(|p| format!("{:?}={}", p.kind, p.amount)).collect();
        let hand: Vec<_> = belief.player.hand.iter().map(|&u| name(belief, u)).collect();
        eprintln!("S-11 AUDIT FAIL relics {relics:?} ppow {pp:?} hand {hand:?} energy {} por {:?}", belief.player.energy, red.por);
        eprintln!("  seen {} vs {}, ends {} vs {}, chances {} vs {}, won {} vs {}", full.seen.len(), red.seen.len(), full.ends.len(), red.ends.len(), full.chances.len(), red.chances.len(), full.won.len(), red.won.len());
        for (k, l) in &full.ends {
            if !red.ends.contains_key(k) {
                eprintln!("  end missing: {}", line(l));
            }
        }
        for (k, l) in &full.chances {
            if !red.chances.contains_key(k) {
                eprintln!("  chance missing: {}", line(l));
            }
        }
        for (k, l) in &red.chances {
            if !full.chances.contains_key(k) {
                eprintln!("  chance extra: {}", line(l));
            }
        }
        let (fe, re) = (shapes(&full, &off), shapes(red, &on));
        eprintln!("  exact front {} vs {}", fe.len(), re.len());
        let sf = full.seen.keys().filter(|k| !red.seen.contains_key(k)).count();
        let sr = red.seen.keys().filter(|k| !full.seen.contains_key(k)).count();
        eprintln!("  seen only full {sf}, only red {sr}; ends eq {}, chances eq {}, kept eq {}",
            full.ends.keys().eq(red.ends.keys()), full.chances.keys().eq(red.chances.keys()),
            kept_keys(&full, &off) == kept_keys(red, &on));
        let (kf, kr) = (kept_keys(&full, &off).0, kept_keys(red, &on).0);
        let mut n = 0;
        for k in kf.iter().filter(|k| !kr.contains(k)).take(3) {
            n += 1;
            if k.0 == 0 {
                let (l, r) = (&full.ends[&k.1], &red.ends[&k.1]);
                eprintln!("  kept only in full: {} | red rep {}", line(l), line(r));
                eprintln!("    full-vs-red rep: {}", front::explain(&off, &l.state, l.shape.basis, &r.state, r.shape.basis).chars().take(600).collect::<String>());
            } else {
                eprintln!("  kept only in full (chance) {k:?}");
            }
        }
        for k in kr.iter().filter(|k| !kf.contains(k)).take(3) {
            n += 1;
            if k.0 == 0 {
                let (l, r) = (&full.ends[&k.1], &red.ends[&k.1]);
                eprintln!("  kept only in red: {} | full rep {}", line(r), line(l));
                eprintln!("    full-vs-red rep: {}", front::explain(&off, &l.state, l.shape.basis, &r.state, r.shape.basis).chars().take(600).collect::<String>());
            } else {
                eprintln!("  kept only in red (chance) {k:?}");
            }
        }
        let _ = n;
        let mut diffs = 0;
        for (k, l) in &full.ends {
            if let Some(r) = red.ends.get(k) {
                if *l.state != *r.state && diffs < 2 {
                    diffs += 1;
                    eprintln!("  end state differs: full {} | red {}", line(l), line(r));
                    eprintln!("    {}", crate::replay::difference(&l.state, &r.state).chars().take(800).collect::<String>());
                }
            }
        }
        let mut shown = 0;
        for (k, l) in &full.ends {
            if let Some(r) = red.ends.get(k) {
                if (l.shape.group, &l.shape.feats, &l.shape.pots) != (r.shape.group, &r.shape.feats, &r.shape.pots) && shown < 3 {
                    shown += 1;
                    eprintln!("  end shape differs: full {} | red {}", line(l), line(r));
                    eprintln!("    {}", front::explain(&off, &l.state, Basis::Projected, &r.state, Basis::Projected).chars().take(1500).collect::<String>());
                }
            }
        }
    }
}

/// 잎의 수순을 `dominance`의 수로(턴 종료 제외). 옮길 수 없는 수가 있으면 `None`.
fn line_taken(root: &CombatState, line: &[Move]) -> Option<Vec<crate::replay::Taken>> {
    use crate::replay::Taken;
    let mut st = root.clone();
    let mut out = Vec::new();
    for m in line {
        match &m.action {
            Action::EndTurn => break,
            Action::PlayCard { hand_index, target } => out.push(Taken::Play {
                uid: *st.player.hand.get(usize::from(*hand_index))?,
                target: *target,
            }),
            Action::DrinkPotion { potion_slot, target } => {
                let j = usize::from(*potion_slot);
                let belt = if st.player.potion_slot_indices.len() == st.player.potions.len() {
                    *st.player.potion_slot_indices.get(j)?
                } else {
                    *potion_slot
                };
                out.push(Taken::Potion { belt, target: *target });
            }
            Action::ResolveChoice { selection } => {
                let pc = st.pending_choice.as_ref()?;
                out.push(match selection.as_slice() {
                    [] => Taken::Pick(None),
                    [i] => match pc.options.get(usize::from(*i))?.card_uid {
                        Some(u) => Taken::Pick(Some(u)),
                        None => Taken::PickAt(*i),
                    },
                    _ => return None,
                });
            }
            _ => return None,
        }
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sts2_core::apply(&mut st, m.action.clone()))).ok()?;
    }
    Some(out)
}

/// S-9 오라클(카탈로그 4.4절): 버린 잎마다 그 지배자가 `dominance::dominates`
/// (시드 포화까지 적 턴을 돌리는 판정)로 지배하거나 같은가. (확인 수, 위반 수).
/// 판정 불가(`NotProven`)는 위반으로 센다(보수적).
fn s9_oracle(root: &CombatState, pairs: &[(Leaf, Leaf)], sample: usize) -> (usize, usize) {
    use crate::dominance::{BContinuation, Continuation, Opts};
    let ctx = crate::dominance::Ctx { start: root, model: None };
    let opts = Opts {
        a_continuation: Continuation::Moves(Vec::new()),
        b_continuation: BContinuation::Moves(Vec::new()),
        ..Opts::default()
    };
    let step = (pairs.len() / sample.max(1)).max(1);
    let (mut checked, mut fail) = (0, 0);
    for (d, k) in pairs.iter().step_by(step).take(sample) {
        let (Some(a), Some(b)) = (line_taken(root, &d.line), line_taken(root, &k.line)) else {
            continue;
        };
        checked += 1;
        let c = crate::dominance::dominates(&ctx, &a, &b, &opts);
        if !(c.verdict.is_dominant() || c.verdict.is_equal()) {
            fail += 1;
            if env_on("STS2_SEG_S9_AUDIT_LOG") {
                eprintln!("S-9 oracle: {:?} over {:?}: {:?}", k.line.iter().map(|m| &m.action).collect::<Vec<_>>(), d.line.iter().map(|m| &m.action).collect::<Vec<_>>(), c.verdict);
            }
        }
    }
    (checked, fail)
}

/// [`FrontCompare`] for the decision at `belief` (the root the search walks).
#[must_use]
pub fn front_compare(belief: &CombatState, node_cap: usize) -> FrontCompare {
    let t0 = std::time::Instant::now();
    let ctx = FrontCtx::at_root(belief);
    let (w, nodes) = Walk::run(belief, ctx.clone(), node_cap, true);
    let mut out = FrontCompare {
        nodes,
        visits: w.visits,
        applies: w.applies,
        partial_order: w.por.any(),
        por_blockers: TurnContext::at_root(belief).flags & crate::turn_context::S11_BLOCKERS,
        por_block: por_ctx(belief).block,
        por_attack: por_ctx(belief).attack,
        por_on_block: w.por.block,
        por_on_attack: w.por.attack,
        por_why: crate::turn_context::por_ctx_why(belief).1,
        por_legacy_blockers: TurnContext::at_root(belief).flags & crate::turn_context::S11_LEGACY_BLOCKERS,
        retried: w.free_cap.is_some(),
        capped: w.capped,
        ends: w.ends.len(),
        chances: w.chances.len(),
        won: w.won.len(),
        projected: w.ends.values().filter(|l| l.shape.basis == Basis::Projected).count(),
        walk_ms: t0.elapsed().as_secs_f64() * 1e3,
        ..FrontCompare::default()
    };
    if w.capped {
        return out;
    }
    let t1 = std::time::Instant::now();
    let (l, won, _) = prune(&ctx, FrontMode::Legacy, &w);
    out.legacy_end = l.iter().filter(|l| l.kind == LeafKind::End).count();
    out.legacy_chance = l.len() - out.legacy_end;
    out.legacy_front = l.len() + usize::from(won.is_some());
    out.legacy_ms = t1.elapsed().as_secs_f64() * 1e3;
    if env_on("STS2_SEG_S11_AUDIT") {
        por_audit(belief, &ctx, node_cap, &w, &mut out);
    }
    let t2 = std::time::Instant::now();
    let (l, won, sure, rep) = prune_s9(&ctx, FrontMode::Exact, &w);
    out.exact_end = l.iter().filter(|l| l.kind == LeafKind::End).count();
    if rep.stats.ran {
        out.s9_in = rep.stats.input;
        out.s9_out = rep.stats.output;
        out.s9_ms = rep.stats.ms;
    } else {
        out.s9_in = out.exact_end;
        out.s9_out = out.exact_end;
    }
    out.exact_chance = l.len() - out.exact_end;
    out.exact_front = l.len() + usize::from(won.is_some());
    out.sure_win = sure;
    out.exact_ms = t2.elapsed().as_secs_f64() * 1e3;
    if env_on("STS2_SEG_S9_AUDIT") && !rep.pairs.is_empty() {
        let (checked, fail) = s9_oracle(belief, &rep.pairs, 16);
        out.s9_oracle_checked = checked;
        out.s9_oracle_fail = fail;
    }
    out.hybrid_front = if sure {
        out.exact_front
    } else {
        out.exact_end + out.legacy_chance + usize::from(won.is_some())
    };
    out
}

fn argmax(p: &[f64]) -> usize {
    let mut b = 0;
    for (i, &x) in p.iter().enumerate() {
        if x > p[b] {
            b = i;
        }
    }
    b
}

/// The engine move at `s` that is the host's candidate `ra`.
fn engine_move(s: &CombatState, ra: &RunAction) -> Option<Action> {
    sts2_core::legal_actions(s)
        .into_iter()
        .find(|a| run_action(a).as_ref() == Some(ra))
}

/// The greedy line from the root: the model's argmax at each decision,
/// until the turn ends, a roll, or the fight ends.
fn greedy_line(
    host: &Host,
    rm: &RunManager,
    belief: &CombatState,
    root_probs: &[f64],
    eval: &impl Eval,
    ctx: &FrontCtx,
) -> Result<Leaf, String> {
    let out = (|| {
        let mut h = host.clone();
        let mut r = rm.clone();
        let mut s = belief.clone();
        let mut probs = root_probs.to_vec();
        let mut line = Vec::new();
        for _ in 0..40 {
            let idx = argmax(&probs);
            let ra = h.actions().get(idx).cloned().ok_or("greedy: no candidate")?;
            let a = engine_move(&s, &ra).ok_or("greedy: candidate not an engine move")?;
            let m = move_at(&s, &a);
            if a == Action::EndTurn {
                line.push(m);
                return Ok(Leaf {
                    line,
                    kind: LeafKind::End,
                    group: group_key(&s),
                    feats: features(&s),
                    state: std::sync::Arc::new(s.clone()),
                    auto: false,
                    shape: front::shape(ctx, &s, Basis::Projected),
                });
            }
            let fp = sts2_mcts::values::rng_fingerprint(&s);
            let before = s.clone();
            let res = sts2_core::apply(&mut s, a.clone());
            line.push(m);
            let chance = chance_edge(&before, &s, fp);
            if !chance && res == StepResult::CombatWon {
                return Ok(Leaf {
                    line,
                    kind: LeafKind::Won,
                    group: group_key(&s),
                    feats: features(&s),
                    state: std::sync::Arc::new(s.clone()),
                    auto: false,
                    shape: front::shape(ctx, &s, Basis::Won),
                });
            }
            if chance || s.is_over {
                return Ok(Leaf {
                    line,
                    kind: LeafKind::Chance,
                    group: group_key(&before),
                    feats: features(&before),
                    shape: front::shape(ctx, &before, Basis::Chance),
                    state: std::sync::Arc::new(before),
                    auto: false,
                });
            }
            if s.phase != CombatPhase::PlayerPlayPhase && s.pending_choice.is_none() {
                return Ok(Leaf {
                    line,
                    kind: LeafKind::End,
                    group: group_key(&s),
                    feats: features(&s),
                    state: std::sync::Arc::new(s.clone()),
                    auto: true,
                    shape: front::shape(ctx, &s, Basis::EndRaw),
                });
            }
            h.step(&mut r, idx)?;
            let f = h.observe(&mut r, true)?;
            probs = if f.choices.len() > 1 {
                eval.eval(&[&f.frame])?.remove(0).0
            } else {
                vec![1.0]
            };
        }
        Err("greedy: line too long".into())
    })();
    out
}

/// The host candidate for move `m` at the host's current decision: by the
/// picked card for a selection-screen pick (another world may order the
/// options differently), by the action otherwise.
pub fn host_move(h: &Host, r: &RunManager, m: &Move) -> Option<usize> {
    if let (Some(fp), Some(pc), Action::ResolveChoice { .. }) = (m.card, r.combat.as_ref().and_then(|c| c.pending_choice.as_ref()), &m.action) {
        let c = r.combat.as_ref()?;
        let opt = (0..pc.options.len()).find(|&i| !pc.picked.contains(&(i as u8)) && card_fp(c, pc.options[i].card_uid) == Some(fp))?;
        let a = Action::ResolveChoice {
            selection: smallvec::smallvec![opt as u8],
        };
        return host_index(h, &a);
    }
    host_index(h, &m.action)
}

/// `line` played in world `seed` (None: the real hidden future): the frame
/// of the next decision with two or more candidates (None when the run is
/// over) and the path rewards on the way.
fn play_line(
    host: &Host,
    rm: &RunManager,
    line: &[Move],
    seed: Option<u32>,
    root: &Frame,
    ctx: &FightCtx,
) -> Result<(Option<Frame>, f64), String> {
    let out = (|| {
        let mut h = host.clone();
        let mut r = rm.clone();
        if let Some(s) = seed {
            crate::ad_world::reseed(&mut r, s);
        }
        let rw = Rewards::default();
        let mut acc = PathAcc::new(root);
        let mut f = None;
        for m in line {
            let i = host_move(&h, &r, m).ok_or("line: move not a host candidate")?;
            h.step(&mut r, i)?;
            let o = h.observe(&mut r, true)?;
            acc.add(&rw, ctx, &o.frame.header);
            f = Some(o);
        }
        for _ in 0..200 {
            let Some(o) = f.as_ref() else { break };
            let hd = o.frame.header;
            if hd[hdr::DONE] != 0 || hd[hdr::STUCK] != 0 || hd[hdr::NUM_ACTIONS] == 0 {
                return Ok((None, acc.acc));
            }
            if o.choices.len() > 1 {
                break;
            }
            h.step(&mut r, 0)?;
            let o = h.observe(&mut r, true)?;
            acc.add(&rw, ctx, &o.frame.header);
            f = Some(o);
        }
        Ok((f.map(|o| o.frame), acc.acc))
    })();
    out
}

/// The values of `leaves` in world `seed`, valued in one batch.
fn value_leaves(
    host: &Host,
    rm: &RunManager,
    leaves: &[&Leaf],
    seed: u32,
    root: &Frame,
    ctx: &FightCtx,
    eval: &impl Eval,
    evals: &mut usize,
) -> Result<Vec<f64>, String> {
    let mut frames = Vec::new();
    let mut acc = Vec::new();
    for l in leaves {
        let (f, a) = play_line(host, rm, &l.line, Some(seed), root, ctx)?;
        acc.push(a);
        frames.push(f);
    }
    let live: Vec<&Frame> = frames.iter().flatten().collect();
    let got = if live.is_empty() { Vec::new() } else { eval.eval(&live)? };
    if got.len() != live.len() {
        return Err("AD leaf batch size mismatch".into());
    }
    *evals += live.len();
    let mut it = got.into_iter();
    Ok(frames
        .iter()
        .zip(acc)
        .map(|(f, a)| match f {
            Some(_) => a + it.next().map_or(0.0, |x| x.1),
            None => a,
        })
        .collect())
}

/// Search the host's current fight decision (`root` its frame, `probs` the
/// model's policy there) in worlds from `dec_seed`.
///
/// # Errors
///
/// The model failed, or a line the walk found could not be played on the
/// host (S1 found none).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn search(
    host: &Host,
    rm: &RunManager,
    root: &Frame,
    probs: &[f64],
    eval: &impl Eval,
    dec_seed: u32,
    ctx: FightCtx,
    cfg: &SegCfg,
) -> Result<SegOut, String> {
    let t0 = std::time::Instant::now();
    let greedy = argmax(probs);
    let mut out = SegOut {
        best: greedy,
        greedy,
        ..SegOut::default()
    };
    let Some(c) = rm.combat.as_ref() else {
        return Ok(out);
    };
    let mut belief = c.clone();
    sts2_core::blindfold::belief_root(&mut belief, u64::from(dec_seed));
    let fctx = FrontCtx::at_root(&belief);
    let (w, nodes) = Walk::run(&belief, fctx.clone(), cfg.node_cap, cfg.front.needs_shapes());
    out.nodes = nodes;
    out.leaves = w.ends.len() + w.chances.len() + w.won.len();
    if w.capped {
        out.capped = true;
        out.ms = t0.elapsed().as_secs_f64() * 1e3;
        return Ok(out);
    }
    let first_index = |l: &Leaf| host_index(host, &l.line[0].action);
    // Lines that win the fight now: valued like the rest (a win that spends
    // a potion can be worse than winning next turn); one stands for them.
    let (mut leaves, won, sure) = prune(&fctx, cfg.front, &w);
    out.won_line = won.is_some();
    out.sure_win = sure;
    out.front = leaves.len() + usize::from(won.is_some());
    // The greedy line first (always valued and refined).
    let g = greedy_line(host, rm, &belief, probs, eval, &fctx)?;
    // S-7: a potion-free win is taken over a greedy line that does not win.
    if let Some(i) = won.as_ref().filter(|_| sure && g.kind != LeafKind::Won).and_then(first_index) {
        out.best = i;
        out.line = won.as_ref().map(|l| l.line.clone()).unwrap_or_default();
        out.changed = i != greedy;
        out.screened = 1;
        out.ms = t0.elapsed().as_secs_f64() * 1e3;
        return Ok(out);
    }
    leaves.retain(|l| l.line != g.line);
    // The rest ranked by the policy's prior on their first move.
    leaves.sort_by(|a, b| {
        let pa = first_index(a).map_or(0.0, |i| probs[i]);
        let pb = first_index(b).map_or(0.0, |i| probs[i]);
        pb.total_cmp(&pa)
    });
    if let Some(cap) = cfg.screen {
        leaves.truncate(cap.saturating_sub(1 + usize::from(won.is_some())));
    }
    if let Some(l) = won.filter(|l| l.line != g.line) {
        leaves.insert(0, l);
    }
    leaves.insert(0, g);
    out.screened = leaves.len();
    out.line = leaves[0].line.clone();
    if leaves.len() == 1 {
        out.ms = t0.elapsed().as_secs_f64() * 1e3;
        return Ok(out);
    }
    // Screen: every leaf once, in one world.
    let refs: Vec<&Leaf> = leaves.iter().collect();
    let mut evals = 0usize;
    let v0 = value_leaves(host, rm, &refs, dec_seed, root, &ctx, eval, &mut evals)?;
    // Refine: the greedy leaf and the best others over the worlds.
    let mut order: Vec<usize> = (1..leaves.len()).collect();
    order.sort_by(|&a, &b| v0[b].total_cmp(&v0[a]));
    order.truncate(cfg.refine.saturating_sub(1));
    order.insert(0, 0);
    let sel: Vec<&Leaf> = order.iter().map(|&i| &leaves[i]).collect();
    let mut vals: Vec<Vec<f64>> = order.iter().map(|&i| vec![v0[i]]).collect();
    for k in 1..cfg.worlds {
        let v = value_leaves(host, rm, &sel, dec_seed.wrapping_add(k), root, &ctx, eval, &mut evals)?;
        for (j, x) in v.into_iter().enumerate() {
            vals[j].push(x);
        }
    }
    out.evals = evals;
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let best = (0..sel.len()).max_by(|&a, &b| mean(&vals[a]).total_cmp(&mean(&vals[b]))).unwrap_or(0);
    if best != 0 {
        let d: Vec<f64> = vals[best].iter().zip(&vals[0]).map(|(a, b)| a - b).collect();
        let m = mean(&d);
        let var = d.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (d.len().max(2) - 1) as f64;
        let se = (var / d.len() as f64).sqrt();
        if m > cfg.z * se && m > 0.0 {
            if let Some(i) = first_index(sel[best]) {
                out.best = i;
                out.line = sel[best].line.clone();
            }
        }
    }
    out.changed = out.best != greedy;
    out.ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok(out)
}

// ── the search on the fight net: thousands of leaves ──

use std::sync::Arc;

use crate::boundary_utility::{self, BoundaryUtility};
use crate::fight_nnue::{Cache, Net, Tok};

/// Budgets of [`search_net`].
#[derive(Clone, Debug)]
pub struct NetCfg {
    /// greedy 외에 AD로 재평가할 상위 후보 수. 0이면 FNN만 사용한다.
    pub ad_top_k: usize,
    pub node_cap: usize,
    /// Leaves valued in the screen (the greedy line's always among them).
    pub screen: usize,
    /// Worlds per leaf in the screen.
    pub screen_worlds: u32,
    /// Leaves re-valued over `worlds` worlds (the screen's worlds among them).
    pub refine: usize,
    pub worlds: u32,
    /// The best leaf replaces the greedy one only when its paired mean gain
    /// is above `z` effective standard errors and above `tau_eff` (end-HP fraction).
    pub z: f64,
    pub margin: f64,
    /// Front-size-adaptive margin coefficient:
    /// `tau_eff = margin + front_margin_k * sqrt(ln(max(screened, 1)))`.
    pub front_margin_k: f64,
    /// Near-tie window around the best prior-adjusted score; if the greedy
    /// leaf is within this window it is kept, otherwise the highest-prior
    /// candidate in the window is chosen.
    pub prior_tie_eps: f64,
    /// Log-prior-ratio penalty coefficient on non-`Won` leaves.
    pub prior_penalty: f64,
    /// Minimum standard-error floor added in quadrature whenever either
    /// compared leaf is not `LeafKind::Won`, guarding deterministic leaves
    /// with `se == 0`.
    pub det_se_floor: f64,
    /// What a potion drunk costs, in end-HP fraction: the potions the line
    /// drinks plus the net's expected potions from the leaf on.
    pub pot_cost: f64,
    /// Pessimism of a net-valued leaf: `u_lcb = u_mean - lcb_beta * u_std`
    /// over the `FNN3` ensemble heads ([`crate::fight_nnue::Net::eval_lcb`]).
    /// `FNN1`/`FNN2` nets have `u_std = 0`, so their leaves are unchanged.
    pub lcb_beta: f32,
    /// End-HP weight in the linear utility (the remaining weight goes to winning).
    pub hp_weight: f32,
    /// Which dominance front prunes the leaves.
    pub front: FrontMode,
    /// G2 combat-boundary utility (`None`: the legacy linear end-HP utility
    /// less `pot_cost` per potion). When set, a net-valued leaf is
    /// `Σ_b p_hp[b]·U[mask][b] − pessimism_pot·E[min(k, m)]·max(0, Σ_b p_hp[b]·dpot[mask][b])`
    /// per `FNN3` head (then the `lcb_beta` LCB), a settled fight is
    /// `U[mask][hp_bin]`, and `pot_cost` is unused: the potions drunk before
    /// the leaf are priced by their cleared `mask` bits only
    /// ([`crate::boundary_utility`]).
    pub boundary: Option<Arc<BoundaryUtility>>,
    /// Pessimism on the net's expected future potions under `boundary`.
    pub pessimism_pot: f32,
}

fn won_value(hp: i32, max_hp: i32, hp_weight: f32) -> f64 {
    crate::fight_nnue::blend_win_hp(1.0, f64::from(hp) / f64::from(max_hp.max(1)), hp_weight)
}

impl Default for NetCfg {
    fn default() -> Self {
        Self {
            ad_top_k: 0,
            node_cap: 50_000,
            screen: 512,
            screen_worlds: 1,
            refine: 32,
            worlds: 8,
            z: 2.0,
            margin: 0.02,
            front_margin_k: 0.0,
            prior_tie_eps: 0.005,
            prior_penalty: 0.003,
            det_se_floor: 0.015,
            pot_cost: 0.1,
            lcb_beta: 1.0,
            hp_weight: 1.0,
            front: FrontMode::default(),
            boundary: None,
            pessimism_pot: 1.0,
        }
    }
}

impl NetCfg {
    /// G1A-full preset: front-size-adaptive margin + prior anchoring + SE floor.
    #[must_use]
    pub fn g1a_full() -> Self {
        Self {
            margin: 0.015,
            front_margin_k: 0.01,
            prior_penalty: 0.003,
            prior_tie_eps: 0.005,
            det_se_floor: 0.015,
            ..Self::default()
        }
    }
}

/// Summary of a refined leaf candidate for [`pick_pessimistic_best`].
#[derive(Clone, Copy, Debug)]
pub struct RefinedCand {
    /// Index of the leaf in `leaves` (`0` is always the greedy leaf).
    pub leaf_idx: usize,
    /// Mean utility across refined worlds.
    pub mean_u: f64,
    /// Policy prior probability of the leaf's first move.
    pub prior: f64,
    /// Leaf outcome kind.
    pub kind: LeafKind,
    /// Number of moves in the leaf's line.
    pub line_len: usize,
}

/// Effective paired standard error for the override gate.
///
/// When both leaves are exact terminal wins (`LeafKind::Won`), `se` is used as
/// is; otherwise `det_se_floor` is added in quadrature so deterministic
/// non-winning leaves (`se == 0`) still require a margin over model error.
#[must_use]
pub fn effective_se(
    se: f64,
    best_kind: LeafKind,
    greedy_kind: LeafKind,
    det_se_floor: f64,
) -> f64 {
    if best_kind == LeafKind::Won && greedy_kind == LeafKind::Won {
        se
    } else {
        se.hypot(det_se_floor)
    }
}

/// Front-size-adaptive minimum gain threshold `tau_eff`.
#[must_use]
pub fn adaptive_margin(margin: f64, front_margin_k: f64, screened: usize) -> f64 {
    margin + front_margin_k * (screened.max(1) as f64).ln().max(0.0).sqrt()
}

/// Prior-anchored selection with near-tie fallback to the greedy leaf (`0`).
///
/// Returns the chosen `leaf_idx` (or `0` when `cands` is empty or the greedy
/// leaf lies within `prior_tie_eps` of the best prior-adjusted score).
#[must_use]
pub fn pick_pessimistic_best(
    cands: &[RefinedCand],
    greedy_prior: f64,
    prior_penalty: f64,
    prior_tie_eps: f64,
) -> usize {
    if cands.is_empty() {
        return 0;
    }
    let p0 = greedy_prior.max(1e-6);
    let score_of = |c: &RefinedCand| -> f64 {
        if c.kind == LeafKind::Won {
            c.mean_u
        } else {
            c.mean_u + prior_penalty * (c.prior.max(1e-6) / p0).ln()
        }
    };
    let s_max = cands
        .iter()
        .map(score_of)
        .fold(f64::NEG_INFINITY, f64::max);
    let thresh = s_max - prior_tie_eps;
    let mut near_ties: Vec<&RefinedCand> = cands
        .iter()
        .filter(|c| score_of(c) >= thresh)
        .collect();
    if near_ties.iter().any(|c| c.leaf_idx == 0) {
        return 0;
    }
    near_ties.sort_by(|a, b| {
        b.prior
            .total_cmp(&a.prior)
            .then_with(|| b.mean_u.total_cmp(&a.mean_u))
            .then_with(|| a.line_len.cmp(&b.line_len))
            .then_with(|| a.leaf_idx.cmp(&b.leaf_idx))
    });
    near_ties.first().map_or(0, |c| c.leaf_idx)
}

/// What [`search_net`] spent.
#[derive(Clone, Debug, Default)]
pub struct NetStats {
    pub valued: usize,
    pub frames: usize,
    pub settles: usize,
    pub replays: usize,
    pub walk_ms: f64,
    pub screen_ms: f64,
    pub refine_ms: f64,
    /// The refined leaves' mean utility and the greedy leaf's.
    pub best_u: f64,
    pub greedy_u: f64,
}

/// Values fight states with the fight net, straight from engine states: a
/// state is put into a scratch copy of the run and observed by a copy of the
/// host (no replay of the line), its fight tokens read by the net through a
/// token cache. Each copy of the host starts from the root's encoder latches.
pub struct LeafEval<'a> {
    pub host: &'a Host,
    pub rm: &'a RunManager,
    scratch: RunManager,
    pub net: &'a Net,
    pub cache: Cache,
    toks: Vec<Tok>,
    acc: Vec<f32>,
    /// Observe leaf frames as after a step (the host notes a step).
    pub stepped: bool,
    pub frames: usize,
    pub settles: usize,
    pub replays: usize,
    /// See [`NetCfg::pot_cost`]; the root's potion count.
    pub pot_cost: f64,
    /// See [`NetCfg::lcb_beta`].
    pub lcb_beta: f32,
    /// End-HP weight in the linear utility (the remaining weight goes to winning).
    pub hp_weight: f32,
    /// See [`NetCfg::boundary`] (`None`: the legacy utility).
    pub boundary: Option<Arc<BoundaryUtility>>,
    /// See [`NetCfg::pessimism_pot`].
    pub pessimism_pot: f32,
    root_pots: usize,
    root_mask: u32,
}

/// The engine steps a state through its forced moves (one legal action).
pub fn advance(st: &mut CombatState) {
    for _ in 0..64 {
        if st.is_over {
            return;
        }
        let la = sts2_core::legal_actions(st);
        if la.len() != 1 {
            return;
        }
        let a = la[0].clone();
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sts2_core::apply(st, a))).is_err() {
            return;
        }
    }
}

/// The utility of a net read: the expected end HP (end-of-fight heals in) as
/// a fraction of max HP, death as 0, less `pot_cost` per potion the net
/// expects to be drunk from here.
#[must_use]
pub fn utility(o: &crate::fight_nnue::Out, pot_cost: f64) -> f64 {
    let pots: f32 = o.pots().iter().enumerate().map(|(k, p)| k as f32 * p).sum();
    f64::from(o.hp_frac()) - pot_cost * f64::from(pots)
}

impl<'a> LeafEval<'a> {
    #[must_use]
    pub fn new(host: &'a Host, rm: &'a RunManager, net: &'a Net) -> Self {
        Self {
            host,
            rm,
            scratch: rm.clone(),
            net,
            cache: Cache::new(1 << 18),
            toks: Vec::new(),
            acc: vec![0.0; net.acc_len()],
            stepped: false,
            frames: 0,
            settles: 0,
            replays: 0,
            pot_cost: 0.0,
            lcb_beta: 1.0,
            hp_weight: 1.0,
            boundary: None,
            pessimism_pot: 1.0,
            root_pots: rm.combat.as_ref().map_or(0, |c| c.player.potions.len()),
            root_mask: rm.combat.as_ref().map_or(0, boundary_utility::pot_mask),
        }
    }

    /// The cost of the potions drunk from the root to `st` (legacy utility
    /// only: under [`Self::boundary`] they are priced by the leaf's mask).
    fn spent(&self, st: &CombatState) -> f64 {
        self.spent_n(st.player.potions.len())
    }

    fn spent_n(&self, pots_now: usize) -> f64 {
        if self.boundary.is_some() {
            return 0.0;
        }
        self.pot_cost * self.root_pots.saturating_sub(pots_now) as f64
    }

    /// The value of a settled fight: legacy, the end HP fraction (death 0);
    /// under [`Self::boundary`], `U[mask][hp_bin]` (the final boss's win is 1).
    fn settled(&self, alive: bool, hp: i32, max_hp: i32, mask: u32) -> f64 {
        match &self.boundary {
            Some(bu) => bu.terminal(if alive { boundary_utility::hp_bin(hp, max_hp) } else { 0 }, mask),
            None if alive => won_value(hp, max_hp, self.hp_weight),
            None => 0.0,
        }
    }

    /// The host's frame at fight state `st` (in the root's run).
    ///
    /// # Errors
    ///
    /// The host fails to observe it.
    pub fn frame_of(&mut self, st: &CombatState) -> Result<HostFrame, String> {
        self.scratch.combat = Some(st.clone());
        let mut h = self.host.clone();
        let f = h.observe(&mut self.scratch, self.stepped);
        self.frames += 1;
        f
    }

    /// The net's read of a frame.
    pub fn read(&mut self, f: &Frame) -> crate::fight_nnue::Out {
        self.net.tokens(f, &mut self.toks);
        self.acc.iter_mut().for_each(|x| *x = 0.0);
        self.net.accumulate(&self.toks, 1.0, &mut self.acc, &mut self.cache);
        self.net.head(&self.acc)
    }

    /// The net's ensemble read of a frame (the body of
    /// [`crate::fight_nnue::Net::eval_lcb`], reusing this evaluator's buffers).
    pub fn read_lcb(&mut self, f: &Frame) -> crate::fight_nnue::LcbOut {
        let mask = self.root_mask;
        self.read_lcb_at(f, mask)
    }

    /// [`Self::read_lcb`] at a leaf whose belt is `mask`: under
    /// [`Self::boundary`] the per-head utility is the boundary leaf value.
    pub fn read_lcb_at(&mut self, f: &Frame, mask: u32) -> crate::fight_nnue::LcbOut {
        self.net.tokens(f, &mut self.toks);
        self.acc.iter_mut().for_each(|x| *x = 0.0);
        self.net.accumulate(&self.toks, 1.0, &mut self.acc, &mut self.cache);
        match &self.boundary {
            Some(bu) => {
                let pess = self.pessimism_pot;
                self.net.head_lcb_by(&self.acc, |raw| bu.leaf_value_raw(raw, mask, pess), f64::from(self.lcb_beta))
            }
            None => self.net.head_lcb_by(&self.acc,
                |raw| crate::fight_nnue::weighted_utility_raw(raw, self.pot_cost, self.hp_weight),
                f64::from(self.lcb_beta)),
        }
    }

    /// The leaf utility the search ranks by: the ensemble's
    /// `u_mean - lcb_beta * u_std` (for `FNN1`/`FNN2`, [`utility`] of the read;
    /// under [`Self::boundary`], at the root's belt).
    pub fn leaf_u(&mut self, f: &Frame) -> f64 {
        self.read_lcb(f).lcb
    }

    /// [`Self::leaf_u`] at a leaf whose belt is `mask`.
    pub fn leaf_u_at(&mut self, f: &Frame, mask: u32) -> f64 {
        self.read_lcb_at(f, mask).lcb
    }

    /// The settled end HP fraction of a fight that is over at `st` (death 0).
    fn settle(&mut self, st: &CombatState) -> f64 {
        self.settles += 1;
        let spent = self.spent(st);
        let mask = boundary_utility::pot_mask(st);
        if !st.player_won || st.player.current_hp <= 0 {
            return self.settled(false, 0, 1, mask) - spent;
        }
        let mut r = self.rm.clone();
        r.combat = Some(st.clone());
        let mut h = self.host.clone();
        for _ in 0..12 {
            if r.phase() != RunPhase::Combat {
                break;
            }
            let Ok(f) = h.observe(&mut r, true) else { break };
            if f.choices.is_empty() || h.step(&mut r, 0).is_err() {
                break;
            }
        }
        let rs = &r.run_state;
        self.settled(rs.current_hp > 0, rs.current_hp, rs.max_hp, mask) - spent
    }

    /// The utility at fight state `st` (a decision, or over).
    fn at(&mut self, st: &CombatState) -> Result<f64, String> {
        if st.is_over {
            return Ok(self.settle(st));
        }
        let f = self.frame_of(st)?;
        if self.scratch.phase() != RunPhase::Combat {
            return Ok(self.settle(st));
        }
        let u = self.leaf_u_at(&f.frame, boundary_utility::pot_mask(st));
        Ok(u - self.spent(st))
    }

    /// The utility of `leaf` in world `seed`.
    ///
    /// # Errors
    ///
    /// The host fails on a leaf frame or on a replayed line.
    pub fn value(&mut self, leaf: &Leaf, seed: u64) -> Result<f64, String> {
        match leaf.kind {
            LeafKind::Won => {
                let s = (*leaf.state).clone();
                Ok(self.settle(&s))
            }
            LeafKind::End if leaf.auto => self.replay(&leaf.line, seed),
            LeafKind::End | LeafKind::Chance => {
                let mut st = (*leaf.state).clone();
                sts2_core::blindfold::belief_root(&mut st, seed);
                let a = leaf.line.last().map_or(Action::EndTurn, |m| m.action.clone());
                let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sts2_core::apply(&mut st, a))).is_ok();
                if !ok {
                    return self.replay(&leaf.line, seed);
                }
                advance(&mut st);
                self.at(&st)
            }
        }
    }

    /// `line` played on copies of the host and run in world `seed`, then on
    /// through forced moves: the utility there (the exact path, for leaves the
    /// direct one does not cover).
    ///
    /// # Errors
    ///
    /// A move is not a host candidate, or the host refuses it.
    pub fn replay(&mut self, line: &[Move], seed: u64) -> Result<f64, String> {
        self.replays += 1;
        let out = (|| {
            let (mut h, mut r, fr, _) = replay_endpoint(self.host, self.rm, line, seed as u32)?;
            let live = r.phase() == RunPhase::Combat && r.combat.as_ref().is_some_and(|c| !c.is_over);
            let pots_now = r.combat.as_ref().map_or(0, |c| c.player.potions.len());
            let mask = r.combat.as_ref().map_or(0, boundary_utility::pot_mask);
            let spent = self.spent_n(pots_now);
            if live {
                return Ok(self.leaf_u_at(&fr.frame, mask) - spent);
            }
            // Over: settle on the host.
            for _ in 0..12 {
                if r.phase() != RunPhase::Combat {
                    break;
                }
                let Ok(o) = h.observe(&mut r, true) else { break };
                if o.choices.is_empty() || h.step(&mut r, 0).is_err() {
                    break;
                }
            }
            let rs = &r.run_state;
            let alive = !(rs.current_hp <= 0 || (rs.is_over && !rs.player_won));
            Ok(self.settled(alive, rs.current_hp, rs.max_hp, mask) - spent)
        })();
        out
    }
}

use sts2_core::run_manager::Phase as RunPhase;

/// Replay a segment through forced moves to the exact host frame used by
/// LeafEval::replay, on copies of the host and run (with their own encoder latches).
pub fn replay_endpoint(host: &Host, rm: &RunManager, line: &[Move], seed: u32)
    -> Result<(Host, RunManager, HostFrame, u32), String> {
    let mut h = host.clone();
    let mut r = rm.clone();
    crate::ad_world::reseed(&mut r, seed);
    let mut f = None;
    let mut pots = 0;
    for m in line {
        let i = host_move(&h, &r, m).ok_or("line: move not a host candidate")?;
        pots += u32::from(matches!(h.actions()[i], RunAction::DrinkPotion { .. }));
        h.step(&mut r, i)?;
        f = Some(h.observe(&mut r, true)?);
    }
    for _ in 0..64 {
        let Some(o) = f.as_ref() else { break };
        let live = r.phase() == RunPhase::Combat && r.combat.as_ref().is_some_and(|c| !c.is_over);
        if !live || o.choices.len() > 1 || o.choices.is_empty() {
            break;
        }
        pots += u32::from(matches!(h.actions()[0], RunAction::DrinkPotion { .. }));
        h.step(&mut r, 0)?;
        f = Some(h.observe(&mut r, true)?);
    }
    Ok((h, r, f.ok_or("line: empty")?, pots))
}

/// Expand the same screened Pareto front as search_net, with greedy at index zero.
/// A capped walk yields no candidates.
pub fn segment_front(host: &Host, rm: &RunManager, probs: &[f64], eval: &impl Eval,
    dec_seed: u32, cfg: &NetCfg) -> Result<(SegOut, Vec<Leaf>), String> {
    let t0 = std::time::Instant::now();
    let greedy = argmax(probs);
    let mut out = SegOut {
        best: greedy,
        greedy,
        ..SegOut::default()
    };
    let Some(c) = rm.combat.as_ref() else {
        return Ok((out, Vec::new()));
    };
    let mut belief = c.clone();
    sts2_core::blindfold::belief_root(&mut belief, u64::from(dec_seed));
    let ctx = FrontCtx::at_root(&belief);
    let (w, nodes) = Walk::run(&belief, ctx.clone(), cfg.node_cap, cfg.front.needs_shapes());
    out.nodes = nodes;
    out.leaves = w.ends.len() + w.chances.len() + w.won.len();
    if w.capped {
        out.capped = true;
        out.ms = t0.elapsed().as_secs_f64() * 1e3;
        return Ok((out, Vec::new()));
    }
    let first_index = |l: &Leaf| host_index(host, &l.line[0].action);
    let (mut leaves, won, sure) = prune(&ctx, cfg.front, &w);
    out.won_line = won.is_some();
    out.sure_win = sure;
    out.front = leaves.len() + usize::from(won.is_some());
    let g = greedy_line(host, rm, &belief, probs, eval, &ctx)?;
    // S-7: a potion-free win replaces a greedy line that does not win; it is
    // then the only leaf (index 0 is the won line, not the greedy one).
    if let Some(i) = won.as_ref().filter(|_| sure && g.kind != LeafKind::Won).and_then(first_index) {
        let l = won.expect("won leaf");
        out.best = i;
        out.line = l.line.clone();
        out.changed = i != greedy;
        out.screened = 1;
        out.ms = t0.elapsed().as_secs_f64() * 1e3;
        return Ok((out, vec![l]));
    }
    leaves.retain(|l| l.line != g.line);
    leaves.sort_by(|a, b| {
        let pa = first_index(a).map_or(0.0, |i| probs[i]);
        let pb = first_index(b).map_or(0.0, |i| probs[i]);
        pb.total_cmp(&pa)
    });
    leaves.truncate(cfg.screen.saturating_sub(1 + usize::from(won.is_some())));
    if let Some(l) = won.filter(|l| l.line != g.line) {
        leaves.insert(0, l);
    }
    leaves.insert(0, g);
    out.screened = leaves.len();
    out.line = leaves[0].line.clone();
    Ok((out, leaves))
}

fn shortlist(vals: &[Vec<f64>], cfg: &NetCfg) -> Vec<usize> {
    let mean = |i: usize| vals[i].iter().sum::<f64>() / vals[i].len() as f64;
    let mut order: Vec<_> = (1..vals.len()).collect();
    order.sort_by(|&a, &b| mean(b).total_cmp(&mean(a)));
    order.truncate(if cfg.ad_top_k == 0 { cfg.refine.saturating_sub(1) } else { cfg.ad_top_k });
    order.insert(0, 0);
    order
}

/// [`search`] with the fight net valuing the leaves: every leaf of the front
/// (up to `cfg.screen`) in `cfg.screen_worlds` worlds, the best
/// `cfg.refine` over `cfg.worlds` worlds (the same worlds for every leaf).
/// 양수인 `ad_top_k`는 greedy와 상위 K개 잎을 AD로 다시 평가한다.
///
/// # Errors
///
/// The model failed, or the host failed on a leaf.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn search_net(
    host: &Host,
    rm: &RunManager,
    probs: &[f64],
    eval: &impl Eval,
    net: &Net,
    dec_seed: u32,
    cfg: &NetCfg,
) -> Result<(SegOut, NetStats), String> {
    let t0 = std::time::Instant::now();
    let (mut out, leaves) = segment_front(host, rm, probs, eval, dec_seed, cfg)?;
    let mut st = NetStats::default();
    if leaves.is_empty() { return Ok((out, st)); }
    let first_index = |l: &Leaf| host_index(host, &l.line[0].action);
    st.walk_ms = t0.elapsed().as_secs_f64() * 1e3;
    if leaves.len() == 1 {
        out.ms = st.walk_ms;
        return Ok((out, st));
    }
    let mut ev = LeafEval::new(host, rm, net);
    ev.pot_cost = cfg.pot_cost;
    ev.lcb_beta = cfg.lcb_beta;
    ev.hp_weight = cfg.hp_weight;
    ev.boundary = cfg.boundary.clone();
    ev.pessimism_pot = cfg.pessimism_pot;
    let seed_of = |k: u32| splitmix(u64::from(dec_seed) ^ u64::from(k).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    // Screen.
    let t1 = std::time::Instant::now();
    let nsw = cfg.screen_worlds.max(1);
    let mut vals: Vec<Vec<f64>> = Vec::with_capacity(leaves.len());
    // A won leaf's settled HP is the same in every world: valued once.
    let mut won_u: Vec<Option<f64>> = vec![None; leaves.len()];
    let mut value = |ev: &mut LeafEval<'_>, i: usize, l: &Leaf, k: u32| -> Result<f64, String> {
        if l.kind == LeafKind::Won {
            if let Some(u) = won_u[i] {
                return Ok(u);
            }
            let u = ev.value(l, seed_of(k))?;
            won_u[i] = Some(u);
            return Ok(u);
        }
        ev.value(l, seed_of(k))
    };
    for (i, l) in leaves.iter().enumerate() {
        let mut v = Vec::with_capacity(cfg.worlds as usize);
        for k in 0..nsw {
            v.push(value(&mut ev, i, l, k)?);
        }
        vals.push(v);
    }
    st.screen_ms = t1.elapsed().as_secs_f64() * 1e3;
    // Refine: the greedy leaf and the best others.
    let t2 = std::time::Instant::now();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let order = shortlist(&vals, cfg);
    if cfg.ad_top_k > 0 {
        let root = ev.frame_of(rm.combat.as_ref().expect("front requires combat"))?.frame;
        let ctx = FightCtx {
            boss3_first: rm.combat.as_ref().is_some_and(|c| c.is_boss)
                && rm.run_state.act_index == 3 && rm.run_state.awaiting_second_boss(),
            floor0: root.header[hdr::FLOOR],
        };
        let selected: Vec<_> = order.iter().map(|&i| &leaves[i]).collect();
        let mut ad_evals = 0;
        for &i in &order {
            vals[i].clear();
        }
        for k in 0..cfg.worlds.max(1) {
            let scores = value_leaves(host, rm, &selected, seed_of(k) as u32, &root, &ctx, eval, &mut ad_evals)?;
            for (&i, score) in order.iter().zip(scores) {
                vals[i].push(score);
            }
        }
        st.replays += order.len() * cfg.worlds.max(1) as usize;
        st.frames += ad_evals;
        st.valued += order.len() * nsw as usize;
    } else {
        for &i in &order {
            for k in nsw..cfg.worlds.max(nsw) {
                vals[i].push(value(&mut ev, i, &leaves[i], k)?);
            }
        }
    }
    st.refine_ms = t2.elapsed().as_secs_f64() * 1e3;
    let prior_of = |l: &Leaf| first_index(l).map_or(0.0, |i| probs[i]);
    let greedy_prior = prior_of(&leaves[0]);
    let cands: Vec<RefinedCand> = order
        .iter()
        .map(|&i| RefinedCand {
            leaf_idx: i,
            mean_u: mean(&vals[i]),
            prior: prior_of(&leaves[i]),
            kind: leaves[i].kind,
            line_len: leaves[i].line.len(),
        })
        .collect();
    let best = pick_pessimistic_best(&cands, greedy_prior, cfg.prior_penalty, cfg.prior_tie_eps);
    st.best_u = mean(&vals[best]);
    st.greedy_u = mean(&vals[0]);
    if best != 0 {
        let d: Vec<f64> = vals[best].iter().zip(&vals[0]).map(|(a, b)| a - b).collect();
        let m = mean(&d);
        let var = d.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (d.len().max(2) - 1) as f64;
        let se = (var / d.len() as f64).sqrt();
        let se_eff = effective_se(se, leaves[best].kind, leaves[0].kind, cfg.det_se_floor);
        let tau_eff = adaptive_margin(cfg.margin, cfg.front_margin_k, out.screened);
        if m > cfg.z * se_eff && m > tau_eff {
            if let Some(i) = first_index(&leaves[best]) {
                out.best = i;
                out.line = leaves[best].line.clone();
            }
        }
    }
    st.valued += vals.iter().map(Vec::len).sum::<usize>();
    st.frames += ev.frames;
    st.settles = ev.settles;
    st.replays += ev.replays;
    out.evals = st.valued;
    out.changed = out.best != out.greedy;
    out.ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok((out, st))
}

fn splitmix(x: u64) -> u64 {
    sts2_core::run_rng_set::splitmix64(x)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn disabled_ad_uses_existing_refine_budget() {
        let cfg = NetCfg { refine: 2, ..NetCfg::default() };
        assert_eq!(cfg.ad_top_k, 0);
        let vals = [vec![0.1], vec![0.2], vec![0.4], vec![0.3]];
        assert_eq!(shortlist(&vals, &cfg), vec![0, 2]);
        assert_eq!(shortlist(&vals, &NetCfg { ad_top_k: 2, ..cfg }), vec![0, 2, 3]);
    }

    pub(crate) fn basic_fight() -> CombatState {
        board_fight(true)
    }

    pub(super) fn basic_fight_all_enemies() -> CombatState {
        board_fight(false)
    }

    fn board_fight(one_enemy: bool) -> CombatState {
        use serde_json::{json, Value};
        let case: Value = serde_json::from_str(
            include_str!("../tests/fixtures/dominance_cases.jsonl")
                .lines()
                .next()
                .unwrap(),
        )
        .unwrap();
        let mut board = case["board"].clone();
        let card = |id: &str| {
            ["hand", "draw_pile", "discard_pile"]
                .iter()
                .flat_map(|&k| {
                    let pile = &board[k];
                    pile.as_array()
                        .or_else(|| pile["cards"].as_array())
                        .unwrap()
                })
                .find(|c| c["id"] == id)
                .unwrap()
                .clone()
        };
        let strike = card("STRIKE_FOOL");
        let defend = card("DEFEND_FOOL");
        board["hand"] = json!([strike, strike, strike, defend, defend]);
        if one_enemy {
            board["enemies"].as_array_mut().unwrap().truncate(1);
        }
        board["player"]["powers"] = json!([]);
        board["potions"] = json!([]);
        board["run_state"]["relics"] = json!([]);
        sts2_advisor::serve::install_engine();
        let (mut s, _, _) =
            sts2_advisor::instinct_combat::combat_fight_remapped(&board, &Default::default(), None)
                .unwrap();
        s.relics.clear();
        s.player.potions.clear();
        s
    }

    fn walk_fixture(s: &CombatState, reduce_copies: bool) -> Walk {
        let mut w = Walk::new(s, FrontCtx::at_root(s), 10000, true);
        w.reduce_copies = reduce_copies;
        w.content_key = false; // S-2만 단독 비교
        w.walk(s, Phase::default(), 0);
        assert!(!w.capped);
        w
    }

    #[test]
    fn transition_key_tracks_counters_and_only_open_attack_marks() {
        use sts2_core::{CardUid, Relic, RelicKind};
        let mut s = CombatState::default();
        s.relics
            .push(Relic::new(1.try_into().unwrap(), RelicKind::PenNib));
        let initial = transition_key(&s);
        s.relics[0].counter += 1;
        let charged = transition_key(&s);
        assert_ne!(initial, charged);
        s.player.cards_played_this_turn[0] += 1;
        assert_ne!(charged, transition_key(&s));
        let card = CardUid::new(3).unwrap();
        sts2_core::fool::fool_mut(&mut s).attacked_card = Some(card);
        let closed = transition_key(&s);
        sts2_core::fool::fool_mut(&mut s).attacked_card = None;
        assert_eq!(closed, transition_key(&s));
        sts2_core::fool::fool_mut(&mut s).open_plays.push((1, card));
        let open = transition_key(&s);
        sts2_core::fool::fool_mut(&mut s).attacked_card = Some(card);
        assert_ne!(open, transition_key(&s));
    }

    #[test]
    fn duplicate_hand_preserves_the_complete_front() {
        let _scope = sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0);
        let s = basic_fight();
        let full = walk_fixture(&s, false);
        let reduced = walk_fixture(&s, true);
        let counts = (full.seen.len(), reduced.seen.len());
        assert!(counts.1 < counts.0);
        let front = |w: Walk| {
            assert!(w.chances.is_empty() && w.won.is_empty());
            front_leaves(w.ends.into_values().map(|l| (l.group, l)).collect())
                .into_iter()
                .map(|l| (l.group, l.feats))
                .collect::<BTreeSet<_>>()
        };
        let expected = front(full);
        eprintln!(
            "전체 {}노드, 축소 {}노드, 앞면 {}개",
            counts.0,
            counts.1,
            expected.len()
        );
        assert!(expected.len() > 1);
        assert_eq!(expected, front(reduced));
    }

    #[test]
    fn guarded_hand_keeps_both_legal_plays() {
        let _scope = sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0);
        let mut s = basic_fight();
        s.player.hand.truncate(2);
        s.player.energy = 1;
        let count = |s: &CombatState, reduce| walk_fixture(s, reduce).seen.len();
        assert!(count(&s, true) < count(&s, false));
        let uid = s.player.hand[1];
        s.player.retain_this_turn.push(uid);
        assert_eq!(count(&s, true), count(&s, false));
        s.player.retain_this_turn.clear();
        let owner = s.player.creature_uid.unwrap();
        sts2_core::card_effects::apply_power_to_creature(
            &mut s,
            owner,
            sts2_core::PowerKind::Simpleton,
            1,
        );
        assert!(TurnContext::hand_order_reader(&s));
        assert_eq!(count(&s, true), count(&s, false));
    }

    #[test]
    fn external_uid_guards_follow_the_engine_latches() {
        use sts2_core::{CardUid, Relic, RelicKind as R};
        let u = CardUid::new(4).unwrap();
        let other = CardUid::new(5).unwrap();
        let state = CombatState::default();
        for kind in [R::Vambrace, R::PaelsLegion] {
            let mut s = state.clone();
            let mut r = Relic::new(1.try_into().unwrap(), kind);
            r.counter = -4;
            s.relics.push(r);
            assert!(!exchangeable(&s, u) && exchangeable(&s, other));
        }
        let mut s = state;
        s.player.pinned_bottom.push(u);
        assert!(!exchangeable(&s, u));
        s.player.pinned_bottom.clear();
        s.combat_log.music_box_card_being_played = Some(u);
        assert!(!exchangeable(&s, u));
        s.combat_log.music_box_card_being_played = None;
        let _ = sts2_core::fool::fool_mut(&mut s);
        let latches = sts2_core::attack::AttackLatches {
            aim: None,
            aim_source: Some(u),
            quietus: false,
        };
        s.attacks.restore(0, latches, None);
        assert!(!exchangeable(&s, u) && exchangeable(&s, other));
    }

    #[test]
    fn potion_target_and_slot_symmetry() {
        use sts2_core::potions::PotionKind as K;
        let _scope = sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0);
        let mut s = basic_fight();
        s.player.hand.clear();
        s.player.potions.extend([K::WeakPotion, K::WeakPotion]);
        let key = |slot, t| {
            action_key(
                &s,
                &Action::DrinkPotion {
                    potion_slot: slot,
                    target: t,
                },
            )
        };
        assert_eq!(key(0, Some(0)), key(1, Some(0)));
        assert_ne!(key(0, Some(0)), key(0, Some(1)));
        assert_ne!(key(0, None), key(0, Some(0)));
        let reduced = walk_fixture(&s, true);
        assert!(reduced.ends.values().any(|l| l.line.len() > 1));
        assert!(reduced
            .ends
            .values()
            .all(|l| !matches!(l.line[0].action, Action::DrinkPotion { potion_slot: 1, .. })));
    }

    #[test]
    fn potion_demotion_uses_the_live_guards() {
        use crate::potion_order::Class;
        use sts2_core::{potions::PotionKind as K, PowerKind as P, Relic, RelicKind as R};
        let _scope = sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0);
        let base = basic_fight();
        for power in [
            P::Infested,
            P::Surprise,
            P::Stock,
            P::Illusion,
            P::Reattach,
            P::Adaptable,
        ] {
            let mut s = base.clone();
            let foe = s.enemy_uids[0];
            sts2_core::card_effects::apply_power_to_creature(&mut s, foe, power, 1);
            assert_eq!(
                PotionRules::for_state(&s).class(K::WeakPotion),
                Class::Free,
                "{power:?}"
            );
        }
        let mut s = base;
        s.relics
            .push(Relic::new(1.try_into().unwrap(), R::UnsettlingLamp));
        assert_eq!(PotionRules::for_state(&s).class(K::WeakPotion), Class::Free);
        s.relics[0].counter = 1;
        assert_eq!(
            PotionRules::for_state(&s).class(K::WeakPotion),
            Class::Prefix
        );
        let owner = s.player.creature_uid.unwrap();
        sts2_core::card_effects::apply_power_to_creature(&mut s, owner, P::Shadowmeld, 1);
        assert_eq!(
            PotionRules::for_state(&s).class(K::BlockPotion),
            Class::Free
        );
        assert_eq!(
            PotionRules::for_state(&s).class(K::ShipInABottle),
            Class::Free
        );
    }

    fn cand(leaf_idx: usize, mean_u: f64, prior: f64, kind: LeafKind, line_len: usize) -> RefinedCand {
        RefinedCand {
            leaf_idx,
            mean_u,
            prior,
            kind,
            line_len,
        }
    }

    #[test]
    fn won_leaf_uses_same_hp_weight() {
        assert_eq!(won_value(1, 4, NetCfg::default().hp_weight).to_bits(), 0.25_f64.to_bits());
        assert_eq!(won_value(1, 4, 0.0), 1.0);
        assert!((won_value(1, 4, 0.2) - 0.85).abs() < 1e-8);
    }

    #[test]
    fn default_and_g1a_full_presets() {
        let def = NetCfg::default();
        assert_eq!(def.screen, 512);
        assert!((def.margin - 0.02).abs() < 1e-12);
        assert!((def.front_margin_k - 0.0).abs() < 1e-12);
        assert!((def.prior_tie_eps - 0.005).abs() < 1e-12);
        assert!((def.prior_penalty - 0.003).abs() < 1e-12);
        assert!((def.det_se_floor - 0.015).abs() < 1e-12);
        assert!((def.lcb_beta - 1.0).abs() < 1e-12);
        // G2 is opt-in: the default keeps the legacy linear utility.
        assert!(def.boundary.is_none());
        assert!((def.pessimism_pot - 1.0).abs() < 1e-12);
        assert!(NetCfg::g1a_full().boundary.is_none());

        let full = NetCfg::g1a_full();
        assert_eq!(full.screen, 512);
        assert!((full.margin - 0.015).abs() < 1e-12);
        assert!((full.front_margin_k - 0.01).abs() < 1e-12);
        assert!((full.prior_tie_eps - 0.005).abs() < 1e-12);
        assert!((full.prior_penalty - 0.003).abs() < 1e-12);
        assert!((full.det_se_floor - 0.015).abs() < 1e-12);
        assert!((full.lcb_beta - 1.0).abs() < 1e-12);
    }

    #[test]
    fn det_non_won_se_zero_blocked_below_z_times_floor() {
        let cfg = NetCfg::default();
        let se_eff = effective_se(0.0, LeafKind::End, LeafKind::End, cfg.det_se_floor);
        assert!((se_eff - 0.015).abs() < 1e-12);
        // z * se_eff = 2.0 * 0.015 = 0.030: gain of 0.025 passes margin (0.02)
        // but must be blocked by z * se_eff.
        let m_blocked = 0.025;
        assert!(m_blocked > cfg.margin);
        assert!(!(m_blocked > cfg.z * se_eff));
        // Gain of 0.035 passes both.
        let m_pass = 0.035;
        assert!(m_pass > cfg.z * se_eff && m_pass > cfg.margin);

        // If only one leaf is Won, the non-Won leaf still has NNUE error.
        let se_mixed = effective_se(0.0, LeafKind::Won, LeafKind::End, cfg.det_se_floor);
        assert!((se_mixed - 0.015).abs() < 1e-12);
        // Non-zero se combines in quadrature.
        let se_quad = effective_se(0.02, LeafKind::Chance, LeafKind::End, cfg.det_se_floor);
        assert!((se_quad - 0.025).abs() < 1e-12);
    }

    #[test]
    fn won_leaves_exempt_from_det_se_floor_and_prior_penalty() {
        // Both Won: det_se_floor does not apply, so se == 0 stays 0.
        let se_won = effective_se(0.0, LeafKind::Won, LeafKind::Won, 0.015);
        assert_eq!(se_won, 0.0);

        // Low-prior guaranteed lethal (Won) is exempt from prior_penalty.
        let cands = [
            cand(0, 0.70, 0.80, LeafKind::End, 2),
            cand(1, 0.72, 0.001, LeafKind::Won, 3),
        ];
        // Without exemption, 0.003 * ln(0.001 / 0.80) ≈ -0.020 would push score(1)
        // to ~0.700 (inside tie eps of greedy 0.70). With exemption, score(1) = 0.72.
        let best = pick_pessimistic_best(&cands, 0.80, 0.003, 0.005);
        assert_eq!(best, 1);
    }

    #[test]
    fn near_tie_keeps_greedy() {
        let cands = [
            cand(0, 0.600, 0.50, LeafKind::End, 2),
            cand(1, 0.604, 0.50, LeafKind::End, 2),
        ];
        // score(1) - score(0) = 0.004 <= prior_tie_eps (0.005) => 0 in T => keep 0.
        assert_eq!(pick_pessimistic_best(&cands, 0.50, 0.003, 0.005), 0);
    }

    #[test]
    fn near_tie_among_non_greedy_prefers_higher_prior_then_mean_then_shorter() {
        let cands = [
            cand(0, 0.500, 0.40, LeafKind::End, 2),
            // Candidate 1 has slightly higher raw mean but lower prior than 2.
            cand(1, 0.600, 0.10, LeafKind::End, 2),
            // Candidate 2 has higher prior and lies within 0.005 of s_max.
            cand(2, 0.598, 0.30, LeafKind::End, 3),
        ];
        assert_eq!(pick_pessimistic_best(&cands, 0.40, 0.0, 0.005), 2);

        // Equal prior and mean => prefer shorter line.
        let tie_len = [
            cand(0, 0.500, 0.40, LeafKind::End, 2),
            cand(1, 0.600, 0.25, LeafKind::End, 4),
            cand(2, 0.600, 0.25, LeafKind::End, 2),
        ];
        assert_eq!(pick_pessimistic_best(&tie_len, 0.40, 0.003, 0.005), 2);
    }

    #[test]
    fn adaptive_margin_scales_with_front_size() {
        let full = NetCfg::g1a_full();
        let t1 = adaptive_margin(full.margin, full.front_margin_k, 1);
        let t10 = adaptive_margin(full.margin, full.front_margin_k, 10);
        let t100 = adaptive_margin(full.margin, full.front_margin_k, 100);
        let t512 = adaptive_margin(full.margin, full.front_margin_k, 512);
        assert!((t1 - 0.015).abs() < 1e-12);
        assert!(t1 < t10 && t10 < t100 && t100 < t512);
        assert!((t10 - (0.015 + 0.01 * 10.0_f64.ln().sqrt())).abs() < 1e-12);

        // When front_margin_k == 0, tau_eff stays equal to margin regardless of front size.
        let base = NetCfg::default();
        assert!((adaptive_margin(base.margin, base.front_margin_k, 512) - base.margin).abs() < 1e-12);
    }

    #[test]
    fn low_prior_move_penalized_unless_gain_beats_penalty() {
        // p_i = 0.001, p_0 = 0.50 => penalty = 0.003 * ln(0.002) ≈ -0.01864
        let blocked = [
            cand(0, 0.600, 0.50, LeafKind::End, 2),
            cand(1, 0.618, 0.001, LeafKind::End, 2),
        ];
        // score(1) ≈ 0.59936 < score(0) = 0.600 => greedy wins.
        assert_eq!(pick_pessimistic_best(&blocked, 0.50, 0.003, 0.005), 0);

        // Gain of +0.030 clearly beats penalty (~0.0186) + tie_eps (0.005).
        let passed = [
            cand(0, 0.600, 0.50, LeafKind::End, 2),
            cand(1, 0.630, 0.001, LeafKind::End, 2),
        ];
        // score(1) ≈ 0.61136 > 0.600 + 0.005 => candidate 1 wins.
        assert_eq!(pick_pessimistic_best(&passed, 0.50, 0.003, 0.005), 1);
    }
}

/// Wave 2 앞면(S-3–S-8, C-3, R-3)의 회귀·오라클 픽스처.
#[cfg(test)]
mod wave2_tests {
    use super::*;
    use crate::dominance::{BContinuation, Continuation, Opts};
    use crate::replay::Taken;
    use sts2_core::{cards::CardId as C, potions::PotionKind as K, MonsterKind as M, PowerKind as P};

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

    /// 풀 시작 덱 대 `roster`, 1라운드 플레이 단계. 손패는 `hand`, 에너지는
    /// `energy`, 유물·포션 없음.
    fn fool_vs(roster: &[(M, i32)], hand: &[C], energy: i32) -> CombatState {
        use sts2_content::monster_dispatch::MonsterSpawnArgs;
        sts2_advisor::serve::install_engine();
        let mut rs = sts2_core::RunState {
            current_hp: 70,
            max_hp: 80,
            rng: sts2_core::run_rng_set::RunRngSet::new(7),
            character_id: sts2_core::potions::CharacterId::Fool,
            game_version: sts2_core::GameVersion::V0_114_0,
            ..sts2_core::RunState::default()
        };
        sts2_content::run_callbacks::populate_starter_deck(&mut rs, sts2_core::potions::CharacterId::Fool);
        let roster: Vec<_> = roster.iter().map(|&(k, hp)| (k, MonsterSpawnArgs::None, hp)).collect();
        let mut s = sts2_content::run_bridge::enter_combat_from_roster(&rs, &roster, sts2_core::RoomType::Boss);
        assert_eq!(s.phase, CombatPhase::PlayerPlayPhase);
        set_hand(&mut s, hand);
        s.relics.clear();
        s.player.potions.clear();
        s.player.potion_slot_indices.clear();
        s.player.energy = energy;
        armed(s)
    }

    fn set_hand(s: &mut CombatState, hand: &[C]) {
        let old = std::mem::take(&mut s.player.hand);
        s.player.draw.extend(old);
        for &id in hand {
            sts2_core::card_effects::spawn_card_into_hand(s, card(id));
        }
    }

    fn enemy(s: &CombatState, i: usize) -> &sts2_core::Creature {
        sts2_core::creature_by_id(&s.creatures, s.enemy_uids[i].0).expect("enemy")
    }

    fn enemy_mut(s: &mut CombatState, i: usize) -> &mut sts2_core::Creature {
        let id = s.enemy_uids[i].0;
        s.creatures.iter_mut().find(|c| c.id == id).expect("enemy")
    }

    fn walk(s: &CombatState) -> Walk {
        let mut w = Walk::new(s, FrontCtx::at_root(s), 20_000, true);
        w.walk(s, Phase::default(), 0);
        assert!(!w.capped);
        w
    }

    /// (legacy 앞면, Wave 2 앞면, S-7)
    fn fronts(s: &CombatState) -> (Walk, Vec<Leaf>, Vec<Leaf>, bool) {
        let w = walk(s);
        let ctx = FrontCtx::at_root(s);
        let (legacy, _, _) = prune(&ctx, FrontMode::Legacy, &w);
        let (exact, _, sure) = prune(&ctx, FrontMode::Exact, &w);
        eprintln!(
            "  잎 end {} chance {} won {} | 앞면 legacy {} → exact {}",
            w.ends.len(),
            w.chances.len(),
            w.won.len(),
            legacy.len(),
            exact.len()
        );
        (w, legacy, exact, sure)
    }

    #[allow(dead_code)]
    fn why(s: &CombatState, v: &[Leaf]) {
        let ctx = FrontCtx::at_root(s);
        let e = ends(v);
        for i in 1..e.len() {
            eprintln!(
                "  [0] vs [{i}]: {}",
                front::explain(&ctx, &e[0].state, Basis::Projected, &e[i].state, Basis::Projected)
            );
        }
    }

    /// 풀의 기본 화살 칸을 루트에서 미리 만든다(첫 사용 때 생기는 것과 같다).
    fn armed(mut s: CombatState) -> CombatState {
        sts2_core::fool::sync_shoot_slot(&mut s);
        sts2_core::fool::fool_mut(&mut s);
        s
    }

    fn ends(v: &[Leaf]) -> Vec<&Leaf> {
        v.iter().filter(|l| l.kind == LeafKind::End).collect()
    }

    fn plays(l: &Leaf, s: &CombatState, id: C) -> bool {
        let mut st = s.clone();
        for m in &l.line {
            if let Action::PlayCard { hand_index, .. } = m.action {
                let u = st.player.hand[usize::from(hand_index)];
                if sts2_core::card_by_uid(&st.cards, u).is_some_and(|c| c.card_id == id) {
                    return true;
                }
            }
            if m.action == Action::EndTurn {
                break;
            }
            sts2_core::apply(&mut st, m.action.clone());
        }
        false
    }

    fn proj(l: &Leaf) -> CombatState {
        front::project(&l.state).expect("projection")
    }

    /// 잎의 수순을 `dominance`의 수로(턴 종료 제외).
    fn taken(root: &CombatState, line: &[Move]) -> Vec<Taken> {
        let mut st = root.clone();
        let mut out = Vec::new();
        for m in line {
            match &m.action {
                Action::EndTurn => break,
                Action::PlayCard { hand_index, target } => out.push(Taken::Play {
                    uid: st.player.hand[usize::from(*hand_index)],
                    target: *target,
                }),
                Action::DrinkPotion { potion_slot, target } => {
                    let j = usize::from(*potion_slot);
                    let belt = if st.player.potion_slot_indices.len() == st.player.potions.len() {
                        st.player.potion_slot_indices[j]
                    } else {
                        *potion_slot
                    };
                    out.push(Taken::Potion { belt, target: *target });
                }
                Action::ResolveChoice { selection } => {
                    let pc = st.pending_choice.as_ref().expect("choice");
                    out.push(match selection.as_slice() {
                        [] => Taken::Pick(None),
                        [i] => match pc.options[usize::from(*i)].card_uid {
                            Some(u) => Taken::Pick(Some(u)),
                            None => Taken::PickAt(*i),
                        },
                        _ => panic!("multi-pick"),
                    });
                }
                a => panic!("unexpected {a:?}"),
            }
            sts2_core::apply(&mut st, m.action.clone());
        }
        out
    }

    /// 오라클(4.4절): Wave 2 앞면이 버린 종료 잎마다, 남은 종료 잎 중 하나가
    /// `dominance::dominates`(적 턴까지 엔진 실행)로 그것을 지배하거나 같다.
    fn oracle(root: &CombatState, w: &Walk, kept: &[Leaf], sample: usize) -> (usize, usize) {
        // `dominance`의 정규형은 풀 상태의 지연 생성(기본 화살 칸)을 접지 않으므로
        // 오라클 픽스처는 루트에서 그 칸을 미리 만든다(`armed`).
        assert!(sts2_core::fool::fool(root).is_some(), "oracle fixtures are armed");
        let kept: Vec<&Leaf> = ends(kept);
        let dropped: Vec<&Leaf> = w
            .ends
            .values()
            .filter(|l| !l.auto && !kept.iter().any(|k| k.line == l.line))
            .collect();
        let step = (dropped.len() / sample.max(1)).max(1);
        let ctx = crate::dominance::Ctx {
            start: root,
            model: None,
        };
        let opts = Opts {
            a_continuation: Continuation::Moves(Vec::new()),
            b_continuation: BContinuation::Moves(Vec::new()),
            ..Opts::default()
        };
        let mut checked = 0;
        for d in dropped.iter().step_by(step).take(sample) {
            checked += 1;
            let a = taken(root, &d.line);
            let mut why = Vec::new();
            let covered = kept.iter().any(|k| {
                let c = crate::dominance::dominates(&ctx, &a, &taken(root, &k.line), &opts);
                let ok = c.verdict.is_dominant() || c.verdict.is_equal();
                if !ok {
                    why.push(format!("{:?}", c.verdict));
                }
                ok
            });
            assert!(covered, "버린 잎 {:?}를 덮는 잎이 없다: {why:?}", d.line);
        }
        (dropped.len(), checked)
    }

    #[test]
    fn projection_shrinks_the_front_and_the_oracle_covers_every_drop() {
        let _s = scope();
        let s = armed(super::tests::basic_fight());
        let (w, legacy, exact, _) = fronts(&s);
        assert!(exact.len() < legacy.len(), "{} !< {}", exact.len(), legacy.len());
        let projected = w.ends.values().filter(|l| l.shape.basis == Basis::Projected).count();
        assert!(projected > 0);
        let (dropped, checked) = oracle(&s, &w, &exact, 200);
        eprintln!("  투영 {projected}, 버린 종료 잎 {dropped}, 오라클 확인 {checked}");
        assert!(checked > 0);
    }

    #[test]
    fn a_pointless_potion_is_dominated() {
        let _s = scope();
        let mut s = armed(super::tests::basic_fight());
        s.player.hand.clear();
        s.player.block = 0;
        s.player.potions.push(K::Fortifier);
        let (w, legacy, exact, _) = fronts(&s);
        let drank = |v: &[Leaf]| {
            v.iter()
                .filter(|l| l.line.iter().any(|m| matches!(m.action, Action::DrinkPotion { .. })))
                .count()
        };
        assert_eq!(drank(&legacy), 0);
        assert_eq!(w.ends.len(), 1);
        assert_eq!(drank(&exact), 0, "방어도 0의 강장제는 포션 ⊇로 지배된다");
        oracle(&s, &w, &exact, 50);
        // 엔트로피의 영액이 벨트에 있으면 포션은 잔여: 강장제 잎도 따로 남는다.
        s.player.potions.push(K::EntropicBrew);
        let (_, _, exact, _) = fronts(&s);
        assert!(
            ends(&exact).iter().any(|l| l
                .line
                .iter()
                .any(|m| matches!(m.action, Action::DrinkPotion { potion_slot: 0, .. }))),
            "영액 가드"
        );
    }

    #[test]
    fn nock_aim_leaf_is_kept() {
        let _s = scope();
        let mut s = armed(super::tests::basic_fight());
        set_hand(&mut s, &[C::Nock, C::StrikeFool]);
        s.player.energy = 1;
        let (_, _, exact, _) = fronts(&s);
        let aimed = ends(&exact)
            .into_iter()
            .filter(|l| plays(l, &s, C::Nock))
            .any(|l| proj(l).player_power_amount(P::Aim) > 0);
        assert!(aimed, "오늬로 조준을 얻은 잎이 남는다");
        // 빗발치는 사격이 있으면 조준은 잔여: 조준 잎과 안 쓴 잎이 따로 남는다.
        sts2_core::card_effects::spawn_card_into_pile(
            &mut s,
            card(C::RainShot),
            sts2_core::card_effects::PileKind::Draw,
        );
        let (_, _, exact, _) = fronts(&s);
        let e = ends(&exact);
        assert!(e.iter().any(|l| plays(l, &s, C::Nock)));
        assert!(e.iter().any(|l| !plays(l, &s, C::Nock)));
    }

    #[test]
    fn per_enemy_components_keep_split_damage() {
        let _s = scope();
        let mut s = armed(super::tests::basic_fight_all_enemies());
        assert!(s.enemy_uids.len() >= 2);
        set_hand(&mut s, &[C::StrikeFool]);
        s.player.energy = 1;
        let target = |l: &Leaf| match l.line[0].action {
            Action::PlayCard { target, .. } => target,
            _ => None,
        };
        let struck = |v: &[Leaf]| {
            let mut t: Vec<_> = ends(v).into_iter().filter_map(|l| target(l)).collect();
            t.sort_unstable();
            t.dedup();
            t.len()
        };
        // 다른 적: 적별 성분이라 대상만 다른 두 잎이 모두 남는다(합산은 하나를 버렸다).
        enemy_mut(&mut s, 1).current_hp = enemy(&s, 0).current_hp + 7;
        let (w, legacy, exact, _) = fronts(&s);
        assert_eq!(struck(&exact), 2);
        assert!(struck(&legacy) < 2, "legacy summed the enemies");
        oracle(&s, &w, &exact, 50);
        // 꿰뚫린 적: 같은 HP여도 동형이 아니므로 둘 다 남는다.
        enemy_mut(&mut s, 1).current_hp = enemy(&s, 0).current_hp;
        let foe = s.enemy_uids[0];
        sts2_core::card_effects::apply_power_to_creature(&mut s, foe, P::Impaled, 1);
        let (_, _, exact, _) = fronts(&s);
        assert_eq!(struck(&exact), 2, "꿰뚫린 적과 아닌 적");
        // 두 적 모두 꿰뚫림: 그래도 기록이 다르면(한쪽만 화살 목록) 남는다.
        let foe = s.enemy_uids[1];
        sts2_core::card_effects::apply_power_to_creature(&mut s, foe, P::Impaled, 2);
        let (_, _, exact, _) = fronts(&s);
        assert_eq!(struck(&exact), 2, "꿰뚫린 적 2마리(양이 다름)");
    }

    #[test]
    fn isomorphic_enemies_merge_mirrored_leaves() {
        let _s = scope();
        let mut s = armed(super::tests::basic_fight_all_enemies());
        set_hand(&mut s, &[C::StrikeFool]);
        s.player.energy = 1;
        // 꿰뚫림을 남기지 않는 대상 지정 피해: 화염 포션.
        s.player.hand.clear();
        s.player.potions.push(K::FirePotion);
        for i in 0..2 {
            enemy_mut(&mut s, i).powers.clear();
        }
        let a = enemy(&s, 0).clone();
        let b = enemy_mut(&mut s, 1);
        assert_eq!(a.monster_id, b.monster_id);
        b.current_hp = a.current_hp;
        b.max_hp = a.max_hp;
        b.block = a.block;
        b.intent = a.intent;
        b.intent_history = a.intent_history;
        b.ai.clone_from(&a.ai);
        let (_, _, exact, _) = fronts(&s);
        let hits = ends(&exact)
            .into_iter()
            .filter(|l| matches!(l.line[0].action, Action::DrinkPotion { .. }))
            .count();
        assert_eq!(hits, 1, "동형 적의 거울상 잎은 하나로 합쳐진다");
    }

    #[test]
    fn ice_cream_keeps_the_energy_leaf() {
        let _s = scope();
        // 풀 상태가 아직 없는 루트: 낸 잎(화살 칸 생성)과 들고 끝낸 잎이 같은 잔여.
        let mut lazy = super::tests::basic_fight();
        assert!(sts2_core::fool::fool(&lazy).is_none());
        set_hand(&mut lazy, &[C::DefendFool]);
        lazy.player.energy = 1;
        let (_, _, exact, _) = fronts(&lazy);
        assert_eq!(ends(&exact).len(), 1, "지연 생성된 풀 상태는 없는 것과 같다");
        let mut s = armed(super::tests::basic_fight());
        set_hand(&mut s, &[C::DefendFool]);
        s.player.energy = 1;
        let (w, _, exact, _) = fronts(&s);
        assert_eq!(ends(&exact).len(), 1, "에너지가 버려지면 수비가 지배한다");
        oracle(&s, &w, &exact, 50);
        s.relics
            .push(sts2_core::Relic::new(9.try_into().unwrap(), sts2_core::RelicKind::IceCream));
        let (w, _, exact, _) = fronts(&s);
        assert_eq!(ends(&exact).len(), 2, "아이스크림: 남은 에너지는 성분");
        oracle(&s, &w, &exact, 50);
    }

    #[test]
    fn block_clipping_needs_no_attack_and_no_carry() {
        let _s = scope();
        // 여왕의 첫 수(꼭두각시 줄)는 공격하지 않는다: 수비 대신 타격이 지배한다.
        let mut s = fool_vs(&[(M::Queen, 400)], &[C::StrikeFool, C::DefendFool], 1);
        assert!(!attacks_now(&s));
        let ctx = FrontCtx::at_root(&s);
        assert!(!ctx.has(crate::turn_context::BLOCK_CARRIES));
        assert!(!ctx.has(crate::turn_context::BLOCK_READER_ENEMY_TURN));
        let (w, legacy, exact, _) = fronts(&s);
        let e = ends(&exact);
        assert_eq!(e.len(), 1, "공격 없는 턴: 방어도 0으로 보고 타격 잎만 남는다");
        assert!(plays(e[0], &s, C::StrikeFool));
        assert!(ends(&legacy).iter().any(|l| plays(l, &s, C::DefendFool)));
        oracle(&s, &w, &exact, 50);
        // 튼튼한 조임쇠: 방어도가 이월되므로 수비 잎도 남는다.
        s.relics
            .push(sts2_core::Relic::new(9.try_into().unwrap(), sts2_core::RelicKind::SturdyClamp));
        let (w, _, exact, _) = fronts(&s);
        oracle(&s, &w, &exact, 50);
        let e = ends(&exact);
        assert!(e.iter().any(|l| plays(l, &s, C::DefendFool)), "조임쇠: 방어도 잎이 남는다");
        assert!(e.iter().any(|l| plays(l, &s, C::StrikeFool)));
        // 공격 의도가 있으면 방어도는 성분 그대로(기본 픽스처의 적은 공격한다).
        let mut s = armed(super::tests::basic_fight());
        set_hand(&mut s, &[C::StrikeFool, C::DefendFool]);
        s.player.energy = 1;
        assert!(attacks_now(&s));
        let (_, _, exact, _) = fronts(&s);
        assert!(ends(&exact).iter().any(|l| plays(l, &s, C::DefendFool)));
    }

    fn attacks_now(s: &CombatState) -> bool {
        s.enemy_uids.iter().any(|u| {
            sts2_core::creature_by_id(&s.creatures, u.0).is_some_and(|c| {
                matches!(
                    c.intent,
                    Some(sts2_core::Intent::Attack { .. } | sts2_core::Intent::MultiAttack { .. })
                )
            })
        })
    }

    #[test]
    fn test_subject_kill_and_no_kill_stay_apart() {
        let _s = scope();
        let mut s = fool_vs(&[(M::TestSubject, 100)], &[C::StrikeFool, C::DefendFool], 2);
        enemy_mut(&mut s, 0).current_hp = 3;
        let (w, _, exact, sure) = fronts(&s);
        assert!(!sure);
        oracle(&s, &w, &exact, 50);
        let alive = |l: &Leaf| enemy(&proj(l), 0).current_hp > 0;
        let e = ends(&exact);
        assert!(e.iter().any(|l| alive(l)), "비처치 잎");
        assert!(e.iter().any(|l| !alive(l)), "처치 잎(디버프 소거)");
    }

    #[test]
    fn queen_amalgam_kill_is_its_own_group() {
        let _s = scope();
        let mut s = fool_vs(
            &[(M::Queen, 400), (M::TorchHeadAmalgam, 199)],
            &[C::StrikeFool, C::StrikeFool, C::DefendFool],
            3,
        );
        let amalgam = (0..s.enemy_uids.len())
            .find(|&i| enemy(&s, i).monster_id.0 == "TorchHeadAmalgam")
            .expect("amalgam");
        enemy_mut(&mut s, amalgam).current_hp = 4;
        let (w, _, exact, _) = fronts(&s);
        let dead = |l: &Leaf| enemy(&proj(l), amalgam).current_hp <= 0;
        let e = ends(&exact);
        assert!(e.iter().any(|l| dead(l)), "융합체 처치 잎");
        assert!(e.iter().any(|l| !dead(l)), "융합체 비처치 잎");
        let queen = 1 - amalgam;
        let intents: BTreeSet<String> = e
            .iter()
            .map(|l| format!("{:?}", enemy(&proj(l), queen).intent))
            .collect();
        eprintln!("  여왕 의도 {intents:?}, 종료 잎 {}", w.ends.len());
        let (dropped, checked) = oracle(&s, &w, &exact, 200);
        eprintln!("  버린 종료 잎 {dropped}, 오라클 확인 {checked}");
    }

    #[test]
    fn aeonglass_counter_and_generated_wither() {
        let _scope = scope();
        let mut later = fool_vs(&[(M::Aeonglass, 300)], &[C::StrikeFool], 1);
        let wp = enemy(&later, 0)
            .powers
            .iter()
            .copied()
            .find(|p| later.powers.get_by_id(p.0).unwrap().kind == P::WitheringPresence)
            .unwrap();
        later.powers.get_mut_by_id(wp.0).unwrap().counter = 5;
        let mut earlier = later.clone();
        earlier.powers.get_mut_by_id(wp.0).unwrap().counter = 3;
        let ctx = FrontCtx::at_root(&earlier);
        let compare = |a: &CombatState, b: &CombatState| {
            let shapes = [
                front::shape(&ctx, a, Basis::EndRaw),
                front::shape(&ctx, b, Basis::EndRaw),
            ];
            front::exact_front(
                &ctx,
                &[&shapes[0], &shapes[1]],
                &[shapes[0].group, shapes[1].group],
                &|i| std::sync::Arc::new([a, b][i].clone()),
            )
        };
        assert_eq!(compare(&later, &earlier), [1]);
        let play = Action::PlayCard {
            hand_index: 0,
            target: Some(0),
        };
        for state in [&mut later, &mut earlier] {
            assert_eq!(sts2_core::apply(state, play.clone()), StepResult::Advanced);
        }
        assert!(later
            .player
            .hand
            .iter()
            .any(|&u| sts2_core::card_by_uid(&later.cards, u).unwrap().card_id == C::Wither));
        assert_eq!(compare(&later, &earlier), [0, 1]);
    }

    #[test]
    fn singleton_target_roll_reaches_end_but_two_targets_stop() {
        let _scope = scope();
        for n in 1..=2 {
            let s = fool_vs(&vec![(M::FrogKnight, 120); n], &[C::Volley], 1);
            let w = walk(&s);
            assert_eq!(w.chances.is_empty(), n == 1);
            assert_eq!(w.ends.values().any(|l| l.line.len() == 2), n == 1);
            let mut drawn = s.clone();
            drawn.run_rng.shuffle.next_int(0, 9);
            assert!(chance_edge(
                &s,
                &drawn,
                sts2_mcts::values::rng_fingerprint(&s)
            ));
        }
    }

    fn plain_fight(ids: &[C]) -> CombatState {
        let mut s = fool_vs(&[(M::FrogKnight, 120)], ids, 3);
        for c in &mut s.creatures { c.powers.clear(); }
        s.player.powers.clear();
        s.powers.clear();
        s
    }

    fn play(index: u8) -> Action {
        Action::PlayCard { hand_index: index, target: None }
    }

    #[test]
    #[ignore = "needs a content-based position key: `segment_content_hash` was never committed and \
                `segment_tt_hash` (its stand-in since b0d0e312) depends on card uids"]
    fn generated_pile_order_merges_only_unobserved_paths() {
        let _scope = scope();
        let s = plain_fight(&[C::Jest, C::BrightenUp]);
        let path = |first| {
            let mut t = s.clone();
            assert_eq!(sts2_core::apply(&mut t, play(first)), StepResult::Advanced);
            assert_eq!(sts2_core::apply(&mut t, play(0)), StepResult::Advanced);
            t
        };
        let (mut a, mut b) = (path(0), path(1));
        let mut w = Walk::new(&s, FrontCtx::at_root(&s), 10000, false);
        assert_ne!(transition_key(&a), transition_key(&b));
        assert_eq!(w.position_key(&a), w.position_key(&b));
        w.walk(&s, Phase::default(), 0);
        let mut raw = Walk::new(&s, FrontCtx::at_root(&s), 10000, false);
        raw.content_key = false;
        raw.walk(&s, Phase::default(), 0);
        assert!(!w.capped && !raw.capped && w.seen.len() < raw.seen.len());
        a.player.retain_this_turn.push(a.player.hand[0]);
        b.player.retain_this_turn.push(b.player.hand[0]);
        assert_ne!(w.position_key(&a), w.position_key(&b));
        a.player.retain_this_turn.clear();
        b.player.retain_this_turn.clear();
        for t in [&mut a, &mut b] {
            t.relics.push(sts2_core::Relic::new(1.try_into().unwrap(), sts2_core::RelicKind::HistoryCourse));
        }
        assert_ne!(w.position_key(&a), w.position_key(&b));
    }

    #[test]
    fn relic_threshold_uses_remaining_matching_plays() {
        let _scope = scope();
        let mut s = plain_fight(&[C::StrikeFool, C::DefendFool]);
        s.relics.push(sts2_core::Relic::new(1.try_into().unwrap(), sts2_core::RelicKind::PenNib));
        let guarded = |s: &CombatState| TurnContext::at_root(s).flags & crate::turn_context::RELIC_COUNT != 0;
        s.relics[0].counter = 8;
        assert!(!guarded(&s));
        s.relics[0].counter = 9;
        assert!(guarded(&s));
        s.relics[0].counter = 0;
        set_hand(&mut s, &[C::Rummage]);
        assert!(guarded(&s));
    }

    #[test]
    fn quietus_needs_a_future_shot_or_trigger() {
        let _scope = scope();
        let mut s = plain_fight(&[C::QuietusCard, C::DefendFool]);
        assert!(crate::turn_context::spent_quietus(&s, &play(0)));
        let owner = s.enemy_uids[0];
        sts2_core::card_effects::apply_power_to_creature(&mut s, owner, P::WitheringPresence, 6);
        assert!(!crate::turn_context::spent_quietus(&s, &play(0)));
        let mut poor = plain_fight(&[C::QuietusCard, C::HeavyShot]);
        poor.player.energy = 1;
        assert!(crate::turn_context::spent_quietus(&poor, &play(0)));
        for id in [C::HeavyShot, C::Rummage] {
            let t = plain_fight(&[C::QuietusCard, id]);
            assert!(!crate::turn_context::spent_quietus(&t, &play(0)));
        }
    }

    #[test]
    fn potion_latch_waits_for_attack_but_reactors_keep_order_free() {
        let _scope = scope();
        let mut s = plain_fight(&[C::DefendFool, C::StrikeFool]);
        s.player.potions.push(K::GigantificationPotion);
        let drink = Action::DrinkPotion { potion_slot: 0, target: None };
        let rules = PotionRules::for_state(&s);
        let ph = Phase::default().step(&rules, &s, &drink, None).unwrap();
        assert!(ph.step(&rules, &s, &play(0), None).is_none());
        assert!(ph.step(&rules, &s, &play(1), None).is_some());
        let mut duplicate = s.clone();
        duplicate.player.potions[0] = K::Duplicator;
        let dup = Phase::default().step(&rules, &duplicate, &drink, None).unwrap();
        assert!(dup.step(&rules, &duplicate, &play(0), None).is_some());
        s.relics.push(sts2_core::Relic::new(1.try_into().unwrap(), sts2_core::RelicKind::BeltBuckle));
        assert!(ph.step(&rules, &s, &play(0), None).is_some());
    }

    #[test]
    fn generated_potion_respects_lock_type_and_hand_reader() {
        let _scope = scope();
        for lock in [P::Ringing, P::Smoggy] {
            let mut s = plain_fight(&[C::DefendFool]);
            s.player.potions.extend([K::SkillPotion, K::AttackPotion]);
            let owner = s.player.creature_uid.unwrap();
            sts2_core::card_effects::apply_power_to_creature(&mut s, owner, lock, 1);
            let rules = PotionRules::for_state(&s);
            let ph = Phase::default().step(&rules, &s, &play(0), None).unwrap();
            assert_eq!(sts2_core::apply(&mut s, play(0)), StepResult::Advanced);
            let drink = |i| Action::DrinkPotion { potion_slot: i, target: None };
            assert!(ph.step(&rules, &s, &drink(0), None).is_none());
            assert_eq!(ph.step(&rules, &s, &drink(1), None).is_some(), lock == P::Smoggy);
            set_hand(&mut s, &[C::DefendFool, C::TheMoon]);
            let guarded = Phase::default().step(&rules, &s, &play(0), None).unwrap();
            assert!(guarded.step(&rules, &s, &drink(0), None).is_some());
        }
    }

    #[test]
    fn symmetric_targets_preserve_mirrored_outcomes() {
        let _scope = scope();
        let mut s = fool_vs(&[(M::FrogKnight, 120); 2], &[C::StrikeFool], 1);
        let id = enemy(&s, 1).id;
        let mut twin = enemy(&s, 0).clone();
        twin.id = id;
        if let Some(ai) = twin.ai.as_mut().filter(|ai| ai.owner_uid().is_some()) {
            ai.set_owner(sts2_core::CreatureUid(id));
        }
        *enemy_mut(&mut s, 1) = twin;
        let reduced = walk(&s);
        let mut full = Walk::new(&s, FrontCtx::at_root(&s), 100, true);
        full.ctx.flags |= crate::turn_context::ENEMY_POSITIONAL;
        full.walk(&s, Phase::default(), 0);
        let attacks = |w: &Walk| w.ends.values().filter(|l| l.line.len() == 2).count();
        assert_eq!((attacks(&reduced), attacks(&full)), (1, 2));
        let outcomes = |w: &Walk| {
            w.ends
                .values()
                .map(|l| {
                    let mut hp = [enemy(&l.state, 0).current_hp, enemy(&l.state, 1).current_hp];
                    hp.sort_unstable();
                    (hp, l.feats.clone())
                })
                .collect::<BTreeSet<_>>()
        };
        assert_eq!(outcomes(&reduced), outcomes(&full));
    }

    #[test]
    fn capped_potion_turn_retries_once_with_one_free_potion() {
        let _scope = scope();
        let mut s = fool_vs(&[(M::FrogKnight, 120)], &[], 0);
        s.player
            .potions
            .extend([K::FirePotion, K::ExplosiveAmpoule]);
        let ctx = FrontCtx::at_root(&s);
        let (w, nodes) = Walk::run(&s, ctx.clone(), 3, true);
        assert_eq!(w.free_cap, Some(1));
        assert!(!w.capped);
        assert_eq!(nodes, 4 + w.seen.len());
        assert!(w.ends.values().all(|l| l.line.len() <= 2));
        let (w, nodes) = Walk::run(&s, ctx, 1, true);
        assert!(w.capped);
        assert_eq!(nodes, 4);
    }

    #[test]
    fn a_potion_free_win_short_circuits() {
        let _s = scope();
        let mut s = armed(super::tests::basic_fight());
        set_hand(&mut s, &[C::StrikeFool, C::DefendFool]);
        s.player.energy = 2;
        enemy_mut(&mut s, 0).current_hp = 2;
        s.player.potions.push(K::BlockPotion);
        let w = walk(&s);
        assert!(!w.won.is_empty());
        let ctx = FrontCtx::at_root(&s);
        let (leaves, won, sure) = prune(&ctx, FrontMode::Exact, &w);
        assert!(sure && leaves.is_empty());
        let won = won.expect("won");
        assert_eq!(won.shape.pots, ctx.root_pots, "포션을 쓰지 않은 승리");
        // 지속 이득(재생)이 있으면 지금 방식.
        let owner = s.player.creature_uid.unwrap();
        sts2_core::card_effects::apply_power_to_creature(&mut s, owner, P::Regen, 2);
        let w = walk(&s);
        let (leaves, _, sure) = prune(&FrontCtx::at_root(&s), FrontMode::Exact, &w);
        assert!(!sure && !leaves.is_empty());
    }

    /// 시작 손패 그대로 여러 전투·시드에서 오라클 대조(조준 등 단조 파워 차이는
    /// `dominates`가 파워를 정확히 비교하므로 따로 센다).
    #[test]
    fn wave2_oracle_stress() {
        let _s = scope();
        let mut tot = (0, 0, 0);
        for (seed, roster) in [
            (1, vec![(M::Queen, 400), (M::TorchHeadAmalgam, 199)]),
            (2, vec![(M::TestSubject, 100)]),
            (3, vec![(M::Aeonglass, 300)]),
            (4, vec![(M::FrogKnight, 120)]),
        ] {
            let mut s = stress_fight(seed, &roster);
            s.player.potions.push(K::BlockPotion);
            let (w, legacy, exact, _) = fronts(&s);
            let (dropped, checked) = oracle(&s, &w, &exact, 100);
            tot.0 += dropped;
            tot.1 += checked;
            tot.2 += legacy.len() - exact.len().min(legacy.len());
        }
        eprintln!("  버린 {}, 확인 {}, 축소 {}", tot.0, tot.1, tot.2);
        assert_eq!(FrontMode::default(), FrontMode::Legacy);
        assert_eq!(FrontMode::parse("exact"), Ok(FrontMode::Exact));
        assert!(FrontMode::parse("x").is_err());
        assert!(tot.1 > 0);
    }

    // ── Phase 3: S-8 완전판 ──

    /// 루트 `s`에서 턴을 끝냈을 때 다음 적 턴에 방어도가 흡수하는 최대량.
    fn incoming(s: &CombatState) -> i32 {
        let mut p = front::project(s).expect("projection");
        front::set_block(&mut p, 999);
        front::block_need(&p).expect("verified need")
    }

    fn walk_with(s: &CombatState, ctx: &FrontCtx) -> Walk {
        let mut w = Walk::new(s, ctx.clone(), 50_000, true);
        w.walk(s, Phase::default(), 0);
        assert!(!w.capped);
        w
    }

    fn exact_of(ctx: &FrontCtx, w: &Walk) -> Vec<Leaf> {
        prune(ctx, FrontMode::Exact, w).0
    }

    fn upgraded(id: C) -> sts2_core::cards::Card {
        let mut c = card(id);
        assert!(c.upgrade_for(sts2_core::GameVersion::V0_114_0));
        c
    }

    /// 기본 픽스처(공격 의도)에서 들어올 피해를 적의 힘으로 12에 맞추고, 방어도
    /// 12에서 [타격, 수비+]를 1에너지로 고르는 루트.
    fn twelve_damage_turn() -> CombatState {
        let mut s = armed(super::tests::basic_fight());
        assert!(attacks_now(&s));
        set_hand(&mut s, &[C::StrikeFool]);
        sts2_core::card_effects::spawn_card_into_hand(&mut s, upgraded(C::DefendFool));
        s.player.energy = 1;
        let d0 = incoming(&s);
        if d0 != 12 {
            let foe = s.enemy_uids[0];
            sts2_core::card_effects::apply_power_to_creature(&mut s, foe, P::Strength, 12 - d0);
        }
        assert_eq!(incoming(&s), 12, "적 공격 피해 12 (조정 전 {d0})");
        front::set_block(&mut s, 12);
        s
    }

    #[test]
    fn full_block_clipping_caps_excess_block_on_attack_turns() {
        let _s = scope();
        let s = twelve_damage_turn();
        let ctx = FrontCtx::at_root(&s);
        assert!(ctx.block_full);
        assert!(!ctx.has(crate::turn_context::BLOCK_CARRIES));
        assert!(!ctx.has(crate::turn_context::BLOCK_READER_ENEMY_TURN));
        let w = walk_with(&s, &ctx);
        // 타격 잎(방어도 12)과 수비+ 잎(방어도 20)은 같은 그룹이고, 공통 상한 12로
        // 잘려 방어도 성분이 같게 비교된다.
        let leaf = |id: C| {
            w.ends
                .values()
                .find(|l| !l.auto && plays(l, &s, id))
                .expect("leaf")
        };
        let (strike, defend) = (leaf(C::StrikeFool), leaf(C::DefendFool));
        assert_eq!(strike.shape.group, defend.shape.group);
        let at = strike.shape.block_at.expect("projected");
        assert_eq!((strike.shape.feats[at], defend.shape.feats[at]), (12, 20));
        let feats = vec![strike.shape.feats.clone(), defend.shape.feats.clone()];
        let pots = [strike.shape.pots.as_slice(), defend.shape.pots.as_slice()];
        let states = [strike.state.clone(), defend.state.clone()];
        let cap = front::group_block_cap(&feats, &pots, at, &|k| front::project(&states[k]));
        assert_eq!(cap, Some(12), "방어도 12와 20은 모두 12로 비교된다");
        let exact = exact_of(&ctx, &w);
        let e = ends(&exact);
        assert_eq!(e.len(), 1, "수비+ 잎은 타격 잎에 지배된다");
        assert!(plays(e[0], &s, C::StrikeFool));
        let (dropped, checked) = oracle(&s, &w, &exact, 50);
        assert!(checked > 0 && dropped > 0);
        // 완전판을 끄면(축약판은 공격 턴에 걸리지 않는다) 수비+ 잎이 남는다.
        let mut off = ctx.clone();
        off.block_full = false;
        let exact_off = exact_of(&off, &walk_with(&s, &off));
        assert!(ends(&exact_off).iter().any(|l| plays(l, &s, C::DefendFool)));
        assert!(ends(&exact).len() < ends(&exact_off).len());
        eprintln!(
            "  S-8 완전판: 앞면 {} → {}, 오라클 버림 {dropped}/확인 {checked}",
            ends(&exact_off).len(),
            ends(&exact).len()
        );
        // 방어도가 피해 이하이면 자르지 않는다(방어도 4 → 4 대 12, 둘 다 남는다).
        let mut low = s.clone();
        front::set_block(&mut low, 4);
        let ctx_low = FrontCtx::at_root(&low);
        let w_low = walk_with(&low, &ctx_low);
        let exact_low = exact_of(&ctx_low, &w_low);
        assert!(ends(&exact_low).iter().any(|l| plays(l, &low, C::DefendFool)));
        assert!(ends(&exact_low).iter().any(|l| plays(l, &low, C::StrikeFool)));
        oracle(&low, &w_low, &exact_low, 50);
    }

    #[test]
    fn full_block_clipping_is_released_by_block_carry() {
        let _s = scope();
        let base = twelve_damage_turn();
        let carries: [(&str, fn(&mut CombatState)); 2] = [
            ("튼튼한 조임쇠", |s| {
                s.relics.push(sts2_core::Relic::new(
                    9.try_into().unwrap(),
                    sts2_core::RelicKind::SturdyClamp,
                ));
            }),
            ("바리케이드", |s| {
                let me = s.player.creature_uid.unwrap();
                sts2_core::card_effects::apply_power_to_creature(s, me, P::Barricade, 1);
            }),
        ];
        for (name, add) in carries {
            let mut s = base.clone();
            add(&mut s);
            let ctx = FrontCtx::at_root(&s);
            assert!(ctx.has(crate::turn_context::BLOCK_CARRIES), "{name}");
            let w = walk_with(&s, &ctx);
            let exact = exact_of(&ctx, &w);
            let e = ends(&exact);
            assert!(e.iter().any(|l| plays(l, &s, C::DefendFool)), "{name}: 방어도 잎이 남는다");
            assert!(e.iter().any(|l| plays(l, &s, C::StrikeFool)), "{name}");
            oracle(&s, &w, &exact, 50);
        }
    }

    #[test]
    fn full_block_clipping_oracle_stress() {
        let _s = scope();
        let mut tot = (0, 0, 0, 0);
        for (seed, roster, block) in [
            (5, vec![(M::Queen, 400), (M::TorchHeadAmalgam, 199)], 25),
            (6, vec![(M::TestSubject, 100)], 18),
            (7, vec![(M::Aeonglass, 300)], 30),
            (8, vec![(M::FrogKnight, 120)], 22),
        ] {
            let mut s = stress_fight(seed, &roster);
            s.player.potions.push(K::BlockPotion);
            front::set_block(&mut s, block);
            let ctx = FrontCtx::at_root(&s);
            let w = walk_with(&s, &ctx);
            let exact = exact_of(&ctx, &w);
            let mut off = ctx.clone();
            off.block_full = false;
            let exact_off = exact_of(&off, &w);
            let (dropped, checked) = oracle(&s, &w, &exact, 200);
            tot.0 += dropped;
            tot.1 += checked;
            tot.2 += exact_off.len();
            tot.3 += exact.len();
        }
        eprintln!(
            "  S-8 완전판 스트레스: 앞면 {} → {}, 오라클 버림 {} / 확인 {} (덮이지 않음 0)",
            tot.2, tot.3, tot.0, tot.1
        );
        assert!(tot.1 > 0);
        assert!(tot.3 <= tot.2);
    }

    // ── Phase 3: S-11 부분 순서 축소 ──

    /// 전체 전개와 S-11 전개가 같은 국면·잎에 닿는다.
    fn same_reach(full: &Walk, red: &Walk) {
        assert_eq!(
            full.seen.keys().collect::<BTreeSet<_>>(),
            red.seen.keys().collect::<BTreeSet<_>>(),
            "방문 국면"
        );
        assert_eq!(
            full.ends.keys().collect::<Vec<_>>(),
            red.ends.keys().collect::<Vec<_>>(),
            "종료 잎"
        );
        assert_eq!(
            full.chances.keys().collect::<Vec<_>>(),
            red.chances.keys().collect::<Vec<_>>(),
            "확률 잎"
        );
        assert_eq!(full.won.len(), red.won.len(), "승리 잎");
        let shapes = |w: &Walk, ctx: &FrontCtx| {
            let (leaves, won, _) = prune(ctx, FrontMode::Exact, w);
            let mut v: Vec<_> = leaves
                .iter()
                .chain(won.as_ref())
                .map(|l| (l.kind as u8, l.shape.group, l.shape.feats.clone(), l.shape.pots.clone()))
                .collect();
            v.sort();
            v
        };
        assert_eq!(shapes(full, &full.ctx), shapes(red, &red.ctx), "Wave 2 앞면");
    }

    fn por_pair(s: &CombatState) -> (Walk, Walk) {
        let ctx = FrontCtx::at_root(s);
        let mut off = ctx.clone();
        off.partial_order = false;
        let (full, red) = (walk_with(s, &off), walk_with(s, &ctx));
        assert!(!full.por.any());
        (full, red)
    }

    fn pure_hand() -> CombatState {
        let mut s = armed(super::tests::basic_fight_all_enemies());
        // 기본 픽스처의 꿰뚫림(공격 순서 민감)을 지운다.
        for i in 0..s.enemy_uids.len() {
            let ids = std::mem::take(&mut enemy_mut(&mut s, i).powers);
            enemy_mut(&mut s, i).powers = ids
                .into_iter()
                .filter(|p| s.powers.get_by_id(p.0).is_some_and(|w| w.kind != P::Impaled))
                .collect();
        }
        set_hand(&mut s, &[C::StrikeFool, C::StrikeFool, C::DefendFool, C::DefendFool]);
        for id in [C::StrikeFool, C::DefendFool] {
            sts2_core::card_effects::spawn_card_into_hand(&mut s, upgraded(id));
        }
        s.player.energy = 5;
        s
    }

    #[test]
    fn partial_order_skips_commuting_orders_and_keeps_the_front() {
        let _s = scope();
        let s = pure_hand();
        assert!(s.enemy_uids.len() >= 2);
        let pc = crate::turn_context::por_ctx(&s);
        assert!(pc.block && pc.attack, "{pc:?}");
        let (full, red) = por_pair(&s);
        assert!(red.por.any());
        same_reach(&full, &red);
        eprintln!(
            "  S-11: 국면 {} = {}, walk 호출 {} → {}, apply {} → {}",
            full.seen.len(),
            red.seen.len(),
            full.visits,
            red.visits,
            full.applies,
            red.applies
        );
        assert!(red.applies * 10 <= full.applies * 7, "간선 30% 이상 감소");
        assert!(red.visits * 10 <= full.visits * 7, "방문 호출 30% 이상 감소");
    }

    #[test]
    fn partial_order_turns_off_under_order_guards() {
        let _s = scope();
        let base = pure_hand();
        let relic = |k: sts2_core::RelicKind, counter: i32| {
            move |s: &mut CombatState| {
                let mut r = sts2_core::Relic::new(9.try_into().unwrap(), k);
                r.counter = counter;
                s.relics.push(r);
            }
        };
        let me = |k: P, n: i32| {
            move |s: &mut CombatState| {
                let me = s.player.creature_uid.unwrap();
                sts2_core::card_effects::apply_power_to_creature(s, me, k, n);
            }
        };
        // 두 교환을 모두 끄는 가드.
        let off: Vec<(&str, u64, Box<dyn Fn(&mut CombatState)>)> = vec![
            ("오르골", crate::turn_context::RELIC_FIRST, Box::new(relic(sts2_core::RelicKind::MusicBox, 0))),
            ("둔화", crate::turn_context::ENEMY_PLAY_REACTOR, Box::new(|s: &mut CombatState| {
                let foe = s.enemy_uids[0];
                sts2_core::card_effects::apply_power_to_creature(s, foe, P::Slow, 1);
            })),
            ("활력", crate::turn_context::LATCH_PENDING, Box::new(me(P::Vigor, 3))),
            ("쇠몽둥이 임박", crate::turn_context::RELIC_COUNT, Box::new(relic(sts2_core::RelicKind::IronClub, 2))),
        ];
        for (name, bit, add) in off {
            let mut s = base.clone();
            add(&mut s);
            assert!(TurnContext::at_root(&s).flags & bit != 0, "{name}: 비트");
            assert_eq!(crate::turn_context::por_ctx(&s), crate::turn_context::PorCtx::default(), "{name}");
            let (full, red) = por_pair(&s);
            assert!(!red.por.any(), "{name}: S-11 꺼짐");
            assert_eq!((full.visits, full.applies), (red.visits, red.applies), "{name}");
        }
        // 공격↔수비만 끄는 가드: 이 쌍에서 수리검(민첩)·편지 칼이 발동, 가시.
        let attack_off: Vec<(&str, Box<dyn Fn(&mut CombatState)>)> = vec![
            ("수리검 임박", Box::new(relic(sts2_core::RelicKind::Kunai, 2))),
            ("쌍절곤 임박", Box::new(relic(sts2_core::RelicKind::Nunchaku, 9))),
            ("가시", Box::new(|s: &mut CombatState| {
                for i in 0..s.enemy_uids.len() {
                    let foe = s.enemy_uids[i];
                    sts2_core::card_effects::apply_power_to_creature(s, foe, P::Thorns, 3);
                }
            })),
        ];
        for (name, add) in attack_off {
            let mut s = base.clone();
            add(&mut s);
            let pc = crate::turn_context::por_ctx(&s);
            assert!(pc.block && !pc.attack, "{name}: {pc:?}");
            let (full, red) = por_pair(&s);
            same_reach(&full, &red);
            assert!(red.applies < full.applies, "{name}");
        }
        // 수비↔수비만 끄는 가드: 스트레칭(첫 방어도 카드가 바뀜).
        let block_off: Vec<(&str, Box<dyn Fn(&mut CombatState)>)> = vec![
            ("스트레칭", Box::new(me(P::Stretch, 4))),
        ];
        for (name, add) in block_off {
            let mut s = base.clone();
            add(&mut s);
            let pc = crate::turn_context::por_ctx(&s);
            assert!(!pc.block && pc.attack, "{name}: {pc:?}");
            let (full, red) = por_pair(&s);
            same_reach(&full, &red);
            assert!(red.applies < full.applies, "{name}");
        }
        // 정밀화로 켜지는 경우(Phase 3 1부에서는 꺼졌다): 수량만 세는 유물, 쌍 밖의
        // 카운터, 화살 전용 풀 파워, 꿰뚫림, 처치 불가능한 사망 반응 적.
        let on: Vec<(&str, Box<dyn Fn(&mut CombatState)>)> = vec![
            ("벨벳 초커", Box::new(relic(sts2_core::RelicKind::VelvetChoker, 0))),
            ("수리검 먼 카운터", Box::new(relic(sts2_core::RelicKind::Kunai, 0))),
            ("표창 임박", Box::new(relic(sts2_core::RelicKind::Shuriken, 2))),
            ("장식용 부채 임박", Box::new(relic(sts2_core::RelicKind::OrnamentalFan, 2))),
            ("펜 촉 임박", Box::new(relic(sts2_core::RelicKind::PenNib, 9))),
            ("소리굽쇠 임박", Box::new(relic(sts2_core::RelicKind::TuningFork, 9))),
            ("붉은 해골", Box::new(relic(sts2_core::RelicKind::RedSkull, 0))),
            ("조준", Box::new(me(P::Aim, 3))),
            ("종지부", Box::new(me(P::Quietus, 2))),
        ];
        for (name, add) in on {
            let mut s = base.clone();
            add(&mut s);
            let pc = crate::turn_context::por_ctx(&s);
            assert!(pc.block && pc.attack, "{name}: {pc:?} {}", crate::turn_context::por_ctx_why(&s).1);
            let (full, red) = por_pair(&s);
            assert!(red.por.block && red.por.attack, "{name}");
            same_reach(&full, &red);
            assert!(red.applies < full.applies, "{name}");
        }
    }

    #[test]
    fn partial_order_attack_swap_follows_kill_reach() {
        let _s = scope();
        // 꿰뚫린 적(공격 교환 허용)과, 사망 반응이 있는 적을 처치할 수 있을 때만 끈다.
        let mut s = pure_hand();
        let foe = s.enemy_uids[0];
        sts2_core::card_effects::apply_power_to_creature(&mut s, foe, P::Impaled, 1);
        let pc = crate::turn_context::por_ctx(&s);
        assert!(pc.attack, "꿰뚫림: {pc:?} {}", crate::turn_context::por_ctx_why(&s).1);
        let (full, red) = por_pair(&s);
        same_reach(&full, &red);
        // 사망 반응(그렘린 뿔): 처치 불가능하면 켜짐, 처치 가능하면 꺼짐.
        let mut s = pure_hand();
        s.relics.push(sts2_core::Relic::new(9.try_into().unwrap(), sts2_core::RelicKind::GremlinHorn));
        for i in 0..s.enemy_uids.len() {
            enemy_mut(&mut s, i).current_hp = 200;
            enemy_mut(&mut s, i).max_hp = 200;
        }
        assert!(!crate::turn_context::kill_possible(&s));
        assert!(crate::turn_context::por_ctx(&s).attack);
        let (full, red) = por_pair(&s);
        same_reach(&full, &red);
        enemy_mut(&mut s, 0).current_hp = 5;
        assert!(crate::turn_context::kill_possible(&s));
        let pc = crate::turn_context::por_ctx(&s);
        assert!(pc.block && !pc.attack, "{pc:?}");
        let (full, red) = por_pair(&s);
        same_reach(&full, &red);
    }

    #[test]
    fn partial_order_stress_matches_the_full_walk() {
        let _s = scope();
        let mut tot = (0, 0, 0);
        for (seed, roster) in [
            (1, vec![(M::Queen, 400), (M::TorchHeadAmalgam, 199)]),
            (2, vec![(M::TestSubject, 100)]),
            (3, vec![(M::Aeonglass, 300)]),
            (4, vec![(M::FrogKnight, 120)]),
            (9, vec![(M::FrogKnight, 120), (M::FrogKnight, 120)]),
        ] {
            let mut s = stress_fight(seed, &roster);
            s.player.potions.push(K::BlockPotion);
            s.player.energy = 4;
            let (full, red) = por_pair(&s);
            same_reach(&full, &red);
            eprintln!(
                "  seed {seed}: {:?} apply {} → {}",
                crate::turn_context::por_ctx(&s),
                full.applies,
                red.applies
            );
            tot.0 += usize::from(red.por.any());
            tot.1 += full.applies;
            tot.2 += red.applies;
        }
        eprintln!("  S-11 스트레스: 켜짐 {}/5, apply {} → {}", tot.0, tot.1, tot.2);
        assert!(tot.0 > 0 && tot.2 < tot.1);
    }

    // ── Phase 3: S-9 적 턴 CRN 2단계 비교 ──

    /// S-9가 버린 종료 잎마다 그 지배자가 `dominance::dominates`로 지배하거나 같다.
    #[test]
    fn s9_drops_are_covered_by_the_oracle() {
        let _s = scope();
        let mut fixtures = vec![armed(super::tests::basic_fight()), pure_hand()];
        for (seed, roster) in [
            (1, vec![(M::Queen, 400), (M::TorchHeadAmalgam, 199)]),
            (2, vec![(M::TestSubject, 100)]),
            (3, vec![(M::Aeonglass, 300)]),
            (4, vec![(M::FrogKnight, 120)]),
            (9, vec![(M::FrogKnight, 120), (M::FrogKnight, 120)]),
        ] {
            let mut s = stress_fight(seed, &roster);
            s.player.potions.push(K::BlockPotion);
            s.player.energy = 4;
            fixtures.push(s);
        }
        let (mut inp, mut out, mut checked) = (0, 0, 0);
        for s in &fixtures {
            let mut ctx = FrontCtx::at_root(s);
            ctx.s9 = false;
            let w = walk_with(s, &ctx);
            let ends: Vec<Leaf> = prune(&ctx, FrontMode::Exact, &w)
                .0
                .into_iter()
                .filter(|l| l.kind == LeafKind::End)
                .collect();
            ctx.s9 = true;
            let shapes: Vec<&Shape> = ends.iter().map(|l| &l.shape).collect();
            let (keep, st) = front::s9_keep_with(&ctx, &shapes, &|i| ends[i].state.clone(), 0, f64::INFINITY);
            assert_eq!(keep.len() + st.drops.len(), ends.len());
            for &(_, j) in &st.drops {
                assert!(keep.contains(&j) || st.drops.iter().any(|&(x, _)| x == j));
            }
            let pairs: Vec<(Leaf, Leaf)> = st.drops.iter().map(|&(i, j)| (ends[i].clone(), ends[j].clone())).collect();
            let (c, fail) = s9_oracle(s, &pairs, usize::MAX);
            assert_eq!(fail, 0, "S-9 오라클 위반");
            inp += ends.len();
            out += keep.len();
            checked += c;
        }
        eprintln!("  S-9: 종료 앞면 {inp} → {out}, 오라클 확인 {checked}");
    }

    fn stress_fight(seed: i32, roster: &[(M, i32)]) -> CombatState {
        use sts2_content::monster_dispatch::MonsterSpawnArgs;
        sts2_advisor::serve::install_engine();
        let mut rs = sts2_core::RunState {
            current_hp: 70,
            max_hp: 80,
            rng: sts2_core::run_rng_set::RunRngSet::new(seed),
            character_id: sts2_core::potions::CharacterId::Fool,
            game_version: sts2_core::GameVersion::V0_114_0,
            ..sts2_core::RunState::default()
        };
        sts2_content::run_callbacks::populate_starter_deck(&mut rs, sts2_core::potions::CharacterId::Fool);
        let roster: Vec<_> = roster.iter().map(|&(k, hp)| (k, MonsterSpawnArgs::None, hp)).collect();
        let mut s = sts2_content::run_bridge::enter_combat_from_roster(&rs, &roster, sts2_core::RoomType::Boss);
        s.player.potions.clear();
        s.player.potion_slot_indices.clear();
        armed(s)
    }
}
