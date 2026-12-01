//! 세그먼트 탐색 앞면 Wave 2 (`experiments/advisor/combat_search_optimization_catalog.md`
//! S-3–S-8, C-3, R-3).
//!
//! 잎 하나를 "단조 비교 성분"([`Shape::feats`], 포션 다중집합)과 "정확히 같아야
//! 하는 나머지"([`Residual`])로 나눈다. 앞면은 같은 잔여끼리만 성분 ≥와 포션 ⊇로
//! 비교한다. 그룹은 잔여의 해시이고, 실제로 버리기 전에는 잔여 전체를 `==`로 한
//! 번 더 확인하므로 해시가 빠뜨린 필드가 있어도 잘못 버리지 않는다.
//!
//! * S-3: 종료 잎은 사본에서 `end_turn_phase(0)`, `(1)`을 돌린 투영 상태에서
//!   비교한다(RNG 지문 불변, 선택 화면 없음일 때만; 아니면 원래 상태).
//! * S-4: 잔여 = 비교 성분을 0으로 지운 정규형(`replay::canon`, 투영이면
//!   `dominance::canon2`) + 성분 밖 파워 목록 + 적 AI + 생존 패턴·임계 버킷.
//! * S-5: 적 성분은 적별(합산 아님). 위치 의존 가드가 없으면 동형 적끼리
//!   정렬한다. 죽은 적은 성분 0, 기록 전체는 잔여.
//! * S-6: 포션은 그룹에서 빼고 다중집합 ⊇로 비교(엔트로피의 영액 등
//!   엔트로피의 영액이 벨트에 있으면 잔여).
//! * S-8 축약판: 공격 의도가 없고 이월·판독이 없으면, 그룹 대표 하나로 적 턴을
//!   방어도 999 대 0으로 돌려 결과가 같을 때 방어도 성분을 0으로 본다.
//! * S-8 완전판: 공격 턴에도 이월·판독이 없으면, 잎마다 적 턴을 방어도 999로
//!   [`S8_WORLDS`]세계 돌려 실제 흡수량의 최대 D를 재고, 같은 세계를 방어도 D로
//!   다시 돌려 결과가 같을 때만 D를 쓴다([`block_need`]). 그룹 공통 상한
//!   T = max D로 방어도 성분을 `min(방어도, T)`로 잘라 비교한다([`group_block_cap`]).
//! * C-3, R-3: 조준·다음 턴 에너지·손 보존·다음 턴 방어도는 단조 성분, 에너지는
//!   이월될 때(또는 투영 전 잎)만 성분.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use sts2_core::{cards::CardId, CombatPhase, CombatState, Intent, PowerKind as P, StepResult};

use crate::turn_context::{
    TurnContext, BLOCK_CARRIES, BLOCK_READER_ENEMY_TURN, ENEMY_POSITIONAL, ENERGY_CARRIES,
    PERSISTENT_GAIN,
};

/// 어느 앞면으로 잎을 줄이나.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FrontMode {
    /// Wave 1까지의 앞면(`segment::group_key`/`segment::features`).
    #[default]
    Legacy,
    /// Wave 2 앞면(이 모듈): 종료·확률·승리 잎 모두.
    Exact,
    /// 종료 잎(S-3–S-8)과 승리 잎(S-7)은 Wave 2, 확률 잎은 Wave 1 비교. 확률 잎은
    /// 턴 중간 상태라 투영으로 줄지 않고, 잔여를 정확히 맞추면 앞면이 커진다
    /// (Wave 1이 무시하던 래치·집계 차이). 실측 비교용 옵션.
    Hybrid,
}

impl FrontMode {
    /// 잎마다 Wave 2 모양(투영)을 계산해야 하나.
    #[must_use]
    pub fn needs_shapes(self) -> bool {
        self != Self::Legacy
    }

    /// `legacy`, `hybrid`, `exact`.
    ///
    /// # Errors
    ///
    /// 다른 이름.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "legacy" => Ok(Self::Legacy),
            "hybrid" => Ok(Self::Hybrid),
            "exact" => Ok(Self::Exact),
            o => Err(format!("front mode legacy|hybrid|exact, not {o}")),
        }
    }
}

/// 잎을 어떤 상태에서 비교하나.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Basis {
    /// 종료 잎, 턴 종료 투영 위.
    #[default]
    Projected,
    /// 종료 잎, 투영 불가(또는 턴을 스스로 끝낸 수 뒤).
    EndRaw,
    /// 확률 잎(굴림 전 상태).
    Chance,
    /// 승리 잎.
    Won,
}

/// 결정(루트)마다 한 번 계산하는 앞면 문맥.
#[derive(Clone, Debug)]
pub struct FrontCtx {
    pub flags: u64,
    /// 버린 더미 순서를 읽는 것이 없다(`order_is_observable`의 부정).
    pub relax: bool,
    /// 루트의 포션(석화된 두꺼비의 돌 제외, 정렬).
    pub root_pots: Vec<String>,
    /// 조준을 단조 성분으로 본다(빗발치는 사격이 전투에 없음).
    aim_monotone: bool,
    /// 엔트로피의 영액이 벨트에 있다: 빈 슬롯이 다시 차므로 포션은 잔여(S-6 가드).
    refills: bool,
    /// S-8 완전판(공격 턴 방어도 클리핑)을 쓴다.
    pub block_full: bool,
    /// S-11 부분 순서 축소를 쓴다.
    pub partial_order: bool,
    /// S-9 적 턴 CRN 2단계 비교를 쓴다.
    pub s9: bool,
}

impl FrontCtx {
    #[must_use]
    pub fn at_root(s: &CombatState) -> Self {
        Self {
            flags: TurnContext::at_root(s).flags,
            relax: !sts2_mcts::dominance::order_is_observable(s),
            root_pots: counted_potions(s),
            aim_monotone: !s.cards.iter().any(|c| c.card_id == CardId::RainShot),
            refills: s
                .player
                .potions
                .contains(&sts2_core::potions::PotionKind::EntropicBrew),
            block_full: s8_full_enabled(),
            partial_order: s11_enabled(),
            s9: s9_enabled(),
        }
    }

    #[must_use]
    pub fn has(&self, flag: u64) -> bool {
        self.flags & flag != 0
    }

    fn player_mono(&self) -> &'static [P] {
        const BASE: &[P] = &[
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
            P::EnergyNextTurn,
            P::RetainHand,
            P::BlockNextTurn,
        ];
        const WITH_AIM: &[P] = &[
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
            P::EnergyNextTurn,
            P::RetainHand,
            P::BlockNextTurn,
            P::Aim,
        ];
        if self.aim_monotone {
            WITH_AIM
        } else {
            BASE
        }
    }
}

/// 살아 있는 적의 단조 파워와 방향(+1: 많을수록 좋음).
const ENEMY_MONO: &[(P, i32)] = &[
    (P::Strength, -1),
    (P::Vulnerable, 1),
    (P::Weak, 1),
    (P::Poison, 1),
    (P::Doom, 1),
    (P::Demise, 1),
    (P::Shrink, 1),
    (P::DislikeYou, 1),
];
/// 적 하나의 성분 수: −HP, −방어도, 단조 파워.
const PER_ENEMY: usize = 3 + ENEMY_MONO.len();

/// 적 턴에 가서야 자기 HP를 읽는 몬스터의 임계값(S-5 b, `dominance::THRESHOLD_MONSTERS`).
const THRESHOLD_MONSTERS: &[(&str, fn(i32, i32) -> bool)] =
    &[("FrogKnight", |hp, max| hp < max / 2)];

/// 앞면 비교에 쓰는 잎의 모양.
#[derive(Clone, Debug, Default)]
pub struct Shape {
    pub basis: Basis,
    /// 잔여 해시(같은 그룹끼리만 비교).
    pub group: u64,
    /// 높을수록 좋은 성분.
    pub feats: Vec<i32>,
    /// 남은 포션(석화된 두꺼비의 돌 제외, 정렬).
    pub pots: Vec<String>,
    /// 플레이어 방어도가 `feats`의 몇 번째인가(투영 잎만: S-8 대상).
    pub block_at: Option<usize>,
    /// 살아 있는 적 모두 이번 턴 공격 의도가 없다.
    pub no_attack: bool,
    pub hp: i32,
}

/// 정확히 같아야 하는 나머지.
#[derive(Debug, PartialEq, Eq)]
pub struct Residual {
    state: CombatState,
    powers: Vec<Vec<String>>,
    ai: Vec<String>,
    extra: Vec<i64>,
}

/// 잎을 비교할 상태: 종료 잎은 투영, 아니면 그대로.
#[must_use]
pub fn compared_state(s: &CombatState, basis: Basis) -> (std::borrow::Cow<'_, CombatState>, Basis) {
    if basis == Basis::Projected {
        if let Some(p) = project(s) {
            return (std::borrow::Cow::Owned(p), Basis::Projected);
        }
        return (std::borrow::Cow::Borrowed(s), Basis::EndRaw);
    }
    (std::borrow::Cow::Borrowed(s), basis)
}

/// S-3: `s`(턴 종료 직전) 사본에서 턴 종료 1·2단계를 돌린 상태. RNG를 쓰거나
/// 선택 화면이 열리거나 전투가 끝나면 `None`.
#[must_use]
pub fn project(s: &CombatState) -> Option<CombatState> {
    if s.is_over || s.phase != CombatPhase::PlayerPlayPhase || s.pending_choice.is_some() {
        return None;
    }
    let fp = sts2_mcts::values::rng_fingerprint(s);
    let mut c = s.clone();
    let ok = std::panic::catch_unwind(AssertUnwindSafe(|| {
        (0..2).all(|ph| {
            matches!(
                sts2_core::combat_loop::end_turn_phase(&mut c, ph),
                StepResult::Advanced
            ) && !c.is_over
                && c.pending_choice.is_none()
        })
    }))
    .unwrap_or(false);
    (ok && sts2_mcts::values::rng_fingerprint(&c) == fp).then_some(c)
}

/// 석화된 두꺼비가 있으면 포션 모양 돌을 뺀 포션, 정렬.
#[must_use]
pub fn counted_potions(s: &CombatState) -> Vec<String> {
    let mut v = crate::dominance::counted_potions(s);
    v.sort_unstable();
    v
}

/// `b`의 포션 다중집합이 `a`의 것을 포함한다(둘 다 정렬).
#[must_use]
pub fn pots_superset(b: &[String], a: &[String]) -> bool {
    let mut i = 0;
    for x in a {
        while i < b.len() && b[i] < *x {
            i += 1;
        }
        if i >= b.len() || b[i] != *x {
            return false;
        }
        i += 1;
    }
    true
}

fn live(c: &sts2_core::Creature) -> bool {
    c.current_hp > 0 && !c.is_beaten_sentinel()
}

fn power_line(s: &CombatState, id: sts2_core::PowerUid, aeonglass: bool) -> Option<(P, String)> {
    s.powers.get_by_id(id.0).map(|w| {
        let mut w = *w;
        w.id = std::num::NonZeroU32::MIN;
        if aeonglass && w.kind == P::WitheringPresence { w.counter = 0; }
        (w.kind, format!("{w:?}"))
    })
}

fn amount(s: &CombatState, ids: &[sts2_core::PowerUid], k: P) -> i32 {
    ids.iter()
        .filter_map(|p| s.powers.get_by_id(p.0))
        .filter(|p| p.kind == k)
        .map(|p| p.amount)
        .sum()
}

fn attacks(i: Option<&Intent>) -> bool {
    !matches!(
        i,
        Some(
            Intent::Defend { .. }
                | Intent::Buff { .. }
                | Intent::Debuff { .. }
                | Intent::DebuffStrong
                | Intent::Sleep
                | Intent::Stun
                | Intent::StatusCard
                | Intent::Summon
                | Intent::Heal
                | Intent::Escape
        )
    )
}

/// 잎의 모양과 잔여(비교할 상태 `t`, 그 기준 `basis`).
#[must_use]
pub fn view(ctx: &FrontCtx, t: &CombatState, basis: Basis) -> (Shape, Residual) {
    let player = t.player.creature_uid.map(|u| u.0);
    let pmono = ctx.player_mono();
    // ── 성분 ──
    let mut feats = vec![t.player.current_hp, t.player.max_hp, t.player.block];
    let block_at = (basis == Basis::Projected).then_some(2);
    if basis != Basis::Projected || ctx.has(ENERGY_CARRIES) {
        feats.push(t.player.energy);
    }
    feats.push(i32::from(t.player.stars));
    feats.push(i32::from(t.player.orbs.capacity));
    for &k in pmono {
        feats.push(t.player_power_amount(k));
    }
    // ── 파워 목록(성분 밖) ──
    let mut powers: Vec<Vec<String>> = Vec::new();
    let mut sig: Vec<Option<String>> = Vec::new();
    let mut comps: Vec<[i32; PER_ENEMY]> = Vec::new();
    let mut alive_mask = 0u64;
    let mut buckets = 0u64;
    let mut ai = Vec::new();
    let mut no_attack = true;
    for c in &t.creatures {
        let is_player = Some(c.id) == player;
        let is_live = !is_player && live(c);
        let list: Vec<String> = c
            .powers
            .iter()
            .filter_map(|&p| power_line(t, p, is_live && t.allies.is_empty() && c.species == Some(sts2_core::MonsterKind::Aeonglass)))
            .filter(|(k, _)| {
                !(is_player && pmono.contains(k)
                    || is_live && ENEMY_MONO.iter().any(|(m, _)| m == k))
            })
            .map(|(_, s)| s)
            .collect();
        powers.push(list);
    }
    powers.push(
        t.player
            .powers
            .iter()
            .filter_map(|&p| power_line(t, p, false))
            .filter(|(k, _)| !pmono.contains(k))
            .map(|(_, s)| s)
            .collect(),
    );
    for a in &t.allies {
        powers.push(
            a.powers
                .iter()
                .filter_map(|&p| power_line(t, p, false))
                .map(|(_, s)| s)
                .collect(),
        );
    }
    for (slot, u) in t.enemy_uids.iter().enumerate() {
        let Some(c) = sts2_core::creature_by_id(&t.creatures, u.0) else {
            sig.push(None);
            comps.push([0; PER_ENEMY]);
            continue;
        };
        let a = format!("{:?}", c.ai);
        if live(c) {
            if slot < 64 {
                alive_mask |= 1 << slot;
            }
            no_attack &= !attacks(c.intent.as_ref());
            for (m, below) in THRESHOLD_MONSTERS {
                if c.monster_id.0 == *m && below(c.current_hp, c.max_hp) && slot < 64 {
                    buckets |= 1 << slot;
                }
            }
            let mut v = [0; PER_ENEMY];
            v[0] = -c.current_hp;
            v[1] = -c.block;
            for (i, &(k, dir)) in ENEMY_MONO.iter().enumerate() {
                v[2 + i] = dir * amount(t, &c.powers, k);
            }
            if t.allies.is_empty() && c.species == Some(sts2_core::MonsterKind::Aeonglass) {
                v[PER_ENEMY - 1] = -c.powers.iter().filter_map(|p| t.powers.get_by_id(p.0))
                    .find(|p| p.kind == P::WitheringPresence).map_or(0, |p| p.counter);
            }
            comps.push(v);
            let own = t.creatures.iter().position(|x| x.id == c.id).map(|i| &powers[i]);
            sig.push(Some(format!(
                "{}|{}|{:?}|{:?}|{a}|{own:?}",
                c.monster_id.0, c.max_hp, c.intent, c.intent_history
            )));
        } else {
            comps.push([0; PER_ENEMY]);
            sig.push(None);
        }
        ai.push(a);
    }
    // S-5 (c): 동형 적은 정렬한 순서로 성분을 놓는다.
    if !ctx.has(ENEMY_POSITIONAL) {
        let n = comps.len();
        let mut done = vec![false; n];
        for i in 0..n {
            if done[i] || sig[i].is_none() {
                continue;
            }
            let class: Vec<usize> = (i..n).filter(|&j| sig[j] == sig[i]).collect();
            for &j in &class {
                done[j] = true;
            }
            if class.len() > 1 {
                let mut vs: Vec<[i32; PER_ENEMY]> = class.iter().map(|&j| comps[j]).collect();
                vs.sort_unstable_by(|a, b| b.cmp(a));
                for (&j, v) in class.iter().zip(vs) {
                    comps[j] = v;
                }
            }
        }
    }
    for v in &comps {
        feats.extend_from_slice(v);
    }
    // ── 잔여 ──
    // 파충류 장식·벨트 버클의 효과는 성분(힘·민첩)에 남아 ⊇ 비교가 건전하다.
    let reactor = ctx.refills;
    let mut extra = vec![basis as i64, alive_mask as i64, buckets as i64];
    // S-5 (d): 붉은 해골·고깃덩어리의 50% 경계.
    if t.relics.owns(sts2_core::RelicKind::RedSkull)
        || t.relics.owns(sts2_core::RelicKind::MeatOnTheBone)
    {
        extra.push(i64::from(t.player.current_hp * 2 <= t.player.max_hp));
    }
    // 어둠 구체는 HP가 가장 낮은 적에게 터진다.
    if t.player
        .orbs
        .slots
        .iter()
        .any(|o| matches!(o, sts2_core::Orb::Dark { .. }))
        && alive_mask.count_ones() > 1
    {
        let low = t
            .enemy_uids
            .iter()
            .enumerate()
            .filter_map(|(i, u)| sts2_core::creature_by_id(&t.creatures, u.0).map(|c| (i, c)))
            .filter(|(_, c)| live(c))
            .min_by_key(|(i, c)| (c.current_hp, *i))
            .map_or(-1, |(i, _)| i as i64);
        extra.push(low);
    }
    let mut state = if basis == Basis::Projected {
        let mut c = crate::dominance::canon2(t, ctx.relax);
        // 적 턴의 사망 반응(여왕의 융합체 감시 등)이 읽는다.
        c.combat_log
            .newly_dead_this_turn
            .clone_from(&t.combat_log.newly_dead_this_turn);
        c
    } else {
        let mut c = crate::replay::canon(t, ctx.relax);
        c.combat_log.card_play_log.clear();
        c
    };
    state.energy_wasted = 0;
    // 풀 상태는 첫 사용 때 만들어지고, 기본 화살 칸도 그때 생긴다
    // (`fool::fool_mut`, `fool::shoot_slot_pending`): 아직 없는 것과 같다.
    sts2_core::fool::sync_shoot_slot(&mut state);
    if state
        .player
        .fool
        .as_deref()
        .is_some_and(|f| *f == sts2_core::fool::FoolState::default())
    {
        state.player.fool = None;
    }
    let p = &mut state.player;
    p.current_hp = 0;
    p.max_hp = 0;
    p.block = 0;
    p.energy = 0;
    p.stars = 0;
    p.orbs.capacity = 0;
    if !reactor {
        p.potions.clear();
        p.potion_slot_indices.clear();
    }
    for c in &mut state.creatures {
        if Some(c.id) == player || !c.is_beaten_sentinel() {
            c.current_hp = 0;
            c.block = 0;
            if Some(c.id) == player {
                c.max_hp = 0;
            }
        }
    }
    let res = Residual {
        state,
        powers,
        ai,
        extra,
    };
    let mut h = DefaultHasher::new();
    sts2_core::chance_outcome_hash(&res.state).hash(&mut h);
    res.powers.hash(&mut h);
    res.ai.hash(&mut h);
    res.extra.hash(&mut h);
    format!("{:?}", res.state.relics.iter().collect::<Vec<_>>()).hash(&mut h);
    format!("{:?}", res.state.player.fool).hash(&mut h);
    if basis != Basis::Projected {
        TurnContext::key_of(t).hash(&mut h);
    }
    let shape = Shape {
        basis,
        group: h.finish(),
        feats,
        pots: counted_potions(t),
        block_at,
        no_attack,
        hp: t.player.current_hp,
    };
    (shape, res)
}

/// 잎 상태 `s`(종료 잎은 턴 종료 직전)의 모양.
#[must_use]
pub fn shape(ctx: &FrontCtx, s: &CombatState, basis: Basis) -> Shape {
    let (t, b) = compared_state(s, basis);
    view(ctx, &t, b).0
}

/// 잎 상태 `s`의 잔여(그룹 대조용).
#[must_use]
pub fn residual(ctx: &FrontCtx, s: &CombatState, basis: Basis) -> Residual {
    let (t, b) = compared_state(s, basis);
    view(ctx, &t, b).1
}

/// 플레이어 방어도를 `b`로 둔다(플레이어 생명체 사본도 함께).
pub fn set_block(s: &mut CombatState, b: i32) {
    s.player.block = b;
    if let Some(p) = s.player.creature_uid {
        if let Some(c) = s.creatures.iter_mut().find(|c| c.id == p.0) {
            c.block = b;
        }
    }
}

/// 적 턴 결과의 서명(방어도를 0으로 지운 정규형, 파워, 적 AI).
type TurnSig = (CombatState, String, Vec<String>);

/// 투영 상태 `p`에서 방어도를 `blk`로 두고 세계 `e`로 재시드해 적 턴을 돌린
/// 상태(다음 플레이어 턴 시작 직전까지, 방어도는 0으로 지움)와 남은 방어도.
fn enemy_turn_raw(p: &CombatState, blk: i32, e: u64) -> Option<(CombatState, i32)> {
    let mut s = p.clone();
    set_block(&mut s, blk);
    crate::dominance::reseed(&mut s, crate::dominance::mix(0x5E8_B10C, e));
    let ok = std::panic::catch_unwind(AssertUnwindSafe(|| {
        (2..sts2_core::combat_loop::END_TURN_PHASE_COUNT - 1).all(|ph| {
            matches!(
                sts2_core::combat_loop::end_turn_phase(&mut s, ph),
                StepResult::Advanced
            ) && !s.is_over
                && s.pending_choice.is_none()
        })
    }))
    .unwrap_or(false);
    if !ok {
        return None;
    }
    let left = s.player.block;
    set_block(&mut s, 0);
    Some((s, left))
}

/// 투영 상태 `p`에서 방어도를 `blk`로 두고 세계 `e`로 재시드해 적 턴을 돌린다
/// (다음 플레이어 턴 시작 직전까지). 결과 서명과 남은 방어도.
fn enemy_turn(p: &CombatState, blk: i32, e: u64) -> Option<(TurnSig, i32)> {
    let mut s = p.clone();
    set_block(&mut s, blk);
    crate::dominance::reseed(&mut s, crate::dominance::mix(0x5E8_B10C, e));
    let ok = std::panic::catch_unwind(AssertUnwindSafe(|| {
        (2..sts2_core::combat_loop::END_TURN_PHASE_COUNT - 1).all(|ph| {
            matches!(
                sts2_core::combat_loop::end_turn_phase(&mut s, ph),
                StepResult::Advanced
            ) && !s.is_over
                && s.pending_choice.is_none()
        })
    }))
    .unwrap_or(false);
    if !ok {
        return None;
    }
    let left = s.player.block;
    set_block(&mut s, 0);
    let ai = s
        .creatures
        .iter()
        .map(|c| format!("{:?}", c.ai))
        .collect();
    let pv = crate::replay::power_view(&s);
    Some(((crate::replay::canon(&s, false), pv, ai), left))
}

/// S-8 축약판: 투영 상태 `p`에서 적 턴을 방어도 999와 0으로 돌려(재시드 세 번)
/// 방어도 말고 모두 같으면 이번 적 턴에 방어도는 쓸모없다.
#[must_use]
pub fn block_moot(p: &CombatState) -> bool {
    (0..3u64).all(|e| match (enemy_turn(p, 999, e), enemy_turn(p, 0, e)) {
        (Some((a, _)), Some((b, _))) => a == b,
        _ => false,
    })
}

/// S-8 완전판의 세계 수. 적 공격 피해는 의도·힘·약화·취약으로 정해지고 RNG는
/// 대개 다음 의도에만 쓰이지만, 무작위 피해·반응이 있으면 세계마다 소모량이
/// 달라 최대를 쓰고 검증도 세계마다 한다.
pub const S8_WORLDS: u64 = 4;

/// 방어도가 넘칠 만큼 큰 값(적 턴 최대 흡수량 측정용).
const BIG_BLOCK: i32 = 999;

/// S-8 완전판: 투영 상태 `p`(방어도 b)에서 다음 적 턴에 방어도가 실제로 흡수하는
/// 최대량 D. 방어도 999로 [`S8_WORLDS`]세계를 돌려 소모량의 최대를 D로 두고, 같은
/// 세계를 방어도 D로 다시 돌려 (방어도 말고) 결과가 모두 같을 때만 `Some(D)`.
/// D ≥ b(자를 것이 없음)이거나, 실행이 끊기거나(전투 종료·선택 화면), 어느
/// 세계에서든 결과가 다르면(방어도 판독·피해 증가 반응) `None`이다.
#[must_use]
pub fn block_need(p: &CombatState) -> Option<i32> {
    let b = p.player.block;
    if b <= 0 {
        return None;
    }
    // 같은 사본·같은 시드에서 방어도만 다른 두 실행이므로 정규형 서명 대신 방어도를
    // 0으로 지운 전체 상태를 그대로 비교한다(서명보다 엄격하다: 더 보수적).
    let mut big = Vec::new();
    let mut need = 0;
    for e in 0..S8_WORLDS {
        let (sig, left) = enemy_turn_raw(p, BIG_BLOCK, e)?;
        need = need.max(BIG_BLOCK - left);
        if need >= b {
            return None;
        }
        big.push(sig);
    }
    for (e, sig) in (0..S8_WORLDS).zip(&big) {
        let (s, _) = enemy_turn_raw(p, need, e)?;
        if s != *sig {
            return None;
        }
    }
    Some(need)
}

/// S-11 부분 순서 축소 켜짐(`STS2_SEG_S11=off`로 끈다: A/B 계측용).
#[must_use]
pub fn s11_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("STS2_SEG_S11").map_or(true, |v| v != "off"))
}

/// S-9 적 턴 CRN 2단계 비교 켜짐(`STS2_SEG_S9=on`으로 켠다; 기본 꺼짐).
///
/// 기본 꺼짐의 근거(W1 시드 0–2, 266턴, `turn_space --front-only`, 2026-11-30):
/// 종료 앞면 > 64인 65턴에서 앞면 15,577 → 15,059(−3.3%), 지연 합계 928ms(턴당
/// 평균 +14ms, 최대 +103ms), 오라클 위반 0/205. 줄인 잎 518개의 평가 비용(잎당
/// 약 66µs, 약 34ms)보다 S-9 비용이 커서 속도 이득이 없고, 앞면 축소도 5% 미만이다.
#[must_use]
pub fn s9_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("STS2_SEG_S9").is_ok_and(|v| v == "on"))
}

/// S-9를 거는 종료 앞면 크기의 하한(`STS2_SEG_S9_MIN`, 기본 64: 이보다 커야 건다).
#[must_use]
pub fn s9_min() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("STS2_SEG_S9_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(64)
    })
}

/// S-9의 결정당 시간 예산(ms, `STS2_SEG_S9_MS`, 기본 50). 넘기면 남은 잎은
/// 적 턴을 돌리지 않고 그대로 둔다(버리지도, 지배자로 쓰지도 않음: 건전).
#[must_use]
pub fn s9_budget_ms() -> f64 {
    static N: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("STS2_SEG_S9_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(50.0)
    })
}

/// S-9의 CRN 세계 수.
pub const S9_WORLDS: u64 = 2;

/// 투영 상태 `p`에서 세계 `e`(S-9 전용 소금)로 재시드해 적 턴을 끝까지(다음
/// 플레이어 턴 시작 직전) 돌린 상태. 전투가 끝나거나 선택 화면이 열리면 `None`.
fn s9_enemy_turn(p: &CombatState, e: u64) -> Option<CombatState> {
    let mut s = p.clone();
    crate::dominance::reseed(&mut s, crate::dominance::mix(0x59C2_0B5E, e));
    let ok = std::panic::catch_unwind(AssertUnwindSafe(|| {
        (2..sts2_core::combat_loop::END_TURN_PHASE_COUNT - 1).all(|ph| {
            matches!(
                sts2_core::combat_loop::end_turn_phase(&mut s, ph),
                StepResult::Advanced
            ) && !s.is_over
                && s.pending_choice.is_none()
        })
    }))
    .unwrap_or(false);
    ok.then_some(s)
}

/// S-9 한 번의 기록.
#[derive(Clone, Debug, Default)]
pub struct S9Stats {
    /// 걸었나(앞면이 하한을 넘었나).
    pub ran: bool,
    pub input: usize,
    pub output: usize,
    /// 적 턴을 돌린 잎(예산 안).
    pub posted: usize,
    pub ms: f64,
    /// (버린 잎, 그것을 지배한 잎) 번호.
    pub drops: Vec<(usize, usize)>,
}

/// S-9: 투영 종료 잎마다 적 턴을 같은 시드 [`S9_WORLDS`]세계로 돌리고, 모든 세계에서
/// 다른 잎이 `dominance::checkpoint2`로 이상(플레이어 HP·포션 ≥, 적 HP·방어도 ≤,
/// 나머지 같음)이면 버린다(같으면 앞의 것). 앞면 그룹이 달라도 비교한다(적 턴이
/// 차이를 지우는 경우: 만료 파워·남는 방어도 등). 후보 쌍은 적 턴 뒤 상태의
/// 모양([`view`])으로 거른다(같은 그룹, 성분 ≥, 포션 ⊇). 오라클
/// (`dominance::dominates`)의 가드(`guard`: 맞으면 반응하는 적을 더 때림, 처치 반응,
/// HP 경계)도 턴 종료와 적 턴 뒤에 똑같이 건다. 버린 잎의 지배자는
/// 남은 잎이거나 남은 잎에 지배된다(전순서 아닌 준순서의 극대 원소가 남음).
pub fn s9_keep(
    ctx: &FrontCtx,
    shapes: &[&Shape],
    src: &dyn Fn(usize) -> Arc<CombatState>,
) -> (Vec<usize>, S9Stats) {
    s9_keep_with(ctx, shapes, src, s9_min(), s9_budget_ms())
}

/// [`s9_keep`]의 하한(`min`: 앞면이 이보다 커야 건다)과 예산(ms)을 직접 준다.
pub fn s9_keep_with(
    ctx: &FrontCtx,
    shapes: &[&Shape],
    src: &dyn Fn(usize) -> Arc<CombatState>,
    min: usize,
    budget: f64,
) -> (Vec<usize>, S9Stats) {
    let t0 = std::time::Instant::now();
    let n = shapes.len();
    let mut st = S9Stats {
        input: n,
        output: n,
        ..S9Stats::default()
    };
    let all: Vec<usize> = (0..n).collect();
    if !ctx.s9 || n <= min {
        return (all, st);
    }
    st.ran = true;
    // 잎마다 세계별 (적 턴 뒤 상태, 모양).
    let mut post: Vec<Option<Vec<(CombatState, Shape)>>> = Vec::with_capacity(n);
    for i in 0..n {
        if t0.elapsed().as_secs_f64() * 1e3 > budget || shapes[i].basis != Basis::Projected {
            post.push(None);
            continue;
        }
        let got = project(&src(i)).and_then(|p| {
            (0..S9_WORLDS)
                .map(|e| {
                    s9_enemy_turn(&p, e).map(|t| {
                        let sh = view(ctx, &t, Basis::Projected).0;
                        (t, sh)
                    })
                })
                .collect::<Option<Vec<_>>>()
        });
        st.posted += usize::from(got.is_some());
        post.push(got);
    }
    // 후보: 모든 세계에서 같은 그룹. 그룹 키 = 세계별 그룹 해시.
    let mut by: std::collections::BTreeMap<Vec<u64>, Vec<usize>> = std::collections::BTreeMap::new();
    for (i, p) in post.iter().enumerate() {
        if let Some(v) = p {
            by.entry(v.iter().map(|(_, s)| s.group).collect()).or_default().push(i);
        }
    }
    let mut dropped = vec![false; n];
    for idx in by.into_values() {
        if idx.len() < 2 {
            continue;
        }
        for &i in &idx {
            let pi = post[i].as_ref().expect("posted");
            let dom = idx.iter().copied().find(|&j| {
                if j == i {
                    return false;
                }
                let pj = post[j].as_ref().expect("posted");
                let mut equal = true;
                for ((_, si), (_, sj)) in pi.iter().zip(pj) {
                    if si.feats.len() != sj.feats.len()
                        || !sj.feats.iter().zip(&si.feats).all(|(a, b)| a >= b)
                        || !pots_superset(&sj.pots, &si.pots)
                    {
                        return false;
                    }
                    equal &= si.feats == sj.feats && si.pots == sj.pots;
                }
                if equal && j > i {
                    return false;
                }
                // 오라클과 같은 가드: 턴 종료 상태(적 턴 전)와 세계마다 적 턴 뒤.
                crate::dominance::oracle_guard(&src(i), &src(j))
                    && pi.iter().zip(pj).all(|((ti, _), (tj, _))| {
                        crate::dominance::post_turn_ge(ti, tj, ctx.relax)
                            && crate::dominance::oracle_guard(ti, tj)
                    })
            });
            if let Some(j) = dom {
                dropped[i] = true;
                st.drops.push((i, j));
            }
        }
    }
    let keep: Vec<usize> = (0..n).filter(|&i| !dropped[i]).collect();
    st.output = keep.len();
    st.ms = t0.elapsed().as_secs_f64() * 1e3;
    (keep, st)
}

/// S-8 완전판이 그룹마다 흡수량을 재는 잎 수의 상한(`STS2_SEG_S8BUDGET`, 기본 128).
#[must_use]
pub fn s8_budget() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("STS2_SEG_S8BUDGET")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128)
    })
}

/// S-8 완전판 켜짐(`STS2_SEG_S8FULL=off`로 끈다: A/B 계측용).
#[must_use]
pub fn s8_full_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("STS2_SEG_S8FULL").map_or(true, |v| v != "off"))
}

/// S-8 완전판: 한 그룹(투영 잎)의 공통 방어도 상한 T. 모든 잎 i에 대해
/// "b_i ≤ T" 또는 "검증된 D_i ≤ T"이므로 `min(b_i, T)`는 잎 i와 같은 결과를
/// 내고, 같은 단조 함수를 모든 잎에 쓰므로 원래 ≥ 관계도 보존된다. 방어도만
/// 막고 있는 지배 쌍이 없거나 T가 최대 방어도 이상이면 `None`.
/// `proj(k)`는 그룹의 k번째 잎의 투영 상태.
pub fn group_block_cap(
    feats: &[Vec<i32>],
    pots: &[&[String]],
    at: usize,
    proj: &dyn Fn(usize) -> Option<CombatState>,
) -> Option<i32> {
    let n = feats.len();
    // 방어도만 지배를 막는 쌍이 있어야 자를 이유가 있다.
    let blocked_only = (0..n).any(|i| {
        (0..n).any(|j| {
            j != i
                && feats[j][at] < feats[i][at]
                && feats[j].len() == feats[i].len()
                && feats[j]
                    .iter()
                    .zip(&feats[i])
                    .enumerate()
                    .all(|(k, (a, b))| k == at || a >= b)
                && pots_superset(pots[j], pots[i])
        })
    });
    if !blocked_only {
        return None;
    }
    let mut order: Vec<usize> = (0..n).filter(|&k| feats[k][at] > 0).collect();
    order.sort_by_key(|&k| std::cmp::Reverse(feats[k][at]));
    let max = feats[*order.first()?][at];
    let mut cap = i32::MIN;
    for (n, k) in order.into_iter().enumerate() {
        let b = feats[k][at];
        if b <= cap {
            break;
        }
        // 비용 상한: 검증할 잎이 너무 많으면 이 그룹은 자르지 않는다(건전).
        if n >= s8_budget() {
            return None;
        }
        let d = proj(k).and_then(|p| block_need(&p)).unwrap_or(b);
        cap = cap.max(d);
        if cap >= max {
            return None;
        }
    }
    (cap < max).then_some(cap.max(0))
}

/// 앞면에 남는 항목의 번호. `groups[i]`는 항목 `i`의 그룹(확률 잎은 행동 키를
/// 접은 값), `src(i)`는 항목 `i`의 잎 상태(종료 잎은 턴 종료 직전). 같은 그룹
/// 안에서 다른 항목이 성분 ≥·포션 ⊇이고 잔여가 같으면 버린다(같으면 앞의 것).
pub fn exact_front(
    ctx: &FrontCtx,
    shapes: &[&Shape],
    groups: &[u64],
    src: &dyn Fn(usize) -> Arc<CombatState>,
) -> Vec<usize> {
    let mut by: std::collections::BTreeMap<u64, Vec<usize>> = std::collections::BTreeMap::new();
    for (i, &g) in groups.iter().enumerate() {
        by.entry(g).or_default().push(i);
    }
    let mut keep = Vec::new();
    let block_ok = !ctx.has(BLOCK_CARRIES) && !ctx.has(BLOCK_READER_ENEMY_TURN);
    for idx in by.into_values() {
        if idx.len() == 1 || idx.len() > 5000 {
            keep.extend(idx);
            continue;
        }
        let mut feats: Vec<Vec<i32>> = idx.iter().map(|&i| shapes[i].feats.clone()).collect();
        // S-8 축약판(그룹 대표 하나로 확인).
        let first = shapes[idx[0]];
        let projected = idx.iter().all(|&i| shapes[i].basis == Basis::Projected);
        let mut clipped = false;
        if block_ok && projected && idx.iter().all(|&i| shapes[i].no_attack) {
            if let (Some(at), Some(p)) = (first.block_at, project(&src(idx[0]))) {
                if block_moot(&p) {
                    for f in &mut feats {
                        f[at] = 0;
                    }
                    clipped = true;
                }
            }
        }
        // S-8 완전판(공격 턴 포함, 잎마다 적 턴 흡수량을 재고 검증).
        if block_ok && projected && !clipped && ctx.block_full {
            if let Some(at) = first.block_at {
                let pots: Vec<&[String]> = idx.iter().map(|&i| shapes[i].pots.as_slice()).collect();
                if let Some(cap) =
                    group_block_cap(&feats, &pots, at, &|k| project(&src(idx[k])))
                {
                    for f in &mut feats {
                        f[at] = f[at].min(cap);
                    }
                }
            }
        }
        let mut res: Vec<Option<Residual>> = (0..idx.len()).map(|_| None).collect();
        let same = |a: usize, b: usize, res: &mut Vec<Option<Residual>>| -> bool {
            for k in [a, b] {
                if res[k].is_none() {
                    let i = idx[k];
                    res[k] = Some(residual(ctx, &src(i), shapes[i].basis));
                }
            }
            res[a] == res[b]
        };
        for i in 0..idx.len() {
            let si = shapes[idx[i]];
            let dominated = (0..idx.len()).any(|j| {
                if j == i {
                    return false;
                }
                let sj = shapes[idx[j]];
                let (fi, fj) = (&feats[i], &feats[j]);
                if fi.len() != fj.len() || sj.basis != si.basis {
                    return false;
                }
                if !fj.iter().zip(fi).all(|(a, b)| a >= b) || !pots_superset(&sj.pots, &si.pots) {
                    return false;
                }
                let equal = fi == fj && sj.pots == si.pots;
                (!equal || j < i) && same(i, j, &mut res)
            });
            if !dominated {
                keep.push(idx[i]);
            }
        }
    }
    keep.sort_unstable();
    keep
}

/// S-7: 포션을 쓰지 않은 승리 잎(포션 ⊇ 루트) 중 최선. 지속 이득이 있으면 `None`.
#[must_use]
pub fn sure_win<'a>(ctx: &FrontCtx, won: impl Iterator<Item = &'a Shape>) -> Option<usize> {
    if ctx.has(PERSISTENT_GAIN) {
        return None;
    }
    won.enumerate()
        .filter(|(_, s)| pots_superset(&s.pots, &ctx.root_pots))
        .max_by_key(|(i, s)| (s.pots.len(), s.hp, std::cmp::Reverse(*i)))
        .map(|(i, _)| i)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn potion_superset_is_a_multiset_order() {
        let v = |xs: &[&str]| xs.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        assert!(pots_superset(&v(&["A", "A", "B"]), &v(&["A", "B"])));
        assert!(!pots_superset(&v(&["A", "B"]), &v(&["A", "A"])));
        assert!(pots_superset(&v(&["A"]), &v(&[])));
        assert!(!pots_superset(&v(&[]), &v(&["A"])));
    }
}

/// 두 잎 상태가 왜 같은 잔여가 아닌지(진단용).
#[must_use]
pub fn explain(ctx: &FrontCtx, a: &CombatState, ba: Basis, b: &CombatState, bb: Basis) -> String {
    let (ta, ba) = compared_state(a, ba);
    let (tb, bb) = compared_state(b, bb);
    let (sa, ra) = view(ctx, &ta, ba);
    let (sb, rb) = view(ctx, &tb, bb);
    let mut out = format!(
        "group {} feats {:?} vs {:?} pots {:?} vs {:?}",
        sa.group == sb.group,
        sa.feats,
        sb.feats,
        sa.pots,
        sb.pots
    );
    if ra.state != rb.state {
        out += &format!(" | state: {}", crate::replay::difference(&ra.state, &rb.state));
        if ra.state.player.fool != rb.state.player.fool {
            out += &format!(" | fool {:?} vs {:?}", ra.state.player.fool, rb.state.player.fool);
        }
    }
    if ra.powers != rb.powers {
        out += &format!(" | powers {:?} vs {:?}", ra.powers, rb.powers);
    }
    if ra.ai != rb.ai {
        out += " | ai";
    }
    if ra.extra != rb.extra {
        out += &format!(" | extra {:?} vs {:?}", ra.extra, rb.extra);
    }
    out
}
