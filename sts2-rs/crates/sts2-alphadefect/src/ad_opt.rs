//! AD 탐색의 건전한 행동 집합 축소([`crate::ad_search::Cfg::opt`]).
//!
//! `segment`의 1턴 전개에서 검증한 축소를 AD PUCT 트리의 노드 행동 집합에
//! 옮긴다. 엔진 상태(`CombatState`)와 호스트 후보(`RunAction`)를 맞대어 후보마다
//! [`Slot`]을 정하고, 탐색은 그것으로 행동 키를 다시 만든다
//! ([`crate::ad_search::effective_keys`]).
//!
//! - **S-2 (동일 사본)**: 카드는 프레임 키를 유지하고 같은 종류·대상의 포션 슬롯을 병합한다.
//! - **E-1 (동형 적)**: 위치 의존(`ENEMY_POSITIONAL`)·사망 소환
//!   (`ENEMY_SPAWN_ON_DEATH`)·동료·어둠 구체가 없을 때, 완전 동형인 적
//!   (`segment::equivalent_enemy`)을 노리는 수는 첫 동형 적을 노리는 수와 같다.
//! - **P-6 (무의미 포션)**: 포션 반응(`POTION_REACTOR`)·동료·엔트로피의 영액이
//!   없을 때 방어도 0의 강장제, 만피의 피 포션, 뽑을 더미·버린 더미가 모두 빈
//!   신속 포션은 후보에서 빠진다.
//! - **S-7 (루트 즉시 킬각)**: 지속 이득(`PERSISTENT_GAIN`)이 없을 때, 포션이
//!   아닌 한 수가 확률 없이(`segment::chance_edge`) 전투를 이기면 그 수를 시뮬
//!   레이션 없이 고른다.
//!
//! 병합은 사전확률을 대표에 더하고(질량 보존), 마스킹은 남은 행동으로
//! 재정규화한다([`crate::ad_search::prior_eff`]).

use std::hash::{DefaultHasher, Hash, Hasher};

use sts2_core::run_manager::RunAction;
use sts2_core::{Action, CombatState, StepResult};

use crate::ad_search::{Reduce, Slot};
use crate::segment::{chance_edge, equivalent_enemy, run_action};
use crate::turn_context::{
    TurnContext, ENEMY_POSITIONAL, ENEMY_SPAWN_ON_DEATH,
    PERSISTENT_GAIN, POTION_REACTOR,
};

/// 대상 슬롯마다 그 대표 슬롯(E-1). 가드가 꺼지면 항등.
fn canonical_targets(s: &CombatState, flags: u64) -> Vec<usize> {
    let n = s.enemy_uids.len();
    let mut canon: Vec<usize> = (0..n).collect();
    if n < 2
        || !s.allies.is_empty()
        || flags & (ENEMY_POSITIONAL | ENEMY_SPAWN_ON_DEATH) != 0
        || s
            .player
            .orbs
            .slots
            .iter()
            .any(|o| matches!(o, sts2_core::Orb::Dark { .. }))
    {
        return canon;
    }
    for i in 1..n {
        if let Some(k) = (0..i).find(|&k| equivalent_enemy(s, s.enemy_uids[k], s.enemy_uids[i])) {
            canon[i] = canon[k];
        }
    }
    canon
}

/// 효과가 없는 포션인가(P-6, `segment::moot_potion`과 같은 판정).
#[must_use]
pub fn moot_potion(s: &CombatState, flags: u64, a: &Action) -> bool {
    use sts2_core::potions::PotionKind as K;
    if flags & POTION_REACTOR != 0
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

fn hash_of(x: impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    x.hash(&mut h);
    h.finish()
}

/// 전투 `s`에서 호스트 후보 `actions`(프레임 순서)의 축소. `root`이면 S-7도 본다.
#[must_use]
pub fn reduce(s: &CombatState, actions: &[RunAction], root: bool) -> Reduce {
    let flags = TurnContext::at_root(s).flags;
    let canon = canonical_targets(s, flags);
    let target = |t: &Option<u8>| t.map(|t| canon.get(usize::from(t)).copied().unwrap_or(usize::from(t)));
    let legal: Vec<(Action, RunAction)> = sts2_core::legal_actions(s)
        .into_iter()
        .filter_map(|a| run_action(&a).map(|r| (a, r)))
        .collect();
    let engine: Vec<Option<&Action>> = actions
        .iter()
        .map(|ra| legal.iter().find(|(_, r)| r == ra).map(|(a, _)| a))
        .collect();
    let slots = engine
        .iter()
        .map(|a| match a {
            None => Slot::Frame,
            Some(Action::PlayCard { hand_index, target: Some(t) }) if canon.get(usize::from(*t)).is_some_and(|&k| k != usize::from(*t)) => {
                let representative = Action::PlayCard {
                    hand_index: *hand_index,
                    target: Some(canon[usize::from(*t)] as u8),
                };
                engine.iter().position(|&a| a == Some(&representative)).map_or(Slot::Frame, Slot::FrameOf)
            }
            Some(a @ (Action::DrinkPotion { target: t, .. } | Action::UsePotion { target: t, .. })) => {
                if moot_potion(s, flags, a) {
                    Slot::Masked
                } else {
                    Slot::Class(hash_of((
                        2u8,
                        crate::potion_order::potion_of(s, a).map(|k| format!("{k:?}")),
                        target(t),
                    )))
                }
            }
            Some(a @ Action::DrinkPotionAtAlly { ally, .. }) => {
                if moot_potion(s, flags, a) {
                    Slot::Masked
                } else {
                    Slot::Class(hash_of((
                        4u8,
                        crate::potion_order::potion_of(s, a).map(|k| format!("{k:?}")),
                        *ally,
                    )))
                }
            }
            Some(_) => Slot::Frame,
        })
        .collect();
    let mut win = Vec::new();
    if root && flags & PERSISTENT_GAIN == 0 {
        let fp = sts2_mcts::values::rng_fingerprint(s);
        for (i, a) in engine.iter().enumerate() {
            let Some(a) = a else { continue };
            if crate::potion_order::is_potion_action(a) || matches!(a, Action::EndTurn) {
                continue;
            }
            let mut c = s.clone();
            let won = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                sts2_core::apply(&mut c, (*a).clone())
            }));
            if matches!(won, Ok(StepResult::CombatWon)) && !chance_edge(s, &c, fp) {
                win.push(i);
            }
        }
    }
    Reduce { slots, win }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ad_search::{effective_keys, prior_eff, Desc, Key};
    use sts2_core::{
        cards::CardId as C, potions::PotionKind as K, CombatPhase, MonsterKind as M,
        PowerKind as P, Relic, RelicKind as R,
    };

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

    /// 풀 시작 덱 대 `roster`, 1라운드 플레이 단계, 손패 `hand`, 유물·포션 없음.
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

    /// 호스트 후보 대신 엔진의 합법 수(순서 그대로).
    fn actions(s: &CombatState) -> Vec<(Action, RunAction)> {
        sts2_core::legal_actions(s)
            .into_iter()
            .filter_map(|a| run_action(&a).map(|r| (a, r)))
            .collect()
    }

    fn reduce_of(s: &CombatState) -> (Vec<Action>, Reduce) {
        let acts = actions(s);
        let ras: Vec<RunAction> = acts.iter().map(|x| x.1.clone()).collect();
        (acts.into_iter().map(|x| x.0).collect(), reduce(s, &ras, true))
    }

    /// 후보마다 서로 다른 프레임 키(축소가 없으면 모두 따로).
    fn distinct_keys(n: usize) -> Vec<Key> {
        (0..n).map(|i| Key(0, i as i32, Desc::None, Desc::None, 0)).collect()
    }

    fn played(s: &CombatState, a: &Action) -> Option<C> {
        match a {
            Action::PlayCard { hand_index, .. } => s
                .player
                .hand
                .get(usize::from(*hand_index))
                .and_then(|&u| sts2_core::card_by_uid(&s.cards, u))
                .map(|c| c.card_id),
            _ => None,
        }
    }

    /// 카드 `id`의 플레이(대상 `t`)들이 몇 개의 행동으로 남는가.
    fn classes_of(s: &CombatState, acts: &[Action], red: &Reduce, id: C) -> usize {
        let eff = effective_keys(&distinct_keys(acts.len()), Some(red));
        let mut ks: Vec<Key> = acts
            .iter()
            .zip(&eff)
            .filter(|(a, _)| played(s, a) == Some(id))
            .filter_map(|(_, k)| k.clone())
            .collect();
        ks.sort();
        ks.dedup();
        ks.len()
    }

    #[test]
    fn card_copies_keep_frame_keys_and_ignore_unobserved_energy() {
        let _scope = scope();
        for id in [C::StrikeFool, C::DefendFool] {
            let mut s = fool_vs(&[(M::FrogKnight, 120)], &[id, id], 3);
            let (a, b) = (s.player.hand[0], s.player.hand[1]);
            let first = s.cards.iter_mut().find(|c| c.uid == a).unwrap();
            first.energy_spent = 1;
            let second = sts2_core::card_by_uid(&s.cards, b).unwrap();
            assert_eq!(second.energy_spent, 0);
            let fp = crate::segment::card_fp(&s, Some(a)).unwrap();
            assert_eq!(Some(fp), crate::segment::card_fp(&s, Some(b)));
            let (acts, red) = reduce_of(&s);
            let copies: Vec<_> = acts.iter().enumerate().filter(|(_, a)| played(&s, a) == Some(id)).collect();
            assert_eq!(copies.len(), 2);
            assert!(copies.iter().all(|(i, _)| red.slots[*i] == Slot::Frame));
        }
    }

    /// 1번 적을 0번 적의 완전한 쌍둥이로 만든다.
    fn twins() -> CombatState {
        let mut s = fool_vs(&[(M::FrogKnight, 120); 2], &[C::StrikeFool], 1);
        let id = s.enemy_uids[1].0;
        let mut twin = sts2_core::creature_by_id(&s.creatures, s.enemy_uids[0].0).unwrap().clone();
        twin.id = id;
        if let Some(ai) = twin.ai.as_mut().filter(|ai| ai.owner_uid().is_some()) {
            ai.set_owner(sts2_core::CreatureUid(id));
        }
        *s.creatures.iter_mut().find(|c| c.id == id).unwrap() = twin;
        s
    }

    #[test]
    fn e1_isomorphic_targets_merge_unless_positional() {
        let _s = scope();
        let s = twins();
        let (acts, red) = reduce_of(&s);
        let strikes = acts.iter().filter(|a| played(&s, a) == Some(C::StrikeFool)).count();
        assert_eq!(strikes, 2, "두 대상");
        assert_eq!(classes_of(&s, &acts, &red, C::StrikeFool), 1);
        let n = acts.len();
        let p = vec![1.0 / n as f64; n];
        let eff = effective_keys(&distinct_keys(n), Some(&red));
        let prior = prior_eff(&p, &eff, true);
        assert!((prior.values().sum::<f64>() - 1.0).abs() < 1e-12);
        let k = acts.iter().position(|a| played(&s, a) == Some(C::StrikeFool)).unwrap();
        assert!((prior[eff[k].as_ref().unwrap()] - 2.0 / n as f64).abs() < 1e-12);
        // 위치 의존(포위): 해제.
        let mut s = twins();
        let owner = s.player.creature_uid.unwrap();
        sts2_core::card_effects::apply_power_to_creature(&mut s, owner, P::Surrounded, 1);
        assert_ne!(TurnContext::at_root(&s).flags & ENEMY_POSITIONAL, 0);
        let (acts, red) = reduce_of(&s);
        assert_eq!(classes_of(&s, &acts, &red, C::StrikeFool), 2);
    }

    fn potion_moves(acts: &[Action], red: &Reduce) -> (usize, usize) {
        let pots: Vec<usize> = (0..acts.len())
            .filter(|&i| crate::potion_order::is_potion_action(&acts[i]))
            .collect();
        let masked = pots.iter().filter(|&&i| red.slots[i] == Slot::Masked).count();
        (pots.len(), masked)
    }

    #[test]
    fn p6_moot_potions_are_masked_unless_a_reactor() {
        let _s = scope();
        let mut s = fool_vs(&[(M::FrogKnight, 120)], &[C::StrikeFool], 1);
        s.player.block = 0;
        s.player.current_hp = s.player.max_hp;
        s.player.potions.extend([K::Fortifier, K::BloodPotion, K::FirePotion]);
        let (acts, red) = reduce_of(&s);
        let (pots, masked) = potion_moves(&acts, &red);
        // 만피의 피 포션은 엔진이 이미 후보로 내지 않는다.
        assert_eq!(pots, 2, "{acts:?}");
        assert_eq!(masked, 1, "방어도 0의 강장제");
        // 재정규화: 남은 행동의 질량 합이 1.
        let n = acts.len();
        let p = vec![1.0 / n as f64; n];
        let eff = effective_keys(&distinct_keys(n), Some(&red));
        let prior = prior_eff(&p, &eff, true);
        assert!((prior.values().sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(prior.len(), n - 1);
        // 방어도가 있으면 강장제는 의미가 있다.
        let mut b = s.clone();
        b.player.block = 5;
        let (ba, br) = reduce_of(&b);
        assert_eq!(potion_moves(&ba, &br), (2, 0));
        // 포션 반응 유물: 해제.
        s.relics.push(Relic::new(1.try_into().unwrap(), R::ReptileTrinket));
        assert_ne!(TurnContext::at_root(&s).flags & POTION_REACTOR, 0);
        let (acts, red) = reduce_of(&s);
        assert_eq!(potion_moves(&acts, &red).1, 0);
    }

    #[test]
    fn s7_a_potion_free_win_is_found_unless_a_persistent_gain() {
        let _s = scope();
        let mut s = fool_vs(&[(M::FrogKnight, 120)], &[C::StrikeFool, C::DefendFool], 2);
        let id = s.enemy_uids[0].0;
        let e = s.creatures.iter_mut().find(|c| c.id == id).unwrap();
        e.current_hp = 2;
        e.block = 0;
        s.player.potions.push(K::FirePotion);
        let (acts, red) = reduce_of(&s);
        assert!(!red.win.is_empty());
        assert!(red.win.iter().all(|&i| played(&s, &acts[i]) == Some(C::StrikeFool)));
        let owner = s.player.creature_uid.unwrap();
        sts2_core::card_effects::apply_power_to_creature(&mut s, owner, P::Regen, 2);
        assert!(reduce_of(&s).1.win.is_empty(), "지속 이득");
    }

    #[test]
    fn no_reduction_keeps_the_frame_keys() {
        let keys = distinct_keys(4);
        let eff = effective_keys(&keys, None);
        assert_eq!(eff, keys.iter().cloned().map(Some).collect::<Vec<_>>());
        // 길이가 맞지 않는 축소는 무시한다.
        let red = Reduce { slots: vec![Slot::Masked; 3], win: vec![] };
        assert_eq!(effective_keys(&keys, Some(&red)), eff);
        // 전부 마스킹이면 축소하지 않는다.
        let red = Reduce { slots: vec![Slot::Masked; 4], win: vec![] };
        assert_eq!(effective_keys(&keys, Some(&red)), eff);
    }
}

#[cfg(test)]
pub(crate) mod golden {
    use fool_alphadefect_adapter::obs::Frame;
    use fool_alphadefect_adapter::{Host, RunConfig};
    use sts2_core::run_manager::RunManager;

    use crate::ad_search::{self, Cfg, Eval, FightCtx};

    /// 프레임 바이트의 해시로 정한 결정적 평가(모델 없이 탐색 전체를 돌린다).
    pub(crate) struct HashEval;

    pub(crate) fn frame_hash(f: &Frame) -> u32 {
        let mut b: Vec<u8> = Vec::new();
        for x in f.header.iter().chain(&f.ti).chain(&f.ci) {
            b.extend_from_slice(&x.to_le_bytes());
        }
        for x in &f.tf {
            b.extend_from_slice(&x.to_bits().to_le_bytes());
        }
        ad_search::crc32(&b)
    }

    pub(crate) fn hash_policy(f: &Frame) -> (Vec<f64>, f64) {
        let h = frame_hash(f);
        let n = f.num_cands().max(1);
        let raw: Vec<f64> = (0..n)
            .map(|i| {
                let x = ad_search::crc32(&[h.to_le_bytes(), (i as u32).to_le_bytes()].concat());
                1.0 + f64::from(x % 97)
            })
            .collect();
        let z: f64 = raw.iter().sum();
        let v = f64::from(h % 1000) / 1000.0;
        (raw.into_iter().map(|x| x / z).collect(), v)
    }

    impl Eval for HashEval {
        fn eval(&self, frames: &[&Frame]) -> Result<Vec<(Vec<f64>, f64)>, String> {
            Ok(frames.iter().map(|f| hash_policy(f)).collect())
        }
    }

    pub(crate) fn new_run(seed: &str) -> (Host, RunManager) {
        Host::new_run(&RunConfig {
            seed: seed.into(),
            ascension: 10,
            stall_turns: 20,
            loop_cut: true,
            route_summary: true,
        })
        .expect("run")
    }

    pub(crate) fn copy_frame(f: &Frame) -> Frame {
        Frame {
            header: f.header,
            ti: f.ti.clone(),
            tf: f.tf.clone(),
            tp: f.tp.clone(),
            ci: f.ci.clone(),
            cf: f.cf.clone(),
            f: f.f,
            p: f.p,
            tok_base: f.tok_base,
            cand_base: f.cand_base,
            xg: f.xg.clone(),
            xc: f.xc.clone(),
        }
    }

    /// 런을 해시 정책의 argmax로 걸어 `n`번째 전투 결정(후보 2개 이상)까지:
    /// 관측된 호스트, 런, 그 프레임들.
    pub(crate) fn fight_decisions(seed: &str, n: usize) -> Vec<(Host, RunManager, Frame)> {
        let (mut host, mut rm) = new_run(seed);
        let mut out = Vec::new();
        let mut stepped = false;
        for _ in 0..600 {
            let f = host.observe(&mut rm, stepped).expect("observe");
            let fighting = rm.combat.as_ref().is_some_and(|c| !c.is_over);
            let pick = if fighting && f.choices.len() > 1 {
                out.push((host.clone(), rm.clone(), copy_frame(&f.frame)));
                if out.len() >= n {
                    return out;
                }
                let (p, _) = hash_policy(&f.frame);
                let mut b = 0;
                for (i, &x) in p.iter().enumerate() {
                    if x > p[b] {
                        b = i;
                    }
                }
                b
            } else {
                0
            };
            host.step(&mut rm, pick).expect("step");
            stepped = true;
        }
        out
    }

    /// 탐색 결과에서 시간을 뺀 모든 필드(최적화 전 필드만).
    pub(crate) fn digest(o: &ad_search::Out) -> String {
        format!(
            "{}|{}|{:?}|{:?}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
            o.best,
            o.greedy,
            o.cands,
            o.q.iter().map(|(c, q, n)| (*c, q.to_bits(), *n)).collect::<Vec<_>>(),
            o.sims,
            o.evals,
            o.term,
            o.post,
            o.errors,
            o.nodes,
            o.chance,
            o.depth,
            o.max_depth,
            o.changed,
            o.batches
        )
    }

    pub(crate) fn run_all(cfg: &Cfg) -> Vec<(String, ad_search::Out)> {
        let mut out = Vec::new();
        for seed in ["W1_0", "W1_1", "W1_2"] {
            for (k, (host, rm, frame)) in fight_decisions(seed, 4).into_iter().enumerate() {
                let (p, _) = hash_policy(&frame);
                let dec = ad_search::decision_seed(seed, k);
                let o = {
                    let mut ws = crate::ad_world::EngineWorlds::new(&rm, &host);
                    ad_search::search(&mut ws, &HashEval, &frame, &p, dec, FightCtx::default(), cfg)
                        .expect("search")
                };
                out.push((format!("{seed}#{k}:{}", digest(&o)), o));
            }
        }
        out
    }

    fn crc_of(all: &[(String, ad_search::Out)]) -> u32 {
        let lines: Vec<&str> = all.iter().map(|x| x.0.as_str()).collect();
        ad_search::crc32(lines.join("\n").as_bytes())
    }

    /// 기본(`Cfg::opt` 꺼짐) 탐색의 다이제스트. 엔진·인코더의 의도한 변경도 값을 바꾼다
    /// (`hash_policy` 가 프레임을 해시한다): 그때는 원인을 확인하고 다시 찍는다.
    /// 처음 값 0x7dce_1242 는 `Cfg::opt` 도입 전 코드의 것이었고 2026-12-06 이전의 패리티
    /// 작업 중에 어긋났다. 2026-12-11 에 spire-mentor cec56edd + 어댑터 6143252 로 갱신.
    const GOLDEN_OFF: u32 = 0xd310_ae81;

    #[test]
    fn opt_off_is_bit_identical_to_the_measured_search() {
        let all = run_all(&Cfg::default());
        for (l, o) in &all {
            eprintln!("{l}");
            assert!(!o.kill && o.merged == 0 && o.masked == 0);
        }
        assert_eq!(crc_of(&all), GOLDEN_OFF);
    }

    #[test]
    fn opt_on_searches_the_same_decisions() {
        let cfg = Cfg { opt: true, ..Cfg::default() };
        let all = run_all(&cfg);
        let mut merged = 0;
        for (l, o) in &all {
            eprintln!("{l} kill={} merged={} masked={}", o.kill, o.merged, o.masked);
            assert_eq!(o.errors, 0);
            assert!(o.kill || o.sims > 0 || o.cands.len() <= 1);
            merged += o.merged;
        }
        eprintln!("merged {merged}");
    }
}
