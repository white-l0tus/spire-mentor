//! 턴 탐색의 공통 가드와 전이 키에 필요한 추가 기록.
use std::hash::{DefaultHasher, Hash, Hasher};
use sts2_core::{
    cards::CardId as C, CardUid, CombatState, PowerKind, PowerKind as P, RelicKind as R,
};

pub(crate) const ON_HIT_POWERS: &[PowerKind] = &[
    PowerKind::Skittish,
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

pub(crate) const ON_DEATH_POWERS: &[PowerKind] = &[
    PowerKind::Hex,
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
pub(crate) const ON_DEATH_MONSTERS: &[&str] = &[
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

pub const ENERGY_CARRIES: u64 = 1 << 0;
pub const BLOCK_CARRIES: u64 = 1 << 1;
pub const BLOCK_READER_ENEMY_TURN: u64 = 1 << 2;
pub const ORDER_OBSERVABLE: u64 = 1 << 3;
pub const RELIC_COUNT: u64 = 1 << 4;
pub const RELIC_FIRST: u64 = 1 << 5;
pub const RELIC_TRANSIENT: u64 = 1 << 6;
pub const RNG_EVENT: u64 = 1 << 7;
pub const RNG_TURN_END: u64 = 1 << 8;
pub const DRAW_EVENT: u64 = 1 << 9;
pub const POTION_REACTOR: u64 = 1 << 10;
pub const DEBUFF_FIRST: u64 = 1 << 11;
pub const ENEMY_PLAY_REACTOR: u64 = 1 << 12;
pub const ENEMY_HIT_REACTOR: u64 = 1 << 13;
pub const ENEMY_DEATH_REACTOR: u64 = 1 << 14;
pub const ENEMY_SPAWN_ON_DEATH: u64 = 1 << 15;
pub const ENEMY_POSITIONAL: u64 = 1 << 16;
pub const HP_CAP_ENEMY: u64 = 1 << 17;
pub const FOOL_LATCH: u64 = 1 << 18;
pub const FOOL_IMPALED: u64 = 1 << 19;
pub const FOOL_MELODY_READER: u64 = 1 << 20;
pub const HAND_ORDER_READER: u64 = 1 << 21;
pub const HAND_SIZE_READER: u64 = 1 << 22;
pub const SELF_HP_THRESHOLD: u64 = 1 << 23;
pub const PERSISTENT_GAIN: u64 = 1 << 24;
pub const LATCH_PENDING: u64 = 1 << 25;

const PLAY_REACTORS: &[P] = &[
    P::Slow,
    P::Tender,
    P::Skittish,
    P::CurlUp,
    P::Ringing,
    P::Smoggy,
    P::ChainsOfBinding,
    P::Galvanic,
    P::Slippery,
    P::Flutter,
    P::Enrage,
    P::WitheringPresence,
    P::PersonalHive,
    P::CrabRage,
    P::PossessStrength,
];
/// 적 턴에 플레이어 방어도 양을 읽는 파워(S-8 가드; 감사 결과 없음).
const ENEMY_TURN_BLOCK_READERS: &[P] = &[];
const SPAWN_ON_DEATH: &[P] = &[
    P::Infested,
    P::Surprise,
    P::Stock,
    P::Illusion,
    P::Reattach,
    P::Adaptable,
];

pub enum Rule {
    DuplicateCards,
    PrefixDebuff,
    PrefixStrength,
    PrefixBlock,
}

pub struct TurnContext {
    pub flags: u64,
    pub key: u64,
    pub hp_buckets: u32,
    lamp: bool,
    helmet: bool,
    shadowmeld: bool,
}

fn hand_has(s: &CombatState, ids: &[C]) -> bool {
    s.player
        .hand
        .iter()
        .any(|&u| sts2_core::card_by_uid(&s.cards, u).is_some_and(|c| ids.contains(&c.card_id)))
}

// 허용 목록 밖의 효과는 재생·생성·드로우 가능성이 있다고 본다.
pub(crate) fn plain_basic(c: &sts2_core::Card) -> bool {
    matches!(
        c.card_id,
        C::StrikeFool
            | C::StrikeSilent
            | C::StrikeDefect
            | C::StrikeIronclad
            | C::DefendFool
            | C::DefendSilent
            | C::DefendDefect
            | C::DefendIronclad
    ) && unmodified_play(c)
}

fn unmodified_play(c: &sts2_core::Card) -> bool {
    c.enchantments.iter().next().is_none() && c.affliction.is_none() && c.base_replay_count == 0
}

fn threshold(
    kind: R,
    version: sts2_core::GameVersion,
) -> Option<(i32, Option<sts2_core::cards::CardType>)> {
    use sts2_core::cards::CardType::{Attack, Skill};
    Some(match kind {
        R::PenNib | R::Nunchaku => (10, Some(Attack)),
        R::TuningFork => (10, Some(Skill)),
        R::Shuriken | R::Kunai | R::OrnamentalFan | R::Kusarigama => (3, Some(Attack)),
        R::LetterOpener => (3, Some(Skill)),
        R::IronClub => (4, None),
        R::BrilliantScarf => (
            sts2_core::hooks::brilliant_scarf_free_after(version) + 1,
            None,
        ),
        _ => return None,
    })
}

// 두 유물은 전투 입장·턴 종료에만 조준을 부여한다.
pub(crate) fn passive_during_play(kind: R) -> bool {
    matches!(kind, R::SongBow | R::Storyteller)
}

fn isolated_plays(s: &CombatState) -> bool {
    s.pending_choice.is_none()
        && s.player.play.is_empty()
        && s.player.potions.is_empty()
        && s.allies.is_empty()
        && s.powers
            .as_slice()
            .iter()
            .all(|p| matches!(p.kind, P::Strength | P::Dexterity | P::Aim | P::Artifact))
}

fn imminent_counter(s: &CombatState) -> bool {
    let possible = |r: &sts2_core::Relic, n: i32, ty: Option<sts2_core::cards::CardType>| {
        let remaining = s
            .player
            .hand
            .iter()
            .filter(|&&u| {
                sts2_core::card_by_uid(&s.cards, u)
                    .is_some_and(|c| ty.is_none_or(|t| t == c.card_type))
            })
            .count();
        r.counter < 0 || remaining >= (n - r.counter.rem_euclid(n)) as usize
    };
    let active = || s.relics.iter().filter(|r| !r.is_melted);
    if !active().any(|r| threshold(r.kind, s.game_version).is_some()) {
        return false;
    }
    let bounded = isolated_plays(s)
        && s.player.hand.iter().all(|&u| {
            sts2_core::card_by_uid(&s.cards, u).is_some_and(|c| {
                plain_basic(c) || (c.card_id == C::QuietusCard && unmodified_play(c))
            })
        });
    if !bounded
        || active()
            .any(|r| threshold(r.kind, s.game_version).is_none() && !passive_during_play(r.kind))
    {
        return true;
    }
    active().any(|r| threshold(r.kind, s.game_version).is_some_and(|(n, ty)| possible(r, n, ty)))
}

pub(crate) fn spent_quietus(s: &CombatState, a: &sts2_core::Action) -> bool {
    let sts2_core::Action::PlayCard { hand_index, .. } = a else {
        return false;
    };
    let Some(&uid) = s.player.hand.get(usize::from(*hand_index)) else {
        return false;
    };
    if !sts2_core::card_by_uid(&s.cards, uid)
        .is_some_and(|c| c.card_id == C::QuietusCard && unmodified_play(c))
        || !isolated_plays(s)
        || s.relics
            .iter()
            .any(|r| !r.is_melted && !passive_during_play(r.kind))
    {
        return false;
    }
    let remaining = s
        .player
        .energy
        .saturating_sub(sts2_core::hooks::effective_card_cost(s, uid).max(0));
    s.player.hand.iter().all(|&u| {
        sts2_core::card_by_uid(&s.cards, u).is_some_and(|c| {
            (plain_basic(c) && !c.has_tag(sts2_core::cards::CardTag::Shoot))
                || (c.card_id == C::QuietusCard && unmodified_play(c))
                || (c.card_id == C::HeavyShot
                    && unmodified_play(c)
                    && sts2_core::hooks::effective_card_cost(s, u) > remaining)
        })
    })
}

impl TurnContext {
    // 다시 뽑거나 생성한 카드 및 새로 얻은 파워도 현재 노드에서 확인한다.
    pub(crate) fn hand_order_reader(s: &CombatState) -> bool {
        hand_has(s, &[C::ChoChorus, C::PunchOfJoy, C::SimpletonCard])
            || s.player_power_amount(P::Simpleton) > 0
    }

    pub fn at_root(s: &CombatState) -> Self {
        let owns = |rs: &[R]| rs.iter().any(|&r| s.relics.owns(r));
        let powered = |ps: &[P]| ps.iter().any(|&p| s.player_power_amount(p) > 0);
        let available = |cs: &[C]| {
            s.player.hand.iter().chain(&s.player.draw).any(|&u| {
                sts2_core::card_by_uid(&s.cards, u).is_some_and(|c| cs.contains(&c.card_id))
            })
        };
        let armed = |r| {
            s.relics.iter().any(|v| {
                !v.is_melted
                    && v.kind == r
                    && if r == R::MusicBox {
                        v.counter & 1 == 0
                    } else {
                        v.counter == 0
                    }
            })
        };
        let lamp = armed(R::UnsettlingLamp);
        let helmet = armed(R::RuinedHelmet);
        let mut flags = 0;
        let mut set = |flag, yes| {
            if yes {
                flags |= flag;
            }
        };
        set(ENERGY_CARRIES, crate::dominance::energy_carries(s));
        set(
            BLOCK_CARRIES,
            crate::dominance::block_carries(s) || powered(&[P::BlockNextTurn]),
        );
        // 적 턴 방어도 판독(S-8 가드). 감사(v0.114.0 `sts2-content/src/monsters`,
        // `monster_ai.rs`, `monster_power_effects.rs`)에서 적 쪽 코드가 플레이어
        // 방어도를 읽는 곳은 없었다. 엔진의 판독은 피해 흡수 경로뿐이고, S-8은
        // 그룹마다 적 턴을 방어도 999 대 0으로 실제로 돌려 결과가 같을 때만
        // 방어도를 0으로 본다(`front::block_moot`). 그래서 정적으로 세울 것은
        // 플레이어 쪽의 적 턴 방어도 반응뿐이다(쳐내기용 방패는 턴 종료라 투영에
        // 들어가고, 판금·가시는 성분이다). 감사로 찾은 판독자가 없어 목록은 비어
        // 있고, 새로 찾으면 `ENEMY_TURN_BLOCK_READERS`에 더한다.
        set(BLOCK_READER_ENEMY_TURN, powered(ENEMY_TURN_BLOCK_READERS));
        set(
            ORDER_OBSERVABLE,
            sts2_mcts::dominance::order_is_observable(s),
        );
        let count_can_trigger = imminent_counter(s);
        set(
            RELIC_COUNT,
            count_can_trigger
                || owns(&[
                    R::VelvetChoker,
                    R::ConductorsBaton,
                    R::Pocketwatch,
                    R::ArtOfWar,
                    R::RippleBasin,
                    R::PaelsEye,
                ]),
        );
        set(
            RELIC_FIRST,
            [
                R::MusicBox,
                R::ThrowingAxe,
                R::Permafrost,
                R::BurningSticks,
                R::Vambrace,
                R::UnsettlingLamp,
                R::RuinedHelmet,
                R::DemonTongue,
                R::CentennialPuzzle,
            ]
            .into_iter()
            .any(armed),
        );
        set(
            RELIC_TRANSIENT,
            (count_can_trigger && owns(&[R::Shuriken, R::Kunai]))
                || owns(&[R::RainbowRing, R::HelicalDart, R::RedSkull]),
        );
        set(
            RNG_EVENT,
            (count_can_trigger && owns(&[R::Kusarigama]))
                || owns(&[R::Tingsha, R::ForgottenSoul, R::MummifiedHand]),
        );
        set(
            RNG_TURN_END,
            owns(&[R::ParryingShield, R::ObsidianVice, R::Bookmark]),
        );
        set(
            DRAW_EVENT,
            (count_can_trigger && owns(&[R::IronClub]))
                || owns(&[
                    R::GamePiece,
                    R::JossPaper,
                    R::CentennialPuzzle,
                    R::GremlinHorn,
                    R::UnceasingTop,
                ]),
        );
        set(
            POTION_REACTOR,
            owns(&[R::ReptileTrinket, R::BeltBuckle])
                || s.player
                    .potions
                    .contains(&sts2_core::potions::PotionKind::EntropicBrew),
        );
        set(DEBUFF_FIRST, lamp || helmet);
        set(ENEMY_PLAY_REACTOR, powered(PLAY_REACTORS));
        set(ENEMY_DEATH_REACTOR, powered(&[P::Hex]));
        set(
            ENEMY_POSITIONAL,
            powered(&[P::Surrounded, P::BackAttackLeft, P::BackAttackRight])
                || owns(&[R::WhisperingEarring]),
        );
        set(
            FOOL_LATCH,
            powered(&[P::Aim, P::Quietus, P::DislikeYou, P::Stretch]),
        );
        set(
            FOOL_IMPALED,
            s.player
                .fool
                .as_ref()
                .is_some_and(|f| !f.impaled.is_empty()),
        );
        set(
            FOOL_MELODY_READER,
            available(&[
                C::Coda,
                C::ChoLimbs,
                C::HarmonicShield,
                C::RhythmStrike,
                C::MelodicShot,
                C::SteadyCadence,
                C::KiRest,
                C::WahBlast,
                C::ChoChorus,
            ]) || powered(&[
                P::SongPath,
                P::ViolentChord,
                P::Lullaby,
                P::Motif,
                P::LostLute,
                P::Tune,
                P::KiVerse,
            ]) || owns(&[R::ConductorsBaton]),
        );
        set(HAND_ORDER_READER, Self::hand_order_reader(s));
        set(
            HAND_SIZE_READER,
            available(&[C::TheMoon, C::TheLovers, C::TheWorld, C::TheDevil])
                || owns(&[
                    R::CloakClasp,
                    R::ObsidianVice,
                    R::ScreamingFlagon,
                    R::UnceasingTop,
                ]),
        );
        set(SELF_HP_THRESHOLD, owns(&[R::RedSkull, R::MeatOnTheBone]));
        set(
            PERSISTENT_GAIN,
            owns(crate::dominance::PERSISTENT_RELICS)
                || powered(&[P::Regen])
                || s.cards.iter().any(|c| {
                    matches!(
                        c.card_id,
                        C::Feed | C::ReaperForm | C::TheHunt | C::HandOfGreed
                    )
                }),
        );
        set(
            LATCH_PENDING,
            powered(&[P::Duplication, P::Gigantification, P::Vigor]),
        );
        let mut hp_buckets = 0;
        for (slot, u) in s.enemy_uids.iter().enumerate() {
            let Some(c) = sts2_core::creature_by_id(&s.creatures, u.0) else {
                continue;
            };
            if c.current_hp <= 0 {
                continue;
            }
            let has = |ps: &[P]| {
                c.powers
                    .iter()
                    .filter_map(|u| s.powers.get_by_id(u.0))
                    .any(|p| ps.contains(&p.kind))
            };
            set(ENEMY_SPAWN_ON_DEATH, has(SPAWN_ON_DEATH));
            set(ENEMY_PLAY_REACTOR, has(PLAY_REACTORS));
            set(ENEMY_HIT_REACTOR, has(ON_HIT_POWERS));
            set(
                ENEMY_DEATH_REACTOR,
                has(ON_DEATH_POWERS) || ON_DEATH_MONSTERS.contains(&c.monster_id.0),
            );
            set(RNG_EVENT, has(&[P::PersonalHive]));
            set(
                HP_CAP_ENEMY,
                has(&[P::Slippery, P::HardenedShell, P::HardToKill, P::Intangible]),
            );
            set(
                ENEMY_POSITIONAL,
                has(&[P::Surrounded, P::BackAttackLeft, P::BackAttackRight])
                    || matches!(
                        c.monster_id.0,
                        "Wriggler" | "DecimillipedeSegment" | "Axebot"
                    ),
            );
            if c.monster_id.0 == "FrogKnight" && c.current_hp < c.max_hp / 2 && slot < 32 {
                hp_buckets |= 1 << slot;
            }
        }
        Self {
            flags,
            key: Self::key_of(s),
            hp_buckets,
            lamp,
            helmet,
            shadowmeld: hand_has(s, &[C::Shadowmeld]) || powered(&[P::Shadowmeld]),
        }
    }

    pub fn allows(&self, rule: Rule) -> bool {
        match rule {
            Rule::DuplicateCards => self.flags & HAND_ORDER_READER == 0,
            Rule::PrefixDebuff => self.flags & ENEMY_SPAWN_ON_DEATH == 0 && !self.lamp,
            Rule::PrefixStrength => !self.helmet,
            Rule::PrefixBlock => !self.shadowmeld,
        }
    }

    pub fn key_of(s: &CombatState) -> u64 {
        let mut h = DefaultHasher::new();
        for r in s.relics.iter() {
            (r.kind, r.counter).hash(&mut h);
        }
        let p = &s.player;
        (
            p.cards_played_this_turn,
            p.card_plays_started_this_turn,
            &p.retain_this_turn,
            &p.sly_this_turn,
            &p.sly_this_combat,
        )
            .hash(&mut h);
        let l = &s.combat_log;
        (
            l.card_plays_finished_this_turn,
            l.energy_spent_this_turn,
            l.hp_lost_this_turn,
            l.cards_discarded_this_turn,
            l.cards_exhausted_this_turn,
            l.cards_exhausted_this_combat,
            l.zero_cost_attacks_played_this_turn,
            l.cards_drawn_by_effect_this_turn,
            l.status_cards_drawn_this_turn,
            l.unblocked_damage_received_this_combat,
            l.bound_cards_afflicted_by_chains_this_turn,
        )
            .hash(&mut h);
        if s.relics.owns(R::HistoryCourse) {
            l.last_attack_skill_played.hash(&mut h);
        }
        if let Some(f) = &p.fool {
            f.open_plays.hash(&mut h);
            if !f.open_plays.is_empty() {
                (f.play_seq, f.last_finished_seq).hash(&mut h);
            }
        }
        for u in &s.enemy_uids {
            u.hash(&mut h);
            if let Some(ai) =
                sts2_core::creature_by_id(&s.creatures, u.0).and_then(|c| c.ai.as_ref())
            {
                ai.hash_segment_state(&mut h);
            }
        }
        h.finish()
    }
}

// uid가 손패 밖에서 의미를 갖는 사본은 대표 행동이 될 수도, 생략될 수도 없다.
pub(crate) fn exchangeable(s: &CombatState, u: CardUid) -> bool {
    !external_reference(s, Some(u))
}

// None은 uid 재명명 전체를 금지하는 참조가 하나라도 있는지 묻는다.
pub(crate) fn external_reference(s: &CombatState, card: Option<CardUid>) -> bool {
    let hits = |uid: CardUid| card.is_none_or(|u| u == uid);
    let p = &s.player;
    let l = &s.combat_log;
    p.retain_this_turn
        .iter()
        .chain(&p.sly_this_turn)
        .chain(&p.sly_this_combat)
        .chain(&p.pinned_top)
        .chain(&p.pinned_bottom)
        .chain(&l.fetch_played_this_turn)
        .copied()
        .any(hits)
        || [
            p.vigor_latch_card,
            l.music_box_card_being_played,
            l.pen_nib_attack_to_double,
            l.feral_claimed_in_play,
            l.juggling_card_to_clone,
            s.resolving_card,
        ]
        .into_iter()
        .flatten()
        .any(hits)
        || l.rupture_deferred_strength.iter().any(|&(id, _)| hits(id))
        || s.pending_play.is_some()
        || s.pending_play_phase_tail.is_some()
        || s.pending_draw_resume.is_some()
        || s.pending_collect_resume.is_some()
        || s.pending_autoplay_resume.is_some()
        || s.pending_cluster_resume.is_some()
        || s.pending_end_turn_resume.is_some()
        || (s.relics.owns(R::HistoryCourse)
            && l.last_attack_skill_played
                .and_then(|(_, _, id)| id)
                .is_some_and(hits))
        || s.powers.as_slice().iter().any(|v| {
            v.kind == P::ShowOff
                && v.counter > 0
                && card.is_none_or(|u| u.get() == v.counter as u32)
        })
        || s.relics.iter().any(|v| {
            matches!(v.kind, R::Vambrace | R::PaelsLegion)
                && v.counter < 0
                && card.is_none_or(|u| u.get() == v.counter.unsigned_abs())
        })
        || p.fool.as_ref().is_some_and(|f| {
            s.attacks.latches().aim_source.is_some_and(hits)
                || f.aim_spent.and_then(|(_, id, _)| id).is_some_and(hits)
                || f.stretch_latch.is_some_and(|(id, _, _)| hits(id))
                || s.exec
                    .parked_walks()
                    .iter()
                    .any(|w| w.ev.card.is_some_and(hits))
                || !f.open_plays.is_empty()
        })
}

// ── S-11 부분 순서 축소의 가드 ──
//
// S-11은 이웃한 두 순수 카드(기본 타격·수비, [`pure_card`])의 순서만 고정한다.
// 공격↔수비 교환(타격 뒤 수비를 막음)과 수비↔수비 교환(내용 키 오름차순)을 따로
// 켠다. 두 순서가 같은 국면에 닿으려면, 그 두 장을 내는 동안에 일어나는 일이
// 순서에 무관하면 된다(그 뒤의 수는 같은 국면에서 같다). 그래서 가드는 "이 쌍
// 안에서" 순서 민감 효과가 일어날 수 있는지만 본다(쌍 국소 판정).
//
// 순수 카드가 바꾸는 것: 플레이어 방어도(수비), 대상 적 하나의 HP·방어도(타격),
// 이번 턴 카드·공격·스킬 수, 손패에서 빠짐, 버린 더미에 쌓임. 바꾸지 않는 것:
// 화살·조준·종지부(화살 피해만), 선율(태그 없음), 플레이어 HP, 포션, 디버프.

/// S-11의 두 교환을 모두 끄는 `TurnContext` 비트.
/// * `ORDER_OBSERVABLE`: 버린 더미 순서가 바뀐다.
/// * `HAND_ORDER_READER`: 손패 순서 판독(보수적).
/// * `RELIC_FIRST`, `DEBUFF_FIRST`: 미발동 래치(첫 공격·첫 방어도 등).
/// * `ENEMY_PLAY_REACTOR`: 카드 플레이에 반응하는 적(둔화는 플레이 수로 피해를 바꾼다).
/// * `LATCH_PENDING`: 복사(다음 카드 두 번)·거대화·활력.
///
/// 카운터·일시 버프 유물(`RELIC_COUNT`, `RELIC_TRANSIENT`, `RNG_EVENT`,
/// `DRAW_EVENT`, `HAND_SIZE_READER`)은 [`por_relics`]가 유물별로, 풀 래치
/// (`FOOL_LATCH`)는 플레이어 파워 판정이, 적 반응은 [`S11_ATTACK_BLOCKERS`]와
/// 처치 가능성이 정밀하게 본다. `SELF_HP_THRESHOLD`(붉은 해골·고깃덩어리)와
/// `FOOL_MELODY_READER`는 순수 카드가 플레이어 HP·선율을 바꾸지 않아 무관하다.
pub const S11_BLOCKERS: u64 = RELIC_FIRST
    | ORDER_OBSERVABLE
    | DEBUFF_FIRST
    | ENEMY_PLAY_REACTOR
    | HAND_ORDER_READER
    | LATCH_PENDING;

/// 공격↔수비 교환만 끄는 비트(수비끼리는 적을 건드리지 않는다). 맞으면 반응하는
/// 적과 피해 상한 적. 사망·소환·위치 반응(`ENEMY_DEATH_REACTOR`,
/// `ENEMY_SPAWN_ON_DEATH`, `ENEMY_POSITIONAL`)은 이 쌍의 타격이 적을 죽일 수 있을
/// 때만 끈다([`kill_possible`]).
pub const S11_ATTACK_BLOCKERS: u64 = ENEMY_HIT_REACTOR | HP_CAP_ENEMY;
const S11_KILL_BLOCKERS: u64 = ENEMY_DEATH_REACTOR | ENEMY_SPAWN_ON_DEATH | ENEMY_POSITIONAL;

/// 예전(Phase 3 1부)의 단일 차단 마스크. 실측 비교(`turn_space`)용 기록.
pub const S11_LEGACY_BLOCKERS: u64 = RELIC_COUNT
    | RELIC_FIRST
    | RELIC_TRANSIENT
    | RNG_EVENT
    | DRAW_EVENT
    | ORDER_OBSERVABLE
    | DEBUFF_FIRST
    | ENEMY_PLAY_REACTOR
    | ENEMY_HIT_REACTOR
    | ENEMY_DEATH_REACTOR
    | ENEMY_SPAWN_ON_DEATH
    | ENEMY_POSITIONAL
    | HP_CAP_ENEMY
    | FOOL_LATCH
    | FOOL_IMPALED
    | FOOL_MELODY_READER
    | HAND_ORDER_READER
    | HAND_SIZE_READER
    | SELF_HP_THRESHOLD
    | LATCH_PENDING;

/// S-11 순수 카드의 부류.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pure {
    /// 무태그 순수 방어(수비): 방어도 = 기본 + 민첩(손상)만.
    Block,
    /// 단순 단일 공격(타격): 대상 하나에 피해 한 번만.
    Attack,
}

/// 카드 `c`가 S-11 순수 카드인가. 기본 타격·수비(캐릭터별) 중 인챈트·고통·
/// 재생 없는 것만(`plain_basic`). 그 밖은 어떤 효과든 의심스러우므로 넣지 않는다.
pub(crate) fn pure_card(c: &sts2_core::Card) -> Option<Pure> {
    use sts2_core::cards::CardType;
    if !plain_basic(c) {
        return None;
    }
    match c.card_type {
        CardType::Skill => Some(Pure::Block),
        CardType::Attack => Some(Pure::Attack),
        _ => None,
    }
}

/// 카드 플레이에 반응하지 않는 플레이어 파워(정적 수정치·턴 경계 효과).
const PLAYER_STATIC: &[P] = &[
    P::Strength,
    P::Dexterity,
    P::Focus,
    P::Weak,
    P::Vulnerable,
    P::Frail,
    P::Plating,
    P::Metallicize,
    P::Artifact,
    P::Ritual,
    P::Regen,
    P::Thorns,
    P::Buffer,
    P::Intangible,
    P::EnergyNextTurn,
    P::DrawCardsNextTurn,
    P::BlockNextTurn,
    P::RetainHand,
];

/// 화살 피해(`FromArrow`)에만 작용하는 풀 파워(`hooks.rs` `AimPower`·
/// `QuietusPower`·`HoningPower`·`DislikeYouPower`): 순수 타격(화살 아님)·수비와
/// 무관하다. 조준의 래치는 화살 공격 명령에서만 잡힌다(`fool::begin_arrow_attack`).
const ARROW_ONLY: &[P] = &[P::Aim, P::Quietus, P::Honing, P::DislikeYou];

/// 맞아도 반응하지 않는 적 파워(공격이 끼는 교환에 필요). 가시·화염 장벽처럼
/// 공격자에게 피해를 돌려주는 파워는 방어도 순서에 따라 결과가 달라지므로 없다.
/// 판금은 턴 종료 방어도·감소뿐이다(`hooks.rs` `PlatingPower.BeforeTurnEndEarly`).
/// 꿰뚫림은 맞은 횟수로 화살을 빼지만(`fool::on_damage_received`) 그 결과
/// (화살 회수·노끈 방어도)는 타격 시점에 가산적으로 일어나 수비 순서와 무관하다
/// (에너지를 주는 야 파워는 정적이 아니어서 이미 꺼진다).
const ENEMY_STATIC: &[P] = &[
    P::Plating,
    P::Strength,
    P::Weak,
    P::Vulnerable,
    P::Frail,
    P::Poison,
    P::Ritual,
    P::Artifact,
    P::Minion,
    P::Doom,
    P::Metallicize,
    P::Regen,
    P::Impaled,
    P::DislikeYou,
];

/// S-11을 노드 `s`에서 쓸 수 있는가: (순수 방어끼리, 순수 방어 대 순수 공격).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PorCtx {
    pub block: bool,
    pub attack: bool,
}

impl PorCtx {
    pub(crate) fn any(self) -> bool {
        self.block || self.attack
    }
}

// `sts2_core::relic_effects::helpers`의 무지개 반지 마스크(crate 비공개라 옮겨 둔다).
const RAINBOW_ATTACK: i32 = 0b001;
const RAINBOW_SKILL: i32 = 0b010;
const RAINBOW_ALL: i32 = 0b111;
const RAINBOW_ACTIVATED: i32 = 0b1000;

/// 노드 `s`에서 시작하는 순수 카드 쌍 안에서 유물이 순서 민감하게 발동할 수
/// 있는가(카탈로그 R-4의 쌍 국소판). `kill`: 쌍의 타격이 적을 죽일 수 있다.
/// 반환: (수비↔수비 허용, 공격↔수비 허용).
///
/// 공격↔수비 쌍은 공격 1·스킬 1, 수비↔수비 쌍은 스킬 2장이다. 카운터가 쌍 안에서
/// 임계에 닿지 못하면 효과가 없고, 닿더라도 효과가 두 카드의 결과에 무관하면 된다.
/// * 무관: 표창(힘은 그 뒤 공격만), 장식용 부채(가산 방어도), 사슬낫(무작위
///   피해는 타격 자체를 확률 간선으로 만들 뿐이고, 타격의 공격 순번은 두 순서에서
///   같다), 펜 촉(10번째 공격 = 같은 타격), 소리굽쇠(가산 방어도), 수량만 세는
///   벨벳 초커·회중시계·병법서·찰랑이는 대야·파엘의 눈·지휘봉, 나선형 다트(단도만),
///   붉은 해골·고깃덩어리(플레이어 HP 불변).
/// * 수리검(민첩)·쌍절곤(에너지: 합법성): 공격↔수비에서 타격이 임계면 끈다.
/// * 편지 칼(전체 피해: 처치·반응 시점): 쌍의 스킬로 임계에 닿으면 끈다.
/// * 쇠몽둥이(드로우: 확률 잎 위치), 멋진 스카프(무료 카드 위치): 쌍으로 닿으면 끈다.
/// * 무지개 반지(힘·민첩): 쌍으로 완성될 수 있으면 끈다.
/// * 그렘린 뿔(처치 시 에너지·드로우): 처치 가능하면 공격↔수비를 끈다.
/// * 멈추지 않는 팽이(빈 손패 드로우): 손패가 2장 이하이면 끈다.
pub(crate) fn por_relics(s: &CombatState, kill: bool) -> PorCtx {
    let mut out = PorCtx {
        block: true,
        attack: true,
    };
    for r in s.relics.iter().filter(|r| !r.is_melted) {
        // 임계 `n`까지 남은 수가 `k` 이하(음수 카운터는 대기 중: 보수적으로 참).
        let near = |n: i32, k: i32| r.counter < 0 || n - r.counter.rem_euclid(n) <= k;
        match r.kind {
            R::Kunai => out.attack &= !near(3, 1),
            R::Nunchaku => out.attack &= !near(10, 1),
            R::LetterOpener => {
                out.attack &= !near(3, 1);
                out.block &= !near(3, 2);
            }
            R::IronClub => {
                if near(4, 2) {
                    out = PorCtx::default();
                }
            }
            R::BrilliantScarf => {
                let n = sts2_core::hooks::brilliant_scarf_free_after(s.game_version) + 1;
                if near(n, 2) {
                    out = PorCtx::default();
                }
            }
            R::RainbowRing => {
                if r.counter & RAINBOW_ACTIVATED == 0 {
                    let m = r.counter & RAINBOW_ALL;
                    out.attack &= (m | RAINBOW_ATTACK | RAINBOW_SKILL) != RAINBOW_ALL;
                    out.block &= m & RAINBOW_SKILL != 0 || (m | RAINBOW_SKILL) != RAINBOW_ALL;
                }
            }
            R::GremlinHorn => out.attack &= !kill,
            R::UnceasingTop => {
                if s.player.hand.len() <= 2 {
                    out = PorCtx::default();
                }
            }
            _ => {}
        }
    }
    out
}

/// 노드 `s`의 순수 타격 한 장이 살아 있는 적을 죽일 수 있는가(보수적 상한).
/// 상한 = 4 × (손패 순수 타격의 최대 기본 피해 + 양의 힘): 취약(1.5)·펜 촉(2)을
/// 겹쳐도(3배) 넘는다. 피해를 키우는 다른 파워는 정적 목록 밖이라 이미 꺼진다.
pub(crate) fn kill_possible(s: &CombatState) -> bool {
    let best = s
        .player
        .hand
        .iter()
        .filter_map(|&u| sts2_core::card_by_uid(&s.cards, u))
        .filter(|c| pure_card(c) == Some(Pure::Attack))
        .map(|c| c.base_damage)
        .max();
    let Some(best) = best else { return false };
    let ub = 4 * (best.max(0) + s.player_power_amount(P::Strength).max(0)) + 1;
    s.enemy_uids.iter().any(|u| {
        sts2_core::creature_by_id(&s.creatures, u.0)
            .is_some_and(|c| c.current_hp > 0 && c.current_hp + c.block.max(0) <= ub)
    })
}

/// 노드 `s`의 S-11 문맥. 열린 플레이·선택·협동·외부 uid 참조가 없고, 두 교환을
/// 모두 끄는 비트([`S11_BLOCKERS`], 노드에서 다시 계산)가 없을 때, 유물
/// ([`por_relics`])·플레이어 파워·적 파워·처치 가능성으로 두 교환을 따로 정한다.
pub(crate) fn por_ctx(s: &CombatState) -> PorCtx {
    por_ctx_why(s).0
}

/// [`por_ctx`]와 그 이유(진단용, `turn_space`의 `por_why`).
pub(crate) fn por_ctx_why(s: &CombatState) -> (PorCtx, String) {
    if s.pending_choice.is_some()
        || s.phase != sts2_core::CombatPhase::PlayerPlayPhase
        || !s.allies.is_empty()
        || !s.player.play.is_empty()
    {
        return (PorCtx::default(), "phase".into());
    }
    if external_reference(s, None) {
        return (PorCtx::default(), "uid_ref".into());
    }
    let flags = TurnContext::at_root(s).flags;
    if flags & S11_BLOCKERS != 0 {
        return (PorCtx::default(), format!("flags:{:#x}", flags & S11_BLOCKERS));
    }
    let player = s.player.creature_uid.map(|u| u.0);
    let kinds = |ids: &[sts2_core::PowerUid]| -> Vec<P> {
        ids.iter()
            .filter_map(|u| s.powers.get_by_id(u.0))
            .map(|p| p.kind)
            .collect()
    };
    let mut ppow = kinds(&s.player.powers);
    if let Some(c) = player.and_then(|id| sts2_core::creature_by_id(&s.creatures, id)) {
        ppow.extend(kinds(&c.powers));
    }
    let mut why = Vec::new();
    let mut block = true;
    for k in ppow {
        if PLAYER_STATIC.contains(&k) || ARROW_ONLY.contains(&k) {
            continue;
        }
        if k == P::Stretch {
            // 스트레칭은 그 턴 첫 방어도 카드에 붙는다: 공격↔수비에서는 어느
            // 순서든 같은 수비가 받지만, 수비끼리는 받는 카드가 바뀐다(손상 반올림).
            block = false;
            continue;
        }
        return (PorCtx::default(), format!("ppow:{k:?}"));
    }
    let kill = kill_possible(s);
    let rel = por_relics(s, kill);
    let mut out = PorCtx {
        block: block && rel.block,
        attack: rel.attack,
    };
    if !rel.block || !rel.attack {
        why.push("relic".to_string());
    }
    if flags & S11_ATTACK_BLOCKERS != 0 {
        out.attack = false;
        why.push(format!("atk_flags:{:#x}", flags & S11_ATTACK_BLOCKERS));
    }
    if kill && flags & S11_KILL_BLOCKERS != 0 {
        out.attack = false;
        why.push(format!("kill_flags:{:#x}", flags & S11_KILL_BLOCKERS));
    }
    if kill && s.relics.owns(R::WhisperingEarring) {
        out.attack = false;
        why.push("earring".into());
    }
    if out.attack {
        for u in &s.enemy_uids {
            let Some(c) = sts2_core::creature_by_id(&s.creatures, u.0) else { continue };
            if c.current_hp <= 0 {
                continue;
            }
            if let Some(k) = kinds(&c.powers).into_iter().find(|k| !ENEMY_STATIC.contains(k)) {
                out.attack = false;
                why.push(format!("epow:{k:?}"));
                break;
            }
        }
    }
    (out, why.join(","))
}
