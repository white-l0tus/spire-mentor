//! When in a turn a potion is worth drinking, for pruning a turn's search
//! (`experiments/advisor/potion_order_classes.md`).
//!
//! - [`Class::Prefix`]: drinking it before anything else this turn is never
//!   worse (a buff, a resource, a debuff the later plays use) or makes no
//!   difference (its effect waits for the turn's end or the enemy's turn).
//!   The search drinks these only at the turn's start, in a fixed order by
//!   kind, so their orderings are not enumerated.
//! - [`Class::End`]: its place is fixed and late (after the turn's block,
//!   self-damage or other potions). Once one is drunk, only other `End`
//!   potions and ending the turn follow.
//! - [`Class::Free`]: the best moment depends on the hand, the piles or the
//!   enemies; searched as any action.
//!
//! [`PotionRules::for_state`] demotes classes when a relic, power or enemy
//! the decompilation shows reacting to a potion or to its effect is present
//! (the doc's "예외" table).

use sts2_core::potions::PotionKind as K;
use sts2_core::{Action, CombatState, PowerKind, RelicKind};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Prefix,
    End,
    Free,
}

/// The class with no relic, power or enemy in play.
#[must_use]
pub fn base_class(k: K) -> Class {
    match k {
        K::StrengthPotion
        | K::FlexPotion
        | K::FyshOil
        | K::DexterityPotion
        | K::SpeedPotion
        | K::EnergyPotion
        | K::RadiantTincture
        | K::StarPotion
        | K::FocusPotion
        | K::PotionOfCapacity
        | K::VulnerablePotion
        | K::PotionOfBinding
        | K::PoisonPotion
        | K::SoldiersStew
        | K::KingsCourage
        | K::BoneBrew
        | K::GhostInAJar
        | K::BlockPotion
        | K::ShipInABottle
        // timing within the turn makes no difference
        | K::WeakPotion
        | K::BeetleJuice
        | K::ShacklingPotion
        | K::PotionOfDoom
        | K::PowderedDemise
        | K::HeartOfIron
        | K::LiquidBronze
        | K::RegenPotion
        | K::MazalethsGift
        | K::StableSerum
        | K::FruitJuice => Class::Prefix,
        K::Fortifier | K::LuckyTonic | K::BloodPotion | K::Ambergris | K::EntropicBrew => Class::End,
        // 거대화·신중함: spent by the next attack, so their place is "just
        // before the attack to boost" (measured: drinking them first lost
        // lines where another attack had to go first)
        _ => Class::Free,
    }
}

const DEBUFFS: [K; 8] = [
    K::VulnerablePotion,
    K::PotionOfBinding,
    K::PoisonPotion,
    K::WeakPotion,
    K::BeetleJuice,
    K::ShacklingPotion,
    K::PotionOfDoom,
    K::PowderedDemise,
];
/// The `Prefix` potions aimed at one enemy (they turn the player under
/// 포위됨).
const TARGETED: [K; 6] = [
    K::VulnerablePotion,
    K::PoisonPotion,
    K::WeakPotion,
    K::BeetleJuice,
    K::PotionOfDoom,
    K::PowderedDemise,
];

/// The classes for one turn's root, with the reasons any were demoted.
#[derive(Clone, Debug, Default)]
pub struct PotionRules {
    free: Vec<K>,
    end_free: bool,
    pub reasons: Vec<&'static str>,
}

fn enemy_has(s: &CombatState, kind: PowerKind) -> bool {
    s.enemy_uids.iter().any(|&u| {
        sts2_core::creature_by_id(&s.creatures, u.0).is_some_and(|c| {
            c.current_hp > 0
                && c.powers.iter().any(|&p| {
                    s.powers
                        .get_by_id(p.0)
                        .is_some_and(|p| p.kind == kind && p.amount > 0)
                })
        })
    })
}

impl PotionRules {
    /// The rules at `s`, the turn's root.
    #[must_use]
    pub fn for_state(s: &CombatState) -> Self {
        let mut r = Self::default();
        let demote = |r: &mut Self, ks: &[K], why: &'static str| {
            r.free.extend_from_slice(ks);
            r.reasons.push(why);
        };
        let ctx = crate::turn_context::TurnContext::at_root(s);
        use crate::turn_context::Rule;
        if s.relics.owns(RelicKind::ReptileTrinket) {
            // every drink gives strength: no potion waits for the end
            r.end_free = true;
            r.reasons.push("reptile_trinket");
        }
        if s.relics.owns(RelicKind::BeltBuckle) {
            r.end_free = true;
            r.reasons.push("belt_buckle");
        }
        if s.player_power_amount(PowerKind::Surrounded) > 0 {
            demote(&mut r, &TARGETED, "surrounded");
        }
        if enemy_has(s, PowerKind::Artifact) {
            demote(&mut r, &DEBUFFS, "enemy_artifact");
        }
        if !ctx.allows(Rule::PrefixDebuff) {
            demote(&mut r, &DEBUFFS, "death_spawn_or_unsettling_lamp");
        }
        if !ctx.allows(Rule::PrefixBlock) {
            demote(&mut r, &[K::BlockPotion, K::ShipInABottle], "shadowmeld");
        }
        if !ctx.allows(Rule::PrefixStrength) {
            demote(
                &mut r,
                &[K::StrengthPotion, K::FlexPotion, K::FyshOil],
                "ruined_helmet",
            );
        }
        if s.player_power_amount(PowerKind::Juggernaut) > 0 {
            demote(
                &mut r,
                &[K::BlockPotion, K::ShipInABottle, K::Fortifier],
                "juggernaut",
            );
        }
        if s.player_power_amount(PowerKind::Vicious) > 0 {
            demote(
                &mut r,
                &[K::VulnerablePotion, K::PotionOfBinding],
                "vicious",
            );
        }
        if s.player_power_amount(PowerKind::SleightOfFlesh) > 0 {
            demote(&mut r, &DEBUFFS, "sleight_of_flesh");
        }
        if s.player_power_amount(PowerKind::BlackHole) > 0 {
            demote(&mut r, &[K::StarPotion], "black_hole");
        }
        if s.relics.owns(RelicKind::RedSkull) {
            demote(&mut r, &[K::FruitJuice], "red_skull");
        }
        r
    }

    #[must_use]
    pub fn class(&self, k: K) -> Class {
        let c = base_class(k);
        if self.free.contains(&k) || (c == Class::End && self.end_free) {
            Class::Free
        } else {
            c
        }
    }
}

/// Where a walk through the turn stands, for [`Phase::step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Phase {
    /// Nothing but `Prefix` potions taken yet.
    pub started: bool,
    /// An `End` potion taken: only `End` potions and ending the turn follow.
    pub ending: bool,
    /// The last `Prefix` potion's kind, for the fixed order.
    pub last_prefix: u16,
    /// `Free` potions taken this turn.
    pub free_used: u8,
    /// 거대화를 마신 직후. 이미 루트에 있던 래치는 미룰 수 없다.
    pub attack_latch: bool,
    /// 직전 플레이 앞으로 카드 생성 포션을 옮길 수 있는 경우.
    pub generator_before: bool,
}

/// The potion `a` drinks at `s`, if it drinks one.
#[must_use]
pub fn potion_of(s: &CombatState, a: &Action) -> Option<K> {
    let slot = match a {
        Action::DrinkPotion { potion_slot, .. } | Action::DrinkPotionAtAlly { potion_slot, .. } => {
            *potion_slot
        }
        Action::UsePotion { slot, .. } => *slot,
        _ => return None,
    };
    s.player.potions.get(usize::from(slot)).copied()
}

/// Whether `a` names a potion at all (drink, or any other potion action such
/// as a discard).
#[must_use]
pub fn is_potion_action(a: &Action) -> bool {
    matches!(
        a,
        Action::DrinkPotion { .. } | Action::UsePotion { .. } | Action::DrinkPotionAtAlly { .. }
    ) || format!("{a:?}").contains("Potion")
}

fn generation_count(k: K) -> usize {
    match k {
        K::AttackPotion | K::SkillPotion | K::PowerPotion | K::ColorlessPotion => 1,
        K::PotOfGhouls => 2,
        K::OrobicAcid | K::CosmicConcoction | K::BottledSong | K::CunningPotion => 3,
        _ => 0,
    }
}

// 연무에서 스킬 외 카드는 여전히 사용할 수 있다.
fn locked_generator(s: &CombatState, k: K) -> bool {
    generation_count(k) != 0
        && ((s.player.card_plays_started_this_turn > 0
            && s.player_power_amount(PowerKind::Ringing) > 0)
            || (matches!(k, K::SkillPotion | K::PotOfGhouls)
                && s.player.cards_played_this_turn[sts2_core::cards::CardType::Skill.index()] > 0
                && s.player_power_amount(PowerKind::Smoggy) > 0))
}

fn simple_potion_order(s: &CombatState) -> bool {
    s.allies.is_empty()
        && s.relics
            .iter()
            .all(|r| r.is_melted || crate::turn_context::passive_during_play(r.kind))
        && s.powers.as_slice().iter().all(|p| {
            matches!(
                p.kind,
                PowerKind::Aim
                    | PowerKind::Strength
                    | PowerKind::Dexterity
                    | PowerKind::Ringing
                    | PowerKind::Smoggy
                    | PowerKind::Gigantification
                    | PowerKind::Vigor
                    | PowerKind::Artifact
            )
        })
}

impl Phase {
    /// The phase after taking `a` at `s`, or `None` when the rules skip `a`
    /// there. `free_cap` caps the `Free` potions per turn (`None`: no cap).
    #[must_use]
    pub fn step(
        self,
        rules: &PotionRules,
        s: &CombatState,
        a: &Action,
        free_cap: Option<u8>,
    ) -> Option<Self> {
        self.step_raw(rules, s, a, free_cap)
            .map(|p| p.normal(free_cap))
    }

    /// Only what still constrains the rest of the walk, so equal states in
    /// equivalent phases merge: the fixed order matters only before the turn
    /// starts, the `Free` count only under a cap.
    fn normal(self, free_cap: Option<u8>) -> Self {
        Self {
            last_prefix: if self.started { 0 } else { self.last_prefix },
            free_used: if free_cap.is_some() {
                self.free_used
            } else {
                0
            },
            ..self
        }
    }

    fn step_raw(
        self,
        rules: &PotionRules,
        s: &CombatState,
        a: &Action,
        free_cap: Option<u8>,
    ) -> Option<Self> {
        // A choice on screen is answered whatever the phase.
        if s.pending_choice.is_some() {
            return Some(Self {
                started: true,
                ..self
            });
        }
        let Some(k) = potion_of(s, a) else {
            if is_potion_action(a) {
                // throwing a potion away never helps within a turn (벨트 버클 aside)
                return s.relics.owns(RelicKind::BeltBuckle).then_some(Self {
                    started: true,
                    ..self
                });
            }
            if *a == Action::EndTurn {
                return Some(self);
            }
            let played = match a {
                Action::PlayCard { hand_index, .. } => s
                    .player
                    .hand
                    .get(usize::from(*hand_index))
                    .and_then(|&u| sts2_core::card_by_uid(&s.cards, u)),
                _ => None,
            };
            if self.attack_latch
                && simple_potion_order(s)
                && played.is_some_and(|c| {
                    crate::turn_context::plain_basic(c)
                        && c.card_type == sts2_core::cards::CardType::Skill
                })
            {
                return None;
            }
            let generator_before = s.player.potions.iter().any(|&k| generation_count(k) != 0)
                && (s.player_power_amount(PowerKind::Ringing) > 0
                    || s.player_power_amount(PowerKind::Smoggy) > 0)
                && simple_potion_order(s)
                && s.player.hand.len() + 3 <= sts2_core::cards::HAND_LIMIT
                && played.is_some_and(|c| {
                    let mut plain = *c;
                    plain.affliction = None;
                    crate::turn_context::plain_basic(&plain)
                })
                && crate::turn_context::TurnContext::at_root(s).flags
                    & crate::turn_context::HAND_SIZE_READER
                    == 0;
            return (!self.ending).then_some(Self {
                started: true,
                attack_latch: false,
                generator_before,
                ..self
            });
        };
        if self.generator_before && locked_generator(s, k) {
            return None;
        }
        // 포션이 끼면 자동 플레이 가능성까지 고려해 기존 정렬 제약을 푼다.
        let next = Self {
            generator_before: false,
            attack_latch: k == K::GigantificationPotion && simple_potion_order(s),
            ..self
        };
        match rules.class(k) {
            Class::Prefix => {
                let ord = k as u16;
                (!self.started && !self.ending && ord >= self.last_prefix).then_some(Self {
                    last_prefix: ord,
                    ..next
                })
            }
            Class::End => Some(Self {
                started: true,
                ending: true,
                ..next
            }),
            Class::Free => {
                let under = free_cap.is_none_or(|c| self.free_used < c);
                (!self.ending && under).then_some(Self {
                    started: true,
                    free_used: self.free_used + 1,
                    ..next
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_classes_follow_the_doc() {
        assert_eq!(base_class(K::StrengthPotion), Class::Prefix);
        assert_eq!(base_class(K::WeakPotion), Class::Prefix);
        assert_eq!(base_class(K::Fortifier), Class::End);
        assert_eq!(base_class(K::EntropicBrew), Class::End);
        assert_eq!(base_class(K::Duplicator), Class::Free);
        assert_eq!(base_class(K::SwiftPotion), Class::Free);
        assert_eq!(base_class(K::FirePotion), Class::Free);
        assert_eq!(base_class(K::GigantificationPotion), Class::Free);
        assert_eq!(base_class(K::PrecisionPotion), Class::Free);
    }

    #[test]
    fn demotion_moves_a_class_to_free() {
        let r = PotionRules {
            free: vec![K::VulnerablePotion],
            end_free: true,
            reasons: vec![],
        };
        assert_eq!(r.class(K::VulnerablePotion), Class::Free);
        assert_eq!(r.class(K::Fortifier), Class::Free);
        assert_eq!(r.class(K::StrengthPotion), Class::Prefix);
    }
}
