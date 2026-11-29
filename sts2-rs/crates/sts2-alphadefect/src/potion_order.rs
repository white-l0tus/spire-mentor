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
        let helmet_armed = s
            .relics
            .iter()
            .any(|x| x.kind == RelicKind::RuinedHelmet && x.counter == 0);
        if helmet_armed {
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
            return (!self.ending).then_some(Self {
                started: true,
                ..self
            });
        };
        match rules.class(k) {
            Class::Prefix => {
                let ord = k as u16;
                (!self.started && !self.ending && ord >= self.last_prefix).then_some(Self {
                    last_prefix: ord,
                    ..self
                })
            }
            Class::End => Some(Self {
                started: true,
                ending: true,
                ..self
            }),
            Class::Free => {
                let under = free_cap.is_none_or(|c| self.free_used < c);
                (!self.ending && under).then_some(Self {
                    started: true,
                    free_used: self.free_used + 1,
                    ..self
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
