//! Canonical answers to a card-selection screen, for pruning a turn's search.
//!
//! The engine answers a multi-pick screen one pick at a time
//! (`ResolveChoice { [i] }` appends `i` to `PendingChoice::picked`, a
//! `ResolveChoice { [] }` confirms) and runs the effect once, over the set
//! picked. `picked` is hashed in order, so k picks reach the same set by k!
//! paths through k! intermediate states. Two rules keep one path per
//! outcome:
//!
//! - **Ascending order:** a pick must come after every pick so far.
//! - **Equal cards:** among options that are the same card (same catalog
//!   card, upgrade, enchantments, costs and per-combat values; only the uid
//!   differs) from the same pile, the lower-indexed ones are picked first. A
//!   single-pick screen offers only the first of each group.
//!
//! The piles are hashed order-free (`hashing::pile_mix`), so an answer that
//! differs only in the order the picked cards land in a pile is already the
//! same state to the search. A card from the draw pile is equal to another
//! only when both sit in its unknown middle (a card whose place the player
//! knows is not interchangeable with one whose place is hidden).

use sts2_core::cards::PileKind;
use sts2_core::{Action, Card, CombatState, PendingChoice};

fn card(s: &CombatState, uid: sts2_core::CardUid) -> Option<Card> {
    sts2_core::card_by_uid(&s.cards, uid).copied()
}

/// Whether options `i` and `j` of `pc` lead to equal outcomes.
fn equal(s: &CombatState, pc: &PendingChoice, i: usize, j: usize) -> bool {
    let (a, b) = (pc.options[i], pc.options[j]);
    if a.card_id != b.card_id || a.upgraded != b.upgraded || a.source_pile != b.source_pile {
        return false;
    }
    match (a.card_uid, b.card_uid) {
        (None, None) => true,
        (Some(ua), Some(ub)) => {
            let (Some(ca), Some(mut cb)) = (card(s, ua), card(s, ub)) else {
                return false;
            };
            cb.uid = ca.uid;
            if ca != cb {
                return false;
            }
            if a.source_pile == Some(PileKind::Draw) {
                let hidden = sts2_core::cards::unknown_middle_uids(&s.player);
                return hidden.contains(&ua) && hidden.contains(&ub);
            }
            true
        }
        _ => false,
    }
}

/// Whether the search takes `a` at `s` (always, unless `a` is a pick on a
/// selection screen that another pick reaches the same outcome as).
#[must_use]
pub fn allowed(s: &CombatState, a: &Action) -> bool {
    let (Some(pc), Action::ResolveChoice { selection }) = (s.pending_choice.as_ref(), a) else {
        return true;
    };
    let [i] = selection.as_slice() else {
        return true;
    };
    let i = usize::from(*i);
    if i >= pc.options.len() {
        return true;
    }
    if pc.max_select <= 1 {
        return !(0..i).any(|j| equal(s, pc, i, j));
    }
    let after_last = pc.picked.iter().all(|&p| usize::from(p) < i);
    after_last && (0..i).all(|j| !equal(s, pc, i, j) || pc.picked.contains(&(j as u8)))
}
