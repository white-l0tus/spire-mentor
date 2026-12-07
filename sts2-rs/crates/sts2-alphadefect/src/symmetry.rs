//! Symmetric outcomes: a random event whose outcomes differ only in WHICH
//! of several identical cards it touched leaves one outcome, not several.
//!
//! Punch of Joy (`Cards/PunchOfJoy.cs`) transforms a random Sadness in the
//! hand into Joy (`StableShuffle(Rng.CombatCardSelection)` over the hand's
//! Sadness, the first N transformed in place by `CardCmd.Transform`). With
//! one Sadness, or several that are the same card in every respect, every
//! roll leaves the same hand as a multiset: a Joy and the other Sadness,
//! only their uids and places differ. The engine states differ (the card
//! uids are arena handles), the fights do not.
//!
//! * [`key`]: a fight state with its card uids relabelled canonically (the
//!   hand as a multiset of card identities, then every pile in its order,
//!   then the rest of the card arena by identity), so two states that are
//!   the same fight up to which identical card is which compare equal. The
//!   relabelling is textual over every `CardUid(n)` of the state's `Debug`,
//!   so a uid any record holds (a pile, the play log, a card's own fields,
//!   a power) is renamed with it; a field holding a card uid as a bare
//!   number is not, and then the keys differ (the safe side).
//! * [`carry`]: whether a move's random outcome is invariant in that sense,
//!   by enumerating its outcomes on the engine: every RNG stream reseeded
//!   (the seeds searched as the dominance check searches its RNG worlds),
//!   the move replayed from the same fight, the keys compared. And which
//!   card of the hand after the move is, in every outcome, the same card as
//!   one of the hand before it (the turn plan keeps that card's place in
//!   the player's hand and names the others).
//! * [`same_end`]: [`crate::draw_first`]'s end-state comparison up to the
//!   relabelling (its fallback when the exact comparison differs).
//!
//! The dominance check's RNG-world classes ([`crate::dominance`]) are keyed
//! by [`key`] as well, so identical-outcome worlds are one class.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use sts2_core::dotnet_rng::Rng;
use sts2_core::{CardUid, CombatState};

use crate::replay::{self, card_key, Taken};

/// Reseeded worlds a move's outcome must agree in (the rebuild's own RNG
/// is one more). A roll with an outcome of probability p that differs is
/// missed with probability (1 - p)^48: under 1% for p = 1/10.
pub const WORLDS: usize = 48;

/// Seed base of [`carry`]'s worlds.
const SEED: u64 = 0x5E3D_C0DE;

/// The canonical label of every card uid of `s`: the hand by identity
/// (a multiset), then the draw, discard, exhaust and play piles in their
/// order, then the rest of the arena by identity.
fn labels(s: &CombatState) -> BTreeMap<u32, u32> {
    let mut map: BTreeMap<u32, u32> = BTreeMap::new();
    let mut next = 1u32;
    let mut put = |u: CardUid, map: &mut BTreeMap<u32, u32>| {
        if let std::collections::btree_map::Entry::Vacant(e) = map.entry(u.get()) {
            e.insert(next);
            next += 1;
        }
    };
    let p = &s.player;
    let mut hand: Vec<(String, CardUid)> = p.hand.iter().map(|&u| (card_key(s, u), u)).collect();
    hand.sort();
    for (_, u) in hand {
        put(u, &mut map);
    }
    for pile in [&p.draw[..], &p.discard[..], &p.exhaust[..], &p.play[..]] {
        for &u in pile {
            put(u, &mut map);
        }
    }
    let mut rest: Vec<(String, CardUid)> = s
        .cards
        .iter()
        .filter(|c| !map.contains_key(&c.uid.get()))
        .map(|c| (card_key(s, c.uid), c.uid))
        .collect();
    rest.sort();
    for (_, u) in rest {
        put(u, &mut map);
    }
    map
}

/// `text` with every `CardUid(n)` renamed by `map` (an unknown uid kept,
/// marked).
fn relabel(text: &str, map: &BTreeMap<u32, u32>) -> String {
    const PAT: &str = "CardUid(";
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find(PAT) {
        out.push_str(&rest[..i + PAT.len()]);
        rest = &rest[i + PAT.len()..];
        let n = rest.bytes().take_while(u8::is_ascii_digit).count();
        match rest[..n].parse::<u32>().ok().and_then(|u| map.get(&u)) {
            Some(l) => {
                let _ = write!(out, "{l}");
            }
            None => {
                out.push('?');
                out.push_str(&rest[..n]);
            }
        }
        rest = &rest[n..];
    }
    out.push_str(rest);
    out
}

/// The fight `s` as a comparison reads it ([`replay::canon`], the powers by
/// holder), its card uids relabelled canonically and its hand a multiset;
/// the event log left out (see [`same_end`]), the RNG cursors kept when
/// `rng`.
#[must_use]
pub fn key(s: &CombatState, relax: bool, rng: bool) -> String {
    let mut c = replay::canon(s, relax);
    c.combat_log.event_log = sts2_core::event_log::EventLog::default();
    if !rng {
        for r in crate::dominance::streams(&mut c) {
            *r = Rng::placeholder();
        }
    }
    let map = labels(s);
    let label = |u: CardUid| map.get(&u.get()).copied().unwrap_or(u32::MAX);
    c.player.hand.sort_by_key(|&u| label(u));
    c.cards.sort_by_key(|card| label(card.uid));
    relabel(&format!("{c:?}{}", replay::power_view(s)), &map)
}

/// The event log rows of `s` past the first `from`, as `replay::same_rows`
/// reads them, relabelled and sorted (a multiset).
fn rows(s: &CombatState, from: usize) -> Vec<String> {
    use sts2_core::event_log::EventLogEntry;
    let map = labels(s);
    let mut out: Vec<String> = s
        .combat_log
        .event_log
        .rows()
        .get(from..)
        .unwrap_or_default()
        .iter()
        .map(|r| {
            let mut r = *r;
            r.source = None;
            if let EventLogEntry::DamageReceived {
                hp_before,
                hp_after,
                unblocked,
                blocked,
                ..
            } = &mut r.entry
            {
                *hp_before = 0;
                *hp_after = 0;
                *unblocked += *blocked;
                *blocked = 0;
            }
            relabel(&format!("{r:?}"), &map)
        })
        .collect();
    out.sort();
    out
}

/// Two end states are the same fight up to which identical card is which:
/// [`key`] with the RNG cursors, and the event log rows past `from` as a
/// relabelled multiset.
#[must_use]
pub fn same_end(a: &CombatState, b: &CombatState, relax: bool, from: usize) -> bool {
    key(a, relax, true) == key(b, relax, true) && rows(a, from) == rows(b, from)
}

/// A move's outcome proven invariant ([`carry`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Carry {
    /// Per card of the hand after the move (in the plan's world, engine
    /// order): the hand index before the move of the card it is in every
    /// outcome, else `None`.
    pub carried: Vec<Option<usize>>,
    /// Worlds compared (the rebuild's own RNG and the reseeds).
    pub worlds: usize,
}

/// Is move `t` from `before` outcome-invariant? `after` is the fight the
/// plan's world reached with it. `Some` when, in the rebuild's own RNG and
/// every one of [`WORLDS`] reseeds of every stream, the move replays to the
/// same [`key`] (RNG cursors aside), draws nothing, and leaves no choice
/// open and the fight going; with which card of `after`'s hand is which
/// card of `before`'s in all of them.
#[must_use]
pub fn carry(before: &CombatState, t: Taken, after: &CombatState) -> Option<Carry> {
    if before.is_over || before.pending_choice.is_some() {
        return None;
    }
    if after.is_over || after.pending_choice.is_some() || replay::took_from_top(before, after) > 0 {
        return None;
    }
    let top0 = replay::TopMark::of(before);
    let relax = !sts2_mcts::dominance::order_is_observable(before);
    let played = match t {
        Taken::Play { uid, .. } => Some(uid),
        _ => None,
    };
    // Each card of the hand before (the played one aside) with its identity.
    let held: Vec<(usize, CardUid, String)> = before
        .player
        .hand
        .iter()
        .enumerate()
        .filter(|(_, &u)| Some(u) != played)
        .map(|(i, &u)| (i, u, card_key(before, u)))
        .collect();
    let mut kept = vec![true; held.len()];
    let mark = |st: &CombatState, kept: &mut [bool]| {
        for (k, (_, u, id)) in held.iter().enumerate() {
            if !st.player.hand.contains(u) || card_key(st, *u) != *id {
                kept[k] = false;
            }
        }
    };
    let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Option<usize> {
        let world = |seed: Option<u64>| -> Option<CombatState> {
            let mut st = before.clone();
            if let Some(s) = seed {
                crate::dominance::reseed(&mut st, s);
            }
            replay::exec(&mut st, t).ok()?;
            (!st.is_over && st.pending_choice.is_none() && top0.took(&st) == 0).then_some(st)
        };
        let first = world(None)?;
        let want = key(&first, relax, false);
        // The plan's world is the same fight (the host steps it as the run
        // loop does).
        if key(after, relax, false) != want {
            return None;
        }
        mark(&first, &mut kept);
        mark(after, &mut kept);
        for s in 1..=WORLDS as u64 {
            let st = world(Some(crate::dominance::mix(SEED, s)))?;
            if key(&st, relax, false) != want {
                return None;
            }
            mark(&st, &mut kept);
        }
        Some(WORLDS + 1)
    }));
    let worlds = got.ok().flatten()?;
    let carried = after
        .player
        .hand
        .iter()
        .map(|u| {
            held.iter()
                .zip(&kept)
                .find(|((_, h, _), &k)| k && h == u)
                .map(|((i, _, _), _)| *i)
        })
        .collect();
    Some(Carry { carried, worlds })
}

/// The name the player's board gives a card of `card`'s identity (id and
/// upgrade): a card of the mod's hand or piles, else the card id (the
/// advisor's names table renames it, `crate::rules35`).
fn board_name(state: &serde_json::Value, card: &sts2_core::cards::Card) -> String {
    use sts2_advisor::py;
    let up = card.upgraded || card.extra_upgrades > 0;
    let same = |c: &serde_json::Value| {
        let id = py::str_of(py::get(c, "id"));
        let id = id.rsplit('.').next().unwrap_or(&id).to_string();
        sts2_content::names::card_id_from_str(&id) == Some(card.card_id)
            && (py::int_of(py::get(c, "upgrade_level")) > 0 || py::truthy(py::get(c, "upgraded")))
                == up
    };
    let mut cards: Vec<&serde_json::Value> = py::list(state, "hand").iter().collect();
    for pile in ["draw_pile", "discard_pile", "exhaust_pile"] {
        let p = py::get(state, pile);
        let p = if p.is_array() { p } else { py::get(p, "cards") };
        cards.extend(py::as_list(p).iter());
    }
    if let Some(c) = cards
        .into_iter()
        .find(|c| same(c) && py::truthy(py::get(c, "name")))
    {
        return py::str_of(py::get(c, "name"));
    }
    let id = card.card_id.to_python_name().to_string();
    if up {
        format!("{id}+")
    } else {
        id
    }
}

/// The turn plan's walk past a move whose outcome [`carry`] proves
/// invariant: `walk` as it stood before the move, `action` the move (engine
/// combat form), `before` / `after_view` the fight around it as the walk
/// compares it, `state` the mod's board; `prev` / `after` the engine fight
/// before and after it, `t` the move. `None` when it is not proven (the
/// plan then ends after the move, as before).
#[must_use]
pub fn continue_walk(
    (walk, action, before, after_view, state): (
        &sts2_advisor::turn_plan::PlanWalk,
        &serde_json::Value,
        &serde_json::Value,
        &serde_json::Value,
        &serde_json::Value,
    ),
    prev: Option<&CombatState>,
    t: Option<Taken>,
    after: &CombatState,
) -> Option<sts2_advisor::turn_plan::PlanWalk> {
    let c = carry(prev?, t?, after)?;
    let names: Vec<String> = after
        .player
        .hand
        .iter()
        .map(|&u| {
            sts2_core::card_by_uid(&after.cards, u)
                .map_or_else(|| "?".into(), |k| board_name(state, k))
        })
        .collect();
    let mut w = walk.clone();
    w.advance_carried(action, before, after_view, &c.carried, &names);
    if replay::debug() {
        eprintln!("SYMMETRY carried {:?} done {}", c.carried, w.done);
    }
    (!w.done).then_some(w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_relabel_renames_every_card_uid() {
        let map: BTreeMap<u32, u32> = [(5, 1), (12, 2)].into_iter().collect();
        assert_eq!(
            relabel("[CardUid(12), CardUid(5)] x CardUid(7) CardUid(", &map),
            "[CardUid(2), CardUid(1)] x CardUid(?7) CardUid(?"
        );
    }
}
