//! Replaying a turn's moves on a rebuilt fight, forcing its draws, and
//! comparing two end states: the machinery the draw-first rule
//! ([`crate::draw_first`]) and the dominance check ([`crate::dominance`])
//! share.
//!
//! * [`Taken`] / [`exec`]: one engine move named by what it acts on (a card
//!   uid, a belt slot, a choice's card), played as the run loop plays it.
//! * [`pile_keys`] / [`outcomes`] / [`stacked`] / [`force`]: the draw pile
//!   by card identity, every ordered draw of N cards from it, and the pile
//!   with a chosen draw put on top, drawn as it lies.
//! * [`canon`] / [`power_view`] / [`same_rows`] / [`difference`]: the end
//!   state as a comparison reads it (the documented order-insensitive
//!   normalization; see [`crate::draw_first`]'s module doc for the fields).

use sts2_core::{Action, CardUid, CombatState, StepResult};

/// One engine move, named by what it acts on rather than an index (the
/// indices shift when the order changes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Taken {
    /// Play this card (its target: an `enemy_uids` index).
    Play { uid: CardUid, target: Option<u8> },
    /// Drink the potion in this belt slot.
    Potion { belt: u8, target: Option<u8> },
    /// Pick this card on the open choice (`None`: confirm / skip).
    Pick(Option<CardUid>),
    /// Pick the open choice's option at this index: an option that holds no
    /// card of the fight (a generated card).
    PickAt(u8),
}

/// Play `t` on `st`, as the run loop plays it (`RunManager::take_action`).
///
/// # Errors
///
/// The move is not legal on `st`: the card is not in hand, the potion is
/// gone, a choice is open (or none is), or the engine refuses it.
pub fn exec(st: &mut CombatState, t: Taken) -> Result<(), String> {
    if st.is_over {
        return Err("the fight is over".into());
    }
    match t {
        Taken::Play { uid, target } => {
            if st.pending_choice.is_some() {
                return Err("a choice is open".into());
            }
            let i = st
                .player
                .hand
                .iter()
                .position(|&u| u == uid)
                .ok_or("the card is not in hand")?;
            let i = u8::try_from(i).map_err(|_| "hand index")?;
            match sts2_core::combat_loop::play_card(st, i, target) {
                StepResult::InvalidTarget | StepResult::IllegalPlay => {
                    Err("the engine refuses the play".into())
                }
                _ => Ok(()),
            }
        }
        Taken::Potion { belt, target } => {
            if st.pending_choice.is_some() {
                return Err("a choice is open".into());
            }
            let potion_slot = belt_index(st, belt).ok_or("the potion is gone")?;
            match sts2_core::apply(
                st,
                Action::DrinkPotion {
                    potion_slot,
                    target,
                },
            ) {
                StepResult::InvalidTarget | StepResult::IllegalPlay => {
                    Err("the engine refuses the potion".into())
                }
                _ => Ok(()),
            }
        }
        Taken::Pick(card) => {
            let pc = st.pending_choice.as_ref().ok_or("no choice is open")?;
            let mut selection = smallvec::SmallVec::new();
            if let Some(uid) = card {
                let i = pc
                    .options
                    .iter()
                    .position(|o| o.card_uid == Some(uid))
                    .ok_or("the choice does not offer the card")?;
                selection.push(u8::try_from(i).map_err(|_| "option index")?);
            }
            let _ = sts2_core::apply(st, Action::ResolveChoice { selection });
            Ok(())
        }
        Taken::PickAt(i) => {
            let pc = st.pending_choice.as_ref().ok_or("no choice is open")?;
            if usize::from(i) >= pc.options.len() {
                return Err("the choice has no such option".into());
            }
            let mut selection = smallvec::SmallVec::new();
            selection.push(i);
            let _ = sts2_core::apply(st, Action::ResolveChoice { selection });
            Ok(())
        }
    }
}

/// The index into `player.potions` of the potion in belt slot `belt`.
#[must_use]
pub fn belt_index(st: &CombatState, belt: u8) -> Option<u8> {
    let p = &st.player;
    let j = if p.potion_slot_indices.len() == p.potions.len() {
        p.potion_slot_indices.iter().position(|&s| s == belt)
    } else {
        Some(usize::from(belt)).filter(|&j| j < p.potions.len())
    }?;
    u8::try_from(j).ok()
}

/// Play `moves` on `st` in order.
///
/// # Errors
///
/// The first move [`exec`] refuses.
pub fn run(st: &mut CombatState, moves: &[Taken]) -> Result<(), String> {
    for &t in moves {
        exec(st, t)?;
    }
    Ok(())
}

/// A card's identity apart from its instance: everything the card holds
/// (id, upgrades, cost changes, enchantments, afflictions ...), its uid
/// left out.
#[must_use]
pub fn card_key(st: &CombatState, uid: CardUid) -> String {
    match sts2_core::card_by_uid(&st.cards, uid) {
        Some(c) => {
            let mut c = *c;
            c.uid = CardUid::new(1).expect("nonzero");
            format!("{c:?}")
        }
        None => format!("?{uid:?}"),
    }
}

/// The draw pile's cards by identity, in pile order.
#[must_use]
pub fn pile_keys(st: &CombatState) -> Vec<(CardUid, String)> {
    st.player
        .draw
        .iter()
        .map(|&u| (u, card_key(st, u)))
        .collect()
}

/// The distinct identities of `pile` in first-seen order, and how many of
/// each it holds.
#[must_use]
pub fn kinds(pile: &[(CardUid, String)]) -> (Vec<String>, Vec<usize>) {
    let mut kinds: Vec<String> = Vec::new();
    let mut count: Vec<usize> = Vec::new();
    for (_, k) in pile {
        match kinds.iter().position(|x| x == k) {
            Some(i) => count[i] += 1,
            None => {
                kinds.push(k.clone());
                count.push(1);
            }
        }
    }
    (kinds, count)
}

/// Every ordered draw of `n` cards from `pile` (distinct identities at
/// each position, as many of one as the pile holds), as identity indices
/// into [`kinds`]; `None` past `cap`.
#[must_use]
pub fn outcomes(pile: &[(CardUid, String)], n: usize, cap: usize) -> Option<Vec<Vec<usize>>> {
    fn walk(
        count: &mut [usize],
        n: usize,
        cur: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
        cap: usize,
    ) -> bool {
        if cur.len() == n {
            out.push(cur.clone());
            return out.len() <= cap;
        }
        for k in 0..count.len() {
            if count[k] == 0 {
                continue;
            }
            count[k] -= 1;
            cur.push(k);
            let ok = walk(count, n, cur, out, cap);
            cur.pop();
            count[k] += 1;
            if !ok {
                return false;
            }
        }
        true
    }
    let (_, mut count) = kinds(pile);
    let mut out = Vec::new();
    walk(&mut count, n, &mut Vec::new(), &mut out, cap).then_some(out)
}

/// `pile` (uid, identity index) with the cards of `want` (identity
/// indices) put on top in that order (the first card of each identity, in
/// pile order) and the rest after them as they lie; `None` when the pile
/// lacks one.
#[must_use]
pub fn stacked(pile: &[(CardUid, Option<usize>)], want: &[usize]) -> Option<Vec<CardUid>> {
    let mut rest: Vec<(CardUid, Option<usize>)> = pile.to_vec();
    let mut top = Vec::with_capacity(pile.len());
    for &k in want {
        let i = rest.iter().position(|(_, x)| *x == Some(k))?;
        top.push(rest.remove(i).0);
    }
    top.extend(rest.into_iter().map(|(u, _)| u));
    Some(top)
}

/// `pile` with each card's identity index in `kinds`.
#[must_use]
pub fn kind_of(kinds: &[String], pile: Vec<(CardUid, String)>) -> Vec<(CardUid, Option<usize>)> {
    pile.into_iter()
        .map(|(u, k)| (u, kinds.iter().position(|x| *x == k)))
        .collect()
}

/// Draw `pile` from the top, as it lies (no draw-order roll).
pub fn force(st: &mut CombatState, pile: Vec<CardUid>) {
    let p = &mut st.player;
    p.deferred_draw_order = false;
    p.pinned_top.clear();
    p.pinned_bottom.clear();
    p.draw = pile.into_iter().collect();
}

/// The draw pile as a turn found it: what [`TopMark::took`] measures a
/// later state against.
///
/// `cards_drawn` alone does not see every card a turn takes off the top of
/// the pile. C# `CardPileCmd.AutoPlayFromDrawPile` (Lost Lute, Mayhem,
/// Havoc, Cascade, Distilled Chaos, I Am Invincible ...) takes the top card
/// and plays it without drawing it, so `cards_drawn` stays put. A check that
/// counts draws by `cards_drawn` then reads such a line as drawing nothing
/// and plays it in one world only, with the rebuild's top card: a line that
/// auto-plays a Defend off the top looks like it always blocks 5 more.
#[derive(Clone, Debug)]
pub struct TopMark {
    drawn: u16,
    pile: Vec<CardUid>,
    deferred: bool,
}

impl TopMark {
    #[must_use]
    pub fn of(st: &CombatState) -> Self {
        Self {
            drawn: st.cards_drawn,
            pile: st.player.draw.to_vec(),
            deferred: st.player.deferred_draw_order,
        }
    }

    /// How many cards `after` took off the top of the pile since the mark:
    /// the cards it drew, or more when cards left the top without a draw.
    ///
    /// With the pile's order laid out (`deferred_draw_order` clear: every
    /// forced world, [`force`], and every rebuilt real-game fight) the top
    /// is `draw[0]` and every take pops it, so a take shows as the run of
    /// the mark's top cards no longer in the pile. Cards put on the pile
    /// since do not count, and neither does a card a choice took from
    /// below the top, since nothing about the order shows there. Under a
    /// deferred order the pile's vector is not its physical order, so every
    /// card of the marked pile that left it counts (an over-count, which
    /// only makes a check enumerate more or prove less).
    #[must_use]
    pub fn took(&self, after: &CombatState) -> usize {
        let drawn = usize::from(after.cards_drawn.saturating_sub(self.drawn));
        let now = &after.player.draw;
        let gone = if self.deferred {
            self.pile.iter().filter(|u| !now.contains(u)).count()
        } else {
            self.pile.iter().take_while(|u| !now.contains(u)).count()
        };
        drawn.max(gone)
    }

    /// [`Self::took`] as a draw count (`Unit::drew`).
    #[must_use]
    pub fn took_u16(&self, after: &CombatState) -> u16 {
        u16::try_from(self.took(after)).unwrap_or(u16::MAX)
    }
}

/// The cards taken off the top of the draw pile from `before` to `after`
/// ([`TopMark::took`]).
#[must_use]
pub fn took_from_top(before: &CombatState, after: &CombatState) -> usize {
    TopMark::of(before).took(after)
}

/// The end state as the comparison reads it (see the module doc of
/// [`crate::draw_first`]).
#[must_use]
pub fn canon(s: &CombatState, relax: bool) -> CombatState {
    let mut c = s.clone();
    c.combat_log
        .card_play_log
        .sort_by_cached_key(|e| format!("{e:?}"));
    if relax {
        // No reader sees the order: sorted by card, then uid, so two
        // copies of a card discarded in the other order are the same pile.
        let order = |u: &CardUid| {
            (
                sts2_core::card_by_uid(&s.cards, *u).map(|c| {
                    (
                        c.card_id.to_python_name(),
                        u32::from(c.upgraded) + u32::from(c.extra_upgrades),
                    )
                }),
                u.0,
            )
        };
        c.player.discard.sort_by_cached_key(order);
        c.combat_log.last_attack_skill_played = None;
    }
    // A non-X card's paid cost of its latest play (`energy_spent`, C#
    // `ResourceInfo.EnergyValue`): overwritten at the start of every play
    // before anything reads it, so a card played earlier is the same card
    // as one that was not (`cards::observational_energy_spent`, GH #741).
    for k in &mut c.cards {
        k.energy_spent = sts2_core::cards::observational_energy_spent(k);
    }
    // Per-play scratch the engine sets when a play starts, before any read
    // (`PlayerCombatState::powered_hits_at_card_play_start` and its two
    // siblings; not hashed): the last play's leftovers.
    c.player.powered_hits_at_card_play_start = 0;
    c.player.attack_command_suppressed_this_play = false;
    c.combat_log.osty_attacks_at_card_play_start = 0;
    // A note's first play this turn is matched by the play's sequence number
    // (`fool::is_first_play_this_turn`), and every later play's number is
    // past every recorded one: only whether a note was played reads on.
    // `fool::hash_into` folds it the same way.
    if let Some(f) = c.player.fool.as_deref_mut() {
        // The play that began an arrow attack: read only against the
        // resolving card (`fool::attack_skipped`), cleared at every play
        // start (`note_play_started_body`).
        f.attacked_card = None;
        f.melody.first_started_seq = f.melody.first_started_seq.map(|s| u32::from(s != 0));
        // The melody runs lost this turn (v0.115.0): no play is open, so only
        // how many there were reads on (`fool::all_melodies_completion`).
        for l in &mut f.melody.lost {
            *l = sts2_core::fool::LostMelodies::default();
        }
    }
    // Powers by holder, in each holder's order, without their arena ids:
    // the ids count allocations, and the swap allocates in another order.
    c.powers = sts2_core::PowerStore::default();
    for cr in &mut c.creatures {
        cr.powers.clear();
    }
    c.player.powers.clear();
    for a in &mut c.allies {
        a.powers.clear();
    }
    c
}

/// One holder's powers, in its order, as their content (kind, amount,
/// counter, applier ...), without their arena ids.
#[must_use]
pub fn power_list(s: &CombatState, ids: &[sts2_core::PowerUid]) -> Vec<String> {
    ids.iter()
        .map(|p| match s.powers.get_by_id(p.0) {
            Some(w) => {
                let mut w = *w;
                w.id = std::num::NonZeroU32::MIN;
                format!("{w:?}")
            }
            None => "?".into(),
        })
        .collect()
}

/// Each holder's powers ([`power_list`]), for [`canon`]'s arena-free
/// comparison; the creatures in `skip` are left out.
#[must_use]
pub fn power_view_without(s: &CombatState, skip: &[std::num::NonZeroU32]) -> String {
    let creatures: Vec<_> = s
        .creatures
        .iter()
        .filter(|c| !skip.contains(&c.id))
        .map(|c| (c.id, power_list(s, &c.powers)))
        .collect();
    let allies: Vec<_> = s.allies.iter().map(|a| power_list(s, &a.powers)).collect();
    format!("{:?}", (creatures, power_list(s, &s.player.powers), allies))
}

/// Each holder's powers, in its order, as their content (kind, amount,
/// counter, applier ...), for [`canon`]'s arena-free comparison.
#[must_use]
pub fn power_view(s: &CombatState) -> String {
    power_view_without(s, &[])
}

/// The event log rows past the first `from` (the rows before the line
/// are the same in both orders), as a multiset: the plays happened in
/// another order. What only says where in the order an event fell is left
/// out: the card mid-flight it is attributed to (a draw or a Stretch bonus
/// lands under another card), a damage row's HP either side of the hit and
/// its split into blocked and unblocked (the enemy's block at that moment).
/// The event kinds, receivers and amounts stay. No rule reads the log (a
/// display record: `event_log::EventLog`'s `PartialEq`); HP, block and the
/// turn's counters are compared on the state itself.
#[must_use]
pub fn same_rows(a: &CombatState, b: &CombatState, from: usize) -> bool {
    use sts2_core::event_log::{EventLogEntry, EventLogRow};
    let norm = |r: &EventLogRow| {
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
        r
    };
    let rows = |s: &CombatState| -> Vec<EventLogRow> {
        s.combat_log
            .event_log
            .rows()
            .get(from..)
            .unwrap_or_default()
            .iter()
            .map(norm)
            .collect()
    };
    let (ra, rb) = (rows(a), rows(b));
    if ra.len() != rb.len() {
        return false;
    }
    let mut used = vec![false; rb.len()];
    ra.iter().all(|x| {
        let hit = (0..rb.len()).find(|&k| !used[k] && rb[k] == *x);
        hit.inspect(|&k| used[k] = true).is_some()
    })
}

/// `STS2_DRAW_FIRST_DEBUG` (or `STS2_DOMINANCE_DEBUG`) is set: the checks
/// print what differs.
#[must_use]
pub fn debug() -> bool {
    std::env::var_os("STS2_DRAW_FIRST_DEBUG").is_some()
        || std::env::var_os("STS2_DOMINANCE_DEBUG").is_some()
}

/// What differs between two end states, by part, for a verdict's reason.
#[must_use]
pub fn difference(a: &CombatState, b: &CombatState) -> String {
    let player = |s: &CombatState| {
        let c = s
            .player
            .creature_uid
            .and_then(|u| s.creatures.iter().find(|c| c.id == u.0));
        format!(
            "{:?}",
            (
                c.map(|c| (c.current_hp, c.block)),
                s.player.energy,
                s.player.stars
            )
        )
    };
    let enemies = |s: &CombatState| format!("{:?}", (&s.creatures, &s.enemy_uids));
    type Part<'a> = (&'a str, &'a dyn Fn(&CombatState) -> String);
    let parts: [Part<'_>; 11] = [
        ("hp/block/energy", &player),
        ("hand", &|s| format!("{:?}", s.player.hand)),
        ("draw pile", &|s| format!("{:?}", s.player.draw)),
        ("discard pile", &|s| format!("{:?}", s.player.discard)),
        ("exhaust pile", &|s| format!("{:?}", s.player.exhaust)),
        ("creatures", &enemies),
        ("cards", &|s| format!("{:?}", s.cards)),
        ("fool", &|s| format!("{:?}", s.player.fool)),
        ("relics", &|s| format!("{:?}", s.relics)),
        ("turn counters", &|s| {
            let mut c = s.clone();
            c.combat_log.event_log = sts2_core::event_log::EventLog::default();
            format!("{:?}", c.combat_log)
        }),
        ("rng", &|s| format!("{:?}", (&s.rng, &s.run_rng))),
    ];
    for (name, f) in parts {
        if f(a) != f(b) {
            if debug() {
                eprintln!("REPLAY {name}\n  a {}\n  b {}", f(a), f(b));
            }
            return name.into();
        }
    }
    if debug() {
        let strip = |s: &CombatState| {
            let mut c = s.clone();
            c.combat_log.event_log = sts2_core::event_log::EventLog::default();
            format!("{c:?}")
        };
        let (x, y) = (strip(a), strip(b));
        let i = x
            .bytes()
            .zip(y.bytes())
            .position(|(p, q)| p != q)
            .unwrap_or(0);
        let lo = i.saturating_sub(300);
        eprintln!(
            "REPLAY state\n  a {}\n  b {}",
            x.get(lo..(i + 200).min(x.len())).unwrap_or(""),
            y.get(lo..(i + 200).min(y.len())).unwrap_or("")
        );
    }
    if format!("{:?}", a.player) != format!("{:?}", b.player) {
        return "player state".into();
    }
    "fight state".into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uid(n: u32) -> CardUid {
        CardUid::new(n).unwrap()
    }

    #[test]
    fn draw_outcomes_are_ordered_and_capped() {
        let pile: Vec<(CardUid, String)> = ["a", "b", "a", "c"]
            .iter()
            .enumerate()
            .map(|(i, k)| (uid(i as u32 + 1), (*k).to_string()))
            .collect();
        assert_eq!(outcomes(&pile, 1, 10).unwrap().len(), 3);
        // aa ab ac ba bc ca cb: no bb, no cc.
        assert_eq!(outcomes(&pile, 2, 10).unwrap().len(), 7);
        assert!(outcomes(&pile, 2, 6).is_none());
        let (k, n) = kinds(&pile);
        assert_eq!((k.len(), n), (3, vec![2, 1, 1]));
    }

    #[test]
    fn a_stacked_pile_puts_the_draw_on_top() {
        let pile = vec![
            (uid(1), Some(0)),
            (uid(2), Some(1)),
            (uid(3), Some(0)),
            (uid(4), Some(2)),
        ];
        assert_eq!(
            stacked(&pile, &[2, 0]).unwrap(),
            vec![uid(4), uid(1), uid(2), uid(3)]
        );
        assert!(stacked(&pile, &[2, 2]).is_none());
    }
}
