//! Draw first: move the turn plan's draw card earlier when the engine
//! proves the order does not matter.
//!
//! The plan ([`crate::backend::plan_line`]) stops after a card whose play
//! draws: the hand after it is unknown. So when the model's line for this
//! turn is `A → B → … → D` and D draws, D is the plan's last step, and
//! playing it earlier shows the drawn cards before the rest is committed.
//! That is only safe when the earlier D leaves the player able to play the
//! rest of the line exactly as the model meant it, to the same end:
//!
//! 1. D is moved one slot earlier (swapped with the step, or the play and
//!    its in-fight choice, right before it);
//! 2. **replication**: from the fight the plan starts on, the new order is
//!    played out and must be executable, and its end state must equal the
//!    model's order's, for every card D can draw. Each distinct card of
//!    the draw pile (and for an N-card draw each ordered sequence of N) is
//!    forced on top of the pile in both orders, the same physical cards in
//!    both;
//! 3. a swap that replicates is taken and the next one is tried; the first
//!    that does not stops the walk, untaken.
//!
//! No value head is read and no model is called: the check is the engine
//! stepping its own rules ([`check`]). A step the new order makes the
//! engine refuse (the card is gone, a choice is open, too little energy)
//! fails it, as does any difference in the end state: HP, block, energy,
//! powers with their amounts and order, the enemies (HP, block, powers,
//! moves), every pile and its order, the Fool's arrows and melodies, relic
//! counters, the cards themselves (cost changes, Stretch's attachment),
//! the turn's counters and the RNG cursors. It is derived `==` on the
//! whole [`CombatState`], so a field nobody listed here still counts.
//!
//! Two things are compared as sets, because the swap reorders them by
//! definition and no rule reads the order:
//!
//! * the play history (`card_play_log`, the event log's rows): the plays
//!   happened in another order;
//! * the discard pile and the last Attack/Skill played, unless something
//!   reads them ([`sts2_mcts::dominance::order_is_observable`]: History
//!   Course, Aggression, Thieving Hopper, the discard-order cards, Perfect
//!   Fit). The discard pile is then compared as the reshuffle sees it: C#
//!   `StableShuffle` (`Extensions/ListExtensions.cs`) sorts by id and
//!   upgrade before it shuffles, so only the order among cards of the same
//!   id and upgrade can reach the draw pile, and that is kept.
//!
//! And a few records are read as the rules read them (`canon`): powers
//! by holder in the holder's order, not by their arena ids (allocation
//! order); the per-play scratch the engine resets when a play starts
//! (`powered_hits_at_card_play_start` and its siblings, the Fool's
//! `attacked_card`); a melody's first-play sequence number as "played or
//! not" (every later play's number is past it); and in the event log, the
//! card an event is attributed to and a hit's blocked / unblocked split.
//!
//! A draw that would reshuffle (the draw pile holds fewer cards than D
//! draws) is not proven: the reshuffled pile holds the cards the line
//! already played in one order and not in the other. More than
//! [`MAX_OUTCOMES`] draw outcomes for one swap, or [`MAX_TOTAL_OUTCOMES`]
//! over the walk, are not proven either (a few ms at most: each outcome
//! is two engine replays of the line).

use std::time::Instant;

use sts2_core::{Action, CardUid, CombatState, StepResult};

/// The draw outcomes one swap checks at most; more is "not proven".
pub const MAX_OUTCOMES: usize = 256;
/// The draw outcomes the whole walk checks at most (the walk stops, the
/// swaps proven so far taken, when the next one would pass it).
pub const MAX_TOTAL_OUTCOMES: usize = 768;

/// One engine move of the plan, named by what it acts on rather than an
/// index (the indices shift when the order changes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Taken {
    /// Play this card (its target: an `enemy_uids` index).
    Play { uid: CardUid, target: Option<u8> },
    /// Drink the potion in this belt slot.
    Potion { belt: u8, target: Option<u8> },
    /// Pick this card on the open choice (`None`: confirm / skip).
    Pick(Option<CardUid>),
}

/// A plan unit: a play or potion, with the picks of the choice it opened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unit {
    pub actions: Vec<Taken>,
    /// The plan steps it shows as (1, or 2 with a `choose` step).
    pub steps: usize,
    /// The cards the engine drew while it resolved.
    pub drew: u16,
}

/// The plan's line as engine moves, unit by unit.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Line {
    pub units: Vec<Unit>,
}

impl Line {
    /// A line of single moves played out from `start`, each unit with the
    /// cards it drew; `None` when a move does not replay.
    #[must_use]
    pub fn from_moves(start: &CombatState, moves: &[Taken]) -> Option<Self> {
        let mut st = start.clone();
        let mut units = Vec::with_capacity(moves.len());
        for &t in moves {
            let before = st.cards_drawn;
            exec(&mut st, t).ok()?;
            units.push(Unit {
                actions: vec![t],
                steps: 1,
                drew: st.cards_drawn.saturating_sub(before),
            });
        }
        Some(Self { units })
    }

    /// The draw unit the rule may move: the last unit, when it drew and is
    /// a lone play or potion, and is not first already.
    #[must_use]
    pub fn draw_unit(&self) -> Option<usize> {
        let d = self.units.len().checked_sub(1)?;
        let u = &self.units[d];
        (d > 0 && u.drew > 0 && u.actions.len() == 1 && !matches!(u.actions[0], Taken::Pick(_)))
            .then_some(d)
    }
}

/// What the check found.
#[derive(Clone, Debug, PartialEq)]
pub struct Verdict {
    /// The draw unit's index in the line.
    pub draw: usize,
    /// Slots D moved earlier (0: the model's order stands).
    pub moved_by: usize,
    /// Why the next swap was not taken (`None`: D reached the front).
    pub stop: Option<String>,
    /// The draw outcomes checked, over all swaps tried.
    pub outcomes: usize,
    pub ms: f64,
}

impl Verdict {
    /// The units in the new order (D moved `moved_by` slots earlier).
    #[must_use]
    pub fn order(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..=self.draw).collect();
        let d = order.remove(self.draw);
        order.insert(self.draw - self.moved_by, d);
        order
    }
}

/// `items` (one per plan step) in the order `verdict` gives the units, up
/// to and with the draw card: after it the hand is unknown, so the plan
/// stops there as before.
#[must_use]
pub fn reorder<T: Clone>(items: &[T], line: &Line, verdict: &Verdict) -> Vec<T> {
    let mut at = Vec::with_capacity(line.units.len());
    let mut i = 0;
    for u in &line.units {
        at.push(i..i + u.steps);
        i += u.steps;
    }
    let order = verdict.order();
    order[..=verdict.draw - verdict.moved_by]
        .iter()
        .flat_map(|&u| items[at[u].clone()].iter().cloned())
        .collect()
}

/// Play `t` on `st`, as the run loop plays it (`RunManager::take_action`).
fn exec(st: &mut CombatState, t: Taken) -> Result<(), String> {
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
            let p = &st.player;
            let j = if p.potion_slot_indices.len() == p.potions.len() {
                p.potion_slot_indices.iter().position(|&s| s == belt)
            } else {
                Some(usize::from(belt)).filter(|&j| j < p.potions.len())
            }
            .ok_or("the potion is gone")?;
            let potion_slot = u8::try_from(j).map_err(|_| "potion slot")?;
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
    }
}

fn run(st: &mut CombatState, units: &[&Unit]) -> Result<(), String> {
    for u in units {
        for &t in &u.actions {
            exec(st, t)?;
        }
    }
    Ok(())
}

/// A card's identity apart from its instance: everything the card holds
/// (id, upgrades, cost changes, enchantments, afflictions ...), its uid
/// left out.
fn card_key(st: &CombatState, uid: CardUid) -> String {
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
fn pile_keys(st: &CombatState) -> Vec<(CardUid, String)> {
    st.player
        .draw
        .iter()
        .map(|&u| (u, card_key(st, u)))
        .collect()
}

/// Every ordered draw of `n` cards from `pile` (distinct identities at
/// each position, as many of one as the pile holds), as identity indices;
/// `None` past `cap`.
fn outcomes(pile: &[(CardUid, String)], n: usize, cap: usize) -> Option<Vec<Vec<usize>>> {
    let mut kinds: Vec<&str> = Vec::new();
    let mut count: Vec<usize> = Vec::new();
    for (_, k) in pile {
        match kinds.iter().position(|x| *x == k.as_str()) {
            Some(i) => count[i] += 1,
            None => {
                kinds.push(k);
                count.push(1);
            }
        }
    }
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
    let mut out = Vec::new();
    walk(&mut count, n, &mut Vec::new(), &mut out, cap).then_some(out)
}

/// `pile` (uid, identity index) with the cards of `want` (identity
/// indices) put on top in that order (the first card of each identity, in
/// pile order) and the rest after them as they lie; `None` when the pile
/// lacks one.
fn stacked(pile: &[(CardUid, Option<usize>)], want: &[usize]) -> Option<Vec<CardUid>> {
    let mut rest: Vec<(CardUid, Option<usize>)> = pile.to_vec();
    let mut top = Vec::with_capacity(pile.len());
    for &k in want {
        let i = rest.iter().position(|(_, x)| *x == Some(k))?;
        top.push(rest.remove(i).0);
    }
    top.extend(rest.into_iter().map(|(u, _)| u));
    Some(top)
}

/// Draw `pile` from the top, as it lies (no draw-order roll).
fn force(st: &mut CombatState, pile: Vec<CardUid>) {
    let p = &mut st.player;
    p.deferred_draw_order = false;
    p.pinned_top.clear();
    p.pinned_bottom.clear();
    p.draw = pile.into_iter().collect();
}

/// The end state as the comparison reads it (see the module doc).
fn canon(s: &CombatState, relax: bool) -> CombatState {
    let mut c = s.clone();
    c.combat_log
        .card_play_log
        .sort_by_cached_key(|e| format!("{e:?}"));
    if relax {
        let order = |u: &CardUid| {
            sts2_core::card_by_uid(&s.cards, *u).map(|c| {
                (
                    c.card_id.to_python_name(),
                    u32::from(c.upgraded) + u32::from(c.extra_upgrades),
                )
            })
        };
        c.player.discard.sort_by_cached_key(order);
        c.combat_log.last_attack_skill_played = None;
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

/// Each holder's powers, in its order, as their content (kind, amount,
/// counter, applier ...), for [`canon`]'s arena-free comparison.
fn power_view(s: &CombatState) -> String {
    let list = |ids: &[sts2_core::PowerUid]| -> Vec<String> {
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
    };
    let creatures: Vec<_> = s
        .creatures
        .iter()
        .map(|c| (c.id, list(&c.powers)))
        .collect();
    let allies: Vec<_> = s.allies.iter().map(|a| list(&a.powers)).collect();
    format!("{:?}", (creatures, list(&s.player.powers), allies))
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
fn same_rows(a: &CombatState, b: &CombatState, from: usize) -> bool {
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

/// What differs between two end states, by part, for the verdict's reason.
fn difference(a: &CombatState, b: &CombatState) -> String {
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
            if std::env::var_os("STS2_DRAW_FIRST_DEBUG").is_some() {
                eprintln!("DRAW_FIRST {name}\n  model {}\n  moved {}", f(a), f(b));
            }
            return name.into();
        }
    }
    if std::env::var_os("STS2_DRAW_FIRST_DEBUG").is_some() {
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
            "DRAW_FIRST state\n  model {}\n  moved {}",
            x.get(lo..(i + 200).min(x.len())).unwrap_or(""),
            y.get(lo..(i + 200).min(y.len())).unwrap_or("")
        );
    }
    if format!("{:?}", a.player) != format!("{:?}", b.player) {
        return "player state".into();
    }
    "fight state".into()
}

fn same_end(a: &CombatState, b: &CombatState, relax: bool, rows: usize) -> Result<(), String> {
    let (ca, cb) = (canon(a, relax), canon(b, relax));
    if ca != cb {
        return Err(format!("different end: {}", difference(&ca, &cb)));
    }
    if power_view(a) != power_view(b) {
        if std::env::var_os("STS2_DRAW_FIRST_DEBUG").is_some() {
            eprintln!(
                "DRAW_FIRST powers\n  model {}\n  moved {}",
                power_view(a),
                power_view(b)
            );
        }
        return Err("different end: powers".into());
    }
    if !same_rows(a, b, rows) {
        if std::env::var_os("STS2_DRAW_FIRST_DEBUG").is_some() {
            let show = |s: &CombatState| -> Vec<String> {
                let r = s.combat_log.event_log.rows();
                r.get(rows..)
                    .unwrap_or_default()
                    .iter()
                    .map(|x| format!("{x:?}"))
                    .collect()
            };
            eprintln!(
                "DRAW_FIRST history\n  model {:?}\n  moved {:?}",
                show(a),
                show(b)
            );
        }
        return Err("different end: combat history".into());
    }
    Ok(())
}

/// Does D moved before unit `j` replicate the model's order, from `start`?
/// `Ok(outcomes checked)`, or why not.
fn replicates(
    start: &CombatState,
    line: &Line,
    d: usize,
    j: usize,
    cap: usize,
) -> Result<usize, String> {
    let units: Vec<&Unit> = line.units.iter().collect();
    let draw = units[d];
    let relax = !sts2_mcts::dominance::order_is_observable(start);
    let mut common = start.clone();
    run(&mut common, &units[..j]).map_err(|e| format!("the start does not replay: {e}"))?;
    // The model's order up to D, and the new order's start (D first).
    let mut model = common.clone();
    run(&mut model, &units[j..d]).map_err(|e| format!("the model's order does not replay: {e}"))?;
    let pile = pile_keys(&model);
    let n = usize::from(draw.drew);
    if pile.len() < n {
        return Err("the draw would reshuffle".into());
    }
    let Some(all) = outcomes(&pile, n, cap) else {
        return Err(format!("more than {cap} draw outcomes"));
    };
    let mut kinds: Vec<&str> = Vec::new();
    for (_, k) in &pile {
        if !kinds.contains(&k.as_str()) {
            kinds.push(k);
        }
    }
    let kind_of = |pile: Vec<(CardUid, String)>| -> Vec<(CardUid, Option<usize>)> {
        pile.into_iter()
            .map(|(u, k)| (u, kinds.iter().position(|x| *x == k)))
            .collect()
    };
    let model_pile = kind_of(pile.clone());
    let moved_pile = kind_of(pile_keys(&common));
    let rows = start.combat_log.event_log.rows().len();
    let mut moved = vec![draw];
    moved.extend_from_slice(&units[j..d]);
    for seq in &all {
        let mut a = model.clone();
        force(
            &mut a,
            stacked(&model_pile, seq).ok_or("the model's pile lacks a card")?,
        );
        run(&mut a, &[draw]).map_err(|e| format!("the model's order does not replay: {e}"))?;
        let mut b = common.clone();
        let Some(top) = stacked(&moved_pile, seq) else {
            return Err("the drawn card is not in the pile then".into());
        };
        force(&mut b, top);
        run(&mut b, &moved).map_err(|e| format!("not executable: {e}"))?;
        same_end(&a, &b, relax, rows)?;
    }
    Ok(all.len())
}

/// The draw-first walk on the line the plan took from `start` (the fight
/// the plan starts on); `None` when the line has no draw unit to move.
#[must_use]
pub fn check(start: &CombatState, line: &Line) -> Option<Verdict> {
    let d = line.draw_unit()?;
    let t0 = Instant::now();
    let mut v = Verdict {
        draw: d,
        moved_by: 0,
        stop: None,
        outcomes: 0,
        ms: 0.0,
    };
    let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        for j in (0..d).rev() {
            let cap = MAX_OUTCOMES.min(MAX_TOTAL_OUTCOMES - v.outcomes);
            match replicates(start, line, d, j, cap) {
                Ok(n) => {
                    v.outcomes += n;
                    v.moved_by += 1;
                }
                Err(why) => {
                    v.stop = Some(why);
                    break;
                }
            }
        }
    }));
    if got.is_err() {
        v.moved_by = 0;
        v.stop = Some("the engine panicked".into());
    }
    v.ms = t0.elapsed().as_secs_f64() * 1000.0;
    Some(v)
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
    }

    #[test]
    fn a_reorder_moves_the_draw_and_its_neighbours_choices_whole() {
        let play = |n| Taken::Play {
            uid: uid(n),
            target: None,
        };
        let unit = |actions: Vec<Taken>, drew| Unit {
            steps: actions.len(),
            actions,
            drew,
        };
        let line = Line {
            units: vec![
                unit(vec![play(1)], 0),
                unit(vec![play(2), Taken::Pick(Some(uid(9)))], 0),
                unit(vec![play(3)], 1),
            ],
        };
        assert_eq!(line.draw_unit(), Some(2));
        let steps = ["A", "B", "choose", "D"];
        let v = |moved_by| Verdict {
            draw: 2,
            moved_by,
            stop: None,
            outcomes: 0,
            ms: 0.0,
        };
        assert_eq!(reorder(&steps, &line, &v(1)), ["A", "D"]);
        assert_eq!(reorder(&steps, &line, &v(2)), ["D"]);
        assert_eq!(v(1).order(), [0, 2, 1]);
        // A draw that opened a choice is not moved.
        let mut chose = line.clone();
        chose.units[2].actions.push(Taken::Pick(None));
        assert_eq!(chose.draw_unit(), None);
    }
}
