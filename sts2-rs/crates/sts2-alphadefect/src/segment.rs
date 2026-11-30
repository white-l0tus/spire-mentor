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
use fool_alphadefect_adapter::obs::Globals;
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
/// `rm`: the copies after it and the frame they stand on. The encoder's
/// process-wide latches are put back as they were.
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
    let g = Globals::save();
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
    g.restore();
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
    let card_fp = |u: Option<&sts2_core::CardUid>| -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        if let Some(mut c) = u.and_then(|&u| sts2_core::card_by_uid(&s.cards, u).copied()) {
            c.uid = sts2_core::CardUid::new(1).expect("uid");
            c.hash(&mut h);
        }
        h.finish()
    };
    let mut h = std::collections::hash_map::DefaultHasher::new();
    match a {
        Action::PlayCard { hand_index, target } => {
            (
                0u8,
                card_fp(s.player.hand.get(usize::from(*hand_index))),
                *target,
            )
                .hash(&mut h);
        }
        Action::ResolveChoice { selection } => {
            let pc = s.pending_choice.as_ref();
            let picks: Vec<u64> = selection
                .iter()
                .map(|&i| {
                    card_fp(
                        pc.and_then(|p| p.options.get(usize::from(i)))
                            .and_then(|o| o.card_uid.as_ref()),
                    )
                })
                .collect();
            (1u8, picks).hash(&mut h);
        }
        _ => match crate::potion_order::potion_of(s, a) {
            Some(k) => (
                2u8,
                format!("{k:?}"),
                format!("{a:?}").contains("target: Some"),
            )
                .hash(&mut h),
            None => (3u8, format!("{a:?}")).hash(&mut h),
        },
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

use std::collections::{BTreeMap, BTreeSet};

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
}

impl Default for SegCfg {
    fn default() -> Self {
        Self {
            node_cap: 50_000,
            screen: Some(64),
            refine: 8,
            worlds: 8,
            z: 2.0,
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
    pub ms: f64,
    /// The line the search settled on (its first move is `best`); empty when
    /// it fell back to the greedy move.
    pub line: Vec<Move>,
}

fn card_fp(s: &CombatState, uid: Option<sts2_core::CardUid>) -> Option<u64> {
    use std::hash::{Hash, Hasher};
    let mut c = sts2_core::card_by_uid(&s.cards, uid?).copied()?;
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

struct Walk {
    seen: BTreeSet<u64>,
    rules: PotionRules,
    ends: BTreeMap<u64, Leaf>,
    chances: BTreeMap<(u64, u64), Leaf>,
    won: Vec<Leaf>,
    path: Vec<Move>,
    cap: usize,
    capped: bool,
}

impl Walk {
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
        }
    }

    fn walk(&mut self, s: &CombatState, ph: Phase) {
        use std::hash::{Hash, Hasher};
        let sh = sts2_core::tt_hash_v2(s);
        let mut hk = std::collections::hash_map::DefaultHasher::new();
        (sh, ph).hash(&mut hk);
        if !self.seen.insert(hk.finish()) {
            return;
        }
        if self.seen.len() > self.cap {
            self.capped = true;
            return;
        }
        let fp = sts2_mcts::values::rng_fingerprint(s);
        for a in sts2_core::legal_actions(s) {
            if self.capped {
                return;
            }
            if !crate::choice_order::allowed(s, &a) {
                continue;
            }
            let Some(next) = ph.step(&self.rules, s, &a, None) else {
                continue;
            };
            let m = move_at(s, &a);
            if a == Action::EndTurn {
                if !self.ends.contains_key(&sh) {
                    let l = self.leaf(m, LeafKind::End, s, s, false);
                    self.ends.insert(sh, l);
                }
                continue;
            }
            let mut c = s.clone();
            let Ok(r) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sts2_core::apply(&mut c, a.clone()))) else {
                continue;
            };
            match r {
                StepResult::CombatWon => {
                    let l = self.leaf(m, LeafKind::Won, &c, &c, false);
                    self.won.push(l);
                    continue;
                }
                StepResult::Advanced | StepResult::PendingChoice => {}
                _ => continue,
            }
            if sts2_mcts::values::rng_fingerprint(&c) != fp {
                let key = (sh, action_key(s, &a));
                if !self.chances.contains_key(&key) {
                    // grouped and compared by the state BEFORE the roll
                    let l = self.leaf(m, LeafKind::Chance, s, s, false);
                    self.chances.insert(key, l);
                }
                continue;
            }
            if c.phase != CombatPhase::PlayerPlayPhase && c.pending_choice.is_none() {
                let ch = sts2_core::tt_hash_v2(&c);
                if !self.ends.contains_key(&ch) {
                    let l = self.leaf(m, LeafKind::End, &c, &c, true);
                    self.ends.insert(ch, l);
                }
                continue;
            }
            self.path.push(m);
            self.walk(&c, next);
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
) -> Result<Leaf, String> {
    let g = Globals::save();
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
                });
            }
            let fp = sts2_mcts::values::rng_fingerprint(&s);
            let before = s.clone();
            let res = sts2_core::apply(&mut s, a.clone());
            line.push(m);
            if res == StepResult::CombatWon {
                return Ok(Leaf {
                    line,
                    kind: LeafKind::Won,
                    group: group_key(&s),
                    feats: features(&s),
                    state: std::sync::Arc::new(s.clone()),
                    auto: false,
                });
            }
            if sts2_mcts::values::rng_fingerprint(&s) != fp || s.is_over {
                return Ok(Leaf {
                    line,
                    kind: LeafKind::Chance,
                    group: group_key(&before),
                    feats: features(&before),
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
    g.restore();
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
    let g = Globals::save();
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
    g.restore();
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
    let mut w = Walk {
        seen: BTreeSet::new(),
        rules: PotionRules::for_state(&belief),
        ends: BTreeMap::new(),
        chances: BTreeMap::new(),
        won: Vec::new(),
        path: Vec::new(),
        cap: cfg.node_cap,
        capped: false,
    };
    w.walk(&belief, Phase::default());
    out.nodes = w.seen.len();
    out.leaves = w.ends.len() + w.chances.len() + w.won.len();
    if w.capped {
        out.capped = true;
        out.ms = t0.elapsed().as_secs_f64() * 1e3;
        return Ok(out);
    }
    let first_index = |l: &Leaf| host_index(host, &l.line[0].action);
    let mut leaves = front_leaves(w.ends.into_values().map(|l| (l.group, l)).collect());
    leaves.extend(front_leaves(
        w.chances
            .into_iter()
            .map(|((_, ak), l)| {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                (l.group, ak).hash(&mut h);
                (h.finish(), l)
            })
            .collect(),
    ));
    // Lines that win the fight now: valued like the rest (a win that spends
    // a potion can be worse than winning next turn); the one keeping the
    // most potions, then HP (features 12 and 10), stands for them.
    let won = w.won.iter().max_by_key(|l| (l.feats[12], l.feats[10])).cloned();
    out.won_line = won.is_some();
    out.front = leaves.len() + usize::from(won.is_some());
    // The greedy line first (always valued and refined).
    let g = greedy_line(host, rm, &belief, probs, eval)?;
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

use crate::fight_nnue::{Cache, Net, Tok};

/// Budgets of [`search_net`].
#[derive(Clone, Debug)]
pub struct NetCfg {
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
    pub lcb_beta: f64,
}

impl Default for NetCfg {
    fn default() -> Self {
        Self {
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
/// token cache. The encoder's process-wide latches are those of the root.
pub struct LeafEval<'a> {
    pub host: &'a Host,
    pub rm: &'a RunManager,
    scratch: RunManager,
    pub net: &'a Net,
    pub cache: Cache,
    g: Globals,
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
    pub lcb_beta: f64,
    root_pots: usize,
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
            g: Globals::save(),
            toks: Vec::new(),
            acc: vec![0.0; net.acc_len()],
            stepped: false,
            frames: 0,
            settles: 0,
            replays: 0,
            pot_cost: 0.0,
            lcb_beta: 1.0,
            root_pots: rm.combat.as_ref().map_or(0, |c| c.player.potions.len()),
        }
    }

    /// The cost of the potions drunk from the root to `st`.
    fn spent(&self, st: &CombatState) -> f64 {
        self.pot_cost * self.root_pots.saturating_sub(st.player.potions.len()) as f64
    }

    /// The host's frame at fight state `st` (in the root's run).
    ///
    /// # Errors
    ///
    /// The host fails to observe it.
    pub fn frame_of(&mut self, st: &CombatState) -> Result<HostFrame, String> {
        self.g.restore();
        self.scratch.combat = Some(st.clone());
        let mut h = self.host.clone();
        let f = h.observe(&mut self.scratch, self.stepped);
        self.g.restore();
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
        self.net.tokens(f, &mut self.toks);
        self.acc.iter_mut().for_each(|x| *x = 0.0);
        self.net.accumulate(&self.toks, 1.0, &mut self.acc, &mut self.cache);
        self.net.head_lcb(&self.acc, self.pot_cost, self.lcb_beta)
    }

    /// The leaf utility the search ranks by: the ensemble's
    /// `u_mean - lcb_beta * u_std` (for `FNN1`/`FNN2`, [`utility`] of the read).
    pub fn leaf_u(&mut self, f: &Frame) -> f64 {
        self.read_lcb(f).lcb
    }

    /// The settled end HP fraction of a fight that is over at `st` (death 0).
    fn settle(&mut self, st: &CombatState) -> f64 {
        self.settles += 1;
        let spent = self.spent(st);
        if !st.player_won || st.player.current_hp <= 0 {
            return -spent;
        }
        self.g.restore();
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
        self.g.restore();
        let rs = &r.run_state;
        if rs.current_hp <= 0 {
            -spent
        } else {
            f64::from(rs.current_hp) / f64::from(rs.max_hp.max(1)) - spent
        }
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
        let u = self.leaf_u(&f.frame);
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
        self.g.restore();
        let out = (|| {
            let (mut h, mut r, fr, _) = replay_endpoint(self.host, self.rm, line, seed as u32)?;
            let live = r.phase() == RunPhase::Combat && r.combat.as_ref().is_some_and(|c| !c.is_over);
            let pots_now = r.combat.as_ref().map_or(0, |c| c.player.potions.len());
            let spent = self.pot_cost * self.root_pots.saturating_sub(pots_now) as f64;
            if live {
                return Ok(self.leaf_u(&fr.frame) - spent);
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
            Ok(if rs.current_hp <= 0 || (rs.is_over && !rs.player_won) {
                -spent
            } else {
                f64::from(rs.current_hp) / f64::from(rs.max_hp.max(1)) - spent
            })
        })();
        self.g.restore();
        out
    }
}

use sts2_core::run_manager::Phase as RunPhase;

/// Replay a segment through forced moves to the exact host frame used by
/// LeafEval::replay. The caller owns the encoder latches and must restore them.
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
    let mut w = Walk {
        seen: BTreeSet::new(),
        rules: PotionRules::for_state(&belief),
        ends: BTreeMap::new(),
        chances: BTreeMap::new(),
        won: Vec::new(),
        path: Vec::new(),
        cap: cfg.node_cap,
        capped: false,
    };
    w.walk(&belief, Phase::default());
    out.nodes = w.seen.len();
    out.leaves = w.ends.len() + w.chances.len() + w.won.len();
    if w.capped {
        out.capped = true;
        out.ms = t0.elapsed().as_secs_f64() * 1e3;
        return Ok((out, Vec::new()));
    }
    let first_index = |l: &Leaf| host_index(host, &l.line[0].action);
    let mut leaves = front_leaves(w.ends.into_values().map(|l| (l.group, l)).collect());
    leaves.extend(front_leaves(
        w.chances
            .into_iter()
            .map(|((_, ak), l)| {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                (l.group, ak).hash(&mut h);
                (h.finish(), l)
            })
            .collect(),
    ));
    let won = w.won.iter().max_by_key(|l| (l.feats[12], l.feats[10])).cloned();
    out.won_line = won.is_some();
    out.front = leaves.len() + usize::from(won.is_some());
    let g = greedy_line(host, rm, &belief, probs, eval)?;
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

/// [`search`] with the fight net valuing the leaves: every leaf of the front
/// (up to `cfg.screen`) in `cfg.screen_worlds` worlds, the best
/// `cfg.refine` over `cfg.worlds` worlds (the same worlds for every leaf).
/// `eval` (the AD model) gives only the greedy line.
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
    let mut order: Vec<usize> = (1..leaves.len()).collect();
    order.sort_by(|&a, &b| mean(&vals[b]).total_cmp(&mean(&vals[a])));
    order.truncate(cfg.refine.saturating_sub(1));
    order.insert(0, 0);
    for &i in &order {
        for k in nsw..cfg.worlds.max(nsw) {
            let x = value(&mut ev, i, &leaves[i], k)?;
            vals[i].push(x);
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
    st.valued = vals.iter().map(Vec::len).sum();
    st.frames = ev.frames;
    st.settles = ev.settles;
    st.replays = ev.replays;
    out.evals = st.valued;
    out.changed = out.best != out.greedy;
    out.ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok((out, st))
}

fn splitmix(x: u64) -> u64 {
    sts2_core::run_rng_set::splitmix64(x)
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn default_and_g1a_full_presets() {
        let def = NetCfg::default();
        assert_eq!(def.screen, 512);
        assert!((def.margin - 0.02).abs() < 1e-12);
        assert!((def.front_margin_k - 0.0).abs() < 1e-12);
        assert!((def.prior_tie_eps - 0.005).abs() < 1e-12);
        assert!((def.prior_penalty - 0.003).abs() < 1e-12);
        assert!((def.det_se_floor - 0.015).abs() < 1e-12);
        assert!((def.lcb_beta - 1.0).abs() < 1e-12);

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
