//! False-positive, leakage and latency audit of the `tc=3` candidate columns.
//!
//! Greedy runs as `run_eval` plays them with rule 2 on (`reorder` + `swap`),
//! exactly as `reorder_swap_audit` plays them. At EVERY fight decision with two
//! or more candidates, override or not, the public-info 1-turn hand solver runs
//! under several node caps and one JSON line is written.
//!
//! The solver reads nothing hidden:
//! * the root is a clone whose unknown draw order and RNG streams are replaced
//!   by constants ([`canonical`]) before anything is executed;
//! * a play that rolls an RNG stream, takes a card out of the draw pile or
//!   opens a choice over the draw pile is not expanded ([`public_step`]).
//!
//! `--leak-test N` checks that on N real decisions (exit code 1 on a
//! difference); `--leak-every K` checks every K-th decision of a collection.
//!
//! ```text
//! tc3_fp_audit --seeds RV1.json --start 0 --count 5 --character defect \
//!     --game-mode dread --infer remote:/path/srv.sock --tag defect_v3700 \
//!     --out decisions.jsonl --runs runs.jsonl [--leak-every 40] [--leak-test 5]
//! ```
#![allow(clippy::all, clippy::pedantic)]
#![recursion_limit = "512"]

use std::collections::{BTreeMap, HashMap};
use std::io::Write as _;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::Instant;

use fool_alphadefect_adapter::decision::Choice;
use fool_alphadefect_adapter::obs::ObsState;
use fool_alphadefect_adapter::run::RunChoice;
use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Map, Value};
use sts2_alphadefect::model::Model;
use sts2_alphadefect::replay::{self, Taken};
use sts2_alphadefect::rules::{self, ReorderRec};
use sts2_core::cards::CardType;
use sts2_core::dotnet_rng::Rng;
use sts2_core::potions::CharacterId;
use sts2_core::run_manager::{Phase, RunAction, RunManager};
use sts2_core::run_rng_set::splitmix64;
use sts2_core::{Action, CombatState, GameMode, GameVersion, PowerKind, RelicKind};

struct Args {
    seeds: PathBuf,
    start: usize,
    count: usize,
    character: CharacterId,
    game_mode: GameMode,
    infer: String,
    tag: String,
    out: PathBuf,
    runs: PathBuf,
    budget_ms: f64,
    max_run_secs: f64,
    caps: Vec<usize>,
    leak_every: usize,
    leak_test: usize,
}

fn usage() -> ! {
    eprintln!(
        "usage: tc3_fp_audit --seeds F --start N --count N --character fool|defect \
         --game-mode standard|dread --infer remote:SOCK --tag NAME --out F --runs F \
         [--caps 256,1024,16384] [--leak-every K] [--leak-test N] [--budget-ms 60000] [--max-run-secs 7200]"
    );
    std::process::exit(2)
}

fn parse_args() -> Args {
    let mut a = Args {
        seeds: PathBuf::new(),
        start: 0,
        count: 1,
        character: CharacterId::Fool,
        game_mode: GameMode::Standard,
        infer: String::new(),
        tag: String::new(),
        out: PathBuf::new(),
        runs: PathBuf::new(),
        budget_ms: 60_000.0,
        max_run_secs: 7200.0,
        caps: vec![256, 1024, 16384],
        leak_every: 0,
        leak_test: 0,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut it = v.into_iter();
    while let Some(k) = it.next() {
        let val = it.next().unwrap_or_else(|| usage());
        let num = |v: &str| v.parse::<usize>().unwrap_or_else(|_| usage());
        match k.as_str() {
            "--seeds" => a.seeds = val.into(),
            "--start" => a.start = num(&val),
            "--count" => a.count = num(&val),
            "--character" => {
                a.character = match val.to_ascii_lowercase().as_str() {
                    "fool" => CharacterId::Fool,
                    "defect" => CharacterId::Defect,
                    _ => usage(),
                }
            }
            "--game-mode" => a.game_mode = GameMode::parse(&val).unwrap_or_else(|| usage()),
            "--infer" => a.infer = val,
            "--tag" => a.tag = val,
            "--out" => a.out = val.into(),
            "--runs" => a.runs = val.into(),
            "--budget-ms" => a.budget_ms = val.parse().unwrap_or_else(|_| usage()),
            "--max-run-secs" => a.max_run_secs = val.parse().unwrap_or_else(|_| usage()),
            "--caps" => a.caps = val.split(',').map(num).collect(),
            "--leak-every" => a.leak_every = num(&val),
            "--leak-test" => a.leak_test = num(&val),
            _ => usage(),
        }
    }
    if a.seeds.as_os_str().is_empty() || a.infer.is_empty() || a.out.as_os_str().is_empty() {
        usage();
    }
    a
}

/// What host candidate `a` does, as an engine move (`backend::taken_of`).
fn taken_of(rm: &RunManager, a: RunAction) -> Option<Taken> {
    let st = rm.combat.as_ref()?;
    match a {
        RunAction::PlayCard { hand_idx, target } => {
            let uid = *st.player.hand.get(hand_idx)?;
            let target = match target {
                Some(t) => Some(u8::try_from(t).ok()?),
                None => {
                    let card = sts2_core::card_by_uid(&st.cards, uid)?;
                    if card.target_type == sts2_core::cards::TargetType::Enemy {
                        let i = st.enemy_uids.iter().position(|u| {
                            st.creatures
                                .iter()
                                .find(|c| c.id == u.0)
                                .is_some_and(|c| c.current_hp > 0)
                        })?;
                        Some(u8::try_from(i).ok()?)
                    } else {
                        None
                    }
                }
            };
            Some(Taken::Play { uid, target })
        }
        RunAction::DrinkPotion {
            potion_slot,
            target,
        } => {
            let belt = st
                .player
                .potion_slot_indices
                .get(potion_slot)
                .copied()
                .filter(|_| st.player.potion_slot_indices.len() == st.player.potions.len())
                .or_else(|| u8::try_from(potion_slot).ok())?;
            Some(Taken::Potion {
                belt,
                target: target.map(u8::try_from).transpose().ok()?,
            })
        }
        _ => None,
    }
}

fn creature_of(st: &CombatState, i: usize) -> Option<&sts2_core::Creature> {
    let u = st.enemy_uids.get(i)?;
    st.creatures.iter().find(|c| c.id == u.0)
}

fn enemy_hp_sum(st: &CombatState) -> i32 {
    (0..st.enemy_uids.len())
        .filter_map(|i| creature_of(st, i))
        .map(|c| c.current_hp.max(0))
        .sum()
}

fn alive_count(st: &CombatState) -> i32 {
    (0..st.enemy_uids.len())
        .filter_map(|i| creature_of(st, i))
        .filter(|c| c.current_hp > 0)
        .count() as i32
}

fn powers_of(st: &CombatState, c: &sts2_core::Creature) -> BTreeMap<String, i32> {
    let mut m = BTreeMap::new();
    for p in &c.powers {
        if let Some(w) = st.powers.get_by_id(p.0) {
            *m.entry(format!("{:?}", w.kind)).or_insert(0) += w.amount;
        }
    }
    m
}

fn player_powers(st: &CombatState) -> BTreeMap<String, i32> {
    let me = st.player.creature_uid;
    me.and_then(|u| st.creatures.iter().find(|c| c.id == u.0))
        .map(|c| powers_of(st, c))
        .unwrap_or_default()
}

// ──────────────────────────── hidden information ────────────────────────────

/// Seed of everything the solver puts in place of hidden state.
const PUBLIC_SEED: u64 = 0x7C3A_11CE_0000_0003;

const N_STREAMS: usize = 18;
const S_LEGACY: usize = 0;
const S_SHUFFLE: usize = 2;
const S_TARGETS: usize = 8;
const S_ORBS: usize = 11;

fn streams(st: &CombatState) -> [&Rng; N_STREAMS] {
    let r = &st.run_rng;
    [
        &st.rng,
        &r.up_front,
        &r.shuffle,
        &r.unknown_map_point,
        &r.combat_card_generation,
        &r.combat_potion_generation,
        &r.combat_card_selection,
        &r.combat_energy_costs,
        &r.combat_targets,
        &r.monster_ai,
        &r.niche,
        &r.combat_orbs,
        &r.treasure_room,
        &r.run_manager,
        &r.rewards,
        &r.shops,
        &r.transformations,
        &r.non_combat_generation,
    ]
}

fn streams_mut(st: &mut CombatState) -> [&mut Rng; N_STREAMS] {
    let r = &mut st.run_rng;
    [
        &mut st.rng,
        &mut r.up_front,
        &mut r.shuffle,
        &mut r.unknown_map_point,
        &mut r.combat_card_generation,
        &mut r.combat_potion_generation,
        &mut r.combat_card_selection,
        &mut r.combat_energy_costs,
        &mut r.combat_targets,
        &mut r.monster_ai,
        &mut r.niche,
        &mut r.combat_orbs,
        &mut r.treasure_room,
        &mut r.run_manager,
        &mut r.rewards,
        &mut r.shops,
        &mut r.transformations,
        &mut r.non_combat_generation,
    ]
}

fn reseed_all(st: &mut CombatState, seed: u64) {
    st.for_each_enemy_side_snapshot(|s| reseed_all(s, seed));
    st.run_rng.seed = splitmix64(seed) & 0xFFFF_FFFF;
    for (i, r) in streams_mut(st).into_iter().enumerate() {
        *r = Rng::from_search_seed(splitmix64(
            seed ^ (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        ));
    }
}

/// `st` with its hidden state replaced: the unknown part of the draw pile in
/// an order that depends only on which cards it holds, every RNG stream and
/// the master seed constants.
fn canonical(st: &CombatState) -> CombatState {
    let mut c = st.clone();
    sts2_core::blindfold::blindfold_root(&mut c, PUBLIC_SEED);
    reseed_all(&mut c, PUBLIC_SEED);
    c
}

fn alive_enemies(st: &CombatState) -> usize {
    alive_count(st) as usize
}

/// Did the move from `before` to `after` roll a stream whose outcome the
/// player could care about? Two rolls are let through: a target roll among
/// one living enemy (forced), and a shuffle roll that leaves the draw pile as
/// it was (a created card's position in the discard pile).
fn rolled(before: &CombatState, after: &CombatState) -> bool {
    let (a, b) = (streams(before), streams(after));
    let single = alive_enemies(before) <= 1;
    let still = before.player.draw == after.player.draw && before.cards_drawn == after.cards_drawn;
    (0..N_STREAMS).any(|i| {
        (a[i].counter() != b[i].counter() || a[i].seed() != b[i].seed())
            && !(i == S_TARGETS && single)
            && !(i == S_SHUFFLE && still)
    })
}

/// May the solver expand the move from `before` to `after`? Not when it rolled,
/// drew, took or reordered draw-pile cards, or offers draw-pile cards to pick.
fn public_step(before: &CombatState, after: &CombatState) -> bool {
    if rolled(before, after) || after.cards_drawn != before.cards_drawn {
        return false;
    }
    let (old, new) = (&before.player.draw, &after.player.draw);
    if old != new {
        // Cards put onto the pile are fine; the old ones must all still be
        // there, in their old order.
        let mut it = new.iter();
        if !old.iter().all(|u| it.any(|v| v == u)) {
            return false;
        }
    }
    if let Some(pc) = after.pending_choice.as_ref() {
        if pc
            .options
            .iter()
            .any(|o| o.card_uid.is_some_and(|u| after.player.draw.contains(&u)))
        {
            return false;
        }
    }
    true
}

// ─────────────────────────────── the solver ───────────────────────────────

/// One reachable end of the turn.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pt {
    dead: bool,
    won: bool,
    loss: i32,
    kills: i32,
    dmg: i32,
}

fn ge(a: &Pt, b: &Pt) -> bool {
    (!a.dead || b.dead)
        && (a.won || !b.won)
        && a.loss <= b.loss
        && a.kills >= b.kills
        && a.dmg >= b.dmg
}

fn insert(front: &mut Vec<Pt>, p: Pt) {
    if front.iter().any(|q| ge(q, &p)) {
        return;
    }
    front.retain(|q| !ge(&p, q));
    front.push(p);
}

fn run_end_turn(s: &mut CombatState) {
    if s.is_over {
        return;
    }
    // Every phase but the last (the next player turn's start, which draws).
    for phase in 0..sts2_core::combat_loop::END_TURN_PHASE_COUNT - 1 {
        match sts2_core::combat_loop::end_turn_phase(s, phase) {
            sts2_core::StepResult::Advanced => {}
            _ => break,
        }
        if s.is_over {
            break;
        }
    }
}

struct Ctx0 {
    hp0: i32,
    enemy0: i32,
    alive0: i32,
}

fn leaf_once(cx: &Ctx0, s: &CombatState) -> Pt {
    let dead = (s.is_over && !s.player_won) || s.player.current_hp <= 0;
    Pt {
        dead,
        won: s.is_over && s.player_won && !dead,
        loss: cx.hp0 - s.player.current_hp.max(0),
        kills: cx.alive0 - alive_count(s),
        dmg: cx.enemy0 - enemy_hp_sum(s),
    }
}

/// What ending the turn at `st` comes to. When the walk picks a random target
/// among several enemies (a Lightning orb's passive), the worst of four fixed
/// rolls is taken on every axis.
fn leaf(cx: &Ctx0, st: &CombatState) -> Pt {
    let mut s = st.clone();
    run_end_turn(&mut s);
    let mut p = leaf_once(cx, &s);
    let (a, b) = (streams(st), streams(&s));
    let random = alive_enemies(st) > 1
        && [S_LEGACY, S_TARGETS, S_ORBS]
            .iter()
            .any(|&i| a[i].counter() != b[i].counter());
    if random {
        for k in 1..4u64 {
            let mut t = st.clone();
            reseed_all(&mut t, PUBLIC_SEED ^ k);
            run_end_turn(&mut t);
            let q = leaf_once(cx, &t);
            p = Pt {
                dead: p.dead || q.dead,
                won: p.won && q.won,
                loss: p.loss.max(q.loss),
                kills: p.kills.min(q.kills),
                dmg: p.dmg.min(q.dmg),
            };
        }
    }
    p
}

fn moves(st: &CombatState) -> Vec<Taken> {
    let mut out = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for a in sts2_core::legal_actions(st) {
        match a {
            Action::PlayCard { hand_index, target } => {
                let Some(&uid) = st.player.hand.get(usize::from(hand_index)) else {
                    continue;
                };
                let key = format!("{}|{target:?}", replay::card_key(st, uid));
                if seen.contains(&key) {
                    continue;
                }
                seen.push(key);
                out.push(Taken::Play { uid, target });
            }
            Action::ResolveChoice { selection } => match selection.as_slice() {
                [] => out.push(Taken::Pick(None)),
                [i] => {
                    let o = st
                        .pending_choice
                        .as_ref()
                        .and_then(|pc| pc.options.get(usize::from(*i)));
                    out.push(match o.and_then(|o| o.card_uid) {
                        Some(u) => Taken::Pick(Some(u)),
                        None => Taken::PickAt(*i),
                    });
                }
                _ => {}
            },
            _ => {}
        }
    }
    out
}

struct Entry {
    front: Rc<Vec<Pt>>,
    complete: bool,
    pass: u8,
}

struct Search {
    cx: Ctx0,
    memo: HashMap<u64, Entry>,
    nodes: usize,
    limit: usize,
    pass: u8,
}

impl Search {
    /// The Pareto frontier of the turn's ends from `st`, and whether the
    /// subtree was expanded completely.
    fn front(&mut self, st: &CombatState, depth: usize) -> (Rc<Vec<Pt>>, bool) {
        let key = sts2_core::state_hash(st);
        if let Some(e) = self.memo.get(&key) {
            if e.complete || e.pass == self.pass || self.nodes >= self.limit {
                return (e.front.clone(), e.complete);
            }
        }
        self.nodes += 1;
        let mut f = Vec::new();
        let mut complete = true;
        if st.pending_choice.is_none() || st.is_over {
            insert(&mut f, leaf(&self.cx, st));
        }
        if !st.is_over {
            if depth == 0 {
                complete = false;
            } else {
                for t in moves(st) {
                    if self.nodes >= self.limit {
                        complete = false;
                        break;
                    }
                    let mut c = st.clone();
                    if replay::exec(&mut c, t).is_err() || !public_step(st, &c) {
                        continue;
                    }
                    let (cf, cc) = self.front(&c, depth - 1);
                    complete &= cc;
                    for p in cf.iter() {
                        insert(&mut f, *p);
                    }
                }
            }
        }
        let f = Rc::new(f);
        self.memo.insert(
            key,
            Entry {
                front: f.clone(),
                complete,
                pass: self.pass,
            },
        );
        (f, complete)
    }
}

#[derive(Clone, Copy, Debug)]
enum Cand {
    End,
    Play(Taken),
    Potion,
    Other,
}

/// One candidate's columns. Damage, loss and waste are in HP points.
#[derive(Clone, Debug, Default)]
struct Cols {
    /// `max_dmg(best) - max_dmg(after c)`.
    raw: i32,
    /// The same against the candidates whose minimum loss is `<=` c's.
    cond: i32,
    /// The same with both sides' damage taken from the lines that lose no more
    /// HP than c's minimum loss.
    condf: i32,
    /// The fight can be won this turn after c.
    win: bool,
    /// Another candidate wins this turn and c provably does not.
    miss: bool,
    loss: i32,
    waste: i32,
    /// c rolls, draws, is a potion or cannot be replayed: no regret is stated.
    masked: bool,
    complete: bool,
    minloss: i32,
    maxdmg: i32,
}

impl Cols {
    fn json(&self) -> Value {
        json!([
            self.raw,
            self.cond,
            self.condf,
            i32::from(self.win),
            i32::from(self.miss),
            self.loss,
            self.waste,
            i32::from(self.masked),
            i32::from(self.complete),
            self.minloss,
            self.maxdmg
        ])
    }

    fn values(&self) -> [i32; 11] {
        [
            self.raw,
            self.cond,
            self.condf,
            i32::from(self.win),
            i32::from(self.miss),
            self.loss,
            self.waste,
            i32::from(self.masked),
            i32::from(self.complete),
            self.minloss,
            self.maxdmg,
        ]
    }
}

struct Solved {
    cols: Vec<Cols>,
    nodes: usize,
    complete: bool,
    best: Option<usize>,
    /// HP loss of the best-damage line over all reference candidates.
    best_dmg_line_loss: i32,
    n_masked: usize,
}

fn usable(f: &[Pt]) -> Vec<Pt> {
    if f.iter().any(|p| !p.dead) {
        f.iter().filter(|p| !p.dead).copied().collect()
    } else {
        f.to_vec()
    }
}

/// `c` with only its deterministic one-step effects: played with the draw and
/// discard piles out of reach, so its draws come to nothing.
fn stripped(root: &CombatState, t: Taken) -> Option<CombatState> {
    let mut before = root.clone();
    before.player.pinned_top.clear();
    before.player.pinned_bottom.clear();
    let draw = std::mem::take(&mut before.player.draw);
    let discard = std::mem::take(&mut before.player.discard);
    let mut c = before.clone();
    replay::exec(&mut c, t).ok()?;
    if rolled(&before, &c) {
        return None;
    }
    let added_draw = std::mem::replace(&mut c.player.draw, draw);
    c.player.draw.extend(added_draw);
    c.player.pinned_top = root.player.pinned_top.clone();
    c.player.pinned_bottom = root.player.pinned_bottom.clone();
    let added = std::mem::replace(&mut c.player.discard, discard);
    c.player.discard.extend(added);
    c.cards_drawn = root.cards_drawn;
    Some(c)
}

fn overblock(root: &CombatState, t: Taken, hp_now: i32) -> i32 {
    let carries = root.player_power_amount(PowerKind::Barricade) > 0
        || root.player_power_amount(PowerKind::Blur) > 0
        || root.relics.owns(RelicKind::SturdyClamp);
    if carries {
        return 0;
    }
    let after = {
        let mut c = root.clone();
        if replay::exec(&mut c, t).is_err() {
            return 0;
        }
        if public_step(root, &c) {
            c
        } else {
            match stripped(root, t) {
                Some(c) => c,
                None => return 0,
            }
        }
    };
    let gain = after.player.block - root.player.block;
    if gain <= 0 {
        return 0;
    }
    let mut with = root.clone();
    with.player.block += gain;
    run_end_turn(&mut with);
    let saved = with.player.current_hp.max(0) - hp_now;
    (gain - saved).clamp(0, gain)
}

/// The `tc=3` columns of every candidate of one decision.
///
/// `strip` picks what a stochastic root gets: nothing (masked), or the
/// frontier after its deterministic one-step effects. `blind = false` leaves
/// the hidden state in place (the diagnostic for the filter alone).
fn solve(real: &CombatState, cands: &[Cand], cap: usize, strip: bool, blind: bool) -> Solved {
    let root = if blind { canonical(real) } else { real.clone() };
    let cx = Ctx0 {
        hp0: root.player.current_hp,
        enemy0: enemy_hp_sum(&root),
        alive0: alive_count(&root),
    };
    let mut ended = root.clone();
    run_end_turn(&mut ended);
    let hp_now = ended.player.current_hp.max(0);
    let mut s = Search {
        cx,
        memo: HashMap::new(),
        nodes: 0,
        limit: 0,
        pass: 0,
    };
    let n = cands.len();
    let mut fronts: Vec<Option<(Rc<Vec<Pt>>, bool)>> = vec![None; n];
    let mut kids: Vec<Option<CombatState>> = vec![None; n];
    let mut cols = vec![Cols::default(); n];
    for (i, c) in cands.iter().enumerate() {
        match *c {
            Cand::End => fronts[i] = Some((Rc::new(vec![leaf(&s.cx, &root)]), true)),
            Cand::Play(t) => {
                let mut k = root.clone();
                if replay::exec(&mut k, t).is_ok() && public_step(&root, &k) {
                    kids[i] = Some(k);
                } else if strip {
                    kids[i] = stripped(&root, t);
                }
            }
            Cand::Potion | Cand::Other => {}
        }
        if let Cand::Play(t) = *c {
            cols[i].waste = overblock(&root, t, hp_now);
        }
    }
    // Two passes over the roots: each first gets an even share of what is
    // left, then the unfinished ones get the remainder.
    for pass in 0..2u8 {
        s.pass = pass;
        let todo: Vec<usize> = (0..n)
            .filter(|&i| kids[i].is_some() && !fronts[i].as_ref().is_some_and(|f| f.1))
            .collect();
        for (j, &i) in todo.iter().enumerate() {
            let left = cap.saturating_sub(s.nodes);
            if pass == 1 && left == 0 {
                break;
            }
            s.limit = s.nodes + (left / (todo.len() - j)).max(1);
            let k = kids[i].as_ref().expect("a child");
            let (f, done) = s.front(k, 12);
            fronts[i] = match fronts[i].take() {
                Some((old, _)) => {
                    let mut m = (*old).clone();
                    for p in f.iter() {
                        insert(&mut m, *p);
                    }
                    Some((Rc::new(m), done))
                }
                None => Some((f, done)),
            };
        }
    }
    // A child that is a choice with no public answer has no frontier at all.
    let views: Vec<Option<(Vec<Pt>, bool)>> = fronts
        .iter()
        .map(|f| match f {
            Some((f, done)) if !f.is_empty() => Some((usable(f), *done)),
            _ => None,
        })
        .collect();
    let minloss = |f: &[Pt]| f.iter().map(|p| p.loss).min().unwrap_or(0);
    let maxdmg = |f: &[Pt]| f.iter().map(|p| p.dmg).max().unwrap_or(0);
    let dmg_at = |f: &[Pt], l: i32| f.iter().filter(|p| p.loss <= l).map(|p| p.dmg).max();
    let refs: Vec<&Vec<Pt>> = views.iter().flatten().map(|v| &v.0).collect();
    let any_alive = refs.iter().any(|f| f.iter().any(|p| !p.dead));
    let refs: Vec<&Vec<Pt>> = refs
        .into_iter()
        .filter(|f| !any_alive || f.iter().any(|p| !p.dead))
        .collect();
    let best_dmg = refs.iter().map(|f| maxdmg(f)).max().unwrap_or(0);
    let best_loss = refs.iter().map(|f| minloss(f)).min().unwrap_or(0);
    let best_win = refs.iter().any(|f| f.iter().any(|p| p.won));
    let best_dmg_line_loss = refs
        .iter()
        .flat_map(|f| f.iter())
        .filter(|p| p.dmg == best_dmg)
        .map(|p| p.loss)
        .min()
        .unwrap_or(0);
    let mut best: Option<(usize, (bool, i32, i32))> = None;
    let mut complete = true;
    let mut n_masked = 0;
    for i in 0..n {
        let c = &mut cols[i];
        let Some((f, done)) = &views[i] else {
            c.masked = true;
            n_masked += 1;
            continue;
        };
        c.complete = *done;
        complete &= *done;
        c.win = f.iter().any(|p| p.won);
        c.minloss = minloss(f);
        c.maxdmg = maxdmg(f);
        let key = (c.win, -c.minloss, c.maxdmg);
        if best.is_none_or(|b| key > b.1) {
            best = Some((i, key));
        }
        // A regret is stated only for a candidate whose subtree was finished:
        // a cut-off frontier understates what the candidate can reach.
        if !*done {
            continue;
        }
        c.miss = best_win && !c.win;
        c.raw = (best_dmg - c.maxdmg).max(0);
        c.loss = (c.minloss - best_loss).max(0);
        let l = c.minloss;
        c.cond = refs
            .iter()
            .filter(|g| minloss(g) <= l)
            .map(|g| maxdmg(g))
            .max()
            .map_or(0, |d| (d - c.maxdmg).max(0));
        c.condf = match dmg_at(f, l) {
            Some(mine) => refs
                .iter()
                .filter_map(|g| dmg_at(g, l))
                .max()
                .map_or(0, |d| (d - mine).max(0)),
            None => 0,
        };
    }
    Solved {
        cols,
        nodes: s.nodes,
        complete,
        best: best.map(|b| b.0),
        best_dmg_line_loss,
        n_masked,
    }
}

// ────────────────────────────── the leak check ──────────────────────────────

/// `st` with another unknown draw order and other RNG streams: the same public
/// state.
fn perturbed(st: &CombatState, seed: u64) -> CombatState {
    let mut c = st.clone();
    fn pile(c: &mut CombatState, seed: u64) {
        c.for_each_enemy_side_snapshot(|s| pile(s, seed));
        let p = &mut c.player;
        let idx: Vec<usize> = (0..p.draw.len())
            .filter(|&i| !p.pinned_top.contains(&p.draw[i]) && !p.pinned_bottom.contains(&p.draw[i]))
            .collect();
        let mut x = seed;
        for k in (1..idx.len()).rev() {
            x = splitmix64(x);
            let j = (x % (k as u64 + 1)) as usize;
            p.draw.swap(idx[k], idx[j]);
        }
    }
    pile(&mut c, seed);
    reseed_all(&mut c, splitmix64(seed ^ 0xD1CE));
    c
}

#[derive(Default)]
struct Leak {
    states: usize,
    clones: usize,
    values: usize,
    max_abs_diff: f64,
    max_abs_diff_norm: f64,
    mismatched_states: usize,
    reordered: usize,
    unguarded_states: usize,
    unguarded_max_abs_diff: f64,
    draw_sizes: Vec<usize>,
}

fn leak_check(
    st: &CombatState,
    cands: &[Cand],
    caps: &[usize],
    clones: usize,
    salt: u64,
    out: &mut Leak,
) {
    let hp = st.player.current_hp.max(1) as f64;
    let ehp = enemy_hp_sum(st).max(1) as f64;
    let all = |s: &CombatState, blind: bool| -> Vec<Cols> {
        let mut v = Vec::new();
        for &cap in caps {
            for strip in [false, true] {
                v.extend(solve(s, cands, cap, strip, blind).cols);
            }
        }
        v
    };
    let base = all(st, true);
    let raw_base = solve(st, cands, caps[0], false, false).cols;
    let (mut bad, mut open) = (false, 0.0f64);
    for k in 0..clones {
        let p = perturbed(st, splitmix64(salt ^ (k as u64 + 1)));
        out.reordered += usize::from(p.player.draw != st.player.draw);
        let got = all(&p, true);
        assert_eq!(got.len(), base.len());
        for (a, b) in base.iter().zip(&got) {
            for (j, (x, y)) in a.values().iter().zip(b.values()).enumerate() {
                let d = f64::from((x - y).abs());
                out.values += 1;
                out.max_abs_diff = out.max_abs_diff.max(d);
                let den = match j {
                    0..=2 => ehp,
                    5 | 6 => hp,
                    _ => 1.0,
                };
                let dn = f64::from(((f64::from(*x) / den) as f32 - (f64::from(y) / den) as f32).abs());
                out.max_abs_diff_norm = out.max_abs_diff_norm.max(dn);
                if d != 0.0 {
                    bad = true;
                    eprintln!("LEAK field {j}: {x} vs {y}\n  {a:?}\n  {b:?}");
                }
            }
        }
        let raw = solve(&p, cands, caps[0], false, false).cols;
        for (a, b) in raw_base.iter().zip(&raw) {
            for (x, y) in a.values().iter().zip(b.values()) {
                open = open.max(f64::from((x - y).abs()));
            }
        }
    }
    out.states += 1;
    out.clones += clones;
    out.mismatched_states += usize::from(bad);
    out.unguarded_states += usize::from(open != 0.0);
    out.unguarded_max_abs_diff = out.unguarded_max_abs_diff.max(open);
    out.draw_sizes.push(st.player.draw.len());
}

impl Leak {
    fn json(&self) -> Value {
        json!({
            "states": self.states, "clones": self.clones, "values_compared": self.values,
            "max_abs_diff": self.max_abs_diff, "max_abs_diff_normalized_f32": self.max_abs_diff_norm,
            "mismatched_states": self.mismatched_states,
            "clones_with_new_draw_order": self.reordered,
            "filter_only_mismatched_states": self.unguarded_states,
            "filter_only_max_abs_diff": self.unguarded_max_abs_diff,
            "draw_sizes": self.draw_sizes,
        })
    }
}

// ─────────────────────────────── the record ───────────────────────────────

fn action_json(rm: &RunManager, root: &CombatState, a: RunAction, t: Option<Taken>) -> Value {
    let st = rm.combat.as_ref().expect("a fight");
    if a == RunAction::EndTurn {
        return json!({"type": "EndTurn", "name": "END_TURN"});
    }
    match t {
        Some(Taken::Potion { belt, .. }) => {
            let name = replay::belt_index(st, belt)
                .and_then(|j| st.player.potions.get(usize::from(j)))
                .map(|k| format!("{k:?}"));
            json!({"type": "Potion", "name": name})
        }
        Some(t @ Taken::Play { uid, target }) => {
            let Some(card) = sts2_core::card_by_uid(&st.cards, uid) else {
                return json!({"type": "Other", "name": "?"});
            };
            let mut c = root.clone();
            let ok = replay::exec(&mut c, t).is_ok();
            let public = ok && public_step(root, &c);
            let drew = c.cards_drawn > root.cards_drawn || replay::took_from_top(root, &c) > 0;
            let new_cards = c.cards.len() > root.cards.len();
            let block = c.player.block - root.player.block;
            let dmg = enemy_hp_sum(root) - enemy_hp_sum(&c);
            let orbs = format!("{:?}", c.player.orbs.slots) != format!("{:?}", root.player.orbs.slots);
            let ppow = player_powers(root) != player_powers(&c);
            let mut epow = false;
            for i in 0..root.enemy_uids.len() {
                if let (Some(x), Some(y)) = (creature_of(root, i), creature_of(&c, i)) {
                    if y.current_hp > 0 && powers_of(root, x) != powers_of(&c, y) {
                        epow = true;
                    }
                }
            }
            let ty = if !public || drew {
                "DrawOrGen"
            } else if card.card_type == CardType::Power {
                "Power"
            } else if card.card_type == CardType::Attack {
                "Attack"
            } else if orbs {
                "Orb/Setup"
            } else if block > 0 && !ppow && !epow && dmg <= 0 {
                "BlockOnly"
            } else {
                "SkillOther"
            };
            json!({
                "type": ty, "name": card.card_id.to_python_name(), "target": target,
                "card_type": format!("{:?}", card.card_type), "upgraded": card.upgraded,
                "public": public, "drew": drew, "new_cards": new_cards,
                "block": block, "dmg_now": dmg, "orbs": orbs, "player_powers": ppow, "enemy_powers": epow,
            })
        }
        _ => json!({"type": "Other", "name": format!("{a:?}")}),
    }
}

fn structural(rr: &ReorderRec) -> &'static str {
    let re_t = rr.retargets > 0;
    let oc = rr.order.iter().enumerate().any(|(i, &j)| i != j);
    match (rr.swap.is_some(), oc, re_t) {
        (true, false, false) => "PURE_SWAP",
        (true, _, _) => "SWAP_PLUS_REORDER_OR_RETARGET",
        (false, true, true) => "REORDER_AND_RETARGET",
        (false, true, false) => "PURE_REORDER",
        (false, false, true) => "PURE_RETARGET",
        (false, false, false) => "TAIL_ONLY",
    }
}

fn append(path: &PathBuf, v: &Value) {
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("output file");
    let mut s = v.to_string();
    s.push('\n');
    f.write_all(s.as_bytes()).expect("write");
}

/// The solver's part of a decision's record, one entry per cap.
fn solve_json(
    st: &CombatState,
    cands: &[Cand],
    caps: &[usize],
    model_i: usize,
    over_i: Option<usize>,
) -> Value {
    let mut m = Map::new();
    for &cap in caps {
        let t0 = Instant::now();
        let got = solve(st, cands, cap, false, true);
        let us = t0.elapsed().as_micros() as u64;
        let t1 = Instant::now();
        let st_ = solve(st, cands, cap, true, true);
        let us_strip = t1.elapsed().as_micros() as u64;
        let pick = |s: &Solved, i: Option<usize>| {
            i.and_then(|i| s.cols.get(i)).map_or(Value::Null, Cols::json)
        };
        m.insert(
            cap.to_string(),
            json!({
                "us": us, "nodes": got.nodes, "complete": got.complete, "masked": got.n_masked,
                "best_i": got.best, "best": pick(&got, got.best),
                "best_dmg_line_loss": got.best_dmg_line_loss,
                "m": pick(&got, Some(model_i)), "o": pick(&got, over_i),
                "strip": {
                    "us": us_strip, "nodes": st_.nodes, "complete": st_.complete, "masked": st_.n_masked,
                    "best": pick(&st_, st_.best), "best_dmg_line_loss": st_.best_dmg_line_loss,
                    "m": pick(&st_, Some(model_i)), "o": pick(&st_, over_i),
                },
            }),
        );
    }
    Value::Object(m)
}

fn play_run(
    seed: &str,
    idx: usize,
    args: &Args,
    model: &Model,
    carry: &mut ObsState,
    leak: &mut Leak,
) -> Value {
    let t0 = Instant::now();
    let cfg = RunConfig {
        seed: seed.to_string(),
        ascension: 10,
        stall_turns: 20,
        loop_cut: true,
        route_summary: true,
    };
    let (mut host, mut rm) =
        match Host::new_run_as(carry.clone(), &cfg, args.game_mode, args.character) {
            Ok(x) => x,
            Err(e) => return json!({"seed": seed, "idx": idx, "err": e}),
        };
    let rule_cfg = rules::Cfg {
        lethal: false,
        draw_first: false,
        reorder: true,
        swap: true,
        next_lethal: false,
        budget_ms: args.budget_ms,
        ..rules::Cfg::default()
    };
    let mut header = [0i32; 64];
    let mut stepped = false;
    let mut steps = 0usize;
    let mut in_fight = false;
    let mut fights = 0usize;
    let mut room = String::new();
    let mut err: Option<String> = None;
    let (mut checks, mut combat_turns, mut decisions) = (0usize, 0usize, 0usize);
    let mut last_turn = (usize::MAX, u16::MAX);
    let (mut fired, mut taken, mut same_first, mut no_pick, mut no_plan) = (0, 0, 0, 0, 0);
    let mut solver_panics = 0usize;
    let (mut rules_ms, mut solver_ms) = (0.0, 0.0);
    let leak_at_start = leak.states;
    loop {
        if args.leak_test > 0 && leak.states - leak_at_start >= args.leak_test {
            break;
        }
        let f = match host.observe(&mut rm, stepped) {
            Ok(f) => f,
            Err(e) => {
                err = Some(format!("observe failed: {e}"));
                break;
            }
        };
        let n = f.frame.header.len().min(header.len());
        header[..n].copy_from_slice(&f.frame.header[..n]);
        if f.choices.is_empty() || header[4] != 0 {
            break;
        }
        let combat = f.kind == "Combat" && rm.combat.is_some();
        let fighting =
            rm.phase() == Phase::Combat && rm.combat.as_ref().is_some_and(|c| !c.is_over);
        if fighting && !in_fight {
            let c = rm.combat.as_ref().expect("fight");
            room = if c.is_boss {
                "Boss"
            } else if c.is_elite {
                "Elite"
            } else {
                "Monster"
            }
            .to_string();
            fights += 1;
        }
        in_fight = fighting;
        let nc = f.choices.len();
        let greedy = if nc > 1 {
            match model.eval(&f.frame) {
                Ok(o) => o.argmax(),
                Err(e) => {
                    err = Some(format!("model: {e}"));
                    break;
                }
            }
        } else {
            0
        };
        let mut act = greedy;
        let fight_turn = combat
            && rm
                .combat
                .as_ref()
                .is_some_and(|c| c.pending_choice.is_none())
            && f.choices
                .iter()
                .all(|c| matches!(c, RunChoice::Combat(Choice::Core(_))));
        if fight_turn {
            let t = rm.combat.as_ref().expect("fight").turn_number();
            if (fights, t) != last_turn {
                last_turn = (fights, t);
                combat_turns += 1;
            }
        }
        if fight_turn && nc > 1 {
            checks += 1;
            let actions: Vec<RunAction> = host.actions().to_vec();
            let cands: Vec<Cand> = actions
                .iter()
                .map(|&a| match (a, taken_of(&rm, a)) {
                    (RunAction::EndTurn, _) => Cand::End,
                    (_, Some(t @ Taken::Play { .. })) => Cand::Play(t),
                    (_, Some(Taken::Potion { .. })) => Cand::Potion,
                    _ => Cand::Other,
                })
                .collect();
            let st = rm.combat.as_ref().expect("fight");
            if args.leak_test > 0 {
                // Every 37th decision that has something hidden to scramble.
                let due = (checks + idx * 11) % 37 == 20;
                if due && st.player.draw.len() >= 4 && cands.len() >= 3 {
                    leak_check(st, &cands, &[256, 1024], 16, splitmix64(checks as u64), leak);
                    let mut v = leak.json();
                    v["last"] = json!({"seed": seed, "fight": fights, "turn": st.turn_number(),
                        "room": room, "draw": st.player.draw.len(), "cands": cands.len(),
                        "char": format!("{:?}", args.character), "mode": args.game_mode.as_str()});
                    append(&args.out, &v);
                }
            } else {
                decisions += 1;
                let ts = Instant::now();
                let got =
                    sts2_alphadefect::backend::rules_pick(model, &host, &rm, greedy, &rule_cfg);
                rules_ms += ts.elapsed().as_secs_f64() * 1000.0;
                let mut over: Option<usize> = None;
                let mut rec = json!({
                    "tag": args.tag,
                    "char": format!("{:?}", args.character),
                    "mode": args.game_mode.as_str(),
                    "seed": seed, "idx": idx,
                    "act": header[6], "floor": header[7], "room": room,
                    "fight": fights, "step": steps, "turn": st.turn_number(),
                    "nc": nc, "hp": st.player.current_hp, "enemy_hp": enemy_hp_sum(st),
                    "enemies": alive_count(st), "hand": st.player.hand.len(),
                    "draw": st.player.draw.len(),
                    "fired": false, "is_override": false,
                });
                match got {
                    None => no_plan += 1,
                    Some((pick, r)) => {
                        if let Some(rr) = &r.reorder {
                            if rr.fired {
                                fired += 1;
                                rec["fired"] = json!(true);
                                match pick {
                                    None => no_pick += 1,
                                    Some(p) if p == greedy => same_first += 1,
                                    Some(p) => {
                                        taken += 1;
                                        over = Some(p);
                                        act = p;
                                        rec["is_override"] = json!(true);
                                        rec["override_kind"] = json!(structural(rr));
                                        rec["margin"] = json!(rr.margin);
                                        rec["exact"] = json!(r.exact);
                                    }
                                }
                            }
                        }
                    }
                }
                let tsv = Instant::now();
                let solved = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let root = canonical(st);
                    let mut v = json!({
                        "a_model": action_json(&rm, &root, actions[greedy], taken_of(&rm, actions[greedy])),
                        "tc3": solve_json(st, &cands, &args.caps, greedy, over),
                    });
                    if let Some(p) = over {
                        v["a_override"] = action_json(&rm, &root, actions[p], taken_of(&rm, actions[p]));
                    }
                    if args.leak_every > 0 && checks % args.leak_every == 0 {
                        leak_check(st, &cands, &[256, 1024], 2, splitmix64(checks as u64), leak);
                    }
                    v
                }));
                solver_ms += tsv.elapsed().as_secs_f64() * 1000.0;
                match solved {
                    Ok(Value::Object(v)) => {
                        for (k, x) in v {
                            rec[k.as_str()] = x;
                        }
                    }
                    _ => {
                        solver_panics += 1;
                        rec["solver_panic"] = json!(true);
                    }
                }
                append(&args.out, &rec);
            }
        }
        if let Err(e) = host.step(&mut rm, act) {
            err = Some(format!("step failed: {e}"));
            break;
        }
        stepped = true;
        steps += 1;
        if steps >= 6000 {
            err = Some("step cap".into());
            break;
        }
        if t0.elapsed().as_secs_f64() > args.max_run_secs {
            err = Some("time cap".into());
            break;
        }
    }
    *carry = host.obs_state().clone();
    let stuck = err.is_some() || header[15] != 0;
    let win = err.is_none() && header[5] != 0 && header[15] == 0;
    json!({
        "tag": args.tag,
        "char": format!("{:?}", args.character),
        "mode": args.game_mode.as_str(),
        "seed": seed, "idx": idx,
        "win": i32::from(win), "stuck": i32::from(stuck), "err": err,
        "floor": header[7], "act": header[6], "steps": steps, "fights": fights,
        "combat_turns": combat_turns, "checks": checks, "decisions": decisions,
        "rs_no_plan": no_plan, "fired": fired, "taken": taken,
        "fired_same_first": same_first, "fired_no_pick": no_pick,
        "solver_panics": solver_panics,
        "leak": leak.json(),
        "tactical_calc": model.tactical().ver,
        "rules_s": (rules_ms).round() / 1000.0,
        "solver_s": (solver_ms).round() / 1000.0,
        "s": t0.elapsed().as_secs_f64().round(),
    })
}

fn main() {
    let args = parse_args();
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        std::env::set_var("RAYON_NUM_THREADS", "1");
    }
    let _scope = sts2_e2e::build::Scope::enter(GameVersion::V0_115_0);
    sts2_core::event_log::arm_new_combats(true);
    sts2_advisor::serve::install_engine();
    let raw = std::fs::read_to_string(&args.seeds).expect("seed file");
    let v: Value = serde_json::from_str(&raw).expect("seed json");
    let seeds: Vec<String> = v
        .get("seeds")
        .unwrap_or(&v)
        .as_array()
        .expect("a seeds array")
        .iter()
        .map(|s| s.as_str().expect("seed string").to_string())
        .collect();
    let model = Model::open(&args.infer, std::path::Path::new("")).unwrap_or_else(|e| {
        eprintln!("model: {e}");
        std::process::exit(2)
    });
    // A restarted worker resumes: the seeds its runs file already holds are done.
    let done: Vec<String> = std::fs::read_to_string(&args.runs)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|v| v["tag"] == json!(args.tag) && v["mode"] == json!(args.game_mode.as_str()))
        .filter_map(|v| v["seed"].as_str().map(str::to_string))
        .collect();
    let mut carry = ObsState::default();
    carry.set_format(model.obs_format().ver);
    carry.set_tactical(model.tactical().ver);
    let end = (args.start + args.count).min(seeds.len());
    let mut failed = false;
    for idx in args.start..end {
        let seed = &seeds[idx];
        if done.contains(seed) {
            continue;
        }
        let mut leak = Leak::default();
        let rec = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            play_run(seed, idx, &args, &model, &mut carry, &mut leak)
        }))
        .unwrap_or_else(|_| json!({"tag": args.tag, "seed": seed, "idx": idx, "err": "panic"}));
        eprintln!(
            "{} {} {idx} {seed}: win {} floor {} {}s checks {} taken {} solver {}s leak {} err {}",
            args.tag,
            args.game_mode.as_str(),
            rec["win"],
            rec["floor"],
            rec["s"],
            rec["checks"],
            rec["taken"],
            rec["solver_s"],
            rec["leak"],
            rec["err"]
        );
        append(&args.runs, &rec);
        failed |= leak.mismatched_states > 0;
        if args.leak_test > 0 && leak.states < args.leak_test {
            eprintln!("only {} of {} leak states found", leak.states, args.leak_test);
            failed = true;
        }
    }
    if failed {
        std::process::exit(1);
    }
}
