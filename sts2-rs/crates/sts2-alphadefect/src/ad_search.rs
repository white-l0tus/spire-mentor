//! AlphaDefect's information-set tree search ("AD search"), ported from
//! `AlphaDefect-Public/tools/future/tree_search.py` and its whole-run
//! driver `run_search.py` (the arm that measured v36500 + search at
//! +6.45pp over greedy on W1 0–9999). The spec this follows, field by
//! field, is `experiments/advisor/spec_ad_search_p0.md`.
//!
//! - **Worlds.** Every simulation is its own world: the root restored, the
//!   hidden future reseeded (draw pile, combat and reward streams), the
//!   root move taken, then the tree followed ([`Worlds`]).
//! - **Actions** are semantic keys read off the encoded frame
//!   ([`frame_keys`]): identical candidates (two equal cards) are one
//!   action, their priors summed, the lowest index taken.
//! - **Nodes** are a parent, an action and the public position it led to
//!   ([`signature`]): a deterministic play shares a node across worlds, an
//!   end of turn whose draws differ splits into chance children.
//! - **Leaves:** a node reached the first time is evaluated once (value
//!   and prior), no rollout. A frame outside a fight (the fight is over)
//!   or past [`Cfg::max_steps`] is valued and not expanded; a finished run
//!   scores its path rewards only (death 0).
//! - **Below the root:** Gumbel MuZero's deterministic selection
//!   (completed Q, min–max normalization, `σ = (c_visit + max N) ·
//!   c_scale · q̃`, the visit term with virtual visits).
//! - **At the root:** the top `k` candidates (greedy always in), sequential
//!   halving over `sims` simulations with common random numbers per round,
//!   the final pick by `log p + Q/λ` among candidates with
//!   `min_visits` backed-up simulations.
//! - **Width:** [`Cfg::width`] simulations are in flight at once, stepped
//!   in lockstep, their leaves evaluated as one batch, as the original's
//!   seven engine processes were (a visit is counted on the way down, Q
//!   reads only what came back).
//!
//! The values are the model's whole-run value head plus the run rewards
//! picked up along the path ([`Rewards`]), as the value head was trained.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use fool_alphadefect_adapter::obs::{Frame, CAND_INTS, TOK_FEATS, TOK_INTS};

// ───────────────────────────── frame reads ─────────────────────────────

const TOK_GLOBAL: i32 = 1;
const TOK_CREATURE: i32 = 2;
const TOK_CARD: i32 = 4;
const TOK_POTION: i32 = 6;
const ZONE_ENEMY: i32 = 2;
const ZONE_HAND: i32 = 3;
const ZONE_UPGRADE_PREVIEW: i32 = 12;

/// The frame's header fields the search reads (`sts2env.protocol.Obs`).
pub mod hdr {
    pub const DECISION: usize = 1;
    pub const NUM_ACTIONS: usize = 3;
    pub const DONE: usize = 4;
    pub const VICTORY: usize = 5;
    pub const ACT: usize = 6;
    pub const FLOOR: usize = 7;
    pub const HP: usize = 8;
    pub const IN_COMBAT: usize = 11;
    pub const STUCK: usize = 15;
    /// The observation format (`header[0]`).
    pub const FORMAT: usize = 0;
}

fn ntok(f: &Frame) -> usize {
    f.num_tokens()
}

fn ti(f: &Frame, t: usize, col: usize) -> i32 {
    f.ti[(f.tok_base + t) * TOK_INTS + col]
}

fn tf(f: &Frame, t: usize, col: usize) -> f32 {
    f.tf[(f.tok_base + t) * TOK_FEATS + col]
}

fn ci(f: &Frame, c: usize, col: usize) -> i32 {
    f.ci[(f.cand_base + c) * CAND_INTS + col]
}

/// Python's `int(x)` of a feature: truncation toward zero.
fn int(x: f32) -> i32 {
    x as i32
}

/// The living enemies' records, in record order (`sim_pimc._enemies`).
fn enemies(f: &Frame) -> Vec<usize> {
    (0..ntok(f))
        .filter(|&t| ti(f, t, 0) == TOK_CREATURE && ti(f, t, 2) == ZONE_ENEMY && tf(f, t, 3) != 0.0)
        .collect()
}

/// The player's record (`sim_pimc._player_tok`).
fn player(f: &Frame) -> Option<usize> {
    (0..ntok(f)).find(|&t| ti(f, t, 0) == TOK_CREATURE && tf(f, t, 5) != 0.0)
}

/// What a candidate's record is (`sim_pimc._tok_desc`, strict).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Desc {
    None,
    /// Id, upgrade, enchantment (`aux`), cost, zone, star cost (in hand,
    /// format ≥ 20).
    Card(i32, i32, i32, i32, i32, Option<i32>),
    Player,
    /// Which living enemy, and its id.
    Enemy(i32, i32),
    /// Id and slot.
    Potion(i32, i32),
    Other(i32, i32, i32),
}

fn desc(f: &Frame, t: i32, en: &[usize]) -> Desc {
    if t < 0 || t as usize >= ntok(f) {
        return Desc::None;
    }
    let t = t as usize;
    let (kind, vid, zone, aux) = (ti(f, t, 0), ti(f, t, 1), ti(f, t, 2), ti(f, t, 4));
    match kind {
        TOK_CARD => {
            let star = (f.header[hdr::FORMAT] >= 20 && zone == ZONE_HAND).then(|| int(tf(f, t, 2)));
            Desc::Card(vid, int(tf(f, t, 3)), aux, int(tf(f, t, 0)), zone, star)
        }
        TOK_CREATURE => {
            if tf(f, t, 5) != 0.0 {
                Desc::Player
            } else {
                let i = en.iter().position(|&e| e == t).map_or(-1, |i| i as i32);
                Desc::Enemy(i, vid)
            }
        }
        TOK_POTION => Desc::Potion(vid, int(tf(f, t, 0))),
        _ => Desc::Other(kind, vid, zone),
    }
}

/// A candidate's semantic key (`sim_pimc.cand_keys` without its
/// duplicate counter): action kind, vocabulary id, records A and B, and a
/// tag that is 0 unless [`Cfg::opt`] tells two candidates with equal frame
/// keys apart ([`effective_keys`]: an S-2 copy whose guard fails).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Key(pub i32, pub i32, pub Desc, pub Desc, pub u32);

/// Every candidate's key, in frame order (`tree_search.frame_keys`).
#[must_use]
pub fn frame_keys(f: &Frame) -> Vec<Key> {
    let en = enemies(f);
    (0..f.num_cands())
        .map(|c| {
            let mut b = ci(f, c, 2);
            if b >= 0 && (b as usize) < ntok(f) && ti(f, b as usize, 2) == ZONE_UPGRADE_PREVIEW {
                b = -1;
            }
            Key(
                ci(f, c, 0),
                ci(f, c, 3),
                desc(f, ci(f, c, 1), &en),
                desc(f, b, &en),
                0,
            )
        })
        .collect()
}

/// The distinct keys in first-seen order, each with its lowest index.
#[must_use]
pub fn first_index(keys: &[Key]) -> Vec<(Key, usize)> {
    let mut out: Vec<(Key, usize)> = Vec::new();
    for (i, k) in keys.iter().enumerate() {
        if !out.iter().any(|(x, _)| x == k) {
            out.push((k.clone(), i));
        }
    }
    out
}

/// The public position after a move (`tree_search.signature`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Sig {
    decision: i32,
    hp: i32,
    block: i32,
    energy: i32,
    hand: Vec<(i32, i32)>,
    enemies: Vec<(i32, i32, i32)>,
    keys: Vec<Key>,
}

#[must_use]
pub fn signature(f: &Frame, keys: &[Key]) -> Sig {
    let me = player(f);
    let g = (0..ntok(f)).find(|&t| ti(f, t, 0) == TOK_GLOBAL);
    let mut hand: Vec<(i32, i32)> = (0..ntok(f))
        .filter(|&t| ti(f, t, 0) == TOK_CARD && ti(f, t, 2) == ZONE_HAND)
        .map(|t| (ti(f, t, 1), int(tf(f, t, 3))))
        .collect();
    hand.sort_unstable();
    let mut ks = keys.to_vec();
    ks.sort();
    Sig {
        decision: f.header[hdr::DECISION],
        hp: f.header[hdr::HP],
        block: me.map_or(-1, |t| int(tf(f, t, 2))),
        energy: g.map_or(-1, |t| int(tf(f, t, 6))),
        hand,
        enemies: enemies(f)
            .into_iter()
            .map(|t| (ti(f, t, 1), int(tf(f, t, 0)), int(tf(f, t, 2))))
            .collect(),
        keys: ks,
    }
}

/// The prior per key: the policy summed over equal candidates.
#[must_use]
pub fn merged_prior(p: &[f64], keys: &[Key]) -> BTreeMap<Key, f64> {
    let mut out = BTreeMap::new();
    for (i, k) in keys.iter().enumerate() {
        *out.entry(k.clone()).or_insert(0.0) += p.get(i).copied().unwrap_or(0.0);
    }
    out
}

// ─────────────────────── the optimised action set ───────────────────────

/// What the engine says one candidate is, under [`Cfg::opt`]
/// ([`crate::ad_opt`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Slot {
    /// Its frame key, as without `opt` (equal frame keys are one action).
    Frame,
    /// 동형 적의 대표를 대상으로 하는 같은 카드의 프레임 키.
    FrameOf(usize),
    /// An engine class: candidates of one class are one action (S-2 copies,
    /// E-1 isomorphic targets); a class never merges with another class or
    /// with a [`Slot::Frame`] candidate, even where their frame keys agree.
    Class(u64),
    /// A move that changes nothing (P-6): not searched, its prior dropped.
    Masked,
}

/// The engine's reduction of one frame's candidates ([`Worlds::reduce`]).
#[derive(Clone, Debug, Default)]
pub struct Reduce {
    /// Per candidate, in frame order.
    pub slots: Vec<Slot>,
    /// S-7 (the root only): candidates that win the fight now, no potion
    /// spent, the win not a roll.
    pub win: Vec<usize>,
}

/// The candidates' actions under `red` (`None`: masked). A class (or a
/// frame key) stands for its first candidate's frame key; a representative
/// whose frame key an earlier, different representative already took is
/// tagged with its own index + 1. Without `red`, the frame keys.
#[must_use]
pub fn effective_keys(keys: &[Key], red: Option<&Reduce>) -> Vec<Option<Key>> {
    let Some(red) = red.filter(|r| r.slots.len() == keys.len()) else {
        return keys.iter().cloned().map(Some).collect();
    };
    #[derive(PartialEq)]
    enum G<'a> {
        Frame(&'a Key),
        Class(u64),
    }
    // (group, its representative's effective key)
    let mut groups: Vec<(G, Key)> = Vec::new();
    let mut out = Vec::with_capacity(keys.len());
    for (i, (k, sl)) in keys.iter().zip(&red.slots).enumerate() {
        let g = match sl {
            Slot::Masked => {
                out.push(None);
                continue;
            }
            Slot::Frame => G::Frame(k),
            Slot::FrameOf(j) => G::Frame(keys.get(*j).unwrap_or(k)),
            Slot::Class(h) => G::Class(*h),
        };
        if let Some((_, ek)) = groups.iter().find(|(x, _)| *x == g) {
            out.push(Some(ek.clone()));
            continue;
        }
        let mut ek = k.clone();
        if groups.iter().any(|(_, x)| *x == ek) {
            ek.4 = i as u32 + 1;
        }
        groups.push((g, ek.clone()));
        out.push(Some(ek));
    }
    // Everything masked: nothing to drop to.
    if out.iter().all(Option::is_none) {
        return keys.iter().cloned().map(Some).collect();
    }
    out
}

/// [`first_index`] over the actions left.
#[must_use]
pub fn first_index_eff(eff: &[Option<Key>]) -> Vec<(Key, usize)> {
    let mut out: Vec<(Key, usize)> = Vec::new();
    for (i, k) in eff.iter().enumerate() {
        if let Some(k) = k {
            if !out.iter().any(|(x, _)| x == k) {
                out.push((k.clone(), i));
            }
        }
    }
    out
}

/// [`merged_prior`] over the actions left: the copies' prior summed into
/// their representative, the masked moves' dropped and the rest
/// renormalized to the mass the policy had (`renorm`).
#[must_use]
pub fn prior_eff(p: &[f64], eff: &[Option<Key>], renorm: bool) -> BTreeMap<Key, f64> {
    let mut out = BTreeMap::new();
    for (i, k) in eff.iter().enumerate() {
        if let Some(k) = k {
            *out.entry(k.clone()).or_insert(0.0) += p.get(i).copied().unwrap_or(0.0);
        }
    }
    if renorm && eff.iter().any(Option::is_none) {
        let total: f64 = p.iter().take(eff.len()).sum();
        let kept: f64 = out.values().sum();
        if kept > 0.0 && total > 0.0 {
            for v in out.values_mut() {
                *v *= total / kept;
            }
        }
    }
    out
}

// ───────────────────────────── the tree ─────────────────────────────

/// One public position; edge statistics per action key.
#[derive(Debug, Default)]
pub struct Node {
    /// Visits, counted on the way down (virtual visits included).
    pub n: BTreeMap<Key, u32>,
    /// Visits backed up.
    pub nq: BTreeMap<Key, u32>,
    /// Sum of the returns backed up.
    pub w: BTreeMap<Key, f64>,
    /// Children per action, by the signature the action led to.
    pub out: BTreeMap<Key, BTreeMap<Sig, usize>>,
    /// The value the node was first evaluated at (path rewards included).
    pub v0: f64,
    pub prior: BTreeMap<Key, f64>,
    pub expanded: bool,
}

impl Node {
    #[must_use]
    pub fn q(&self, k: &Key) -> Option<f64> {
        match self.nq.get(k).copied().unwrap_or(0) {
            0 => None,
            n => Some(self.w.get(k).copied().unwrap_or(0.0) / f64::from(n)),
        }
    }
    fn n_of(&self, k: &Key) -> f64 {
        f64::from(self.n.get(k).copied().unwrap_or(0))
    }
}

/// The search's knobs (the original's defaults as run on Vast).
#[derive(Clone, Debug)]
pub struct Cfg {
    pub sims: usize,
    pub k: usize,
    pub pmin: f64,
    pub tau: f64,
    pub lam: f64,
    pub min_visits: u32,
    pub c_visit: f64,
    pub c_scale: f64,
    /// Simulations in flight at once (the original's `--procs`).
    pub width: usize,
    pub max_depth: usize,
    pub max_steps: usize,
    pub rewards: Rewards,
    /// The engine's sound reductions of the action set ([`Worlds::reduce`],
    /// [`crate::ad_opt`]): S-2 copies and E-1 isomorphic targets merged
    /// (prior summed), P-6 no-op potions masked (prior renormalized), S-7 a
    /// potion-free win at the root taken without simulations. Off, the
    /// search is the measured one, bit for bit.
    pub opt: bool,
    /// Defer a lockstep simulation by one wave when it lands on an unexpanded
    /// leaf already claimed for evaluation by another simulation in the same
    /// wave, so it descends through the expanded node instead of duplicating
    /// the leaf evaluation.
    pub defer_pending: bool,
}

impl Default for Cfg {
    fn default() -> Self {
        Self {
            sims: 32,
            k: 4,
            pmin: 0.02,
            tau: 0.9,
            lam: 0.06,
            min_visits: 4,
            c_visit: 50.0,
            c_scale: 0.1,
            width: 7,
            max_depth: 200,
            max_steps: 600,
            rewards: Rewards::default(),
            opt: false,
            defer_pending: false,
        }
    }
}

/// The run rewards the value head was trained on (v36500's config; no
/// milestone ramp, every shaping term 0).
#[derive(Clone, Debug)]
pub struct Rewards {
    pub floor: f64,
    pub act1_boss: f64,
    pub act2_boss: f64,
    pub act3_boss: f64,
    pub victory: f64,
    pub act3_boss2: f64,
}

impl Default for Rewards {
    fn default() -> Self {
        Self {
            floor: 0.02,
            act1_boss: 0.1,
            act2_boss: 0.5,
            act3_boss: 1.5,
            victory: 2.0,
            act3_boss2: 2.0,
        }
    }
}

/// The fight the root stands in, for the path rewards.
#[derive(Clone, Copy, Debug, Default)]
pub struct FightCtx {
    /// The first of Act 3's two bosses (its win pays `act3_boss`).
    pub boss3_first: bool,
    /// The floor the fight started on.
    pub floor0: i32,
}

/// The run rewards a world has collected since the root (`_path_reward`).
#[derive(Clone, Copy, Debug)]
pub struct PathAcc {
    pub acc: f64,
    pub floor: i32,
    pub act: i32,
    pub b3: bool,
}

impl PathAcc {
    /// Nothing collected yet, at the root's floor and act.
    #[must_use]
    pub fn new(root: &Frame) -> Self {
        Self {
            acc: 0.0,
            floor: root.header[hdr::FLOOR],
            act: root.header[hdr::ACT],
            b3: false,
        }
    }

    /// Add the rewards between the last frame seen and the frame whose
    /// header is `h`.
    pub fn add(&mut self, rw: &Rewards, ctx: &FightCtx, h: &[i32]) {
        let (floor, act) = (h[hdr::FLOOR], h[hdr::ACT]);
        if floor > self.floor {
            self.acc += rw.floor * f64::from(floor - self.floor);
        }
        for a in (self.act + 1)..=act {
            self.acc += match a {
                1 => rw.act1_boss,
                2 => rw.act2_boss,
                _ => 0.0,
            };
        }
        let done = h[hdr::DONE] != 0;
        if ctx.boss3_first && !self.b3 && !done && (h[hdr::IN_COMBAT] == 0 || floor > ctx.floor0) {
            self.acc += rw.act3_boss;
            self.b3 = true;
        }
        if done && h[hdr::VICTORY] != 0 && h[hdr::STUCK] == 0 {
            self.acc += rw.victory + rw.act3_boss2;
        }
        self.floor = self.floor.max(floor);
        self.act = self.act.max(act);
    }
}

/// Whether the model's policy `p` calls for a search (`boss_pimc.gated`):
/// its top move under `tau`, and at least two of its top `k` at `pmin`.
#[must_use]
pub fn gated(p: &[f64], cfg: &Cfg) -> bool {
    if p.len() <= 1 {
        return false;
    }
    let order = crate::rule_veto::ranked(p);
    p[order[0]] < cfg.tau
        && order
            .iter()
            .take(cfg.k)
            .filter(|&&c| p[c] >= cfg.pmin)
            .count()
            > 1
}

/// The decision seed (`run_search.play_run`): the run's seed, the number
/// of moves the run has taken, the policy seed 0.
#[must_use]
pub fn decision_seed(seed: &str, steps: usize) -> u32 {
    crc32(format!("{seed}:{steps}:0").as_bytes()) & 0x3FFF_FFFF
}

/// zlib's CRC-32.
#[must_use]
pub fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ 0xEDB8_8320
            } else {
                c >> 1
            };
        }
    }
    !c
}

/// Gate 0-a 계측용 키. info는 UID 기반 공개 상태 키다.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct WorldKey {
    pub seed: u32,
    pub info: (u64, u64),
    pub rng: [u32; sts2_mcts::values::RNG_FINGERPRINT_LEN],
}

/// The worlds the search walks: a copy of the root with its hidden future
/// redrawn.
pub trait Worlds {
    type W;
    /// A world from the root: reseeded by `seed`, candidate `first` taken,
    /// single-candidate frames walked through.
    ///
    /// # Errors
    ///
    /// The engine refused or failed (the world is dropped).
    fn start(&mut self, seed: u32, first: usize) -> Result<Self::W, String>;
    /// Take candidate `i`, then walk single-candidate frames through.
    ///
    /// # Errors
    ///
    /// As [`Self::start`].
    fn step(&mut self, w: &mut Self::W, i: usize) -> Result<(), String>;
    /// The world's current frame.
    fn frame<'a>(&self, w: &'a Self::W) -> &'a Frame;
    /// 전치율 계측을 지원하는 월드에서만 키를 제공한다.
    fn tkey(&self, _w: &Self::W, _seed: u32) -> Option<WorldKey> {
        None
    }
    /// Frames the world has received, each auto-walked step counted.
    fn steps(&self, w: &Self::W) -> usize;
    /// The engine's reduction of the candidates of world `w`'s frame (the
    /// root's with `None`), read only under [`Cfg::opt`]. `None`: none.
    fn reduce(&self, _w: Option<&Self::W>) -> Option<Reduce> {
        None
    }
}

/// The model over a batch of frames: per frame, the policy over its
/// candidates and the value.
pub trait Eval {
    /// # Errors
    ///
    /// The model failed (the search gives up).
    fn eval(&self, frames: &[&Frame]) -> Result<Vec<(Vec<f64>, f64)>, String>;
}

impl Eval for crate::model::Model {
    fn eval(&self, frames: &[&Frame]) -> Result<Vec<(Vec<f64>, f64)>, String> {
        Ok(self
            .eval_many(frames)?
            .into_iter()
            .map(|o| (o.probs(), f64::from(o.value)))
            .collect())
    }
}

/// What a search found.
#[derive(Clone, Debug, Default)]
pub struct Out {
    /// The candidate to take.
    pub best: usize,
    /// The model's own.
    pub greedy: usize,
    /// The root candidates searched (their lowest indices).
    pub cands: Vec<usize>,
    /// Per root candidate: Q and backed-up visits (visited ones).
    pub q: Vec<(usize, f64, u32)>,
    pub sims: usize,
    pub evals: usize,
    pub leaf_evals: usize,
    pub dup_later: usize,
    pub dup_same_wave_xparent: usize,
    pub collide_same_edge: usize,
    pub dup_info_extra: usize,
    pub dup_frame_eq: usize,
    pub dup_frame_ne: usize,

    /// Finished runs reached.
    pub term: usize,
    /// Frames outside a fight (or past the step cap) valued.
    pub post: usize,
    pub errors: usize,
    pub nodes: usize,
    pub chance: usize,
    pub depth: usize,
    pub max_depth: usize,
    /// Whether the pick's key differs from the greedy move's.
    pub changed: bool,
    /// Wall milliseconds: the whole search, inside [`Worlds`] (copying the
    /// root, reseeding, stepping the engine, encoding frames), inside
    /// [`Eval`]; the rest is the tree (keys, signatures, selection).
    pub ms: f64,
    pub ms_worlds: f64,
    pub ms_eval: f64,
    /// Leaf batches evaluated.
    pub batches: usize,
    /// [`Cfg::opt`]: S-7 took a potion-free win at the root.
    pub kill: bool,
    /// [`Cfg::opt`], at the root: actions merged beyond the frame keys'
    /// own merge (S-2 potion slots, E-1 targets; net of split copies), and
    /// candidates masked (P-6).
    pub merged: usize,
    pub masked: usize,
}

struct Live<W> {
    w: W,
    seed: u32,
    key0: Key,
    /// (node, action) from the root down.
    path: Vec<(usize, Key)>,
    acc: f64,
    floor: i32,
    act: i32,
    b3: bool,
    /// The node this frame stands on, and its actions (a leaf).
    node: Option<(usize, Vec<Option<Key>>)>,
}

// 같은 부모 간선의 서로 다른 확률 자식은 별개의 노드다.
struct Arrival {
    wave: usize,
    node: usize,
    edge: (usize, Key),
    frame: (u64, u64),
}

#[derive(Default)]
struct LeafHistory {
    worlds: HashMap<WorldKey, Vec<Arrival>>,
    infos: HashSet<(u64, u64)>,
}

impl LeafHistory {
    fn record(&mut self, out: &mut Out, key: WorldKey, leaf: Arrival) {
        let seen = self.worlds.entry(key).or_default();
        let new_info = self.infos.insert(key.info);
        if let Some(first) = seen.first() {
            if first.frame == leaf.frame {
                out.dup_frame_eq += 1;
            } else {
                out.dup_frame_ne += 1;
            }
            if seen.iter().any(|a| a.wave < leaf.wave && a.node != leaf.node) {
                out.dup_later += 1;
            }
            if seen.iter().any(|a| a.wave == leaf.wave && a.edge != leaf.edge) {
                out.dup_same_wave_xparent += 1;
            }
        } else if !new_info {
            out.dup_info_extra += 1;
        }
        seen.push(leaf);
    }
}

struct Search<'a, WS: Worlds, E: Eval> {
    worlds: &'a mut WS,
    eval: &'a E,
    cfg: &'a Cfg,
    ctx: FightCtx,
    nodes: Vec<Node>,
    /// Per root key: the return of each world seed.
    ret: BTreeMap<Key, Vec<(u32, f64)>>,
    out: Out,
    history: LeafHistory,
    root_floor: i32,
    root_act: i32,
}

/// Search the root whose frame is `root` and whose policy is `p`
/// (`tree_search.TreeRunner.search`), its worlds from `worlds`.
///
/// # Errors
///
/// The model failed during the search.
pub fn search<WS: Worlds, E: Eval>(
    worlds: &mut WS,
    eval: &E,
    root: &Frame,
    p: &[f64],
    dec_seed: u32,
    ctx: FightCtx,
    cfg: &Cfg,
) -> Result<Out, String> {
    search_with_trace(worlds, eval, root, p, dec_seed, ctx, cfg, None)
}

/// 감사 실행에서만 대표 후보별 (월드 시드, 수익)을 돌려준다.
pub type RootReturns = Vec<(usize, Vec<(u32, f64)>)>;

pub fn search_with_trace<WS: Worlds, E: Eval>(
    worlds: &mut WS,
    eval: &E,
    root: &Frame,
    p: &[f64],
    dec_seed: u32,
    ctx: FightCtx,
    cfg: &Cfg,
    trace: Option<&mut RootReturns>,
) -> Result<Out, String> {
    let mut trace = trace;
    if let Some(t) = trace.as_deref_mut() { t.clear(); }
    let t_all = std::time::Instant::now();
    let keys = frame_keys(root);
    let red = if cfg.opt { worlds.reduce(None) } else { None };
    let eff = effective_keys(&keys, red.as_ref());
    let first = first_index_eff(&eff);
    let prior = prior_eff(p, &eff, cfg.opt);
    let greedy = argmax(p);
    // The model's move as an action; a masked one stands down for the
    // likeliest action left.
    let model_key = eff[greedy].clone();
    let gk = model_key.clone().unwrap_or_else(|| {
        let mut best: Option<&(Key, usize)> = None;
        for x in &first {
            if best.is_none_or(|b| prior[&x.0] > prior[&b.0]) {
                best = Some(x);
            }
        }
        best.expect("an action is left").0.clone()
    });
    // Prior descending; ties in first-seen order (Python's stable sort over
    // the dict's insertion order).
    let mut order: Vec<Key> = first.iter().map(|(k, _)| k.clone()).collect();
    order.sort_by(|a, b| prior[b].total_cmp(&prior[a]));
    let mut cands: Vec<Key> = order
        .iter()
        .take(cfg.k)
        .filter(|k| prior[*k] >= cfg.pmin)
        .cloned()
        .collect();
    if !cands.contains(&gk) {
        cands.truncate(cfg.k.saturating_sub(1));
        cands.insert(0, gk.clone());
    }
    let idx = |k: &Key| first.iter().find(|(x, _)| x == k).map_or(0, |(_, i)| *i);
    let mut out = Out {
        best: if model_key.is_some() { greedy } else { idx(&gk) },
        greedy,
        cands: cands.iter().map(idx).collect(),
        changed: model_key.is_none(),
        ..Out::default()
    };
    if cfg.opt {
        out.masked = eff.iter().filter(|k| k.is_none()).count();
        // The actions the frame keys alone leave among the unmasked moves,
        // less the ones left now (a split copy counts back).
        let unmasked: Vec<Key> = keys
            .iter()
            .zip(&eff)
            .filter(|(_, e)| e.is_some())
            .map(|(k, _)| k.clone())
            .collect();
        out.merged = first_index(&unmasked).len().saturating_sub(first.len());
        // S-7: a potion-free win now is taken, the likeliest of them.
        let mut win: Option<(f64, usize)> = None;
        for &i in red.as_ref().map_or(&[][..], |r| &r.win[..]) {
            let Some(k) = eff.get(i).cloned().flatten() else {
                continue;
            };
            let pr = prior[&k];
            if win.is_none_or(|(b, _)| pr > b) {
                win = Some((pr, i));
            }
        }
        if let Some((_, i)) = win {
            let k = eff[i].clone().expect("kept");
            out.best = if model_key.as_ref() == Some(&k) { greedy } else { idx(&k) };
            out.changed = model_key.as_ref() != Some(&k);
            out.cands = vec![idx(&k)];
            out.kill = true;
            out.ms = t_all.elapsed().as_secs_f64() * 1000.0;
            return Ok(out);
        }
    }
    if cands.len() <= 1 || cfg.sims == 0 {
        return Ok(out);
    }
    let root_node = Node {
        prior: prior.clone(),
        expanded: true,
        ..Node::default()
    };
    let mut s = Search {
        worlds,
        eval,
        cfg,
        ctx,
        nodes: vec![root_node],
        ret: cands.iter().map(|k| (k.clone(), Vec::new())).collect(),
        out: Out::default(),
        history: LeafHistory::default(),
        root_floor: root.header[hdr::FLOOR],
        root_act: root.header[hdr::ACT],
    };
    let mut alive = cands.clone();
    let phases = (cands.len() as f64).log2().ceil().max(1.0) as usize;
    let mut used = 0u32;
    for ph in 0..phases {
        let per = ((cfg.sims / phases) / alive.len()).max(1) as u32;
        let seeds: Vec<u32> = (0..per).map(|j| dec_seed.wrapping_add(used + j)).collect();
        used += per;
        let sims: Vec<(u32, Key)> = seeds
            .iter()
            .flat_map(|&sd| alive.iter().map(move |k| (sd, k.clone())))
            .collect();
        s.simulate(sims, &first)?;
        if alive.len() <= 2 || ph == phases - 1 {
            continue;
        }
        let rest: Vec<Key> = alive.iter().filter(|k| **k != gk).cloned().collect();
        let sc: Vec<f64> = rest
            .iter()
            .map(|k| {
                let r = &s.ret[k];
                if r.is_empty() {
                    -9.0
                } else {
                    r.iter().map(|x| x.1).sum::<f64>() / r.len() as f64
                }
            })
            .collect();
        let mut ord: Vec<usize> = (0..rest.len()).collect();
        ord.sort_by(|&a, &b| sc[b].total_cmp(&sc[a]));
        let keep = (alive.len().div_ceil(2)).saturating_sub(1).max(1);
        alive = std::iter::once(gk.clone())
            .chain(ord.iter().take(keep).map(|&i| rest[i].clone()))
            .collect();
    }
    // The pick: log prior + Q/λ among candidates with enough visits; ties
    // to the greedy move, then to the earlier candidate.
    let rn = &s.nodes[0];
    let mut best: Option<(f64, bool, Key)> = None;
    for k in &cands {
        if rn.nq.get(k).copied().unwrap_or(0) < cfg.min_visits {
            continue;
        }
        let v = prior[k].max(1e-6).ln() + rn.q(k).unwrap_or(0.0) / cfg.lam;
        let is_g = *k == gk;
        if best
            .as_ref()
            .is_none_or(|(bv, bg, _)| (v, is_g) > (*bv, *bg))
        {
            best = Some((v, is_g, k.clone()));
        }
    }
    let bk = best.map_or(gk.clone(), |b| b.2);
    let mut o = std::mem::take(&mut s.out);
    o.best = idx(&bk);
    o.greedy = greedy;
    o.cands = out.cands.split_off(0);
    o.changed = model_key.as_ref() != Some(&bk);
    o.merged = out.merged;
    o.masked = out.masked;
    o.nodes = s.nodes.len() - 1;
    o.q = cands
        .iter()
        .filter_map(|k| rn.q(k).map(|q| (idx(k), q, rn.nq[k])))
        .collect();
    o.ms = t_all.elapsed().as_secs_f64() * 1000.0;
    if let Some(trace) = trace {
        trace.extend(s.ret.into_iter().map(|(k, returns)| (idx(&k), returns)));
    }
    Ok(o)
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

/// The completed Q values (`_completed`): log prior, completed Q and visits
/// of each of `legal` at `node`.
#[must_use]
pub fn completed(node: &Node, legal: &[Key]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let lp: Vec<f64> = legal
        .iter()
        .map(|k| node.prior.get(k).copied().unwrap_or(1e-6).max(1e-6).ln())
        .collect();
    let nk: Vec<f64> = legal.iter().map(|k| node.n_of(k)).collect();
    let qk: Vec<Option<f64>> = legal.iter().map(|k| node.q(k)).collect();
    let sum_n: f64 = legal
        .iter()
        .map(|k| f64::from(node.nq.get(k).copied().unwrap_or(0)))
        .sum();
    let vis: Vec<usize> = (0..legal.len()).filter(|&i| qk[i].is_some()).collect();
    let vmix = if vis.is_empty() {
        node.v0
    } else {
        let pr: Vec<f64> = vis.iter().map(|&i| lp[i].exp()).collect();
        let z = pr.iter().sum::<f64>().max(1e-12);
        let pq: f64 = vis
            .iter()
            .zip(&pr)
            .map(|(&i, p)| p / z * qk[i].unwrap_or(0.0))
            .sum();
        (node.v0 + sum_n * pq) / (sum_n + 1.0)
    };
    let cq = qk.iter().map(|q| q.unwrap_or(vmix)).collect();
    (lp, cq, nk)
}

/// σ of the completed Q (`_sigma`, min–max).
#[must_use]
pub fn sigma(cq: &[f64], nk: &[f64], cfg: &Cfg) -> Vec<f64> {
    let lo = cq.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = cq.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mx = nk.iter().copied().fold(0.0, f64::max);
    let s = (cfg.c_visit + mx) * cfg.c_scale;
    cq.iter()
        .map(|q| s * (q - lo) / (hi - lo).max(1e-8))
        .collect()
}

/// The action to take below the root (`_select`).
#[must_use]
pub fn select(node: &Node, legal: &[Key], cfg: &Cfg) -> usize {
    let (lp, cq, nk) = completed(node, legal);
    let sg = sigma(&cq, &nk, cfg);
    let z: Vec<f64> = lp.iter().zip(&sg).map(|(a, b)| a + b).collect();
    let m = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = z.iter().map(|x| (x - m).exp()).collect();
    let se: f64 = e.iter().sum();
    let sn: f64 = nk.iter().sum();
    let mut best = 0;
    let mut bv = f64::NEG_INFINITY;
    for i in 0..legal.len() {
        let v = e[i] / se - nk[i] / (1.0 + sn);
        if v > bv {
            bv = v;
            best = i;
        }
    }
    best
}

impl<WS: Worlds, E: Eval> Search<'_, WS, E> {
    /// One round of simulations (`RunTreeRunner._simulate`).
    #[allow(clippy::needless_range_loop)] // `j` also names the world in the leaf lists
    fn simulate(&mut self, sims: Vec<(u32, Key)>, first: &[(Key, usize)]) -> Result<(), String> {
        let mut queue: VecDeque<(u32, Key)> = sims.into();
        let mut busy: Vec<Live<WS::W>> = Vec::new();
        loop {
            // Fill the free slots, in the order they are taken.
            while busy.len() < self.cfg.width {
                let Some((seed, k0)) = queue.pop_front() else {
                    break;
                };
                *self.nodes[0].n.entry(k0.clone()).or_insert(0) += 1;
                let fi = first.iter().find(|(k, _)| *k == k0).map_or(0, |(_, i)| *i);
                let tw = std::time::Instant::now();
                let started = self.worlds.start(seed, fi);
                self.out.ms_worlds += tw.elapsed().as_secs_f64() * 1000.0;
                match started {
                    Ok(w) => busy.push(Live {
                        w,
                        seed,
                        key0: k0.clone(),
                        path: vec![(0, k0)],
                        acc: 0.0,
                        floor: self.root_floor,
                        act: self.root_act,
                        b3: false,
                        node: None,
                    }),
                    Err(_) => {
                        self.abort(&[(0, k0)]);
                    }
                }
            }
            if busy.is_empty() {
                break;
            }
            // Each busy world's frame: back up, stop to be valued, or walk on.
            let mut leaves: Vec<usize> = Vec::new();
            let mut claimed: std::collections::HashSet<usize> = std::collections::HashSet::new();
            let mut posts: Vec<usize> = Vec::new();
            let mut done: Vec<(usize, f64)> = Vec::new();
            let mut dead: Vec<usize> = Vec::new();
            for j in 0..busy.len() {
                let (h, steps) = {
                    let f = self.worlds.frame(&busy[j].w);
                    (f.header, self.worlds.steps(&busy[j].w))
                };
                self.path_reward(&mut busy[j], &h);
                if h[hdr::DONE] != 0 || h[hdr::STUCK] != 0 || h[hdr::NUM_ACTIONS] == 0 {
                    done.push((j, busy[j].acc));
                    self.out.term += 1;
                    continue;
                }
                if h[hdr::IN_COMBAT] == 0 || steps > self.cfg.max_steps {
                    posts.push(j);
                    continue;
                }
                let f = self.worlds.frame(&busy[j].w);
                let keys = frame_keys(f);
                let sig = signature(f, &keys);
                let red = if self.cfg.opt {
                    self.worlds.reduce(Some(&busy[j].w))
                } else {
                    None
                };
                let keys = effective_keys(&keys, red.as_ref());
                let (parent, k) = busy[j].path.last().cloned().expect("root edge");
                let next = self.nodes.len();
                let kids = self.nodes[parent].out.entry(k).or_default();
                let node = *kids.entry(sig).or_insert(next);
                if node == next {
                    if kids.len() > 1 {
                        self.out.chance += 1;
                    }
                    self.nodes.push(Node::default());
                }
                if !self.nodes[node].expanded || busy[j].path.len() >= self.cfg.max_depth {
                    if self.cfg.defer_pending
                        && !self.nodes[node].expanded
                        && busy[j].path.len() < self.cfg.max_depth
                        && !claimed.insert(node)
                    {
                        continue;
                    }
                    busy[j].node = Some((node, keys));
                    leaves.push(j);
                    continue;
                }
                let fk = first_index_eff(&keys);
                let legal: Vec<Key> = fk.iter().map(|(k, _)| k.clone()).collect();
                let a = select(&self.nodes[node], &legal, self.cfg);
                let (ka, ia) = fk[a].clone();
                *self.nodes[node].n.entry(ka.clone()).or_insert(0) += 1;
                busy[j].path.push((node, ka));
                let tw = std::time::Instant::now();
                let stepped = self.worlds.step(&mut busy[j].w, ia);
                self.out.ms_worlds += tw.elapsed().as_secs_f64() * 1000.0;
                if stepped.is_err() {
                    dead.push(j);
                }
            }
            // The leaves and the stopped frames, as one batch.
            let js: Vec<usize> = leaves.iter().chain(&posts).copied().collect();
            if !js.is_empty() {
                let frames: Vec<&Frame> =
                    js.iter().map(|&j| self.worlds.frame(&busy[j].w)).collect();
                let te = std::time::Instant::now();
                let got = self.eval.eval(&frames)?;
                self.out.ms_eval += te.elapsed().as_secs_f64() * 1000.0;
                self.out.batches += 1;
                self.out.evals += js.len();
                self.out.leaf_evals += leaves.len();
                let mut pending = HashSet::new();
                for &j in &leaves {
                    let sim = &busy[j];
                    let node = sim.node.as_ref().expect("evaluated leaf").0;
                    // 트리 노드는 한 부모 간선에만 속한다. 월드 시드와 무관한 F2.
                    if !self.nodes[node].expanded && !pending.insert(node) {
                        self.out.collide_same_edge += 1;
                    }
                    if let Some(key) = self.worlds.tkey(&sim.w, sim.seed) {
                        let leaf = Arrival {
                            wave: self.out.batches,
                            node,
                            edge: sim.path.last().expect("root edge").clone(),
                            frame: crate::model::frame_key(self.worlds.frame(&sim.w)),
                        };
                        self.history.record(&mut self.out, key, leaf);
                    }
                }
                for (i, &j) in js.iter().enumerate() {
                    let (p, v) = &got[i];
                    if i < leaves.len() {
                        if let Some((node, keys)) = &busy[j].node {
                            let nd = &mut self.nodes[*node];
                            if !nd.expanded {
                                nd.prior = prior_eff(p, keys, self.cfg.opt);
                                nd.v0 = busy[j].acc + v;
                                nd.expanded = true;
                            }
                        }
                    } else {
                        self.out.post += 1;
                    }
                    done.push((j, busy[j].acc + v));
                }
            }
            for &j in &dead {
                let path = busy[j].path.clone();
                self.abort(&path);
            }
            for &(j, v) in &done {
                let (path, key0, seed) = (busy[j].path.clone(), busy[j].key0.clone(), busy[j].seed);
                self.backup(&path, &key0, seed, v);
            }
            // Drop the finished worlds, keeping the others' order.
            let mut gone: Vec<usize> = done.iter().map(|x| x.0).chain(dead).collect();
            gone.sort_unstable();
            for j in gone.into_iter().rev() {
                busy.remove(j);
            }
        }
        Ok(())
    }

    /// The run rewards between the world's last frame and `h`
    /// (`_path_reward`).
    fn path_reward(&self, w: &mut Live<WS::W>, h: &[i32]) {
        let mut p = PathAcc {
            acc: w.acc,
            floor: w.floor,
            act: w.act,
            b3: w.b3,
        };
        p.add(&self.cfg.rewards, &self.ctx, h);
        (w.acc, w.floor, w.act, w.b3) = (p.acc, p.floor, p.act, p.b3);
    }

    fn backup(&mut self, path: &[(usize, Key)], key0: &Key, seed: u32, v: f64) {
        for (node, k) in path {
            let nd = &mut self.nodes[*node];
            *nd.nq.entry(k.clone()).or_insert(0) += 1;
            *nd.w.entry(k.clone()).or_insert(0.0) += v;
        }
        if let Some(r) = self.ret.get_mut(key0) {
            match r.iter_mut().find(|x| x.0 == seed) {
                Some(x) => x.1 = v,
                None => r.push((seed, v)),
            }
        }
        self.out.sims += 1;
        self.out.depth += path.len();
        self.out.max_depth = self.out.max_depth.max(path.len());
    }

    /// A world the engine failed in: its visits taken back.
    fn abort(&mut self, path: &[(usize, Key)]) {
        for (node, k) in path {
            if let Some(n) = self.nodes[*node].n.get_mut(k) {
                *n = n.saturating_sub(1);
            }
        }
        self.out.errors += 1;
    }
}

#[cfg(test)]
mod gate0a_tests {
    use super::*;

    fn key(seed: u32) -> WorldKey {
        WorldKey {
            seed,
            info: (3, 4),
            rng: [0; sts2_mcts::values::RNG_FINGERPRINT_LEN],
        }
    }

    #[test]
    fn distinguishes_wave_edge_frame_and_rng() {
        let mut history = LeafHistory::default();
        let mut out = Out::default();
        let mut record = |k, wave, node, action, frame| {
            history.record(&mut out, k, Arrival {
                wave,
                node,
                edge: (0, Key(action, 0, Desc::None, Desc::None, 0)),
                frame: (frame, 0),
            });
        };
        record(key(1), 1, 1, 0, 10);
        record(key(1), 2, 1, 0, 10); // 같은 노드 재방문
        record(key(1), 2, 2, 0, 11); // 같은 간선의 다른 확률 자식
        record(key(1), 2, 3, 1, 10); // 이전 바퀴와 현재 바퀴 모두에 선행 잎이 있음
        let mut advanced = key(1);
        advanced.rng[0] += 1;
        record(advanced, 3, 1, 0, 10);
        assert_eq!((out.dup_later, out.dup_same_wave_xparent), (2, 1));
        assert_eq!((out.dup_frame_eq, out.dup_frame_ne, out.dup_info_extra), (2, 1, 1));
    }

    fn frame() -> Frame {
        let mut f = Frame::default();
        f.header[hdr::IN_COMBAT] = 1;
        f.header[hdr::NUM_ACTIONS] = 2;
        for i in 0..2 {
            f.ci.extend_from_slice(&[2, -1, -1, i, 0]);
            f.cf.extend_from_slice(&[0.0; fool_alphadefect_adapter::obs::CAND_FEATS]);
        }
        f
    }

    struct Toy(bool);

    impl Worlds for Toy {
        type W = Frame;

        fn start(&mut self, _: u32, _: usize) -> Result<Frame, String> {
            Ok(frame())
        }

        fn step(&mut self, w: &mut Frame, _: usize) -> Result<(), String> {
            w.header[hdr::IN_COMBAT] = 0;
            Ok(())
        }

        fn frame<'a>(&self, w: &'a Frame) -> &'a Frame { w }
        fn steps(&self, _: &Frame) -> usize { 1 }
        fn tkey(&self, _: &Frame, seed: u32) -> Option<WorldKey> {
            self.0.then(|| key(seed))
        }
    }

    #[derive(Default)]
    struct Model(std::cell::RefCell<Vec<Vec<(u64, u64)>>>);

    impl Eval for Model {
        fn eval(&self, frames: &[&Frame]) -> Result<Vec<(Vec<f64>, f64)>, String> {
            self.0.borrow_mut().push(frames.iter().map(|f| crate::model::frame_key(f)).collect());
            Ok(frames.iter().map(|f| (vec![0.5; 2], f64::from(f.header[hdr::IN_COMBAT]))).collect())
        }
    }

    #[test]
    fn observes_evaluated_leaves_without_changing_search() {
        let run = |keyed| {
            let mut trace = Vec::new();
            let model = Model::default();
            let cfg = Cfg { width: 4, sims: 8, ..Cfg::default() };
            let out = search_with_trace(&mut Toy(keyed), &model, &frame(), &[0.6, 0.4],
                7, FightCtx::default(), &cfg, Some(&mut trace)).unwrap();
            (out, trace, model.0.into_inner())
        };
        let (baseline, trace, batches) = run(false);
        let (out, observed_trace, observed_batches) = run(true);
        assert_eq!(observed_trace, trace);
        assert_eq!(observed_batches, batches);
        assert_eq!((out.best, &out.q, out.nodes, out.depth), (baseline.best, &baseline.q, baseline.nodes, baseline.depth));
        assert_eq!((out.leaf_evals, out.post, out.evals), (4, 4, 8));
        assert_eq!((out.collide_same_edge, out.dup_same_wave_xparent, out.dup_later), (2, 2, 0));
        assert_eq!((out.dup_info_extra, out.dup_frame_eq, out.dup_frame_ne), (1, 2, 0));
    }
}
