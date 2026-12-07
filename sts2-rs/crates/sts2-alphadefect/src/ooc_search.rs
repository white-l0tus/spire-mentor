//! Out-of-combat (OOC) scenario lookahead: at an uncertain decision outside a
//! fight (rest site, card reward, boss relic, shop, map, event) the model's
//! top candidates are each rolled forward in the same redrawn worlds by the
//! model's greedy policy, `floors` floors past the root, and the pick is
//! `log prior + Q / lam`, Q the mean of the path rewards plus the value head
//! where the rollout stopped.
//!
//! `run_eval --ooc-search` runs it; the live advisor can call the same
//! [`search`] (with [`Reseed::Public`] only: the other reseed keeps hidden
//! information a live run does not have).
//!
//! Ported from Diuven's `ooc_search_pick`
//! (`research_notes/ooc_search_run_eval.patch`) with the bugs of the audit
//! (`research_notes/fable_ooc_search_audit_20261208.md` §2) fixed;
//! [`Cfg::compat`] restores B1–B3 and B6 for the reproduction arm:
//!
//! - **B1** the horizon and the floor rewards are counted from the root
//!   frame's floor. The original counted from `RunState::total_floor`, which
//!   is the header's floor less the act number: the horizon was 2, 1 and 0
//!   floors in acts 1 to 3.
//! - **B2** Act 3's first boss is recognized when its fight starts and paid
//!   when it is won. The original read the fight anew at every step and paid
//!   on entry.
//! - **B3** a world the engine fails in is left out of every candidate's
//!   mean (the same world index for all, so candidates stay paired); no
//!   world left gives up the search. The original scored it without the
//!   value.
//! - **B4** rollouts cut at [`Cfg::max_steps`] are counted
//!   ([`Stats::truncated`], [`CandQ::truncated`]).
//! - **B5** a search given up is an [`Abort`], counted by the caller.
//! - **B6** frames with one candidate are walked through without the model.
//!
//! Still as the original (B7, B8): the rollout policy is the plain argmax,
//! and the `cvar` tail is `(n + 2) / 3` worlds.
//!
//! **Hidden information.** [`Reseed::Public`] redraws everything the player
//! cannot see, with two exceptions. With an event open the redraw waits for
//! the event's end, so the event's own outcomes stay true
//! ([`Cfg::no_event`] leaves those roots out). An open Crystal Sphere board
//! lives in the [`Host`], which no reseed reaches, so such a root is not
//! searched under [`Reseed::Public`].
//!
//! The root run and host are only read. Each world owns a copy of both, the
//! encoder's latches included.

use std::collections::BTreeMap;
use std::panic::AssertUnwindSafe;

use fool_alphadefect_adapter::host::HostFrame;
use fool_alphadefect_adapter::obs::Frame;
use fool_alphadefect_adapter::Host;
use serde_json::{json, Value};
use sts2_core::run_manager::{Phase, RunManager};

use crate::ad_search::{hdr, FightCtx, PathAcc, Rewards};
use crate::model::{Model, Output};

/// How a world's hidden future is redrawn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reseed {
    /// [`crate::ad_world::reseed`] (C# `RunSession.Reseed`): the next fights,
    /// `?` rooms and event outcomes stay the run's true ones.
    Legacy,
    /// [`crate::ad_world::reseed_ooc`]: from public information only.
    #[default]
    Public,
}

impl Reseed {
    /// Redraw `rm`'s hidden future from `seed`.
    pub fn apply(self, rm: &mut RunManager, seed: u32) {
        match self {
            Self::Legacy => crate::ad_world::reseed(rm, seed),
            Self::Public => crate::ad_world::reseed_ooc(rm, seed),
        }
    }

    /// `legacy` or `public`.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "legacy" => Some(Self::Legacy),
            "public" => Some(Self::Public),
            _ => None,
        }
    }

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::Public => "public",
        }
    }
}

/// The search's settings.
#[derive(Clone, Debug)]
pub struct Cfg {
    /// Search only when the model's move has less probability than this.
    pub tau: f64,
    /// Candidates: the top `k` (at least 2) by prior, those under `pmin`
    /// left out; the model's move always in.
    pub k: usize,
    pub pmin: f64,
    /// Worlds per candidate (world `i` is reseeded with `seed + i`).
    pub worlds: usize,
    /// Floors past the root before a rollout is valued (at the first
    /// decision outside a fight from there on).
    pub floors: i32,
    /// The pick maximizes `log prior + Q / lam`.
    pub lam: f64,
    /// Weight of the worst third of the worlds in Q (0: the mean).
    pub cvar: f64,
    /// A move other than the model's is taken only when its paired
    /// difference to it over the worlds is at least `min_z` standard errors
    /// (0: off; with one world no difference is significant).
    pub min_z: f64,
    /// Value the position right after the candidate, in one world.
    pub one_step: bool,
    /// Engine steps per rollout before it is valued where it stands.
    pub max_steps: usize,
    pub reseed: Reseed,
    /// The original's B1–B3 and B6 behaviour (module docs).
    pub compat: bool,
    /// Do not search while an event is open (module docs), Crystal Sphere
    /// boards included.
    pub no_event: bool,
    pub rewards: Rewards,
}

impl Default for Cfg {
    fn default() -> Self {
        Self {
            tau: 0.82,
            k: 3,
            pmin: 0.08,
            worlds: 4,
            floors: 3,
            lam: 0.06,
            cvar: 0.0,
            min_z: 0.0,
            one_step: false,
            max_steps: 160,
            reseed: Reseed::Public,
            compat: false,
            no_event: false,
            rewards: Rewards::default(),
        }
    }
}

/// The model over a batch of frames.
pub trait Evaluator {
    /// # Errors
    ///
    /// The model failed (the search gives up).
    fn eval_many(&self, frames: &[&Frame]) -> Result<Vec<Output>, String>;
}

impl Evaluator for Model {
    fn eval_many(&self, frames: &[&Frame]) -> Result<Vec<Output>, String> {
        Model::eval_many(self, frames)
    }
}

/// One candidate's rollouts.
#[derive(Clone, Debug, PartialEq)]
pub struct CandQ {
    /// The candidate's index in the root frame.
    pub idx: usize,
    pub prior: f64,
    pub q_mean: f64,
    /// Q as scored: `q_mean`, mixed with the tail mean under `cvar`.
    pub q_eff: f64,
    /// Standard error of `q_mean` (0 with one world).
    pub se: f64,
    /// (world index, return).
    pub returns: Vec<(usize, f64)>,
    /// The fewest floors past the root at which the value head was read;
    /// `None` when every scored rollout ended the run first.
    pub floors: Option<i32>,
    /// Scored rollouts that were cut at [`Cfg::max_steps`].
    pub truncated: usize,
}

/// What a search cost and lost.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Worlds started (candidates × worlds).
    pub worlds: usize,
    /// Engine steps over all of them.
    pub steps: usize,
    /// Frames given to the model.
    pub evals: usize,
    /// Worlds the engine failed in.
    pub errors: usize,
    /// Rollouts cut at [`Cfg::max_steps`].
    pub truncated: usize,
}

/// A finished search.
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    /// The candidate to take.
    pub pick: usize,
    /// The model's own.
    pub greedy: usize,
    /// The candidates with a scored world, by prior.
    pub cands: Vec<CandQ>,
    pub stats: Stats,
}

impl Outcome {
    #[must_use]
    pub fn changed(&self) -> bool {
        self.pick != self.greedy
    }

    /// Q of the pick less Q of the model's move.
    #[must_use]
    pub fn dq(&self) -> f64 {
        let q = |i: usize| self.cands.iter().find(|c| c.idx == i).map(|c| c.q_eff);
        match (q(self.pick), q(self.greedy)) {
            (Some(a), Some(b)) => a - b,
            _ => 0.0,
        }
    }
}

/// A search given up: the model's move stands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Abort {
    pub why: String,
    pub stats: Stats,
}

/// The root candidates: see [`Cfg::k`].
#[must_use]
pub fn candidates(probs: &[f64], greedy: usize, cfg: &Cfg) -> Vec<usize> {
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
    let mut cands: Vec<usize> = order
        .into_iter()
        .take(cfg.k.max(2))
        .filter(|&i| i == greedy || probs[i] >= cfg.pmin)
        .collect();
    if !cands.contains(&greedy) {
        cands.insert(0, greedy);
    }
    cands
}

/// Whether the decision `root` (just observed by `host`, with the model's
/// policy `probs` and move `greedy`) is searched.
#[must_use]
pub fn gated(
    host: &Host,
    rm: &RunManager,
    root: &HostFrame,
    probs: &[f64],
    greedy: usize,
    cfg: &Cfg,
) -> bool {
    let n = root.choices.len();
    if n <= 1 || probs.len() != n || greedy >= n || root.frame.header[hdr::IN_COMBAT] != 0 {
        return false;
    }
    if probs[greedy] >= cfg.tau
        || !matches!(
            rm.phase(),
            Phase::RestSite
                | Phase::CardReward
                | Phase::BossRelic
                | Phase::Shop
                | Phase::MapChoice
                | Phase::Event
        )
    {
        return false;
    }
    if host.in_crystal_sphere() && (cfg.no_event || cfg.reseed == Reseed::Public) {
        return false;
    }
    if cfg.no_event && rm.run_state.current_event.is_some() {
        return false;
    }
    candidates(probs, greedy, cfg).len() > 1
}

/// The fight a rollout is in or was last in, for the path rewards (B2).
#[derive(Clone, Copy, Debug, Default)]
struct Fights {
    ctx: FightCtx,
    live: bool,
}

impl Fights {
    /// The engine's live fight, if any: whether it is Act 3's first boss.
    fn of(rm: &RunManager) -> Option<bool> {
        let rs = &rm.run_state;
        rm.combat
            .as_ref()
            .filter(|c| !c.is_over)
            .map(|c| c.is_boss && rs.act_index == 3 && !rs.at_second_boss_point())
    }

    /// Add to `acc` the rewards up to the frame whose header is `h`, `live`
    /// being [`Self::of`] the run there.
    fn account(&mut self, acc: &mut PathAcc, rw: &Rewards, h: &[i32], live: Option<bool>) {
        let floor = h[hdr::FLOOR];
        let mut ctx = self.ctx;
        // Not before the fight is over (some of its screens are not encoded
        // as combat).
        if live.is_some() && floor <= ctx.floor0 {
            ctx.boss3_first = false;
        }
        acc.add(rw, &ctx, h);
        if let Some(boss3_first) = live {
            if !self.live || floor != self.ctx.floor0 {
                self.ctx = FightCtx {
                    boss3_first,
                    floor0: floor,
                };
            }
        }
        self.live = live.is_some();
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum State {
    Active,
    Scored(f64),
    Failed,
}

/// One rollout.
struct World {
    cand: usize,
    index: usize,
    rm: RunManager,
    host: Host,
    /// The frame it stands on (`None` before the first step).
    frame: Option<HostFrame>,
    acc: PathAcc,
    fights: Fights,
    /// The last frame's floor.
    floor: i32,
    steps: usize,
    state: State,
    /// Scored with the value head (not at the run's end).
    valued: bool,
    truncated: bool,
}

impl World {
    /// Take candidate `i`, then (not under `compat`) every one-candidate
    /// frame after it, short of the step cap.
    fn advance(&mut self, i: usize, cfg: &Cfg) -> Result<(), String> {
        std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut i = i;
            loop {
                self.host.step(&mut self.rm, i)?;
                let f = self.host.observe(&mut self.rm, true)?;
                self.receive(f, cfg);
                let f = self.frame.as_ref().expect("received");
                if cfg.compat
                    || f.choices.len() != 1
                    || f.frame.header[hdr::DONE] != 0
                    || f.frame.header[hdr::STUCK] != 0
                    || self.steps + 1 >= cfg.max_steps
                {
                    return Ok(());
                }
                i = 0;
            }
        }))
        .unwrap_or_else(|_| Err("engine panicked".into()))
    }

    fn receive(&mut self, f: HostFrame, cfg: &Cfg) {
        let h = &f.frame.header;
        if cfg.compat {
            // The original: the fight read anew, from the last frame's floor.
            let rs = &self.rm.run_state;
            let ctx = FightCtx {
                boss3_first: self.steps > 0
                    && self.rm.combat.as_ref().is_some_and(|c| c.is_boss)
                    && rs.act_index == 3
                    && !rs.at_second_boss_point(),
                floor0: self.floor,
            };
            self.acc.add(&cfg.rewards, &ctx, h);
        } else {
            self.fights
                .account(&mut self.acc, &cfg.rewards, h, Fights::of(&self.rm));
        }
        self.floor = h[hdr::FLOOR];
        self.steps += 1;
        let stuck = h[hdr::STUCK] != 0 || (f.choices.is_empty() && h[hdr::DONE] == 0);
        self.state = if stuck && !cfg.compat {
            State::Failed
        } else if stuck || h[hdr::DONE] != 0 || f.choices.is_empty() {
            State::Scored(self.acc.acc)
        } else {
            State::Active
        };
        self.frame = Some(f);
    }

    /// The engine failed: dropped, or under `compat` scored without the
    /// value (a world that never left the root is dropped there too).
    fn fail(&mut self, cfg: &Cfg) {
        self.state = if cfg.compat && self.frame.is_some() {
            State::Scored(self.acc.acc)
        } else {
            State::Failed
        };
    }
}

/// Mean and standard error of the mean.
fn mean_se(x: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    if x.len() < 2 {
        return (mean, 0.0);
    }
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

/// The paired difference `a − b` over the worlds both have, in standard
/// errors; `None` with fewer than two.
fn paired_z(a: &[(usize, f64)], b: &[(usize, f64)]) -> Option<f64> {
    let d: Vec<f64> = a
        .iter()
        .filter_map(|&(w, x)| b.iter().find(|y| y.0 == w).map(|y| x - y.1))
        .collect();
    if d.len() < 2 {
        return None;
    }
    let (mean, se) = mean_se(&d);
    Some(if se > 1e-12 {
        mean / se
    } else if mean > 1e-12 {
        f64::INFINITY
    } else {
        0.0
    })
}

/// Search the decision `root`, which `host` has just observed on `rm`, with
/// the model's policy `probs` and move `greedy` ([`gated`] says whether to).
/// World `i` of every candidate is reseeded with `seed + i`.
///
/// # Errors
///
/// [`Abort`]: the model failed, no world could be played, or there is
/// nothing to compare.
#[allow(clippy::too_many_arguments)]
pub fn search<E: Evaluator>(
    eval: &E,
    host: &Host,
    rm: &RunManager,
    root: &HostFrame,
    probs: &[f64],
    greedy: usize,
    seed: u32,
    cfg: &Cfg,
) -> Result<Outcome, Abort> {
    let mut stats = Stats::default();
    let cands = candidates(probs, greedy, cfg);
    if cands.len() < 2 {
        return Err(Abort {
            why: "fewer than two candidates".into(),
            stats,
        });
    }
    let h = &root.frame.header;
    // B1: the original's floor lags the header's by the act number.
    let from = if cfg.compat {
        rm.run_state.total_floor
    } else {
        h[hdr::FLOOR]
    };
    let target = from + cfg.floors.max(1);
    let n_worlds = if cfg.one_step { 1 } else { cfg.worlds.max(1) };
    // World indices lost for every candidate (B3).
    let mut dropped = vec![false; n_worlds];
    let mut worlds: Vec<World> = Vec::with_capacity(cands.len() * n_worlds);
    for (cand, &first) in cands.iter().enumerate() {
        for index in 0..n_worlds {
            let mut acc = PathAcc::new(&root.frame);
            if cfg.compat {
                acc.floor = from;
                acc.act = (i32::from(rm.run_state.act_index) - 1).max(0);
                acc.b3 = rm.run_state.at_second_boss_point();
            }
            let live = Fights::of(rm);
            let mut w = World {
                cand,
                index,
                rm: rm.clone(),
                host: host.clone(),
                frame: None,
                acc,
                fights: Fights {
                    ctx: FightCtx {
                        boss3_first: live == Some(true),
                        floor0: h[hdr::FLOOR],
                    },
                    live: live.is_some(),
                },
                floor: from,
                steps: 0,
                state: State::Active,
                valued: false,
                truncated: false,
            };
            stats.worlds += 1;
            cfg.reseed
                .apply(&mut w.rm, seed.wrapping_add(index as u32));
            if w.advance(first, cfg).is_err() {
                w.fail(cfg);
                stats.errors += 1;
            } else if w.state == State::Failed {
                stats.errors += 1;
            }
            dropped[index] |= !cfg.compat && w.state == State::Failed;
            worlds.push(w);
        }
    }

    // Every rollout in step, one model batch per round.
    loop {
        let active: Vec<usize> = (0..worlds.len())
            .filter(|&i| worlds[i].state == State::Active && !dropped[worlds[i].index])
            .collect();
        if active.is_empty() {
            break;
        }
        let frames: Vec<&Frame> = active
            .iter()
            .map(|&i| &worlds[i].frame.as_ref().expect("stepped").frame)
            .collect();
        stats.evals += frames.len();
        let outs = match eval.eval_many(&frames) {
            Ok(o) if o.len() == frames.len() => o,
            Ok(_) => {
                return Err(Abort {
                    why: "the model answered another number of frames".into(),
                    stats,
                })
            }
            Err(why) => return Err(Abort { why, stats }),
        };
        for (&i, out) in active.iter().zip(&outs) {
            let w = &mut worlds[i];
            let f = w.frame.as_ref().expect("stepped");
            let h = &f.frame.header;
            let horizon = h[hdr::FLOOR] >= target && h[hdr::IN_COMBAT] == 0;
            let capped = w.steps + 1 >= cfg.max_steps;
            if cfg.one_step || horizon || capped {
                w.valued = true;
                w.truncated = capped && !horizon && !cfg.one_step;
                stats.truncated += usize::from(w.truncated);
                w.state = State::Scored(w.acc.acc + f64::from(out.value));
                continue;
            }
            let a = if f.choices.len() > 1 { out.argmax() } else { 0 };
            if w.advance(a, cfg).is_err() {
                w.fail(cfg);
                stats.errors += 1;
            } else if w.state == State::Failed {
                stats.errors += 1;
            }
            dropped[w.index] |= !cfg.compat && w.state == State::Failed;
        }
    }
    stats.steps = worlds.iter().map(|w| w.steps).sum();
    if dropped.iter().all(|&d| d) {
        return Err(Abort {
            why: "every world failed".into(),
            stats,
        });
    }

    let cvar = cfg.cvar.clamp(0.0, 1.0);
    let root_floor = root.frame.header[hdr::FLOOR];
    let mut scored: Vec<CandQ> = Vec::with_capacity(cands.len());
    for (cand, &idx) in cands.iter().enumerate() {
        let mine: Vec<(&World, f64)> = worlds
            .iter()
            .filter(|w| w.cand == cand && !dropped[w.index])
            .filter_map(|w| match w.state {
                State::Scored(s) => Some((w, s)),
                _ => None,
            })
            .collect();
        if mine.is_empty() {
            continue;
        }
        let mut values: Vec<f64> = mine.iter().map(|x| x.1).collect();
        let (q_mean, se) = mean_se(&values);
        let q_eff = if cvar > 0.0 && values.len() >= 2 {
            values.sort_by(f64::total_cmp);
            let k = values.len().div_ceil(3);
            let tail = values[..k].iter().sum::<f64>() / k as f64;
            (1.0 - cvar) * q_mean + cvar * tail
        } else {
            q_mean
        };
        scored.push(CandQ {
            idx,
            prior: probs[idx],
            q_mean,
            q_eff,
            se,
            returns: mine.iter().map(|&(w, s)| (w.index, s)).collect(),
            floors: mine
                .iter()
                .filter(|(w, _)| w.valued)
                .map(|(w, _)| w.floor - root_floor)
                .min(),
            truncated: mine.iter().filter(|(w, _)| w.truncated).count(),
        });
    }

    let own = scored
        .iter()
        .find(|c| c.idx == greedy)
        .map_or(&[][..], |c| &c.returns);
    let mut pick = greedy;
    let mut best = f64::NEG_INFINITY;
    for c in &scored {
        if c.idx != greedy
            && cfg.min_z > 0.0
            && paired_z(&c.returns, own).is_none_or(|z| z < cfg.min_z)
        {
            continue;
        }
        let score = c.prior.max(1e-6).ln() + c.q_eff / cfg.lam;
        if score > best {
            best = score;
            pick = c.idx;
        }
    }
    Ok(Outcome {
        pick,
        greedy,
        cands: scored,
        stats,
    })
}

/// A run's searches, by decision kind (`HostFrame::kind`).
#[derive(Clone, Debug, Default)]
pub struct Tally(BTreeMap<String, Count>);

#[derive(Clone, Copy, Debug, Default)]
struct Count {
    searches: usize,
    changed: usize,
    errors: usize,
    truncated: usize,
    aborts: usize,
    evals: usize,
    /// Sum of [`Outcome::dq`] over the changed decisions.
    dq: f64,
    ms: f64,
}

impl Count {
    fn add(&mut self, o: &Count) {
        self.searches += o.searches;
        self.changed += o.changed;
        self.errors += o.errors;
        self.truncated += o.truncated;
        self.aborts += o.aborts;
        self.evals += o.evals;
        self.dq += o.dq;
        self.ms += o.ms;
    }

    fn to_value(self) -> Value {
        json!({"searches": self.searches, "changed": self.changed, "errors": self.errors,
               "truncated": self.truncated, "aborts": self.aborts, "evals": self.evals,
               "dq": (self.dq * 1e4).round() / 1e4, "ms": self.ms.round()})
    }
}

impl Tally {
    /// Record one search of a `kind` decision that took `ms`.
    pub fn note(&mut self, kind: &str, got: &Result<Outcome, Abort>, ms: f64) {
        let c = self.0.entry(kind.to_string()).or_default();
        c.ms += ms;
        let stats = match got {
            Ok(o) => {
                c.searches += 1;
                if o.changed() {
                    c.changed += 1;
                    c.dq += o.dq();
                }
                o.stats
            }
            Err(a) => {
                c.aborts += 1;
                a.stats
            }
        };
        c.errors += stats.errors;
        c.truncated += stats.truncated;
        c.evals += stats.evals;
    }

    /// The totals, `by_kind`, and the settings they were made with.
    #[must_use]
    pub fn to_value(&self, cfg: &Cfg) -> Value {
        let mut all = Count::default();
        for c in self.0.values() {
            all.add(c);
        }
        let mut v = all.to_value();
        v["by_kind"] = Value::Object(
            self.0
                .iter()
                .map(|(k, c)| (k.clone(), c.to_value()))
                .collect(),
        );
        v["cfg"] = json!({
            "tau": cfg.tau, "k": cfg.k, "pmin": cfg.pmin, "worlds": cfg.worlds,
            "floors": cfg.floors, "lam": cfg.lam, "cvar": cfg.cvar, "min_z": cfg.min_z,
            "one_step": cfg.one_step, "max_steps": cfg.max_steps,
            "reseed": cfg.reseed.name(), "compat": cfg.compat, "no_event": cfg.no_event,
        });
        v
    }
}

#[cfg(test)]
mod tests;
