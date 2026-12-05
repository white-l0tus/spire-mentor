//! OOC policy-margin calibration for the Fool A10 (v0.114.0) greedy model.
//!
//! Plays fresh runs of the pool's seeds with the pure greedy policy (argmax on
//! every frame: no dominance rules, no AD search). At each out-of-combat
//! decision with two or more candidates it bins the policy margin
//! `p1 - p2` (top-1 minus top-2 softmax probability) into 9 bins
//! (`[0.0, 0.1)`, ..., `[0.7, 0.8)`, `[0.8, 1.0]`). While a bin is below
//! `--target-per-bin` (and the seed has fewer than 2 samples in that bin), it
//! forks the run and plays `--rollouts` CRN-paired rollouts: rollout `k`
//! reseeds the fork's RNG streams with `rollout_seed(k)` (as `fool_cf_eval`)
//! BEFORE the branch action, steps top-1 or top-2, and plays to the end with
//! the pure greedy policy. One JSONL line per sampled decision; the base run
//! continues with top-1.
//!
//! Stops (exit 0) when every bin is full, when `--time-limit-s` has elapsed
//! (checked at every sampled-candidate decision and between rollouts; a
//! decision interrupted mid-sample is dropped, not written), or when the
//! shard's seeds run out.
//!
//! `CardSelect` copies (Python `H3-Fast` `O2`, `fool_h3.equiv_key`): candidates
//! of kind `smith`, `deck_remove`, `deck_upgrade`, `deck_transform`,
//! `deck_enchant` or `choose_card` that share `(kind, card id, upgraded,
//! enchantment (id, amount))` form one group whose probability is the members'
//! sum; every other candidate is its own group. `p1`/`p2` are the top two group
//! masses (ties: lowest representative index) and each group is played through
//! its highest-probability member (ties: lowest index). A decision with fewer
//! than two groups is not sampled (the base run still takes top-1).
//!
//! ```text
//! fool_ooc_margin_calib --pool W1.json --model remote:/dev/shm/cf_infer.sock \
//!     --out shard_00.jsonl --shard 0/48 [--rollouts 4] [--target-per-bin 10] \
//!     [--time-limit-s 900] [--seed-offset 0]
//! ```

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use fool_alphadefect_adapter::host::HostFrame;
use fool_alphadefect_adapter::obs::Globals;
use fool_alphadefect_adapter::run::RunChoice;
use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_alphadefect::model::Model;
use sts2_core::run_manager::{Phase, RunAction, RunManager};
use sts2_core::GameVersion;
use sts2_wire::emit::run_manager as wire;

const NBINS: usize = 9;
const PER_SEED_BIN_CAP: usize = 2;
const MAX_STEPS: usize = 6000;
const MAX_RUN_SECS: f64 = 7200.0;

struct Args {
    pool: PathBuf,
    model: String,
    out: PathBuf,
    shard: (usize, usize),
    rollouts: usize,
    target_per_bin: usize,
    time_limit_s: f64,
    seed_offset: usize,
}

fn usage() -> ! {
    eprintln!(
        "fool_ooc_margin_calib --pool W1.json --model remote:SOCK|model.onnx --out out.jsonl \
         --shard i/M [--rollouts 4] [--target-per-bin 10] [--time-limit-s 900] [--seed-offset 0]"
    );
    std::process::exit(2)
}

fn parse_args() -> Args {
    let mut a = Args {
        pool: PathBuf::new(),
        model: String::new(),
        out: PathBuf::new(),
        shard: (0, 0),
        rollouts: 4,
        target_per_bin: 10,
        time_limit_s: 900.0,
        seed_offset: 0,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let next = || v.get(i + 1).cloned().unwrap_or_else(|| usage());
        match v[i].as_str() {
            "--pool" => a.pool = PathBuf::from(next()),
            "--model" => a.model = next(),
            "--out" => a.out = PathBuf::from(next()),
            "--shard" => {
                let s = next();
                let (x, m) = s.split_once('/').unwrap_or_else(|| usage());
                let x: usize = x.parse().unwrap_or_else(|_| usage());
                let m: usize = m.parse().unwrap_or_else(|_| usage());
                if m == 0 || x >= m {
                    usage();
                }
                a.shard = (x, m);
            }
            "--rollouts" => a.rollouts = next().parse().unwrap_or_else(|_| usage()),
            "--target-per-bin" => a.target_per_bin = next().parse().unwrap_or_else(|_| usage()),
            "--time-limit-s" => a.time_limit_s = next().parse().unwrap_or_else(|_| usage()),
            "--seed-offset" => a.seed_offset = next().parse().unwrap_or_else(|_| usage()),
            _ => usage(),
        }
        i += 2;
    }
    if a.pool.as_os_str().is_empty()
        || a.model.is_empty()
        || a.out.as_os_str().is_empty()
        || a.shard.1 == 0
        || a.rollouts == 0
        || a.target_per_bin == 0
    {
        usage();
    }
    a
}

fn load_pool(path: &Path) -> Result<Vec<String>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("pool json: {e}"))?;
    v["seeds"]
        .as_array()
        .ok_or("pool: no `seeds` array")?
        .iter()
        .map(|s| s.as_str().map(str::to_string).ok_or_else(|| format!("pool: bad seed {s}")))
        .collect()
}

// ---------------------------------------------------------------------------
// The run state and the pure greedy loop
// ---------------------------------------------------------------------------

/// Everything the decision loop carries between frames, cloneable for a fork.
#[derive(Clone)]
struct Sim {
    host: Host,
    rm: RunManager,
    in_fight: bool,
    header: [i32; 64],
    steps: usize,
    stepped: bool,
}

struct Seen {
    f: HostFrame,
    ooc: bool,
}

#[derive(Clone, Copy, Default)]
struct Outcome {
    win: bool,
    stuck: bool,
    floor: i32,
}

impl Sim {
    fn new(seed: &str) -> Result<Self, String> {
        let (host, rm) = Host::new_run(&RunConfig {
            seed: seed.to_string(),
            ascension: 10,
            stall_turns: 20,
            loop_cut: true,
            route_summary: true,
        })?;
        Ok(Self {
            host,
            rm,
            in_fight: false,
            header: [0; 64],
            steps: 0,
            stepped: false,
        })
    }

    /// Observe the next decision (`None`: the run is over).
    fn observe(&mut self) -> Result<Option<Seen>, String> {
        let f = self
            .host
            .observe(&mut self.rm, self.stepped)
            .map_err(|e| format!("observe failed: {e}"))?;
        let n = f.frame.header.len().min(self.header.len());
        self.header[..n].copy_from_slice(&f.frame.header[..n]);
        if f.choices.is_empty() || self.header[4] != 0 {
            return Ok(None);
        }
        let rm = &self.rm;
        let fighting = rm.phase() == Phase::Combat && rm.combat.as_ref().is_some_and(|c| !c.is_over);
        self.in_fight = fighting;
        let ooc = !fighting && !f.choices.iter().any(|c| matches!(c, RunChoice::Combat(_)));
        Ok(Some(Seen { f, ooc }))
    }

    /// The model's probabilities (none on a one-candidate frame).
    fn probs(model: &Model, s: &Seen) -> Result<Vec<f64>, String> {
        if s.f.choices.len() > 1 {
            Ok(model.eval(&s.f.frame).map_err(|e| format!("model: {e}"))?.probs())
        } else {
            Ok(Vec::new())
        }
    }

    fn step(&mut self, act: usize) -> Result<(), String> {
        self.host
            .step(&mut self.rm, act)
            .map_err(|e| format!("step failed: {e}"))?;
        self.stepped = true;
        self.steps += 1;
        Ok(())
    }

    fn outcome(&self, err: bool) -> Outcome {
        let h = &self.header;
        Outcome {
            win: !err && h[5] != 0 && h[15] == 0,
            stuck: err || h[15] != 0,
            floor: h[7],
        }
    }

    /// Play to the end with the pure greedy policy (argmax everywhere).
    fn play_out(&mut self, model: &Model) -> (Outcome, Option<String>) {
        let t0 = Instant::now();
        let err = loop {
            let s = match self.observe() {
                Ok(Some(s)) => s,
                Ok(None) => break None,
                Err(e) => break Some(e),
            };
            let act = match Self::probs(model, &s) {
                Ok(p) => top2(&p).0.0,
                Err(e) => break Some(e),
            };
            if let Err(e) = self.step(act) {
                break Some(e);
            }
            if self.steps >= MAX_STEPS {
                break Some("step cap".into());
            }
            if t0.elapsed().as_secs_f64() > MAX_RUN_SECS {
                break Some("time cap".into());
            }
        };
        (self.outcome(err.is_some()), err)
    }
}

/// Top-1 and top-2 `(index, prob)` (first of equals wins, as `Output::argmax`).
/// An empty or one-element `p` yields index 0 for both.
fn top2(p: &[f64]) -> ((usize, f64), (usize, f64)) {
    let mut a = (0usize, f64::NEG_INFINITY);
    let mut b = (0usize, f64::NEG_INFINITY);
    for (i, &x) in p.iter().enumerate() {
        if x > a.1 {
            b = a;
            a = (i, x);
        } else if x > b.1 {
            b = (i, x);
        }
    }
    (a, b)
}

// ---------------------------------------------------------------------------
// CardSelect copies (Python `H3-Fast` `O2`)
// ---------------------------------------------------------------------------

/// A candidate's equivalence key: a `CardSelect` copy's
/// `(kind, card id, upgraded, enchantment)` (as `fool_h3.equiv_key` reads the
/// bridge's candidate), or the candidate's own index for anything else.
#[derive(Clone, Debug, PartialEq, Eq)]
enum CandKey {
    Card {
        kind: &'static str,
        id: Option<String>,
        upgraded: bool,
        enchantment: Option<(String, i64)>,
    },
    Solo(usize),
}

/// A group of equivalent candidates: summed mass, best member.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Group {
    prob: f64,
    rep_idx: usize,
}

/// Group `probs` by `keys` (index-aligned), sorted by mass descending (ties:
/// lowest `rep_idx`). `rep_idx` is the member with the highest probability
/// (ties: lowest index).
fn group_probs(probs: &[f64], keys: &[CandKey]) -> Vec<Group> {
    // (merge key: `None` for a solo candidate, group)
    let mut groups: Vec<(Option<&CandKey>, Group)> = Vec::new();
    for (i, &p) in probs.iter().enumerate() {
        let k = keys.get(i).filter(|k| matches!(k, CandKey::Card { .. }));
        match k.and_then(|k| groups.iter().position(|(f, _)| *f == Some(k))) {
            Some(g) => {
                let gr = &mut groups[g].1;
                gr.prob += p;
                if p > probs[gr.rep_idx] {
                    gr.rep_idx = i;
                }
            }
            None => groups.push((k, Group { prob: p, rep_idx: i })),
        }
    }
    let mut out: Vec<Group> = groups.into_iter().map(|(_, g)| g).collect();
    out.sort_by(|a, b| b.prob.total_cmp(&a.prob).then(a.rep_idx.cmp(&b.rep_idx)));
    out
}

/// The master-deck position a deck-select action picks (the host's
/// `RunSession` mapping; identical to `fool_hybrid_bridge::deck_pos`).
fn deck_pos(rm: &RunManager, a: &RunAction) -> Option<usize> {
    let rs = &rm.run_state;
    let picked = rm.deck_select_picked();
    let pick_n = |idx: usize| {
        if picked.is_empty() {
            idx
        } else {
            (0..).filter(|p| !picked.contains(p)).nth(idx).unwrap_or(idx)
        }
    };
    match *a {
        RunAction::ShopRemoveCard { deck_idx } => Some(deck_idx),
        RunAction::RemoveDeckCard { idx } => rs.removal_offer_order().get(pick_n(idx)).copied(),
        RunAction::UpgradeDeckCard { idx } => rs
            .master_deck
            .iter()
            .enumerate()
            .filter(|(_, c)| c.is_upgradable())
            .nth(pick_n(idx))
            .map(|(i, _)| i),
        RunAction::TransformDeckCard { idx } => {
            rm.transform_eligible_deck_indices().get(pick_n(idx)).copied()
        }
        RunAction::EnchantDeckCard { idx } => {
            rm.enchant_eligible_deck_indices().get(pick_n(idx)).copied()
        }
        _ => None,
    }
}

/// Every candidate's key, from the same fields `fool_hybrid_bridge::candidate`
/// writes (`smith`: id + enchantment, no upgraded flag; `choose_card`: id only;
/// `deck_*`: the master-deck card's id, upgraded and enchantment).
fn cand_keys(rm: &RunManager, host: &Host, choices: &[RunChoice]) -> Vec<CandKey> {
    let acts = host.actions();
    choices
        .iter()
        .enumerate()
        .map(|(i, ch)| match ch {
            RunChoice::Smith(j) => CandKey::Card {
                kind: "smith",
                id: wire::smith_options(rm).get(*j).cloned(),
                upgraded: false,
                enchantment: wire::smith_option_enchantments(rm).get(*j).cloned().flatten(),
            },
            RunChoice::ChooseCard(j) => CandKey::Card {
                kind: "choose_card",
                id: rm.card_reward_options().get(*j).map(|c| format!("{c:?}")),
                upgraded: false,
                enchantment: None,
            },
            RunChoice::DeckSelect(_) => {
                let Some(a) = acts.get(i) else {
                    return CandKey::Solo(i);
                };
                let kind = match a {
                    RunAction::ShopRemoveCard { .. } | RunAction::RemoveDeckCard { .. } => "deck_remove",
                    RunAction::UpgradeDeckCard { .. } => "deck_upgrade",
                    RunAction::TransformDeckCard { .. } => "deck_transform",
                    RunAction::EnchantDeckCard { .. } => "deck_enchant",
                    // deck_grant and other deck screens: not a CardSelect copy.
                    _ => return CandKey::Solo(i),
                };
                match deck_pos(rm, a).and_then(|p| rm.run_state.master_deck.get(p)) {
                    Some(c) => CandKey::Card {
                        kind,
                        id: Some(format!("{:?}", c.card_id)),
                        upgraded: c.upgraded,
                        enchantment: wire::card_enchantment(&c.enchantments),
                    },
                    None => CandKey::Card {
                        kind,
                        id: None,
                        upgraded: false,
                        enchantment: None,
                    },
                }
            }
            _ => CandKey::Solo(i),
        })
        .collect()
}

fn margin_bin(m: f64) -> usize {
    ((m.max(0.0) * 10.0).floor() as usize).min(NBINS - 1)
}

/// Reseed every RNG stream of the run from `master`, keeping the current act's
/// map RNG (identical to `fool_cf_eval::reseed`).
fn reseed(rm: &mut RunManager, master: u64) {
    let gv = rm.game_version;
    let master = gv.normalize_seed(master);
    let act0 = i32::from(rm.run_state.act_index).saturating_sub(1);
    let kept = rm.run_state.rng.map_rngs.get(act0).cloned();
    let mut rng = sts2_core::RunRngSet::new_for(gv, master);
    if let Some(r) = kept {
        rng.map_rngs.get_or_insert_with(act0, || r);
    }
    rm.run_state.rng = rng;
    rm.seed = master as i32;
    rm.run_state.rewards_rng_seed = u64::from(rm.seed as u32);
}

fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn rollout_seed(base: u64, step: usize, k: usize) -> u64 {
    splitmix64(base ^ ((step as u64) << 20) ^ (k as u64 + 1))
}

fn panic_msg(p: &(dyn std::any::Any + Send)) -> String {
    let why = p
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_string()))
        .unwrap_or_default();
    format!("panic: {}", why.chars().take(200).collect::<String>())
}

/// One branch of one rollout: from the fork `base` (globals `g`), reseed with
/// `rs`, take `idx`, play to the end greedily.
fn branch(model: &Model, base: &Sim, g: &Globals, rs: u64, idx: usize) -> (Outcome, Option<String>) {
    g.restore();
    let mut b = base.clone();
    let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        reseed(&mut b.rm, rs);
        if let Err(e) = b.step(idx) {
            return (b.outcome(true), Some(e));
        }
        b.play_out(model)
    }));
    match got {
        Ok(x) => x,
        Err(p) => (
            Outcome {
                stuck: true,
                ..Outcome::default()
            },
            Some(panic_msg(p.as_ref())),
        ),
    }
}

/// Why the shard stops early.
enum Stop {
    Time,
    Full,
}

struct State<'a> {
    args: &'a Args,
    model: &'a Model,
    t0: Instant,
    bins: [usize; NBINS],
    written: usize,
    out: std::io::BufWriter<std::fs::File>,
}

impl State<'_> {
    fn timed_out(&self) -> bool {
        self.t0.elapsed().as_secs_f64() >= self.args.time_limit_s
    }

    fn full(&self) -> bool {
        self.bins.iter().all(|&c| c >= self.args.target_per_bin)
    }

    /// The CRN-paired rollouts of one decision (`None`: time ran out mid-sample).
    #[allow(clippy::too_many_arguments)]
    fn sample(
        &self,
        sim: &Sim,
        g: &Globals,
        base_hash: u64,
        (i1, p1): (usize, f64),
        (i2, p2): (usize, f64),
    ) -> Option<Value> {
        let t = Instant::now();
        let n = self.args.rollouts;
        let (mut w1, mut w2, mut bw, mut o1, mut o2, mut bl) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        let (mut f1, mut f2) = (0f64, 0f64);
        let (mut s1, mut s2) = (0usize, 0usize);
        let mut errs: BTreeMap<String, usize> = BTreeMap::new();
        for k in 0..n {
            if self.timed_out() {
                return None;
            }
            let rs = rollout_seed(base_hash, sim.steps, k);
            let (a, ea) = branch(self.model, sim, g, rs, i1);
            let (b, eb) = branch(self.model, sim, g, rs, i2);
            for e in [ea, eb].into_iter().flatten() {
                *errs.entry(e.chars().take(80).collect()).or_default() += 1;
            }
            w1 += usize::from(a.win);
            w2 += usize::from(b.win);
            match (a.win, b.win) {
                (true, true) => bw += 1,
                (true, false) => o1 += 1,
                (false, true) => o2 += 1,
                (false, false) => bl += 1,
            }
            f1 += f64::from(a.floor);
            f2 += f64::from(b.floor);
            s1 += usize::from(a.stuck);
            s2 += usize::from(b.stuck);
        }
        let nf = n as f64;
        Some(json!({
            "p1": p1, "p2": p2, "margin": p1 - p2,
            "top1_idx": i1, "top2_idx": i2, "n_rollouts": n,
            "top1_wins": w1, "top2_wins": w2,
            "both_w": bw, "only_top1": o1, "only_top2": o2, "both_l": bl,
            "delta_win": (w1 as f64 - w2 as f64) / nf,
            "mean_floor_top1": f1 / nf, "mean_floor_top2": f2 / nf,
            "top1_stuck": s1, "top2_stuck": s2,
            "rollout_errors": errs,
            "elapsed_s": (t.elapsed().as_secs_f64() * 100.0).round() / 100.0,
            "err": Value::Null,
        }))
    }

    fn emit(&mut self, v: &Value) {
        writeln!(self.out, "{v}").expect("write");
        self.out.flush().expect("flush");
        self.written += 1;
        eprintln!(
            "fool_ooc_margin_calib: [{}] {} step {} bin {} margin {:.3} delta_win={} bins={:?} ({:.0}s)",
            self.written,
            v["seed"],
            v["step"],
            v["bin"],
            v["margin"].as_f64().unwrap_or(f64::NAN),
            v["delta_win"],
            self.bins,
            self.t0.elapsed().as_secs_f64()
        );
    }

    /// Play one seed's greedy base run, sampling decisions on the way.
    fn run_seed(&mut self, seed: &str) -> Result<(), Stop> {
        let base_hash = GameVersion::V0_114_0.run_seed_hash(seed);
        let mut sim = match Sim::new(seed) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("fool_ooc_margin_calib: {seed}: new_run: {e}");
                return Ok(());
            }
        };
        let mut seed_bins = [0usize; NBINS];
        let model = self.model;
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<Result<(), Stop>, String> {
            loop {
                let Some(s) = sim.observe()? else {
                    return Ok(Ok(()));
                };
                let nc = s.f.choices.len();
                let probs = Sim::probs(model, &s)?;
                let ((i1, _), _) = top2(&probs);
                if s.ooc && nc >= 2 {
                    if self.timed_out() {
                        return Ok(Err(Stop::Time));
                    }
                    if self.full() {
                        return Ok(Err(Stop::Full));
                    }
                    let keys = cand_keys(&sim.rm, &sim.host, &s.f.choices);
                    let groups = group_probs(&probs, &keys);
                    let ng = groups.len();
                    if ng < 2 {
                        // Every candidate is a copy of one card: nothing to fork.
                        sim.step(i1)?;
                        if sim.steps >= MAX_STEPS {
                            return Err("step cap".into());
                        }
                        continue;
                    }
                    let (g1, g2) = (groups[0], groups[1]);
                    let (t1, p1, t2, p2) = (g1.rep_idx, g1.prob, g2.rep_idx, g2.prob);
                    let margin = p1 - p2;
                    let bin = margin_bin(margin);
                    if self.bins[bin] < self.args.target_per_bin && seed_bins[bin] < PER_SEED_BIN_CAP {
                        eprintln!(
                            "fool_ooc_margin_calib: {seed} step {} {} ({nc} cands, {ng} groups) bin {bin} margin {margin:.3} x{}",
                            sim.steps, s.f.kind, self.args.rollouts
                        );
                        let g = Globals::save();
                        let got = self.sample(&sim, &g, base_hash, (t1, p1), (t2, p2));
                        g.restore();
                        let Some(mut rec) = got else {
                            return Ok(Err(Stop::Time));
                        };
                        let h = &sim.header;
                        let obj = rec.as_object_mut().expect("object");
                        for (k, v) in [
                            ("seed", json!(seed)),
                            ("step", json!(sim.steps)),
                            ("act", json!(h[6] + 1)),
                            ("floor", json!(h[7])),
                            ("screen", json!(s.f.kind)),
                            ("bin", json!(bin)),
                            ("n_cands", json!(nc)),
                            ("n_groups", json!(ng)),
                            ("cards_merged", json!(ng < nc)),
                        ] {
                            obj.insert(k.into(), v);
                        }
                        self.bins[bin] += 1;
                        seed_bins[bin] += 1;
                        self.emit(&rec);
                    }
                }
                sim.step(i1)?;
                if sim.steps >= MAX_STEPS {
                    return Err("step cap".into());
                }
            }
        }));
        match res {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => {
                eprintln!("fool_ooc_margin_calib: {seed}: base run: {e}");
                Ok(())
            }
            Err(p) => {
                eprintln!("fool_ooc_margin_calib: {seed}: base run: {}", panic_msg(p.as_ref()));
                Ok(())
            }
        }
    }
}

fn main() {
    let args = parse_args();
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        std::env::set_var("RAYON_NUM_THREADS", "1");
    }
    let _scope = sts2_e2e::build::Scope::enter(GameVersion::V0_114_0);
    sts2_core::event_log::arm_new_combats(true);
    sts2_advisor::serve::install_engine();
    let model = if args.model.starts_with("remote:") {
        Model::open(&args.model, Path::new(""))
    } else {
        Model::open("tract", Path::new(&args.model))
    }
    .unwrap_or_else(|e| {
        eprintln!("fool_ooc_margin_calib: model: {e}");
        std::process::exit(2)
    });
    let pool = load_pool(&args.pool).unwrap_or_else(|e| {
        eprintln!("fool_ooc_margin_calib: {e}");
        std::process::exit(2)
    });
    let (si, sm) = args.shard;
    let mine: Vec<&String> = pool
        .iter()
        .skip(args.seed_offset)
        .enumerate()
        .filter(|(i, _)| i % sm == si)
        .map(|(_, s)| s)
        .collect();
    eprintln!(
        "fool_ooc_margin_calib: shard {si}/{sm}: {} seeds (offset {}), {} rollouts, target {}/bin, limit {}s, infer {}",
        mine.len(),
        args.seed_offset,
        args.rollouts,
        args.target_per_bin,
        args.time_limit_s,
        model.backend()
    );
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.out)
        .unwrap_or_else(|e| {
            eprintln!("fool_ooc_margin_calib: {}: {e}", args.out.display());
            std::process::exit(2)
        });
    let mut st = State {
        args: &args,
        model: &model,
        t0: Instant::now(),
        bins: [0; NBINS],
        written: 0,
        out: std::io::BufWriter::new(file),
    };
    let mut why = "seeds exhausted";
    for seed in mine {
        match st.run_seed(seed) {
            Ok(()) => {}
            Err(Stop::Time) => {
                why = "time limit";
                break;
            }
            Err(Stop::Full) => {
                why = "all bins full";
                break;
            }
        }
    }
    st.out.flush().expect("flush");
    eprintln!(
        "fool_ooc_margin_calib: done ({why}): {} decisions, bins={:?}, {:.0}s",
        st.written,
        st.bins,
        st.t0.elapsed().as_secs_f64()
    );
    std::process::exit(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(kind: &'static str, id: &str, up: bool, ench: Option<(&str, i64)>) -> CandKey {
        CandKey::Card {
            kind,
            id: Some(id.into()),
            upgraded: up,
            enchantment: ench.map(|(e, n)| (e.into(), n)),
        }
    }

    #[test]
    fn identical_copies_sum_and_pick_distinct_top2() {
        // Strike x3 (0.15 each = 0.45), Strike+ (0.30), Strike w/ Sharp 2 (0.05),
        // Strike w/ Sharp 3 (0.10), Defend (0.10), cancel (solo, 0.0).
        let keys = vec![
            card("deck_remove", "StrikeFool", false, None),
            card("deck_remove", "StrikeFool", true, None),
            card("deck_remove", "StrikeFool", false, None),
            card("deck_remove", "StrikeFool", false, Some(("SHARP", 2))),
            card("deck_remove", "StrikeFool", false, Some(("SHARP", 3))),
            card("deck_remove", "DefendFool", false, None),
            card("deck_remove", "StrikeFool", false, None),
            CandKey::Solo(7),
        ];
        let probs = [0.15, 0.30, 0.15, 0.05, 0.10, 0.10, 0.15, 0.0];
        let g = group_probs(&probs, &keys);
        assert_eq!(g.len(), 6, "{g:?}");
        assert!((g[0].prob - 0.45).abs() < 1e-12);
        assert_eq!(g[0].rep_idx, 0, "equal-prob copies: lowest index");
        assert!((g[1].prob - 0.30).abs() < 1e-12);
        assert_eq!(g[1].rep_idx, 1, "upgraded copy is its own group");
        // Sharp 3 (idx 4) and Defend (idx 5) tie at 0.10: lowest rep_idx first.
        assert_eq!((g[2].rep_idx, g[3].rep_idx), (4, 5));
        assert_eq!(g[4].rep_idx, 3, "enchantment amount separates groups");
        assert_eq!(g[5].rep_idx, 7);
        // Raw top-2 would be (1, 0): the merged top-1 flips to the Strike group.
        let ((r1, _), (r2, _)) = top2(&probs);
        assert_eq!((r1, r2), (1, 0));
    }

    #[test]
    fn rep_is_the_most_likely_member() {
        let k = card("smith", "Bash", false, None);
        let keys = vec![k.clone(), CandKey::Solo(1), k.clone(), k];
        let g = group_probs(&[0.1, 0.35, 0.3, 0.25], &keys);
        assert_eq!(g.len(), 2);
        assert!((g[0].prob - 0.65).abs() < 1e-12);
        assert_eq!(g[0].rep_idx, 2);
        assert_eq!(g[1].rep_idx, 1);
    }

    #[test]
    fn kinds_and_solos_never_merge() {
        let keys = vec![
            card("deck_upgrade", "Bash", false, None),
            card("deck_transform", "Bash", false, None),
            CandKey::Solo(2),
            CandKey::Solo(3),
        ];
        assert_eq!(group_probs(&[0.25; 4], &keys).len(), 4);
    }

    /// Real frames: play `FOOL_CALIB_SEEDS` (comma-separated) greedily with
    /// the ONNX model at `FOOL_CALIB_MODEL` and print every `CardSelect`
    /// frame's keys and groups (run with `--ignored --nocapture`).
    #[test]
    #[ignore = "needs FOOL_CALIB_MODEL and FOOL_CALIB_SEEDS"]
    fn card_select_keys_on_real_frames() {
        let model_path = std::env::var("FOOL_CALIB_MODEL").expect("FOOL_CALIB_MODEL");
        let seeds = std::env::var("FOOL_CALIB_SEEDS").expect("FOOL_CALIB_SEEDS");
        let want: usize = std::env::var("FOOL_CALIB_FRAMES").ok().and_then(|x| x.parse().ok()).unwrap_or(6);
        let _scope = sts2_e2e::build::Scope::enter(GameVersion::V0_114_0);
        sts2_core::event_log::arm_new_combats(true);
        sts2_advisor::serve::install_engine();
        let model = Model::open("tract", Path::new(&model_path)).expect("model");
        let mut seen = 0usize;
        let mut merged = 0usize;
        for seed in seeds.split(',') {
            let mut sim = Sim::new(seed).expect("new run");
            while let Some(s) = sim.observe().expect("observe") {
                let probs = Sim::probs(&model, &s).expect("probs");
                let nc = s.f.choices.len();
                if s.ooc && nc >= 2 && s.f.kind == "CardSelect" {
                    let keys = cand_keys(&sim.rm, &sim.host, &s.f.choices);
                    let g = group_probs(&probs, &keys);
                    let mass: f64 = g.iter().map(|x| x.prob).sum();
                    assert!((mass - probs.iter().sum::<f64>()).abs() < 1e-9);
                    assert!(g.windows(2).all(|w| w[0].prob >= w[1].prob));
                    for k in &keys {
                        if let CandKey::Card { id, .. } = k {
                            assert!(id.is_some(), "unplaced card candidate: {k:?}");
                        }
                    }
                    if g.len() >= 2 {
                        assert_ne!(g[0].rep_idx, g[1].rep_idx);
                    }
                    merged += usize::from(g.len() < nc);
                    seen += 1;
                    eprintln!("{seed} step {} {nc} cands -> {} groups", sim.steps, g.len());
                    for (i, k) in keys.iter().enumerate() {
                        eprintln!("  [{i}] p={:.3} {k:?}", probs[i]);
                    }
                    eprintln!("  groups: {g:?}");
                    if seen >= want {
                        break;
                    }
                }
                sim.step(top2(&probs).0 .0).expect("step");
            }
            if seen >= want {
                break;
            }
        }
        eprintln!("CardSelect frames: {seen}, merged: {merged}");
        assert!(seen > 0, "no CardSelect frame reached");
    }

    #[test]
    fn all_identical_is_one_group() {
        let k = card("deck_remove", "StrikeFool", false, None);
        let g = group_probs(&[0.5, 0.3, 0.2], &[k.clone(), k.clone(), k]);
        assert_eq!(g.len(), 1);
        assert!((g[0].prob - 1.0).abs() < 1e-12);
        assert_eq!(g[0].rep_idx, 0);
    }
}
