//! Counterfactual CRN rollout evaluation of the OOC overrides of a Fool A10
//! (v0.114.0) hybrid run (`fool_hybrid_bridge --ooc-mode stdio`).
//!
//! For each override (a step where the hybrid agent took `llm_index` while the
//! model's argmax was `rl_index`):
//!
//! 1. Replay the run's prefix exactly as `fool_hybrid_bridge` played it: the
//!    same `Host::new_run` config, the same decision loop (model eval on every
//!    frame with two or more candidates, `--rules all`, rules 3/5, the AD
//!    search in the `--rooms` fights, rule 1b), the same step counter; OOC
//!    decisions come from the spec's `ooc_actions` (`step -> index`), the
//!    model's argmax when a step is missing (counted as `prefix_fallbacks`).
//! 2. At the override's step, fork the run (`Host`, `RunManager`, loop state,
//!    the encoder globals) and play `N` paired rollouts. Rollout `k` reseeds
//!    the fork's RNG streams with `rollout_seed(k)` BEFORE the branch action,
//!    then steps `llm_index` (LLM branch) or `rl_index` (RL branch) and plays
//!    to the end with the pure model policy (`--ooc-mode model` parity:
//!    argmax OOC + the same combat stack). Both branches of rollout `k` share
//!    `rollout_seed(k)` (common random numbers).
//! 3. Write one JSONL line per override, then continue the prefix with the
//!    spec's action at that step.
//!
//! Reseeding (`reseed`): `run_state.rng = RunRngSet::new_for(version, s)`
//! (every run/player stream: rewards, shops, transforms, unknown map point,
//! treasure, run_manager → per-combat seeds and gold, combat streams, niche,
//! non-combat generation, named content streams), `run_state.rewards_rng_seed`
//! and `RunManager::seed` follow; the current act's map RNG is carried over
//! (the act's map is already generated), so later acts' maps derive from `s`.
//! What is already rolled stays: the visible screen (shop stock, card reward,
//! rest options, map), and the run-start pre-rolls (`generated_rooms`: every
//! act's encounter/event/boss/ancient lists off `up_front`, the act list,
//! the relic grab bag).
//!
//! ```text
//! fool_cf_eval --spec overrides_64.json --model remote:/dev/shm/cf_infer.sock \
//!     --out shard_00.jsonl --rollouts 16 [--shard 0/48] [--rules all|off] \
//!     [--ad] [--rooms boss,elite|all] [--max-overrides K] [--k0-actual] \
//!     [--ad-sims 32] [--ad-width 7] [--rules-budget-ms 300] [--max-steps 6000] \
//!     [--max-run-secs 7200]
//! ```

use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use fool_alphadefect_adapter::decision::Choice;
use fool_alphadefect_adapter::host::HostFrame;
use fool_alphadefect_adapter::obs::Globals;
use fool_alphadefect_adapter::run::RunChoice;
use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_alphadefect::model::Model;
use sts2_core::run_manager::{Phase, RunManager};
use sts2_core::GameVersion;

struct Args {
    spec: PathBuf,
    model: String,
    out: PathBuf,
    rollouts: usize,
    shard: (usize, usize),
    rules: bool,
    ad: bool,
    all_rooms: bool,
    ad_sims: usize,
    ad_width: usize,
    rules_budget_ms: f64,
    max_steps: usize,
    max_run_secs: f64,
    max_overrides: Option<usize>,
    k0_actual: bool,
}

fn usage() -> ! {
    eprintln!(
        "fool_cf_eval --spec overrides.json --model remote:SOCK|model.onnx --out out.jsonl \
         --rollouts N [--shard i/M] [--rules all|off] [--ad] [--rooms boss,elite|all] \
         [--max-overrides K] [--k0-actual] [--ad-sims 32] [--ad-width 7] \
         [--rules-budget-ms 300] [--max-steps 6000] [--max-run-secs 7200]"
    );
    std::process::exit(2)
}

fn parse_args() -> Args {
    let mut a = Args {
        spec: PathBuf::new(),
        model: String::new(),
        out: PathBuf::new(),
        rollouts: 0,
        shard: (0, 1),
        rules: true,
        ad: false,
        all_rooms: false,
        ad_sims: 32,
        ad_width: 7,
        rules_budget_ms: 300.0,
        max_steps: 6000,
        max_run_secs: 7200.0,
        max_overrides: None,
        k0_actual: false,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let next = || v.get(i + 1).cloned().unwrap_or_else(|| usage());
        match v[i].as_str() {
            "--spec" => a.spec = PathBuf::from(next()),
            "--model" => a.model = next(),
            "--out" => a.out = PathBuf::from(next()),
            "--rollouts" => a.rollouts = next().parse().unwrap_or_else(|_| usage()),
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
            "--rules" => {
                a.rules = match next().as_str() {
                    "all" => true,
                    "off" => false,
                    _ => usage(),
                }
            }
            "--rooms" => {
                a.all_rooms = match next().as_str() {
                    "boss,elite" | "elite,boss" => false,
                    "all" => true,
                    _ => usage(),
                }
            }
            "--ad-sims" => a.ad_sims = next().parse().unwrap_or_else(|_| usage()),
            "--ad-width" => a.ad_width = next().parse().unwrap_or_else(|_| usage()),
            "--rules-budget-ms" => a.rules_budget_ms = next().parse().unwrap_or_else(|_| usage()),
            "--max-steps" => a.max_steps = next().parse().unwrap_or_else(|_| usage()),
            "--max-run-secs" => a.max_run_secs = next().parse().unwrap_or_else(|_| usage()),
            "--max-overrides" => a.max_overrides = Some(next().parse().unwrap_or_else(|_| usage())),
            "--ad" | "--k0-actual" => {
                if v[i] == "--ad" {
                    a.ad = true;
                } else {
                    a.k0_actual = true;
                }
                i += 1;
                continue;
            }
            _ => usage(),
        }
        i += 2;
    }
    if a.spec.as_os_str().is_empty()
        || a.model.is_empty()
        || a.out.as_os_str().is_empty()
        || a.rollouts == 0
    {
        usage();
    }
    a
}

// ---------------------------------------------------------------------------
// The spec
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Override {
    id: String,
    seed: String,
    step: usize,
    screen: String,
    rl_index: usize,
    llm_index: usize,
}

struct SeedSpec {
    seed: String,
    ooc: HashMap<usize, usize>,
    overrides: Vec<Override>,
}

fn as_usize(v: &Value, k: &str) -> Result<usize, String> {
    v[k].as_u64()
        .map(|x| x as usize)
        .ok_or_else(|| format!("missing integer `{k}` in {v}"))
}

fn load_spec(path: &Path) -> Result<Vec<SeedSpec>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("spec json: {e}"))?;
    let seeds = v["seeds"].as_array().ok_or("spec: no `seeds` array")?;
    let mut out = Vec::new();
    for s in seeds {
        let seed = s["seed"].as_str().ok_or("spec: seed without `seed`")?.to_string();
        let mut ooc = HashMap::new();
        for a in s["ooc_actions"].as_array().map_or(&[][..], Vec::as_slice) {
            ooc.insert(as_usize(a, "step")?, as_usize(a, "index")?);
        }
        let mut ovs = Vec::new();
        for o in s["overrides"].as_array().map_or(&[][..], Vec::as_slice) {
            let step = as_usize(o, "step")?;
            ovs.push(Override {
                id: o["override_id"]
                    .as_str()
                    .map_or_else(|| format!("{seed}_s{step}"), str::to_string),
                seed: o["seed"].as_str().unwrap_or(&seed).to_string(),
                step,
                screen: o["screen"].as_str().unwrap_or("").to_string(),
                rl_index: as_usize(o, "rl_index")?,
                llm_index: as_usize(o, "llm_index")?,
            });
        }
        out.push(SeedSpec { seed, ooc, overrides: ovs });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// The run state and the decision loop (`fool_hybrid_bridge::play_run`)
// ---------------------------------------------------------------------------

/// What the loop reads of a fight (the AD search's room gate and context).
#[derive(Clone)]
struct Fight {
    room: String,
    act: i64,
    floor: i64,
}

/// Everything the decision loop carries between frames, cloneable for a fork.
#[derive(Clone)]
struct Sim {
    host: Host,
    rm: RunManager,
    fights: Vec<Fight>,
    in_fight: bool,
    header: [i32; 64],
    steps: usize,
    stepped: bool,
    /// The string the AD search's decision seed hashes (the run's seed on the
    /// prefix, a per-rollout string in a rollout).
    ad_seed: String,
}

struct Ctx<'a> {
    args: &'a Args,
    model: &'a Model,
    ad_cfg: sts2_alphadefect::ad_search::Cfg,
}

struct Seen {
    f: HostFrame,
    combat: bool,
    ooc: bool,
}

#[derive(Clone, Copy, Default)]
struct Outcome {
    win: bool,
    stuck: bool,
    act: i32,
    floor: i32,
    steps: usize,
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
            fights: Vec::new(),
            in_fight: false,
            header: [0; 64],
            steps: 0,
            stepped: false,
            ad_seed: seed.to_string(),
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
        let combat = f.kind == "Combat" && rm.combat.is_some();
        let fighting = rm.phase() == Phase::Combat && rm.combat.as_ref().is_some_and(|c| !c.is_over);
        if fighting && !self.in_fight {
            let c = rm.combat.as_ref().expect("fight");
            self.fights.push(Fight {
                room: if c.is_boss {
                    "Boss"
                } else if c.is_elite {
                    "Elite"
                } else {
                    "Monster"
                }
                .into(),
                act: i64::from(self.header[6]),
                floor: i64::from(self.header[7]),
            });
        }
        self.in_fight = fighting;
        let ooc = !fighting && !f.choices.iter().any(|c| matches!(c, RunChoice::Combat(_)));
        Ok(Some(Seen { f, combat, ooc }))
    }

    /// The model's argmax and probabilities (`0` and none on a one-candidate frame).
    fn greedy(ctx: &Ctx, s: &Seen) -> Result<(usize, Vec<f64>), String> {
        if s.f.choices.len() > 1 {
            let o = ctx.model.eval(&s.f.frame).map_err(|e| format!("model: {e}"))?;
            Ok((o.argmax(), o.probs()))
        } else {
            Ok((0, Vec::new()))
        }
    }

    /// The combat-side pick (`fool_hybrid_bridge::play_run`'s non-OOC branch).
    #[allow(clippy::too_many_lines)]
    fn combat_pick(&self, ctx: &Ctx, s: &Seen, greedy: usize, probs: &[f64]) -> usize {
        let args = ctx.args;
        let model = ctx.model;
        let (host, rm, f) = (&self.host, &self.rm, &s.f);
        let nc = f.choices.len();
        let mut act = greedy;
        let fight_turn = s.combat
            && rm.combat.as_ref().is_some_and(|c| c.pending_choice.is_none())
            && f.choices.iter().all(|c| matches!(c, RunChoice::Combat(Choice::Core(_))));
        let room = self.fights.last().map(|x| x.room.clone()).unwrap_or_default();
        let wanted = args.all_rooms || room == "Boss" || room == "Elite";
        let mut rule_fired = false;
        let mut hold: Option<Vec<sts2_alphadefect::replay::Taken>> = None;
        if args.rules && fight_turn && nc > 1 {
            let cfg = sts2_alphadefect::rules::Cfg {
                lethal: true,
                reorder: true,
                swap: true,
                next_lethal: true,
                draw_first: true,
                budget_ms: args.rules_budget_ms,
                ..sts2_alphadefect::rules::Cfg::default()
            };
            if let Some((pick, r)) = sts2_alphadefect::backend::rules_pick(model, host, rm, greedy, &cfg) {
                if let Some(l) = &r.lethal {
                    hold.clone_from(&l.hold);
                    rule_fired |= l.fired;
                }
                rule_fired |= r.reorder.as_ref().is_some_and(|x| x.fired);
                rule_fired |= r.next_lethal.as_ref().is_some_and(|x| x.fired);
                if let Some(p) = pick {
                    if p != greedy {
                        act = p;
                    }
                }
            }
        }
        if args.rules && fight_turn && nc > 1 && act == greedy && !rule_fired {
            let cfg = sts2_alphadefect::rules35::Cfg {
                veto: true,
                overblock: true,
                ..Default::default()
            };
            let (pick, _) = sts2_alphadefect::rules35::pick(model, host, rm, probs, greedy, &cfg);
            if let Some(p) = pick {
                if p != greedy {
                    act = p;
                }
            }
        }
        let act_pre_ad = act;
        if args.ad
            && self.header[11] != 0
            && wanted
            && nc > 1
            && act == greedy
            && !rule_fired
            && sts2_alphadefect::ad_search::gated(probs, &ctx.ad_cfg)
        {
            let fl = self.fights.last();
            let act3 = self.fights.iter().filter(|x| x.room == "Boss" && x.act == 2).count();
            let fctx = sts2_alphadefect::ad_search::FightCtx {
                boss3_first: fl.is_some_and(|x| x.room == "Boss" && x.act == 2) && act3 == 1,
                floor0: fl.map_or(0, |x| x.floor as i32),
            };
            let dec = sts2_alphadefect::ad_search::decision_seed(&self.ad_seed, self.steps);
            let got = {
                let mut ws = sts2_alphadefect::ad_world::EngineWorlds::new(rm, host);
                sts2_alphadefect::ad_search::search(&mut ws, model, &f.frame, probs, dec, fctx, &ctx.ad_cfg)
            };
            if let Ok(o) = got {
                if o.changed {
                    act = o.best;
                }
            }
        }
        if act != act_pre_ad {
            if let Some(h) = &hold {
                if sts2_alphadefect::backend::hold_pick(
                    model,
                    host,
                    rm,
                    h,
                    act,
                    sts2_alphadefect::ad_live::HOLD_BUDGET_MS,
                )
                .is_ok()
                {
                    act = act_pre_ad;
                }
            }
        }
        act
    }

    fn step(&mut self, act: usize) -> Result<(), String> {
        self.host
            .step(&mut self.rm, act)
            .map_err(|e| format!("step failed: {e}"))?;
        self.stepped = true;
        self.steps += 1;
        Ok(())
    }

    /// The outcome as `fool_hybrid_bridge` reports it.
    fn outcome(&self, err: bool) -> Outcome {
        let h = &self.header;
        Outcome {
            win: !err && h[5] != 0 && h[15] == 0,
            stuck: err || h[15] != 0,
            act: h[6] + 1,
            floor: h[7],
            steps: self.steps,
        }
    }

    /// Play to the end with the pure model policy (`--ooc-mode model`).
    fn play_out(&mut self, ctx: &Ctx) -> (Outcome, Option<String>) {
        let t0 = Instant::now();
        let err = loop {
            let s = match self.observe() {
                Ok(Some(s)) => s,
                Ok(None) => break None,
                Err(e) => break Some(e),
            };
            let (greedy, probs) = match Self::greedy(ctx, &s) {
                Ok(x) => x,
                Err(e) => break Some(e),
            };
            let act = if s.ooc { greedy } else { self.combat_pick(ctx, &s, greedy, &probs) };
            if let Err(e) = self.step(act) {
                break Some(e);
            }
            if self.steps >= ctx.args.max_steps {
                break Some("step cap".into());
            }
            if t0.elapsed().as_secs_f64() > ctx.args.max_run_secs {
                break Some("time cap".into());
            }
        };
        (self.outcome(err.is_some()), err)
    }
}

/// Reseed every RNG stream of the run from `master`, keeping the current act's
/// map RNG (its map is already generated); see the module docs.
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

/// One branch of one rollout: from the fork `base` (globals `g`), reseed
/// (unless `rs` is `None`: the actual run), take `idx`, play to the end.
fn branch(ctx: &Ctx, base: &Sim, g: &Globals, rs: Option<u64>, idx: usize) -> (Outcome, Option<String>) {
    g.restore();
    let mut b = base.clone();
    let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if let Some(s) = rs {
            reseed(&mut b.rm, s);
            b.ad_seed = format!("{}~cf{s:016x}", base.ad_seed);
        }
        if let Err(e) = b.step(idx) {
            return (b.outcome(true), Some(e));
        }
        b.play_out(ctx)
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

#[allow(clippy::too_many_arguments)]
fn eval_override(
    ctx: &Ctx,
    base: &Sim,
    g: &Globals,
    s: &Seen,
    ov: &Override,
    base_hash: u64,
    prefix_fallbacks: usize,
    ooc_map_pick: Option<usize>,
) -> Value {
    let t0 = Instant::now();
    let nc = s.f.choices.len();
    let screen_match = s.f.kind == ov.screen;
    let mut rec = json!({
        "override_id": ov.id, "seed": ov.seed, "step": ov.step, "screen": ov.screen,
        "observed_screen": s.f.kind, "n_cands": nc,
        "rl_index": ov.rl_index, "llm_index": ov.llm_index, "n_rollouts": ctx.args.rollouts,
        "screen_match": screen_match, "prefix_fallbacks": prefix_fallbacks,
        "ooc_map_index": ooc_map_pick,
    });
    if !s.ooc || ov.llm_index >= nc || ov.rl_index >= nc {
        rec["err"] = json!(format!(
            "bad fork: ooc={} n_cands={nc} llm={} rl={}",
            s.ooc, ov.llm_index, ov.rl_index
        ));
        return rec;
    }
    let n = ctx.args.rollouts;
    let (mut lw, mut rw, mut bw, mut ol, mut or, mut bl) = (0usize, 0usize, 0, 0, 0, 0);
    let (mut lf, mut rf) = (0f64, 0f64);
    let (mut ls, mut rst) = (0usize, 0usize);
    let mut per = Vec::with_capacity(n);
    let mut errs: BTreeMap<String, usize> = BTreeMap::new();
    for k in 0..n {
        let rs = if ctx.args.k0_actual && k == 0 {
            None
        } else {
            Some(rollout_seed(base_hash, ov.step, k))
        };
        let (lo, le) = branch(ctx, base, g, rs, ov.llm_index);
        let (ro, re) = branch(ctx, base, g, rs, ov.rl_index);
        for e in [le, re].into_iter().flatten() {
            *errs.entry(e.chars().take(80).collect()).or_default() += 1;
        }
        lw += usize::from(lo.win);
        rw += usize::from(ro.win);
        match (lo.win, ro.win) {
            (true, true) => bw += 1,
            (true, false) => ol += 1,
            (false, true) => or += 1,
            (false, false) => bl += 1,
        }
        lf += f64::from(lo.floor);
        rf += f64::from(ro.floor);
        ls += usize::from(lo.stuck);
        rst += usize::from(ro.stuck);
        per.push(json!({
            "k": k, "rollout_seed": rs.map(|x| format!("{x:016x}")),
            "llm_win": lo.win, "rl_win": ro.win, "llm_floor": lo.floor, "rl_floor": ro.floor,
            "llm_act": lo.act, "rl_act": ro.act, "llm_stuck": lo.stuck, "rl_stuck": ro.stuck,
            "llm_steps": lo.steps, "rl_steps": ro.steps,
        }));
    }
    g.restore();
    let nf = n as f64;
    let obj = rec.as_object_mut().expect("object");
    for (k, v) in [
        ("llm_wins", json!(lw)),
        ("rl_wins", json!(rw)),
        ("both_w", json!(bw)),
        ("only_llm", json!(ol)),
        ("only_rl", json!(or)),
        ("both_l", json!(bl)),
        ("delta_win", json!((lw as f64 - rw as f64) / nf)),
        ("mean_floor_llm", json!(lf / nf)),
        ("mean_floor_rl", json!(rf / nf)),
        ("delta_floor", json!((lf - rf) / nf)),
        ("llm_stuck", json!(ls)),
        ("rl_stuck", json!(rst)),
        ("k0_actual", json!(ctx.args.k0_actual)),
        ("rollouts", Value::Array(per)),
        ("rollout_errors", json!(errs)),
        ("elapsed_s", json!((t0.elapsed().as_secs_f64() * 100.0).round() / 100.0)),
        ("err", Value::Null),
    ] {
        obj.insert(k.into(), v);
    }
    rec
}

fn err_line(ov: &Override, args: &Args, msg: &str) -> Value {
    json!({"override_id": ov.id, "seed": ov.seed, "step": ov.step, "screen": ov.screen,
           "rl_index": ov.rl_index, "llm_index": ov.llm_index, "n_rollouts": args.rollouts,
           "screen_match": false, "elapsed_s": 0.0, "err": msg})
}

/// Replay one seed's prefix and evaluate its assigned overrides.
fn run_seed(ctx: &Ctx, sp: &SeedSpec, mine: &[Override], emit: &mut dyn FnMut(Value)) {
    let mut pending: BTreeMap<usize, Vec<&Override>> = BTreeMap::new();
    for o in mine {
        pending.entry(o.step).or_default().push(o);
    }
    let base_hash = GameVersion::V0_114_0.run_seed_hash(&sp.seed);
    let mut sim = match Sim::new(&sp.seed) {
        Ok(s) => s,
        Err(e) => {
            for o in mine {
                emit(err_line(o, ctx.args, &format!("new_run: {e}")));
            }
            return;
        }
    };
    let mut fallbacks = 0usize;
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<(), String> {
        while !pending.is_empty() {
            let Some(s) = sim.observe()? else {
                return Err(format!("run ended at step {} before the override", sim.steps));
            };
            let nc = s.f.choices.len();
            let step = sim.steps;
            let here = pending.remove(&step);
            if s.ooc && nc > 1 {
                let mapped = sp.ooc.get(&step).copied();
                if let Some(ovs) = &here {
                    let g = Globals::save();
                    for ov in ovs {
                        eprintln!("fool_cf_eval: {} step {step} ({} cands) x{}", ov.id, nc, ctx.args.rollouts);
                        emit(eval_override(ctx, &sim, &g, &s, ov, base_hash, fallbacks, mapped));
                    }
                    g.restore();
                }
                let act = match mapped.filter(|&i| i < nc) {
                    Some(i) => i,
                    None => {
                        if let Some(o) = here.as_ref().and_then(|v| v.first()) {
                            o.llm_index
                        } else {
                            fallbacks += 1;
                            Sim::greedy(ctx, &s)?.0
                        }
                    }
                };
                sim.step(act)?;
            } else {
                if let Some(ovs) = here {
                    for ov in ovs {
                        let mut r = err_line(ov, ctx.args, &format!(
                            "step {step} is not an OOC decision (kind {}, {nc} cands)", s.f.kind));
                        r["observed_screen"] = json!(s.f.kind);
                        r["prefix_fallbacks"] = json!(fallbacks);
                        emit(r);
                    }
                }
                let act = if s.ooc {
                    0
                } else {
                    let (greedy, probs) = Sim::greedy(ctx, &s)?;
                    sim.combat_pick(ctx, &s, greedy, &probs)
                };
                sim.step(act)?;
            }
            if sim.steps >= ctx.args.max_steps {
                return Err("step cap".into());
            }
        }
        Ok(())
    }));
    let why = match res {
        Ok(Ok(())) => return,
        Ok(Err(e)) => e,
        Err(p) => panic_msg(p.as_ref()),
    };
    for ovs in pending.values() {
        for o in ovs {
            let mut r = err_line(o, ctx.args, &format!("prefix: {why}"));
            r["prefix_fallbacks"] = json!(fallbacks);
            emit(r);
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
        eprintln!("fool_cf_eval: model: {e}");
        std::process::exit(2)
    });
    let spec = load_spec(&args.spec).unwrap_or_else(|e| {
        eprintln!("fool_cf_eval: {e}");
        std::process::exit(2)
    });
    // Shard at the override level: global index (file order) mod M.
    let (si, sm) = args.shard;
    let mut gi = 0usize;
    let mut taken = 0usize;
    let mut plan: Vec<(&SeedSpec, Vec<Override>)> = Vec::new();
    for sp in &spec {
        let mut mine = Vec::new();
        for o in &sp.overrides {
            if gi % sm == si && args.max_overrides.map_or(true, |k| taken < k) {
                mine.push(o.clone());
                taken += 1;
            }
            gi += 1;
        }
        if !mine.is_empty() {
            plan.push((sp, mine));
        }
    }
    eprintln!(
        "fool_cf_eval: shard {si}/{sm}: {taken} of {gi} overrides over {} seeds, {} rollouts, infer {}",
        plan.len(),
        args.rollouts,
        model.backend()
    );
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.out)
        .unwrap_or_else(|e| {
            eprintln!("fool_cf_eval: {}: {e}", args.out.display());
            std::process::exit(2)
        });
    let mut out = std::io::BufWriter::new(file);
    let ctx = Ctx {
        args: &args,
        model: &model,
        ad_cfg: sts2_alphadefect::ad_search::Cfg {
            sims: args.ad_sims,
            width: args.ad_width,
            ..Default::default()
        },
    };
    let t0 = Instant::now();
    let mut done = 0usize;
    for (sp, mine) in &plan {
        let mut emit = |mut v: Value| {
            v["rules"] = json!(if args.rules { "all" } else { "off" });
            v["ad"] = json!(args.ad);
            v["rooms"] = json!(if args.all_rooms { "all" } else { "boss,elite" });
            writeln!(out, "{v}").expect("write");
            out.flush().expect("flush");
            done += 1;
            eprintln!(
                "fool_cf_eval: [{done}/{taken}] {} delta_win={} err={} ({:.0}s)",
                v["override_id"], v["delta_win"], v["err"], t0.elapsed().as_secs_f64()
            );
        };
        run_seed(&ctx, sp, mine, &mut emit);
    }
}
