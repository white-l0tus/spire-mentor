//! `--dump-ad-trace FILE`: one JSON line per AD search root, with every root
//! candidate's return in every world it was simulated in. Candidates share
//! the world seeds, so `scripts/analyze_ad_trace_gate0.py` can pair them.
//!
//! A line:
//!
//! ```text
//! {"v":1,"seed":"W1_0","step":57,"dec_seed":123,"floor":48,"act":2,
//!  "room_type":"Boss","boss3_first":true,"hp":40,"max_hp":75,"n_potions":1,
//!  "greedy_idx":0,"chosen_idx":2,"changed":true,"lam":0.06,"min_visits":4,
//!  "sims":32,"k":4,
//!  "candidates":[{"action_idx":0,"prior":0.61,"seeds":[0,1],"values":[0.41,0.39]}]}
//! ```
//!
//! `act` counts from 0 (frame header 6), `step` is the run's decision count,
//! a world's seed is `dec_seed + seeds[i]` (wrapping), a candidate's `prior`
//! is the search's (merged over equal actions), and `greedy_idx` is the
//! model's move as the index of its candidate. Roots the search settles
//! without simulations (one candidate, `--ad-opt`'s kill) have no line. A
//! run restarted after a kill repeats its lines: the last of a
//! `(seed, step)` counts.

use std::io::Write as _;
use std::path::Path;
use std::sync::Mutex;

use fool_alphadefect_adapter::obs::Frame;
use serde_json::{json, Value};
use sts2_alphadefect::ad_search::{
    effective_keys, first_index_eff, frame_keys, prior_eff, search, search_with_trace, Cfg, Eval,
    FightCtx, Key, Out, RootReturns, Worlds,
};

/// The trace file, shared by `--concurrent`'s threads: a line per write.
pub struct Sink(Mutex<std::fs::File>);

impl Sink {
    /// Open for appending, past a line a killed process cut off.
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let cut = std::fs::read(path).is_ok_and(|b| b.last().is_some_and(|&c| c != b'\n'));
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        if cut {
            f.write_all(b"\n")?;
        }
        Ok(Self(Mutex::new(f)))
    }

    fn write(&self, rec: &Value) {
        let line = format!("{rec}\n");
        self.0
            .lock()
            .expect("a worker failed to write")
            .write_all(line.as_bytes())
            .expect("ad trace file");
    }
}

/// What the line says about the root beyond the search itself.
pub struct Root<'a> {
    pub seed: &'a str,
    pub step: usize,
    pub floor: i32,
    pub act: i32,
    pub room_type: &'a str,
    pub hp: i32,
    pub max_hp: i32,
    pub n_potions: usize,
}

/// [`search`], its root written to `sink` if there is one.
#[allow(clippy::too_many_arguments)]
pub fn traced_search<'a, WS: Worlds, E: Eval>(
    sink: Option<&Sink>,
    at: impl FnOnce() -> Root<'a>,
    worlds: &mut WS,
    eval: &E,
    frame: &Frame,
    p: &[f64],
    dec_seed: u32,
    ctx: FightCtx,
    cfg: &Cfg,
) -> Result<Out, String> {
    let Some(sink) = sink else {
        return search(worlds, eval, frame, p, dec_seed, ctx, cfg);
    };
    let mut returns = RootReturns::new();
    let out = search_with_trace(
        worlds,
        eval,
        frame,
        p,
        dec_seed,
        ctx,
        cfg,
        Some(&mut returns),
    )?;
    if !returns.is_empty() {
        sink.write(&record(
            &at(),
            worlds,
            frame,
            p,
            dec_seed,
            ctx,
            cfg,
            &out,
            returns,
        ));
    }
    Ok(out)
}

/// Seven decimals: more than the model's f32 values hold, in short lines.
fn short(x: f64) -> f64 {
    (x * 1e7).round() / 1e7
}

#[allow(clippy::too_many_arguments)]
fn record<WS: Worlds>(
    at: &Root<'_>,
    worlds: &WS,
    frame: &Frame,
    p: &[f64],
    dec_seed: u32,
    ctx: FightCtx,
    cfg: &Cfg,
    out: &Out,
    mut returns: RootReturns,
) -> Value {
    // The root's actions as the search saw them.
    let red = if cfg.opt { worlds.reduce(None) } else { None };
    let eff = effective_keys(&frame_keys(frame), red.as_ref());
    let first = first_index_eff(&eff);
    let prior = prior_eff(p, &eff, cfg.opt);
    let index = |k: &Key| first.iter().find(|x| x.0 == *k).map_or(0, |x| x.1);
    // The model's move; a masked one stands down as in the search.
    let top = (1..p.len()).fold(0, |b, i| if p[i] > p[b] { i } else { b });
    let greedy = match &eff[top] {
        Some(k) => index(k),
        None => {
            first
                .iter()
                .fold(None::<&(_, usize)>, |b, x| match b {
                    Some(b) if prior[&x.0] <= prior[&b.0] => Some(b),
                    _ => Some(x),
                })
                .expect("an action is left")
                .1
        }
    };
    returns.sort_by_key(|(i, _)| out.cands.iter().position(|c| c == i));
    let candidates: Vec<Value> = returns
        .into_iter()
        .map(|(i, mut worlds)| {
            worlds.sort_by_key(|&(seed, _)| seed.wrapping_sub(dec_seed));
            let pr = eff[i].as_ref().map_or(0.0, |k| prior[k]);
            json!({
                "action_idx": i,
                "prior": short(pr),
                "seeds": worlds.iter().map(|x| x.0.wrapping_sub(dec_seed)).collect::<Vec<_>>(),
                "values": worlds.iter().map(|x| short(x.1)).collect::<Vec<_>>(),
            })
        })
        .collect();
    json!({
        "v": 1,
        "seed": at.seed,
        "step": at.step,
        "dec_seed": dec_seed,
        "floor": at.floor,
        "act": at.act,
        "room_type": at.room_type,
        "boss3_first": ctx.boss3_first,
        "hp": at.hp,
        "max_hp": at.max_hp,
        "n_potions": at.n_potions,
        "greedy_idx": greedy,
        "chosen_idx": out.best,
        "changed": out.best != greedy,
        "lam": cfg.lam,
        "min_visits": cfg.min_visits,
        "sims": cfg.sims,
        "k": cfg.k,
        "candidates": candidates,
    })
}
