//! AD search in the live advisor: after every combat rule, a Boss or Elite
//! fight decision the model is unsure of is searched
//! ([`crate::ad_search`], 32 simulations through tract), and a move the
//! search prefers takes the crown.
//!
//! - It runs only where no rule changed the move or proved a lethal line:
//!   a proven move stands, the search is a value judgement.
//! - The panel marks it apart from the proven rules: the note says
//!   "AD search", `advice.search` holds the root's Q values and visits.
//! - `STS2_AD_SEARCH=off` turns it off; `STS2_AD_SEARCH_SIMS` sets the
//!   simulations (default 32); `STS2_AD_SEARCH_ROOMS=all` searches every
//!   fight (default Boss and Elite, as measured);
//!   `STS2_AD_SEARCH_OPT=on|1` turns on the sound action-set reductions
//!   ([`crate::ad_opt`]: S-2, E-1, P-6, S-7; default off, the measured
//!   search).
//!
//! Measured on W1 0–9999 (v36500, Rust engine, the shared GPU server):
//! search alone +7.2pp over greedy, every rule plus search +6.4pp over
//! every rule (interim, `plan_ad_search_rust_port.md` §8).

use std::time::Instant;

use fool_alphadefect_adapter::obs::{Frame, TOK_PRIV};
use fool_alphadefect_adapter::Host;
use serde_json::{json, Value};
use sts2_advisor::display_names::Names;
use sts2_advisor::py;
use sts2_core::run_manager::RunManager;
use sts2_core::runstate::RoomType;

use crate::ad_search::{self, Cfg, FightCtx};
use crate::backend::Read;
use crate::model::Model;
use crate::rules35::{crown, name_steps, step_of};

/// The rule 1b check's budget ([`crate::backend::hold_pick`]).
pub const HOLD_BUDGET_MS: f64 = 300.0;

/// The live switches.
#[derive(Clone, Debug)]
pub struct Live {
    pub on: bool,
    pub all_rooms: bool,
    pub cfg: Cfg,
}

impl Live {
    #[must_use]
    pub fn from_env() -> Self {
        let var = |k: &str| std::env::var(k).ok();
        Self {
            on: var("STS2_AD_SEARCH").is_none_or(|v| v != "off" && v != "0"),
            all_rooms: var("STS2_AD_SEARCH_ROOMS").is_some_and(|v| v == "all"),
            cfg: Cfg {
                sims: var("STS2_AD_SEARCH_SIMS")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(32),
                opt: var("STS2_AD_SEARCH_OPT").is_some_and(|v| v == "on" || v == "1"),
                ..Cfg::default()
            },
        }
    }
}

/// The frame the model read (the request's own encoding).
pub(crate) fn frame_of(read: &Read) -> Frame {
    let mut f = Frame::default();
    for (d, s) in f.header.iter_mut().zip(&read.frame.header) {
        *d = *s;
    }
    f.ti.clone_from(&read.frame.ti);
    f.tf.clone_from(&read.frame.tf);
    f.tp = vec![0.0; read.frame.ti.len() / fool_alphadefect_adapter::obs::TOK_INTS * TOK_PRIV];
    f.ci.clone_from(&read.frame.ci);
    f.cf.clone_from(&read.frame.cf);
    f
}

/// A seed per position: the same request searches the same worlds.
pub(crate) fn position_seed(f: &Frame) -> u32 {
    let mut b: Vec<u8> = Vec::new();
    for x in f.header.iter().chain(&f.ti).chain(&f.ci) {
        b.extend_from_slice(&x.to_le_bytes());
    }
    for x in &f.tf {
        b.extend_from_slice(&x.to_bits().to_le_bytes());
    }
    ad_search::crc32(&b) & 0x3FFF_FFFF
}

/// Whether a rule settled this decision: it changed the move, or proved
/// a lethal line (whose first move may be the model's own).
fn settled(advice: &Value) -> bool {
    advice.get("dominance").is_some_and(|d| !d.is_null())
        || advice.get("reordered").is_some_and(|d| !d.is_null())
        || advice
            .pointer("/rules/lethal/fired")
            .and_then(Value::as_bool)
            .unwrap_or(false)
}

/// Search the position and crown the search's move if it differs
/// (`advice` as the rules left it).
#[allow(clippy::too_many_arguments)]
pub fn apply(
    advice: &mut Value,
    timing: &mut Value,
    model: &Model,
    host: &Host,
    rm: &RunManager,
    state: &Value,
    wire: &Value,
    read: &Read,
    room: RoomType,
    names: &Names,
    hold: Option<&[crate::draw_first::Taken]>,
) {
    let live = Live::from_env();
    if !live.on || settled(advice) {
        return;
    }
    if !live.all_rooms && !matches!(room, RoomType::Boss | RoomType::Elite) {
        return;
    }
    if rm.combat.as_ref().is_none_or(|c| c.is_over) {
        return;
    }
    let probs = read.out.probs();
    let greedy = read.out.argmax();
    // The crown must still be the model's own move.
    let Some(first) = step_of(host, wire, state, greedy) else {
        return;
    };
    if !sts2_advisor::turn_plan::same_move(&first, &advice["best"]) {
        return;
    }
    if probs.len() < 2 || !ad_search::gated(&probs, &live.cfg) {
        advice["search"] = json!({"ran": false, "why": "model sure"});
        return;
    }
    let root = frame_of(read);
    let ctx = FightCtx {
        boss3_first: room == RoomType::Boss
            && root.header[ad_search::hdr::ACT] == 2
            && !rm.run_state.at_second_boss_point(),
        floor0: root.header[ad_search::hdr::FLOOR],
    };
    let t0 = Instant::now();
    let got = {
        let mut ws = crate::ad_world::EngineWorlds::new(rm, host);
        ad_search::search(
            &mut ws,
            model,
            &root,
            &probs,
            position_seed(&root),
            ctx,
            &live.cfg,
        )
    };
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    timing["ad_search"] = json!(py::round(ms, 1));
    let o = match got {
        Ok(o) => o,
        Err(e) => {
            advice["search"] = json!({"ran": false, "why": e});
            return;
        }
    };
    let label =
        |c: usize| step_of(host, wire, state, c).map_or(Value::Null, |s| s["label"].clone());
    advice["search"] = json!({
        "ran": true,
        "changed": o.changed,
        "pick": label(o.best),
        "model": label(o.greedy),
        "q": o.q.iter().map(|(c, q, n)| json!({"move": label(*c), "q": py::round(*q, 3), "visits": n})).collect::<Vec<_>>(),
        "sims": o.sims, "nodes": o.nodes, "chance": o.chance, "errors": o.errors,
        "opt": live.cfg.opt, "kill": o.kill, "merged": o.merged, "masked": o.masked,
        "ms": py::round(ms, 1),
    });
    if !o.changed {
        if o.sims > 0 {
            add_note(
                advice,
                &format!("AD search: model move kept ({} sims)", o.sims),
            );
        }
        return;
    }
    // Rule 1b: the model's own line wins this turn; the search's move
    // replaces it only when that win is not proven better.
    if let Some(margin) = hold
        .and_then(|h| crate::backend::hold_pick(model, host, rm, h, o.best, HOLD_BUDGET_MS).ok())
    {
        advice["search"]["held"] = json!(margin);
        add_note(
            advice,
            "AD search overruled: the model's line wins this turn (proven better)",
        );
        return;
    }
    let Some(step) = step_of(host, wire, state, o.best) else {
        return;
    };
    crown(advice, &step);
    let mut plan = crate::backend::plan_rollout(model, host, rm, state, wire, o.best, &step)
        .map_or_else(|_| Vec::new(), |p| p.steps);
    if plan.is_empty() {
        plan = vec![step.clone()];
    }
    name_steps(&mut plan, names);
    advice["plan"] = Value::Array(plan);
    let note = format!(
        "AD search: {} instead of {} ({})",
        py::str_of(&step["label"]),
        py::str_of(&first["label"]),
        if o.kill {
            "S-7 potion-free win".to_string()
        } else {
            format!("{} sims", o.sims)
        }
    );
    add_note(advice, &note);
}

pub(crate) fn add_note(advice: &mut Value, note: &str) {
    if let Some(n) = advice.get("note").and_then(Value::as_str) {
        advice["note"] = json!(format!("{n} · {note}"));
    }
}
