//! Rules 3 (veto a wasted move, [`crate::rule_veto`]) and 5 (replace an
//! unneeded block card with an attack, [`crate::rule_overblock`]) on the
//! advisor's answer, after the model's pick and the rules before them.
//!
//! [`apply`] is the advisor's one hook (`backend::AlphaDefect::combat`):
//! it runs when no earlier rule changed the pick (no `advice.dominance`,
//! `best` still the model's argmax), veto first, then overblock on the
//! model's move. When one fires, the move it takes instead gets the crown
//! (`best`, `options[].is_best`; every `prob` stays the model's), the plan
//! is the model's greedy plan from that move, `advice.dominance` says why
//! (`{"rule": "veto" | "overblock", ...}`) and the note ends with it.
//! `advice.rules.{veto, overblock}` record every check, `timing_ms.veto` /
//! `timing_ms.overblock` their time.
//! It returns the rebuilt plan's line ([`crate::draw_first::Line`]) when a
//! rule fired, for the fewest-actions pass on the plan
//! ([`crate::rule_noop_select::apply_plan`]).
//!
//! It also names the plan's steps that play a card by identity only (the
//! turn plan's `card_name`, [`crate::symmetry`]) with the advisor's names
//! table when the board had no name for it.

use fool_alphadefect_adapter::Host;
use serde_json::{json, Value};
use sts2_advisor::display_names::Names;
use sts2_advisor::instinct::{combat_form, Pick};
use sts2_advisor::py;
use sts2_advisor::turn_plan::{same_move, step_label, PlanWalk};
use sts2_core::run_manager::RunManager;

use crate::dominance::Verdict;
use crate::model::Model;

/// Which of the two rules run.
#[derive(Clone, Debug)]
pub struct Cfg {
    pub veto: bool,
    pub overblock: bool,
    pub veto_cfg: crate::rule_veto::Cfg,
    pub overblock_cfg: crate::rule_overblock::Cfg,
}

impl Default for Cfg {
    fn default() -> Self {
        Self {
            veto: true,
            overblock: true,
            veto_cfg: crate::rule_veto::Cfg::default(),
            overblock_cfg: crate::rule_overblock::Cfg::default(),
        }
    }
}

impl Cfg {
    /// The live (real-game) advisor's: both off. `STS2_RULES=all` (every
    /// rule, [`crate::backend::live_rules_cfg`]) or `STS2_RULES35=on` turns
    /// both on, `STS2_RULES35=veto` / `overblock` one of them;
    /// `STS2_RULES=off` (every rule) or `STS2_RULES35=off` keeps both off.
    /// `STS2_RULES35_BUDGET_MS` sets both rules' budgets (400 ms and 500 ms
    /// by default). `STS2_VETO_EQUAL=off` turns the veto's fewest-actions
    /// tie-break off (dominated moves only).
    #[must_use]
    pub fn live() -> Self {
        Self::live_from(&crate::backend::process_env)
    }

    /// [`Self::live`] under the environment `env`.
    #[must_use]
    pub fn live_from(env: crate::backend::Env<'_>) -> Self {
        let all = env("STS2_RULES").as_deref() == Some("all");
        let mut c = Self {
            veto: all,
            overblock: all,
            ..Self::default()
        };
        if let Some(ms) = env("STS2_RULES35_BUDGET_MS").and_then(|v| v.parse::<f64>().ok()) {
            c.veto_cfg.budget_ms = ms;
            c.overblock_cfg.budget_ms = ms;
        }
        match env("STS2_RULES35").as_deref() {
            Some("on" | "all") => {
                c.veto = true;
                c.overblock = true;
            }
            Some("off") => {
                c.veto = false;
                c.overblock = false;
            }
            Some("veto") => {
                c.veto = true;
                c.overblock = false;
            }
            Some("overblock") => {
                c.veto = false;
                c.overblock = true;
            }
            _ => {}
        }
        if env("STS2_RULES").as_deref() == Some("off") {
            c.veto = false;
            c.overblock = false;
        }
        if env("STS2_VETO_EQUAL").as_deref() == Some("off") {
            c.veto_cfg.equal = false;
        }
        c
    }
}

/// What the two rules did.
#[derive(Clone, Debug, Default)]
pub struct Out {
    pub veto: Option<crate::rule_veto::VetoOut>,
    pub overblock: Option<crate::rule_overblock::OverOut>,
}

impl Out {
    /// The rule that fired and the host candidate it takes.
    #[must_use]
    pub fn fired(&self) -> Option<(&'static str, usize)> {
        if let Some(p) = self.veto.as_ref().and_then(|v| v.pick) {
            return Some(("veto", p));
        }
        self.overblock
            .as_ref()
            .and_then(|o| o.pick)
            .map(|p| ("overblock", p))
    }

    #[must_use]
    pub fn ms(&self) -> f64 {
        self.veto.as_ref().map_or(0.0, |v| v.ms) + self.overblock.as_ref().map_or(0.0, |o| o.ms)
    }
}

/// The rules at `rm` (the host as it observed it): `probs` the model's
/// policy over the host's candidates, `first` the model's move.
#[must_use]
pub fn run(
    model: &Model,
    host: &Host,
    rm: &RunManager,
    probs: &[f64],
    first: usize,
    cfg: &Cfg,
) -> Out {
    let mut out = Out::default();
    if cfg.veto {
        let v = crate::rule_veto::check(model, host, rm, probs, &cfg.veto_cfg);
        let fired = v.pick.is_some();
        out.veto = Some(v);
        if fired {
            return out;
        }
    }
    if cfg.overblock {
        out.overblock = Some(crate::rule_overblock::check(
            model,
            host,
            rm,
            probs,
            first,
            &cfg.overblock_cfg,
        ));
    }
    out
}

/// The rules on the host's own run (`examples/run_eval`'s `--veto` /
/// `--overblock`): the host candidate to play instead of `first`, if one
/// fired.
#[must_use]
pub fn pick(
    model: &Model,
    host: &Host,
    rm: &RunManager,
    probs: &[f64],
    first: usize,
    cfg: &Cfg,
) -> (Option<usize>, Out) {
    let out = run(model, host, rm, probs, first, cfg);
    (out.fired().map(|(_, c)| c), out)
}

/// Host candidate `c` as a plan step on the request's board (labelled).
pub(crate) fn step_of(host: &Host, wire: &Value, state: &Value, c: usize) -> Option<Value> {
    let a = host.actions().get(c)?;
    let mut s = PlanWalk::new(wire, state)
        .to_step(&combat_form(&sts2_wire::emit::run_action_to_value(a)))?;
    let label = step_label(state, &s);
    s["label"] = json!(label);
    Some(s)
}

fn label_of(host: &Host, wire: &Value, state: &Value, c: usize) -> Value {
    step_of(host, wire, state, c).map_or(Value::Null, |s| s["label"].clone())
}

fn verdict(v: &Verdict) -> Value {
    match v {
        Verdict::Dominant { margin } => json!({"dominant": margin}),
        Verdict::NotDominant { reason } => json!({"not_dominant": reason}),
        Verdict::NotProven { reason } => json!({"not_proven": reason}),
    }
}

fn r1(x: f64) -> Value {
    json!(py::round(x, 1))
}

/// `step` takes the crown: `best` and `options[].is_best`.
pub(crate) fn crown(advice: &mut Value, step: &Value) {
    let Some(options) = advice.get_mut("options").and_then(Value::as_array_mut) else {
        return;
    };
    let Some(at) = options.iter().position(|o| same_move(step, o)) else {
        return;
    };
    for (i, o) in options.iter_mut().enumerate() {
        o["is_best"] = json!(i == at);
    }
    let mut b = serde_json::Map::new();
    for k in ["action", "card_index", "target_index", "ally_index", "slot"] {
        if let Some(x) = step.get(k).filter(|x| !x.is_null()) {
            b.insert(k.into(), x.clone());
        }
    }
    b.insert("label".into(), step["label"].clone());
    advice["best"] = Value::Object(b);
}

/// The plan's identity-only steps ([`crate::symmetry`]) named with
/// `names` where the board had no name (the card id stood in).
pub fn name_steps(plan: &mut [Value], names: &Names) {
    for s in plan {
        let Some(id) = s
            .get("card_name")
            .and_then(Value::as_str)
            .map(str::to_string)
        else {
            continue;
        };
        let (bare, plus) = id.strip_suffix('+').map_or((id.as_str(), ""), |b| (b, "+"));
        if sts2_content::names::card_id_from_str(bare).is_none() {
            continue;
        }
        let shown = names.display_name_str(bare);
        if shown.is_empty() {
            continue;
        }
        let name = format!("{shown}{plus}");
        let label = py::str_of(&s["label"]).replacen(&id, &name, 1);
        s["card_name"] = json!(name);
        s["label"] = json!(label);
    }
}

/// The advisor's hook (module doc). `pick` is the model's read (`best`:
/// the host candidate), the host the run's as it observed `rm`.
#[allow(clippy::too_many_arguments)]
pub fn apply(
    advice: &mut Value,
    timing: &mut Value,
    model: &Model,
    host: &Host,
    rm: &RunManager,
    state: &Value,
    wire: &Value,
    pick: &Pick,
    names: &Names,
) -> Option<crate::draw_first::Line> {
    if let Some(plan) = advice.get_mut("plan").and_then(Value::as_array_mut) {
        name_steps(plan, names);
    }
    let cfg = Cfg::live();
    if !cfg.veto && !cfg.overblock {
        return None;
    }
    // An earlier rule changed the pick: these rules read the model's.
    if advice.get("dominance").is_some_and(|d| !d.is_null()) {
        return None;
    }
    let first = step_of(host, wire, state, pick.best)?;
    if !same_move(&first, &advice["best"]) {
        return None;
    }
    let out = run(model, host, rm, &pick.probs, pick.best, &cfg);
    let mut rec = advice
        .get("rules")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    if let Some(v) = &out.veto {
        timing["veto"] = r1(v.ms);
        rec.insert(
            "veto".into(),
            json!({
                "checked": v.checked.iter().map(|c| json!({
                    "move": label_of(host, wire, state, c.cand),
                    "screen": verdict(&c.screen),
                    "full": c.full.as_ref().map(verdict),
                    "ms": r1(c.ms),
                })).collect::<Vec<_>>(),
                "vetoed": v.vetoed.iter().map(|&c| label_of(host, wire, state, c)).collect::<Vec<_>>(),
                "equal": v.equal,
                "pick": v.pick.map(|c| label_of(host, wire, state, c)),
                "stop": v.stop,
                "ms": r1(v.ms),
            }),
        );
    }
    if let Some(o) = &out.overblock {
        timing["overblock"] = r1(o.ms);
        rec.insert(
            "overblock".into(),
            json!({
                "gated": o.gated,
                "skip": o.skip,
                "tried": o.tried.iter().map(|t| json!({
                    "move": label_of(host, wire, state, t.cand),
                    "verdict": verdict(&t.verdict),
                    "ms": r1(t.ms),
                })).collect::<Vec<_>>(),
                "pick": o.pick.map(|c| label_of(host, wire, state, c)),
                "stop": o.stop,
                "ms": r1(o.ms),
            }),
        );
    }
    advice["rules"] = Value::Object(rec);
    let (rule, c) = out.fired()?;
    let step = step_of(host, wire, state, c)?;
    crown(advice, &step);
    let (mut plan, new_line) = crate::backend::plan_rollout(model, host, rm, state, wire, c, &step)
        .map_or_else(|_| (Vec::new(), None), |o| (o.steps, Some(o.line)));
    if plan.is_empty() {
        plan = vec![step.clone()];
    }
    name_steps(&mut plan, names);
    let line: Vec<Value> = plan.iter().map(|s| s["label"].clone()).collect();
    let (d, note) = if rule == "veto" {
        let v = out.veto.as_ref().expect("fired");
        let vetoed: Vec<Value> = v
            .vetoed
            .iter()
            .map(|&x| label_of(host, wire, state, x))
            .collect();
        // A tie is skipped (fewest actions), a dominated move vetoed.
        let pick_names = |tie: bool| -> Vec<String> {
            vetoed
                .iter()
                .zip(&v.equal)
                .filter(|(_, &e)| e == tie)
                .map(|(n, _)| py::str_of(n))
                .collect()
        };
        let (skipped, worse) = (pick_names(true), pick_names(false));
        let mut parts = Vec::new();
        if !skipped.is_empty() {
            parts.push(format!("skip: {} (no effect)", skipped.join(", ")));
        }
        if !worse.is_empty() {
            parts.push(format!("vetoed: {} (worse)", worse.join(", ")));
        }
        (
            json!({"rule": "veto", "vetoed": vetoed, "equal": v.equal, "margin": v.margin, "line": line}),
            parts.join(" · "),
        )
    } else {
        let o = out.overblock.as_ref().expect("fired");
        let x = py::str_of(&first["label"]);
        let y = py::str_of(&step["label"]);
        (
            json!({"rule": "overblock", "replaced": x, "with": y, "margin": o.margin, "line": line}),
            format!("overblock: {y} instead of {x} (proven no worse)"),
        )
    };
    advice["dominance"] = d;
    advice["plan"] = Value::Array(plan);
    if let Some(n) = advice.get("note").and_then(Value::as_str) {
        advice["note"] = json!(format!("{n} · {note}"));
    }
    new_line
}
