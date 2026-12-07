//! A recorded real-game request log, replayed in order through
//! [`AlphaDefect::advise`]: how many requests the brain failed, whether any
//! index it answered with falls outside the board it was asked about, and how
//! long each answer took.
//!
//! ```text
//! cargo run --profile dev-opt --example replay_requests -- \
//!     --requests requests-YYYYMMDD-HHMMSS.jsonl --model fool_v4_v5000.onnx \
//!     [--json-out report.json] [--data-root SimAdvisor/]
//! ```
//!
//! The log is `SimAdvisor --record-requests`' file. Between requests the
//! messages the server hands the brain or its context are followed as
//! `sts2_advisor::serve` does: `human_action` (the fight mirror and the
//! brain), a rewind, and the end of the run. Not followed: the coach, the
//! run logs, the dropping of a request a newer one overtook, and the search
//! that answers in place of a failed brain. The replay is open loop: each
//! board is the recorded one, whatever this build would have played before.
//!
//! The search switches are read from the environment as the live advisor
//! reads them (`STS2_AD_SEARCH`, `STS2_AD_SEARCH_SIMS`, ...). Latencies are
//! the wall time of `advise` alone, the model already loaded.
//!
//! The exit status is non-zero only when the replay itself could not run.
#![allow(unsafe_code)]

use std::collections::BTreeMap;
use std::ffi::{c_int, c_long};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use serde_json::{json, Map, Value};
use sts2_advisor::advisor_mirror::AdvisorMirror;
use sts2_advisor::display_names::{self, Names};
use sts2_advisor::instinct_advisor::{Context, ExternalBrain, InstinctError};
use sts2_advisor::search::RecommendConfig;
use sts2_advisor::serve;
use sts2_alphadefect::backend::AlphaDefect;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const MI_OPTION_PURGE_DELAY: c_int = 15;

extern "C" {
    fn mi_option_set(option: c_int, value: c_long);
}

/// `SimAdvisor`'s command-line defaults (`--sims`, `--boss-sims`, `--threads`).
const SIMS: u32 = 4000;
const BOSS_SIMS: u32 = 16000;
const THREADS: u32 = 4;

struct Args {
    requests: PathBuf,
    model: PathBuf,
    json_out: Option<PathBuf>,
    data_root: Option<PathBuf>,
}

const USAGE: &str =
    "usage: replay_requests --requests PATH --model ONNX [--json-out PATH] [--data-root DIR]";

fn args() -> Result<Args, String> {
    let (mut requests, mut model, mut json_out, mut data_root) = (None, None, None, None);
    let mut it = std::env::args_os().skip(1);
    while let Some(flag) = it.next() {
        let slot = match flag.to_str() {
            Some("--requests") => &mut requests,
            Some("--model") => &mut model,
            Some("--json-out") => &mut json_out,
            Some("--data-root") => &mut data_root,
            _ => return Err(format!("unknown argument {flag:?}\n{USAGE}")),
        };
        let value = it
            .next()
            .ok_or_else(|| format!("{flag:?} needs a value\n{USAGE}"))?;
        *slot = Some(PathBuf::from(value));
    }
    Ok(Args {
        requests: requests.ok_or(USAGE)?,
        model: model.ok_or(USAGE)?,
        json_out,
        data_root,
    })
}

/// Which of the three latency groups a request belongs to.
fn group(state: &Value, advice_for: &str) -> &'static str {
    match advice_for {
        "combat_action" => "combat_turn",
        "card_select" if !state["combat"].is_null() => "combat_choice",
        "card_reward" if sts2_advisor::screen_advice::is_fight_offer(state) => "combat_choice",
        _ => "out_of_combat",
    }
}

fn list<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    v[key].as_array().map_or(&[], Vec::as_slice)
}

/// The indices a screen's options go by: each entry's own `index`, else its
/// position.
fn screen_indices(state: &Value, advice_for: &str) -> Vec<i64> {
    let key = match advice_for {
        "map_select" => "nodes",
        "card_select" | "card_reward" => "cards",
        "card_bundle" => "bundles",
        _ => "options",
    };
    list(state, key)
        .iter()
        .zip(0i64..)
        .map(|(o, i)| o["index"].as_i64().unwrap_or(i))
        .collect()
}

/// One index in an answer that the board it answers cannot resolve.
struct Bad {
    /// `card_index`, `target_index`, `unhittable_target`, `slot` or `index`.
    kind: &'static str,
    detail: String,
}

/// Check one move (`best`, an `options[]` row or a `plan[]` step) of a combat
/// answer, as the mod resolves it: `card_index` into `hand`, `target_index`
/// into `enemies` (which must be hittable), `slot` a belt slot holding a
/// potion. A later plan step's `card_index` counts on the hand of its own
/// moment, so only `now` moves check the card, the slot and the target's life.
fn check_move(state: &Value, mv: &Value, place: &str, now: bool, bad: &mut Vec<Bad>) {
    let enemies = list(state, "enemies");
    let out = |field: &str, size: usize| {
        mv[field]
            .as_i64()
            .filter(|&i| i < 0 || usize::try_from(i).is_ok_and(|i| i >= size))
    };
    let mut push = |kind: &'static str, detail: String| {
        bad.push(Bad {
            kind,
            detail: format!("{place}: {detail}"),
        });
    };
    if let Some(i) = out("target_index", enemies.len()) {
        push("target_index", format!("{i} of {} enemies", enemies.len()));
    } else if now {
        let target = mv["target_index"]
            .as_u64()
            .and_then(|i| usize::try_from(i).ok())
            .and_then(|i| enemies.get(i));
        if let Some(e) = target.filter(|e| {
            e["is_alive"].as_bool() == Some(false) || e["is_hittable"].as_bool() == Some(false)
        }) {
            push("unhittable_target", format!("{}", e["id"]));
        }
    }
    if !now {
        return;
    }
    let hand = list(state, "hand").len();
    if let Some(i) = out("card_index", hand) {
        push("card_index", format!("{i} of {hand} cards"));
    }
    if let Some(slot) = mv["slot"].as_i64() {
        let held = list(state, "potions")
            .iter()
            .any(|p| p["slot"].as_i64() == Some(slot) && p["empty"].as_bool() != Some(true));
        if !held {
            push("slot", format!("{slot} holds no potion"));
        }
    }
}

/// Every unresolvable index of one answer.
fn check_advice(state: &Value, advice_for: &str, combat: bool, advice: &Value) -> Vec<Bad> {
    let mut bad = Vec::new();
    if combat && advice_for == "combat_action" {
        check_move(state, &advice["best"], "best", true, &mut bad);
        for (i, o) in list(advice, "options").iter().enumerate() {
            check_move(state, o, &format!("options[{i}]"), true, &mut bad);
        }
        for (i, s) in list(advice, "plan").iter().enumerate() {
            check_move(state, s, &format!("plan[{i}]"), i == 0, &mut bad);
        }
        return bad;
    }
    // A screen (an in-fight choice included): option indices.
    let valid = screen_indices(state, advice_for);
    let mut rows = vec![("best".to_string(), &advice["best"])];
    rows.extend(
        list(advice, "options")
            .iter()
            .enumerate()
            .map(|(i, o)| (format!("options[{i}]"), o)),
    );
    for (place, row) in rows {
        // `skip` is not one of the listed options: the mod clicks past them.
        if row["action"].as_str() == Some("skip") {
            continue;
        }
        for (kind, field) in [("index", "index"), ("card_index", "card_index")] {
            if let Some(i) = row[field].as_i64().filter(|i| !valid.contains(i)) {
                bad.push(Bad {
                    kind,
                    detail: format!("{place}: {i} not among {valid:?}"),
                });
            }
        }
    }
    bad
}

/// Nearest-rank percentiles of `ms`.
fn latency(ms: &[f64]) -> Value {
    if ms.is_empty() {
        return json!({"n": 0});
    }
    let mut v = ms.to_vec();
    v.sort_by(f64::total_cmp);
    let r = |x: f64| (x * 10.0).round() / 10.0;
    let at = |p: usize| r(v[(v.len() * p).div_ceil(100).max(1) - 1]);
    #[allow(clippy::cast_precision_loss)]
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    json!({
        "n": v.len(), "mean": r(mean), "p50": at(50), "p95": at(95), "p99": at(99),
        "max": r(v[v.len() - 1]),
    })
}

#[derive(Default)]
struct Report {
    requests: usize,
    by_advice_for: BTreeMap<String, usize>,
    failures: Vec<Value>,
    index_errors: BTreeMap<&'static str, usize>,
    index_error_list: Vec<Value>,
    latency: BTreeMap<String, Vec<f64>>,
    search: BTreeMap<&'static str, usize>,
    /// Per request, in order: what was answered.
    answers: Vec<Value>,
}

/// What the server keeps between messages, as far as the brain reads it.
struct Server {
    brain: AlphaDefect,
    names: Names,
    cfg: RecommendConfig,
    mirror: AdvisorMirror,
    session: Map<String, Value>,
    report: Report,
}

impl Server {
    fn message(&mut self, line: usize, msg: &Value) {
        match msg["type"].as_str() {
            Some("advice_request") => self.request(line, msg),
            Some("human_action") => {
                self.mirror.on_world_action(msg);
                self.brain.on_human_action(msg);
            }
            Some(t @ ("snapshot_restored" | "combat_undone")) => {
                self.mirror.on_rewind(&msg["type"]);
                self.brain.reset(t);
            }
            Some("game_over" | "run_complete") => {
                self.mirror.drop_fight("run over");
                self.brain.reset("run over");
                self.session.clear();
            }
            _ => {}
        }
    }

    fn request(&mut self, line: usize, msg: &Value) {
        let advice_for = msg["advice_for"]
            .as_str()
            .filter(|s| !s.is_empty())
            .unwrap_or("combat_action")
            .to_string();
        let mut state = msg.clone();
        state["type"] = json!(advice_for);
        sts2_advisor::i18n::set_language(msg["language"].as_str());
        self.session
            .insert("game_version".into(), msg["game_version"].clone());
        let sims = if state["room_type"].as_str() == Some("Boss") {
            BOSS_SIMS
        } else {
            SIMS
        };
        let cfg = serve::fight_search_cfg(&self.cfg, &state);
        let group = group(&state, &advice_for);
        let mut log = Vec::new();
        let plays = self.brain.plays(&state);
        let t0 = Instant::now();
        let out = if plays {
            self.brain.advise(
                &state,
                &advice_for,
                Context {
                    names: &self.names,
                    cfg: Some(&cfg),
                    mirror: Some(&mut self.mirror),
                    session: Some(&mut self.session),
                    sims: Some(sims),
                },
                &mut log,
            )
        } else {
            Err(InstinctError::Unavailable(
                "the brain does not play this run".into(),
            ))
        };
        let ms = t0.elapsed().as_secs_f64() * 1000.0;

        let r = &mut self.report;
        r.requests += 1;
        if r.requests.is_multiple_of(100) {
            eprintln!("replay_requests: {} requests", r.requests);
        }
        *r.by_advice_for.entry(advice_for.clone()).or_default() += 1;
        for key in ["all", group, &advice_for] {
            r.latency.entry(key.to_string()).or_default().push(ms);
        }
        let place = json!({
            "line": line, "request_id": msg["request_id"], "advice_for": advice_for,
            "floor": msg["floor"],
        });
        let with = |extra: Value| {
            let mut v = place.clone();
            if let (Some(v), Some(e)) = (v.as_object_mut(), extra.as_object()) {
                v.extend(e.clone());
            }
            v
        };
        let advice = match out {
            Ok(a) => a,
            Err(e) => {
                let why = e.to_string();
                r.failures
                    .push(with(json!({"why": "instinct_unavailable", "error": why})));
                r.answers
                    .push(with(json!({"ms": ms, "error": e.to_string()})));
                return;
            }
        };
        if !advice["best"].is_object() {
            r.failures.push(with(json!({
                "why": "no_best", "note": advice["note"], "hand_back": advice["hand_back"],
            })));
        }
        for b in check_advice(&state, &advice_for, group == "combat_turn", &advice) {
            *r.index_errors.entry(b.kind).or_default() += 1;
            r.index_error_list
                .push(with(json!({"kind": b.kind, "detail": b.detail})));
        }
        if let Some(ran) = advice["search"]["ran"].as_bool() {
            let key = match (ran, advice["search"]["changed"].as_bool()) {
                (false, _) => "skipped",
                (true, Some(true)) => "ran_changed",
                (true, _) => "ran_kept",
            };
            *r.search.entry(key).or_default() += 1;
            let key = if ran {
                "combat_turn_ad_search"
            } else {
                "combat_turn_search_skipped"
            };
            r.latency.entry(key.to_string()).or_default().push(ms);
        } else if group == "combat_turn" {
            r.latency
                .entry("combat_turn_no_search".to_string())
                .or_default()
                .push(ms);
        }
        r.answers.push(with(json!({
            "ms": ms, "best": advice["best"], "timing_ms": advice["timing_ms"],
            "search": advice["search"]["ran"],
        })));
    }
}

fn run() -> Result<(), String> {
    let args = args()?;
    let text = std::fs::read_to_string(&args.requests)
        .map_err(|e| format!("{}: {e}", args.requests.display()))?;
    // As the AlphaDefect `SimAdvisor` and its server set the engine up.
    serve::install_engine();
    sts2_core::event_log::arm_new_combats(true);
    let brain = AlphaDefect::new(args.model.clone());
    let t0 = Instant::now();
    brain.model(&mut Vec::new())?;
    let load_s = t0.elapsed().as_secs_f64();
    let mut server = Server {
        brain,
        names: args
            .data_root
            .as_deref()
            .map_or_else(Names::default, display_names::load),
        cfg: RecommendConfig {
            sims: SIMS,
            threads: THREADS,
            hidden_info: serve::HONEST_HIDDEN_INFO.into(),
            c_puct: Some(serve::HONEST_C_PUCT),
            draw_widening_c: Some(serve::HONEST_DRAW_WIDENING_C),
            ..RecommendConfig::default()
        },
        mirror: AdvisorMirror::new(true, false),
        session: Map::new(),
        report: Report::default(),
    };
    let t0 = Instant::now();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let msg: Value = serde_json::from_str(line).map_err(|e| format!("line {}: {e}", i + 1))?;
        server.message(i + 1, &msg);
    }
    let r = &server.report;
    if r.requests == 0 {
        return Err(format!("no advice_request in {}", args.requests.display()));
    }
    let env: BTreeMap<String, String> = std::env::vars()
        .filter(|(k, _)| k.starts_with("STS2_"))
        .collect();
    let latency: Map<String, Value> = r
        .latency
        .iter()
        .map(|(k, v)| (k.clone(), latency(v)))
        .collect();
    let summary = json!({
        "requests_file": args.requests.display().to_string(),
        "model": args.model.display().to_string(),
        "env": env,
        "model_load_s": (load_s * 10.0).round() / 10.0,
        "replay_s": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
        "advice_requests": r.requests,
        "by_advice_for": r.by_advice_for,
        "brain_failures": r.failures.len(),
        "failures": r.failures,
        "out_of_range": {
            "target_index": r.index_errors.get("target_index").copied().unwrap_or(0),
            "card_index": r.index_errors.get("card_index").copied().unwrap_or(0),
            "unhittable_target": r.index_errors.get("unhittable_target").copied().unwrap_or(0),
            "slot": r.index_errors.get("slot").copied().unwrap_or(0),
            "index": r.index_errors.get("index").copied().unwrap_or(0),
        },
        "out_of_range_list": r.index_error_list,
        "ad_search": r.search,
        "latency_ms": latency,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
    );
    if let Some(path) = &args.json_out {
        let mut full = summary;
        full["answers"] = Value::Array(r.answers.clone());
        std::fs::write(path, format!("{full}\n"))
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(())
}

fn main() -> ExitCode {
    // SAFETY: as `SimAdvisor`'s `main`: an in-range option index, set before
    // any other thread exists.
    unsafe { mi_option_set(MI_OPTION_PURGE_DELAY, -1) };
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("replay_requests: {e}");
            ExitCode::FAILURE
        }
    }
}
