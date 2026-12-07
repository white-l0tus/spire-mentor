//! DFB W0-5: the live kit's shadow frames (G0) against the frame lane's
//! contract and against the advisor's own rebuild of the same boards.
//!
//! Inputs stay out of the repository; without them the test returns early.
//!
//! - `STS2_G0_FRAMES`: the mod's `frames-*.jsonl` (`type: frame` records).
//! - `STS2_G0_REQUESTS`: the same game's `requests-*.jsonl`.
//! - `STS2_G0_MANIFEST`: the model manifest the lane checks against.
//! - `STS2_AD_LIVE_MODEL` (optional): the ONNX; with it every request is
//!   also answered twice, the old way and on the frame lane, and the two
//!   fight answers are compared.
//! - `STS2_G0_REPORT` (optional): where to write the JSON report.
//!
//! Asserts: every frame decodes losslessly and passes `C-IN`; with the
//! model, every lane answer's contract is ok.

use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

use serde_json::{json, Value};
use sts2_advisor::display_names::Names;
use sts2_advisor::instinct_advisor::{Context, ExternalBrain};
use sts2_alphadefect::backend::AlphaDefect;
use sts2_alphadefect::live::{
    frame_codec, gate,
    sync::{ActionKey, EntityMap},
    wire::{FrameReq, Manifest},
    Lane,
};

fn lines(path: &str) -> Vec<Value> {
    std::fs::read_to_string(path)
        .expect("readable")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("json"))
        .collect()
}

fn pct(xs: &mut [f64], q: f64) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    xs.sort_by(f64::total_cmp);
    xs[((xs.len() - 1) as f64 * q).round() as usize]
}

#[test]
#[allow(clippy::too_many_lines)]
fn the_g0_frames_pass_the_contract_and_meet_the_rebuild() {
    let (Ok(frames_path), Ok(reqs_path), Ok(man_path)) = (
        std::env::var("STS2_G0_FRAMES"),
        std::env::var("STS2_G0_REQUESTS"),
        std::env::var("STS2_G0_MANIFEST"),
    ) else {
        eprintln!("STS2_G0_FRAMES / STS2_G0_REQUESTS / STS2_G0_MANIFEST unset: skipped");
        return;
    };
    let manifest: Value = serde_json::from_str(&std::fs::read_to_string(&man_path).unwrap()).unwrap();
    let lane = Lane::new(Manifest::of(&manifest).expect("a manifest")).expect("the lane starts");
    assert!(lane.track_b().is_ok(), "the linked encoder is the model's");

    // 1. Decode and C-IN, every frame.
    let mut by_state: HashMap<i64, Value> = HashMap::new();
    let (mut n, mut lossless, mut admitted) = (0, 0, 0);
    let mut refusals: Vec<Value> = Vec::new();
    let mut notes: BTreeMap<String, usize> = BTreeMap::new();
    let mut no_b = 0;
    let mut decode_us: Vec<f64> = Vec::new();
    for rec in lines(&frames_path).into_iter().filter(|r| r["type"] == "frame") {
        n += 1;
        let fr = &rec["frame"];
        let t0 = Instant::now();
        let req = FrameReq::of(fr, None).expect("a frame object");
        let bytes = frame_codec::b64_decode(&req.b64).expect("base64");
        let f = frame_codec::decode(&bytes).expect("a frame");
        if frame_codec::encode(&f) == bytes && frame_codec::b64_encode(&bytes) == req.b64 {
            lossless += 1;
        }
        match lane.admit(&req) {
            Ok(adm) => {
                decode_us.push(t0.elapsed().as_secs_f64() * 1e6);
                admitted += 1;
                if !adm.no_track_b.is_empty() {
                    no_b += 1;
                }
                for v in &adm.notes {
                    *notes.entry(format!("{} {}", v.id, v.why)).or_default() += 1;
                }
            }
            Err(vs) => refusals.push(json!({"state_id": rec["state_id"], "violations":
                vs.iter().map(|v| json!([v.id, v.why])).collect::<Vec<_>>()})),
        }
        by_state.insert(rec["state_id"].as_i64().unwrap(), rec);
    }
    eprintln!("frames {n}: lossless {lossless}, C-IN admitted {admitted}, C-IN-5 no track B {no_b}");
    eprintln!("notes {notes:?}");

    // 2. The rebuild's root against the kit's frame, without the model.
    let requests: Vec<Value> = lines(&reqs_path)
        .into_iter()
        .filter(|r| r["type"] == "advice_request")
        .collect();
    let probe = AlphaDefect::new("/nonexistent/model.onnx".into());
    let (mut probed, mut paired, mut zero) = (0, 0, 0);
    let mut fails: BTreeMap<String, usize> = BTreeMap::new();
    let mut cells: Vec<f64> = Vec::new();
    let mut cols: BTreeMap<String, usize> = BTreeMap::new();
    let mut hdr: BTreeMap<usize, usize> = BTreeMap::new();
    let (mut same_records, mut same_counts) = (0, 0);
    let mut per_frame: Vec<Value> = Vec::new();
    for state in &requests {
        let advice_for = state["advice_for"].as_str().unwrap_or("");
        let sid = state["state_id"].as_str().and_then(|s| s.parse().ok()).or_else(|| state["state_id"].as_i64());
        let rec = sid.and_then(|s| by_state.get(&s));
        if advice_for != "combat_action" || rec.is_none() {
            probe.note_request(state, advice_for);
            continue;
        }
        let rec = rec.unwrap();
        let req = FrameReq::of(&rec["frame"], None).unwrap();
        let cs = frame_codec::decode(&frame_codec::b64_decode(&req.b64).unwrap()).unwrap();
        let p = match probe.live_probe(state) {
            Ok(p) => p,
            Err(e) => {
                *fails.entry(format!("probe: {}", e.chars().take(80).collect::<String>())).or_default() += 1;
                continue;
            }
        };
        probed += 1;
        let map = EntityMap::of_board(state).unwrap();
        let keys: Vec<ActionKey> = req.handles.iter().map(|h| map.key_of_handle(h)).collect();
        let order = match gate::bijection(&p.keys, &keys) {
            Ok(o) => {
                paired += 1;
                Some(o)
            }
            Err(f) => {
                *fails.entry(f.reason().to_string()).or_default() += 1;
                per_frame.push(json!({"state_id": sid, "gate": f.to_value()}));
                None
            }
        };
        let d = gate::frame_diff(&p.frame, &cs, order.as_deref());
        if d.is_zero() {
            zero += 1;
        }
        if d.same_records {
            same_records += 1;
        }
        if d.tokens.0 == d.tokens.1 && d.cands.0 == d.cands.1 {
            same_counts += 1;
        }
        cells.push((d.tok_cells + d.cand_cells) as f64);
        for ((k, c), m) in &d.by_col {
            *cols.entry(format!("tok{k}:{c}")).or_default() += m;
        }
        for h in &d.header {
            *hdr.entry(*h).or_default() += 1;
        }
        if !d.is_zero() {
            per_frame.push(json!({"state_id": sid, "diff": d.to_value()}));
        }
    }
    let mut top: Vec<(String, usize)> = cols.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1));
    let shadow = json!({
        "probed": probed, "bijection": paired, "gate_fails": fails,
        "zero_diff": zero, "same_counts": same_counts, "same_records": same_records,
        "cells_p50": pct(&mut cells.clone(), 0.5), "cells_p90": pct(&mut cells.clone(), 0.9),
        "cells_max": cells.iter().copied().fold(0.0, f64::max),
        "header_diffs": hdr, "top_cols": top.iter().take(20).collect::<Vec<_>>(),
    });
    eprintln!("shadow {shadow}");

    // 3. With the model: the old answer against the lane's.
    let mut lane_report = Value::Null;
    if let Ok(model) = std::env::var("STS2_AD_LIVE_MODEL") {
        let old = AlphaDefect::new(model.clone().into());
        let new = AlphaDefect::new(model.into());
        let names = Names::default();
        let ctx = || Context { names: &names, cfg: None, mirror: None, session: None, sims: None };
        let (mut fights, mut agree, mut contract_ok, mut failed) = (0, 0, 0, Vec::new());
        let mut status: BTreeMap<String, usize> = BTreeMap::new();
        let mut changed = 0;
        let (mut ms_old, mut ms_new): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
        let mut disagree: Vec<Value> = Vec::new();
        for state in &requests {
            let advice_for = state["advice_for"].as_str().unwrap_or("");
            let sid = state["state_id"].as_str().and_then(|s| s.parse().ok()).or_else(|| state["state_id"].as_i64());
            let rec = sid.and_then(|s| by_state.get(&s)).filter(|_| advice_for == "combat_action");
            let t0 = Instant::now();
            let a_old = old.advise(state, advice_for, ctx(), &mut Vec::new());
            let t_old = t0.elapsed().as_secs_f64() * 1000.0;
            let Some(rec) = rec else {
                let _ = new.advise(state, advice_for, ctx(), &mut Vec::new());
                continue;
            };
            fights += 1;
            let mut with_frame = state.clone();
            with_frame["frame"] = rec["frame"].clone();
            let t1 = Instant::now();
            let a_new = new.advise(&with_frame, advice_for, ctx(), &mut Vec::new());
            ms_new.push(t1.elapsed().as_secs_f64() * 1000.0);
            ms_old.push(t_old);
            let Ok(a_new) = a_new else {
                failed.push(json!({"state_id": sid, "error": format!("{a_new:?}")}));
                continue;
            };
            if a_new["v"] != json!(6) {
                failed.push(json!({"state_id": sid, "contract": a_new["contract"]}));
                continue;
            }
            if a_new["contract"]["ok"] == json!(true) {
                contract_ok += 1;
            }
            let st = a_new["track_b"]["status"].as_str().unwrap_or("?").to_string();
            let why = a_new["track_b"]["why"].as_str().map(|w| w.chars().take(60).collect::<String>());
            *status.entry(match why { Some(w) => format!("{st}: {w}"), None => st }).or_default() += 1;
            if a_new["track_b"]["changed"] == json!(true) {
                changed += 1;
            }
            let req = FrameReq::of(&rec["frame"], None).unwrap();
            let map = EntityMap::of_board(state).unwrap();
            let keys: Vec<ActionKey> = req.handles.iter().map(|h| map.key_of_handle(h)).collect();
            let old_cand = a_old
                .as_ref()
                .ok()
                .and_then(|a| map.key_of_move(&a["best"]).ok())
                .and_then(|k| keys.iter().position(|x| *x == k));
            if old_cand.is_some() && old_cand == a_new["best"]["cand"].as_u64().map(|c| c as usize) {
                agree += 1;
            } else {
                disagree.push(json!({"state_id": sid,
                    "old": a_old.as_ref().map(|a| a["best"]["label"].clone()).unwrap_or(Value::Null),
                    "new": a_new["best"]["label"], "track_a": a_new["track_a"], "track_b": a_new["track_b"]["status"]}));
            }
        }
        lane_report = json!({
            "fights": fights, "contract_ok": contract_ok, "best_agrees_with_old_path": agree,
            "track_b_status": status, "track_b_changed": changed, "failed": failed,
            "ms_old_p50": pct(&mut ms_old.clone(), 0.5), "ms_old_p90": pct(&mut ms_old.clone(), 0.9),
            "ms_new_p50": pct(&mut ms_new.clone(), 0.5), "ms_new_p90": pct(&mut ms_new.clone(), 0.9),
            "disagree": disagree,
        });
        eprintln!("lane {}", json!({"fights": fights, "contract_ok": contract_ok, "agree": agree,
            "status": lane_report["track_b_status"], "changed": changed, "failed": lane_report["failed"].as_array().map(Vec::len),
            "ms_old_p50": lane_report["ms_old_p50"], "ms_new_p50": lane_report["ms_new_p50"],
            "ms_new_p90": lane_report["ms_new_p90"]}));
        assert!(lane_report["failed"].as_array().is_some_and(Vec::is_empty), "{}", lane_report["failed"]);
        assert_eq!(contract_ok, fights, "every lane answer's contract is ok");
    }

    let report = json!({
        "frames": n, "lossless": lossless, "c_in_admitted": admitted, "c_in_refused": refusals,
        "c_in5_no_track_b": no_b, "c_in_notes": notes,
        "decode_and_check_us_p50": pct(&mut decode_us.clone(), 0.5),
        "decode_and_check_us_max": decode_us.iter().copied().fold(0.0, f64::max),
        "shadow": shadow, "lane": lane_report, "per_frame": per_frame,
    });
    if let Ok(out) = std::env::var("STS2_G0_REPORT") {
        std::fs::write(&out, serde_json::to_string_pretty(&report).unwrap()).unwrap();
        eprintln!("report: {out}");
    }
    assert_eq!(lossless, n, "every frame round-trips byte for byte");
    assert_eq!(admitted, n, "every frame passes C-IN: {refusals:?}");
}
