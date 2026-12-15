//! L0 for the frame lane (DFB design §6.2, §6.3): the contract's table, the
//! codec on real kit frames, the EntityMap / bijection on real boards, and
//! the five live bugs as fixtures. No model: track A reads through a fixed
//! stand-in, track B through scripted runners or the model-free probe.
//!
//! `tests/fixtures/live_g0_slice.jsonl`: three fight turns of the G0 shadow
//! game (2026-12-07, kit `8182f66`): the first turn (state 36), and two
//! turns of the slimes fight after kills (164: two of three left, 169: one).

use std::cell::Cell;
use std::sync::Arc;

use fool_alphadefect_adapter::obs::{Frame, Tok, Zone, CAND_FEATS};
use fool_alphadefect_adapter::{Host, LiveKit};
use serde_json::{json, Value};
use sts2_alphadefect::backend::AlphaDefect;
use sts2_alphadefect::live::contract::{self, check_out, Encoder, OutCtx, Violation};
use sts2_alphadefect::live::frame_codec::{self, H_CANDS, H_FORMAT, H_IN_FIGHT, H_KIND, H_TOKENS, H_VOCAB_MISSING};
use sts2_alphadefect::live::instinct::Infer;
use sts2_alphadefect::live::sync::EntityMap;
use sts2_alphadefect::live::tactics::{Line, Root, Runner, TrackB};
use sts2_alphadefect::live::wire::{FrameReq, Manifest};
use sts2_alphadefect::live::{annotate, gate, reply, Lane};
use sts2_alphadefect::model::Output;
use sts2_alphadefect::surv_calib::SurvCalibrator;

// -- helpers ---------------------------------------------------------------

fn manifest_json() -> Value {
    json!({"model": "alphadefect-fool-v4_v5000", "game": "v0.114.0", "character": "FOOL",
        "obs_format": 27, "tok_feats": 22, "cand_feats": 14, "header_ints": 34, "vocab_n": 2559,
        "vocab_sha": "a6fa3596e6e4e570f3bd00ab596fcc6e5dd595d472a3ec08f9bc24aba8079c8b",
        "route_summary": true, "privileged": false,
        "heads": {"value": "v_pub_fp32", "survival": true, "fh": 5}, "inputs": 7})
}

fn manifest() -> Manifest {
    Manifest::of(&manifest_json()).expect("the manifest")
}

fn lane() -> Lane {
    Lane::new(manifest()).expect("the lane starts")
}

/// Track A's stand-in: fixed logits (or the candidates' first feature).
struct Fixed(Option<Vec<f32>>);

impl Infer for Fixed {
    fn infer(&self, f: &Frame) -> Result<Output, String> {
        let n = f.num_cands();
        let logits = self.0.clone().unwrap_or_else(|| (0..n).map(|c| f.cf[c * CAND_FEATS]).collect());
        Ok(Output {
            fh: logits.iter().map(|&x| [x * 0.1, -1.0, 0.0, 0.0, 0.0]).collect(),
            logits,
            value: 3.0,
            aux: [1.5, 0.05],
            surv: Some((0..60).map(|i| if i < 4 { 0.0 } else { -(i as f32) }).collect()),
        })
    }
}

/// A frame from records and candidates, as the kit sends it (a fight turn
/// in a fight, any other decision out of one).
fn frame_req(kind: i64, toks: &[(Tok, i32, Zone, i32)], cands: &[(i32, i32, i32)], handles: Value) -> (FrameReq, Value) {
    frame_req_in(kind, kind == 1, toks, cands, handles)
}

/// [`frame_req`] with header 11 (in a fight) set as `fight` says.
fn frame_req_in(
    kind: i64,
    fight: bool,
    toks: &[(Tok, i32, Zone, i32)],
    cands: &[(i32, i32, i32)],
    handles: Value,
) -> (FrameReq, Value) {
    let mut f = Frame::default();
    f.header[H_FORMAT] = 27;
    f.header[H_KIND] = kind as i32;
    f.header[H_IN_FIGHT] = i32::from(fight);
    for &(t, id, z, owner) in toks {
        f.begin();
        f.emit(t, id, z, owner, 0);
    }
    for (i, &(act, a, b)) in cands.iter().enumerate() {
        let mut feats = [0.0; CAND_FEATS];
        feats[0] = i as f32;
        f.cand(act, a, b, 0, feats);
    }
    f.header[H_TOKENS] = f.num_tokens() as i32;
    f.header[H_CANDS] = f.num_cands() as i32;
    let bytes = frame_codec::encode(&f);
    let v = json!({"v": 1, "kind": kind, "obs_format": 27, "n_tok": f.num_tokens(), "n_cand": f.num_cands(),
        "b64": frame_codec::b64_encode(&bytes), "crc32": frame_codec::crc32(&bytes),
        "expect_route": false, "handles": handles});
    (FrameReq::of(&v, None).expect("a frame"), v)
}

/// A fight turn: player, two enemies (UID 1, 2), two strikes (UID 9, 4),
/// a defend (UID 5); candidates Strike(9)->1, Strike(9)->2, Strike(4)->2,
/// Defend(5), end turn.
fn fight() -> (FrameReq, Value) {
    let toks = [
        (Tok::Global, 3, Zone::None, -1),
        (Tok::Creature, 10, Zone::Ally, -1),
        (Tok::Creature, 11, Zone::Enemy, -1),
        (Tok::Creature, 12, Zone::Enemy, -1),
        (Tok::Card, 20, Zone::Hand, -1),
        (Tok::Card, 20, Zone::Hand, -1),
        (Tok::Card, 21, Zone::Hand, -1),
    ];
    let cands = [(2, 4, 2), (2, 4, 3), (2, 5, 3), (2, 6, -1), (1, -1, -1)];
    let handles = json!([{"k": 2, "card": 9, "tgt": 1}, {"k": 2, "card": 9, "tgt": 2},
        {"k": 2, "card": 4, "tgt": 2}, {"k": 2, "card": 5}, {"k": 1}]);
    frame_req(1, &toks, &cands, handles)
}

fn fight_board(enemies: Value) -> Value {
    json!({"hand": [{"id": "STRIKE_FOOL", "uid": 9}, {"id": "STRIKE_FOOL", "uid": 4}, {"id": "DEFEND_FOOL", "uid": 5}],
           "enemies": enemies, "potions": [{"slot": 0, "empty": true}],
           "draw_pile": {"cards": [{"id": "A"}, {"id": "B"}, {"id": "C"}, {"id": "D"}]},
           "run_state": {"hp": 50, "max_hp": 70}})
}

fn two_enemies() -> Value {
    json!([{"id": "SLIME", "combat_id": 1, "hp": 10}, {"id": "SLIME", "combat_id": 2, "hp": 12}])
}

/// A scripted track B.
struct Scripted<F: FnMut(&Value, bool) -> TrackB> {
    f: F,
    calls: Cell<usize>,
}

impl<F: FnMut(&Value, bool) -> TrackB> Runner for Scripted<F> {
    fn run(&mut self, _root: &Root<'_>, board: &Value, twin: bool) -> TrackB {
        self.calls.set(self.calls.get() + 1);
        (self.f)(board, twin)
    }
}

fn line(best: Value, by_rule: bool) -> TrackB {
    TrackB::Ran(Line {
        plan: vec![best.clone(), json!({"action": "end_turn", "label": "End turn"})],
        best,
        by_rule,
        gate: json!({"cand": "bijection"}),
        ..Line::default()
    })
}

fn answer(req: &FrameReq, board: &Value, infer: &Fixed, runner: Option<&mut dyn Runner>) -> Value {
    let lane = lane();
    let adm = lane.admit(req).expect("admitted");
    lane.answer(infer, board, req, adm, runner, "test").expect("an answer")
}

/// The survival calibration reaches the lane's estimate for the mode it
/// names, and no other answer field.
#[test]
fn a_calibrator_rewrites_the_estimate_of_its_mode_only() {
    let calib = SurvCalibrator::parse(
        r#"{"version": 1, "modes": {"dread": {"p_run":
            {"combat": {"intercept": 1.0, "logit_p_run": 1.0, "f": 0.0, "f2": 0.0},
             "ooc": {"intercept": -1.0, "logit_p_run": 1.0, "f": 0.0, "f2": 0.0}}}}}"#,
    )
    .expect("the file reads");
    let calib = Arc::new(calib);
    let (req, _) = fight();
    let ask = |calib: Option<Arc<SurvCalibrator>>, mode: &str| {
        let mut board = fight_board(two_enemies());
        board["run_state"]["game_mode"] = json!(mode);
        let lane = lane().with_calibrator(calib);
        let adm = lane.admit(&req).expect("admitted");
        let mut a = lane.answer(&Fixed(None), &board, &req, adm, None, "test").expect("an answer");
        a.as_object_mut().unwrap().remove("timing_ms");
        a.as_object_mut().unwrap().remove("ms");
        a
    };
    let plain = ask(None, "dread");
    let dread = ask(Some(calib.clone()), "dread");
    // In a fight: the `combat` fit, sigmoid(1 + logit(0.5)).
    assert_eq!(plain["estimate"]["p_run"], json!(0.5));
    assert_eq!(dread["estimate"]["p_run"], json!(0.7311));
    assert_eq!(dread["estimate"]["milestones"]["win"], json!(0.7311));
    assert_eq!(dread["estimate"]["p_run_raw"], json!(0.5));
    assert_eq!(dread["contract"], plain["contract"]);
    for key in ["best", "plan", "options"] {
        assert_eq!(dread[key], plain[key], "{key}");
    }
    assert_eq!(ask(Some(calib), "standard")["estimate"], ask(None, "standard")["estimate"]);
}

fn ids(vs: &[Violation]) -> Vec<&'static str> {
    vs.iter().map(|v| v.id).collect()
}

fn slice() -> Vec<Value> {
    include_str!("fixtures/live_g0_slice.jsonl")
        .lines()
        .map(|l| serde_json::from_str(l).expect("json"))
        .collect()
}

// -- real kit frames --------------------------------------------------------

#[test]
fn real_kit_frames_decode_losslessly_and_pass_c_in() {
    let lane = lane();
    for rec in slice() {
        let req = FrameReq::of(&rec["frame"], None).unwrap();
        let bytes = frame_codec::b64_decode(&req.b64).unwrap();
        let f = frame_codec::decode(&bytes).unwrap();
        assert_eq!(frame_codec::encode(&f), bytes, "state {}", rec["state_id"]);
        assert_eq!(frame_codec::b64_encode(&bytes), req.b64);
        let adm = lane.admit(&req).unwrap_or_else(|v| panic!("state {}: {v:?}", rec["state_id"]));
        assert!(adm.no_track_b.is_empty(), "{:?}", adm.no_track_b);
    }
}

#[test]
fn real_boards_pair_one_to_one_with_their_frames_after_kills() {
    let probe = AlphaDefect::new("/nonexistent/model.onnx".into());
    for rec in slice() {
        let state = &rec["request"];
        let req = FrameReq::of(&rec["frame"], None).unwrap();
        let p = probe.live_probe(state).unwrap_or_else(|e| panic!("state {}: {e}", rec["state_id"]));
        assert_eq!(p.kind, "Combat");
        let map = EntityMap::of_board(state).unwrap();
        let keys: Vec<_> = req.handles.iter().map(|h| map.key_of_handle(h)).collect();
        let order = gate::bijection(&p.keys, &keys).unwrap_or_else(|e| panic!("state {}: {e:?}", rec["state_id"]));
        let cs = frame_codec::decode(&frame_codec::b64_decode(&req.b64).unwrap()).unwrap();
        let d = gate::frame_diff(&p.frame, &cs, Some(&order));
        assert_eq!(d.cands.0, d.cands.1);
        assert!(d.same_records, "state {}: {}", rec["state_id"], d.to_value());
    }
}

// -- the five live bugs (§6.3) -----------------------------------------------

/// Bug 1: a map frame whose route summary is missing is refused, and the
/// live host takes the route summary from its kit (no default exists).
#[test]
fn bug1_a_frame_without_its_route_summary_is_refused() {
    let toks = [(Tok::Global, 3, Zone::None, -1), (Tok::MapNode, 40, Zone::None, -1), (Tok::MapNode, 41, Zone::None, -1)];
    let handles = json!([{"k": 15}, {"k": 15}]);
    let (_, mut v) = frame_req(11, &toks, &[(15, 1, -1), (15, 2, -1)], handles.clone());
    v["expect_route"] = json!(true);
    let req = FrameReq::of(&v, None).unwrap();
    let err = lane().admit(&req).unwrap_err();
    assert_eq!(ids(&err), ["C-IN-4"]);

    let mut with_route = toks.to_vec();
    with_route.push((Tok::RouteSummary, 50, Zone::None, -1));
    let (_, mut v) = frame_req(11, &with_route, &[(15, 1, -1), (15, 2, -1)], handles);
    v["expect_route"] = json!(true);
    assert!(lane().admit(&FrameReq::of(&v, None).unwrap()).is_ok());

    // A kit that says it encodes without the route summary is refused outright.
    let (_, mut v) = fight();
    v["kit"] = json!({"route_summary": false, "obs_format": 27});
    let err = lane().admit(&FrameReq::of(&v, None).unwrap()).unwrap_err();
    assert_eq!(ids(&err), ["C-IN-1"]);

    for on in [true, false] {
        let h = Host::for_live(Default::default(), LiveKit { route_summary: on });
        assert_eq!(h.obs_state().route_summary(), on);
    }
}

/// Bug 2: the Knowledge Demon's curse select, as its own frame, with no
/// fight board before it: track A answers; nothing looks for an opener.
#[test]
fn bug2_a_select_frame_answers_with_no_fight_behind_it() {
    let toks = [(Tok::Global, 3, Zone::None, -1), (Tok::SelectPrompt, 7, Zone::None, -1),
        (Tok::Card, 30, Zone::Offer, -1), (Tok::Card, 31, Zone::Offer, -1), (Tok::Card, 32, Zone::Offer, -1)];
    let (req, _) = frame_req(2, &toks, &[(5, 2, -1), (5, 3, -1), (5, 4, -1)], json!([{"k": 5}, {"k": 5}, {"k": 5}]));
    let mut never = Scripted { f: |_: &Value, _| panic!("track B on a select"), calls: Cell::new(0) };
    let a = answer(&req, &json!({}), &Fixed(Some(vec![0.1, 2.0, 0.3])), Some(&mut never));
    assert_eq!(a["v"], json!(6));
    assert_eq!(a["best"]["cand"], json!(1));
    assert_eq!(a["track_b"]["status"], json!("skipped"));
    assert!(a["track_b"]["why"].as_str().unwrap().starts_with("track A only: a card_select"), "{}", a["track_b"]);
    assert_eq!(a["contract"]["ok"], json!(true), "{}", a["contract"]);
    assert!(a["estimate"]["p_fight"].is_null());
    assert_eq!(never.calls.get(), 0);
}

/// Bug 3: a board with a card the engine does not know. The rebuild either
/// refuses it or leaves it out; either way the rebuild's candidates do not
/// pair with the frame's (`G-B1`), track B is skipped, and track A's move
/// goes out.
#[test]
fn bug3_an_unknown_card_skips_track_b_and_track_a_answers() {
    let rec = &slice()[0];
    let mut state = rec["request"].clone();
    state["hand"][0]["id"] = json!("NOT_A_CARD_EVER");
    let probe = AlphaDefect::new("/nonexistent/model.onnx".into());
    let why = match probe.live_probe(&state) {
        Err(e) => e,
        Ok(p) => {
            let req = FrameReq::of(&rec["frame"], None).unwrap();
            let map = EntityMap::of_board(&state).unwrap();
            let keys: Vec<_> = req.handles.iter().map(|h| map.key_of_handle(h)).collect();
            let fail = gate::bijection(&p.keys, &keys).expect_err("the unknown card's moves do not pair");
            format!("G-B1: {}", fail.reason())
        }
    };
    eprintln!("bug 3: track B {why}");
    let (req, _) = fight();
    let mut runner = Scripted { f: move |_: &Value, _| TrackB::Skipped { why: why.clone(), gate: Value::Null }, calls: Cell::new(0) };
    let a = answer(&req, &fight_board(two_enemies()), &Fixed(Some(vec![0.0, 0.5, 3.0, 0.2, 0.1])), Some(&mut runner));
    assert_eq!(a["best"]["cand"], json!(2));
    assert_eq!(a["track_b"]["status"], json!("skipped"));
    assert_eq!(a["contract"]["ok"], json!(true));
    assert_eq!(a["plan"], json!([{"cand": 2}]));
}

/// Bug 4: The Lost dead and left off the board; track B's move at the board's
/// enemy 0 is The Forgotten (UID 2), whatever the board does with the dead.
#[test]
fn bug4_a_move_at_the_living_enemy_lands_on_its_uid() {
    let (req, _) = fight();
    let a_logits = Some(vec![3.0, 0.5, 0.2, 0.1, 0.0]); // track A: Strike(9) -> 1
    for (enemies, at) in [
        (json!([{"id": "THE_FORGOTTEN", "combat_id": 2, "hp": 40}]), 0),
        (json!([{"id": "THE_LOST", "combat_id": 1, "hp": 0, "is_alive": false},
                {"id": "THE_FORGOTTEN", "combat_id": 2, "hp": 40}]), 1),
    ] {
        let mut runner = Scripted {
            f: move |_: &Value, _| line(json!({"action": "play", "card_index": 1, "target_index": at, "label": "Strike"}), false),
            calls: Cell::new(0),
        };
        let a = answer(&req, &fight_board(enemies), &Fixed(a_logits.clone()), Some(&mut runner));
        assert_eq!(a["best"]["cand"], json!(2), "{a}");
        assert_eq!(a["track_b"]["changed"], json!(true));
        assert_eq!(a["plan"], json!([{"cand": 2}, {"k": 1, "label": "End turn"}]));
        assert_eq!(a["contract"]["ok"], json!(true), "{}", a["contract"]);
        assert!(!a.to_string().contains("target_index"));
    }
}

/// Bug 5: a rule's move that changes with the draw pile's order read hidden
/// information: refused (I-HID), track A's move stands. One that does not
/// survive the twin is kept.
#[test]
fn bug5_a_rule_move_that_reads_the_draw_order_is_refused() {
    let (req, _) = fight();
    let a_logits = Some(vec![3.0, 0.5, 0.2, 0.1, 0.0]);
    // A rule that proves its move only on the pile's true order.
    let peeks = |board: &Value, _twin: bool| {
        let true_order = board["draw_pile"]["cards"] == fight_board(two_enemies())["draw_pile"]["cards"];
        let card_index = if true_order { 1 } else { 0 };
        line(json!({"action": "play", "card_index": card_index, "target_index": 1}), true)
    };
    let mut runner = Scripted { f: peeks, calls: Cell::new(0) };
    let a = answer(&req, &fight_board(two_enemies()), &Fixed(a_logits.clone()), Some(&mut runner));
    assert_eq!(a["best"]["cand"], json!(0), "{a}");
    assert_eq!(a["track_b"]["status"], json!("skipped"));
    assert!(a["track_b"]["why"].as_str().unwrap().starts_with("I-HID"));
    assert_eq!(runner.calls.get(), 2, "the twin ran");

    let blind = |_: &Value, _: bool| line(json!({"action": "play", "card_index": 1, "target_index": 1}), true);
    let mut runner = Scripted { f: blind, calls: Cell::new(0) };
    let a = answer(&req, &fight_board(two_enemies()), &Fixed(a_logits), Some(&mut runner));
    assert_eq!(a["best"]["cand"], json!(2));
    assert_eq!(a["track_b"]["gate"]["i_hid"], json!("same"));
}

// -- C-IN ------------------------------------------------------------------

#[test]
fn c_in_refuses_broken_bytes() {
    let (_, v) = fight();
    let refused = |v: &Value| lane().admit(&FrameReq::of(v, None).unwrap()).unwrap_err();
    let mut bad_crc = v.clone();
    bad_crc["crc32"] = json!(v["crc32"].as_u64().unwrap() ^ 1);
    assert_eq!(ids(&refused(&bad_crc)), ["C-IN-2"]);
    let mut short = v.clone();
    let mut bytes = frame_codec::b64_decode(v["b64"].as_str().unwrap()).unwrap();
    bytes.truncate(bytes.len() - 4);
    short["b64"] = json!(frame_codec::b64_encode(&bytes));
    short["crc32"] = Value::Null;
    assert_eq!(ids(&refused(&short)), ["C-IN-2"]);
    let mut counts = v.clone();
    counts["n_cand"] = json!(4);
    assert!(ids(&refused(&counts)).contains(&"C-IN-2"));
    let mut handles = v.clone();
    handles["handles"].as_array_mut().unwrap().pop();
    assert!(ids(&refused(&handles)).contains(&"C-IN-2"));
    let mut kind = v.clone();
    kind["kind"] = json!(3);
    assert!(ids(&refused(&kind)).contains(&"C-IN-2"));
    let mut b64 = v;
    b64["b64"] = json!("**");
    assert_eq!(ids(&refused(&b64)), ["C-IN-2"]);
}

#[test]
fn c_in_refuses_records_outside_their_tables() {
    let h = json!([{"k": 1}]);
    let cases: Vec<(Vec<(Tok, i32, Zone, i32)>, Vec<(i32, i32, i32)>, &str)> = vec![
        (vec![(Tok::Global, 3, Zone::None, -1), (Tok::Card, 9999, Zone::Hand, -1)], vec![(1, -1, -1)], "C-IN-3"),
        (vec![(Tok::Global, 3, Zone::None, -1), (Tok::Power, 5, Zone::None, 7)], vec![(1, -1, -1)], "C-IN-3"),
        (vec![(Tok::Global, 3, Zone::None, -1)], vec![(15, 0, -1)], "C-IN-3"),
        (vec![(Tok::Global, 3, Zone::None, -1)], vec![(1, -1, 4)], "C-IN-3"),
        (vec![(Tok::Card, 3, Zone::Hand, -1)], vec![(1, -1, -1)], "C-IN-4"),
        (vec![(Tok::Global, 3, Zone::None, -1), (Tok::Global, 3, Zone::None, -1)], vec![(1, -1, -1)], "C-IN-4"),
    ];
    for (toks, cands, want) in cases {
        let (req, _) = frame_req(1, &toks, &cands, h.clone());
        let got = lane().admit(&req).unwrap_err();
        assert!(ids(&got).contains(&want), "{want}: {got:?}");
    }
    // A play whose A is not a card, a target that is not a creature.
    let toks = [(Tok::Global, 3, Zone::None, -1), (Tok::Relic, 5, Zone::None, -1)];
    let (req, _) = frame_req(1, &toks, &[(2, 1, -1)], json!([{"k": 2, "card": 1}]));
    assert_eq!(ids(&lane().admit(&req).unwrap_err()), ["C-IN-3"]);
    let toks = [(Tok::Global, 3, Zone::None, -1), (Tok::Card, 5, Zone::Hand, -1)];
    let (req, _) = frame_req(1, &toks, &[(2, 1, 1)], json!([{"k": 2, "card": 1, "tgt": 1}]));
    assert_eq!(ids(&lane().admit(&req).unwrap_err()), ["C-IN-3"]);
    // A NaN feature.
    let (_, v) = fight();
    let mut bytes = frame_codec::b64_decode(v["b64"].as_str().unwrap()).unwrap();
    let at = 4 * (34 + 7 * 5) + 4;
    bytes[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    let mut nan = v;
    nan["b64"] = json!(frame_codec::b64_encode(&bytes));
    nan["crc32"] = Value::Null;
    assert_eq!(ids(&lane().admit(&FrameReq::of(&nan, None).unwrap()).unwrap_err()), ["C-IN-3"]);
}

#[test]
fn c_in_checks_the_kit_against_the_manifest() {
    let (_, v) = fight();
    let kit_ok = json!({"game": "v0.114.0", "obs_format": 27, "tok_feats": 22, "cand_feats": 14, "header_ints": 34,
        "vocab_n": 2559, "vocab_sha": manifest_json()["vocab_sha"], "route_summary": true, "privileged": false});
    let mut good = v.clone();
    good["kit"] = kit_ok.clone();
    let adm = lane().admit(&FrameReq::of(&good, None).unwrap()).unwrap();
    assert!(adm.notes.is_empty(), "{:?}", adm.notes);
    for (k, bad) in [("vocab_sha", json!("00")), ("tok_feats", json!(0)), ("privileged", json!(true)), ("game", json!("v0.115.0"))] {
        let mut b = v.clone();
        b["kit"] = kit_ok.clone();
        b["kit"][k] = bad;
        assert_eq!(ids(&lane().admit(&FrameReq::of(&b, None).unwrap()).unwrap_err()), ["C-IN-1"], "{k}");
    }
    // The kit as the mod sends it (FrameWire.cs): no tok_feats / cand_feats
    // (the live kit fixes no format, its KitInfo says 0 for both), the
    // widths read off obs_format; nothing is left unchecked.
    let mut modwire = v.clone();
    modwire["kit"] = json!({"game": "v0.114.0", "encoder_rev": "8182f66", "obs_format": 27, "header_ints": 34,
        "vocab_n": 2559, "vocab_sha": manifest_json()["vocab_sha"], "route_summary": true, "privileged": false,
        "drawtop": "full"});
    let adm = lane().admit(&FrameReq::of(&modwire, None).unwrap()).unwrap();
    assert!(adm.notes.is_empty(), "{:?}", adm.notes);
    modwire["kit"]["obs_format"] = json!(29);
    let why = lane().admit(&FrameReq::of(&modwire, None).unwrap()).unwrap_err();
    assert!(why.iter().all(|v| v.id == "C-IN-1") && why.len() == 3, "{why:?}");
    // The kit's own KitInfo spelling reads the same.
    let mut pascal = v;
    pascal["kit"] = json!({"ObsFormat": null, "TokFeats": 0});
    assert_eq!(ids(&lane().admit(&FrameReq::of(&pascal, None).unwrap()).unwrap_err()), ["C-IN-1"]);
}

#[test]
fn c_in_5_forbids_track_b_but_track_a_answers() {
    let (_, mut v) = fight();
    v["handles"][1] = v["handles"][0].clone();
    let req = FrameReq::of(&v, None).unwrap();
    let adm = lane().admit(&req).unwrap();
    assert_eq!(ids(&adm.no_track_b), ["C-IN-5"]);
    let mut never = Scripted { f: |_: &Value, _| panic!("track B ran"), calls: Cell::new(0) };
    let a = answer(&req, &fight_board(two_enemies()), &Fixed(None), Some(&mut never));
    assert_eq!(a["track_b"]["status"], json!("skipped"));
    assert_eq!(a["contract"]["ok"], json!(false));
    assert_eq!(a["contract"]["violations"][0]["id"], json!("C-IN-5"));
    assert_eq!(never.calls.get(), 0);
}

#[test]
fn c_in_6_alarms_when_the_vocabulary_falls_behind() {
    let lane = lane();
    let (req, _) = fight();
    assert!(lane.admit(&req).unwrap().notes.iter().all(|v| v.id != "C-IN-6"));
    let mut f = frame_codec::decode(&frame_codec::b64_decode(&req.b64).unwrap()).unwrap();
    f.header[H_VOCAB_MISSING] = 2;
    let (_, mut v) = fight();
    let bytes = frame_codec::encode(&f);
    v["b64"] = json!(frame_codec::b64_encode(&bytes));
    v["crc32"] = json!(frame_codec::crc32(&bytes));
    let adm = lane.admit(&FrameReq::of(&v, None).unwrap()).unwrap();
    assert_eq!(ids(&adm.notes), ["C-IN-1", "C-IN-6"]);
}

#[test]
fn startup_refuses_a_model_the_lane_cannot_read() {
    let mut m = manifest_json();
    m["privileged"] = json!(true);
    assert!(Lane::new(Manifest::of(&m).unwrap()).is_err());
    let mut m = manifest_json();
    m["tok_feats"] = json!(24);
    assert!(Lane::new(Manifest::of(&m).unwrap()).is_err());
    // Another vocabulary than the linked encoder's: track A only.
    let mut m = manifest_json();
    m["vocab_sha"] = json!("ff");
    let lane = Lane::new(Manifest::of(&m).unwrap()).unwrap();
    assert!(lane.track_b().is_err());
    let (req, _) = fight();
    let mut never = Scripted { f: |_: &Value, _| panic!("track B ran"), calls: Cell::new(0) };
    let adm = lane.admit(&req).unwrap();
    let a = lane.answer(&Fixed(None), &fight_board(two_enemies()), &req, adm, Some(&mut never), "t").unwrap();
    assert_eq!(a["track_b"]["status"], json!("off"));
    assert_eq!(Encoder::linked().vocab_n, 2559);
}

// -- track A, re-asks, the answer ---------------------------------------------

#[test]
fn track_a_answers_with_the_estimate_and_uid_plan() {
    let (req, _) = fight();
    let a = answer(&req, &fight_board(two_enemies()), &Fixed(Some(vec![0.0, 4.0, 1.0, 0.5, 0.1])), None);
    assert_eq!(a["best"]["cand"], json!(1));
    assert_eq!(a["options"][0]["cand"], json!(1));
    assert_eq!(a["options"].as_array().unwrap().len(), 5);
    let p: f64 = a["options"].as_array().unwrap().iter().map(|o| o["prob"].as_f64().unwrap()).sum();
    assert!((p - 1.0).abs() < 1e-3);
    assert_eq!(a["estimate"]["v_pub"], json!(3.0));
    assert!(a["estimate"]["p_run"].as_f64().is_some());
    assert!(a["estimate"]["p_fight"].as_f64().unwrap() > 0.8);
    assert_eq!(a["estimate"]["hp_loss_mean"], json!(3.5));
    assert_eq!(a["track_b"]["status"], json!("off"));
    assert_eq!(a["contract"]["ok"], json!(true));
    for key in contract::POSITION_KEYS {
        assert!(!a.to_string().contains(&format!("\"{key}\"")), "{key}");
    }
}

#[test]
fn a_re_ask_excludes_the_refused_move() {
    let (_, v) = fight();
    let req = FrameReq::of(&v, Some(&json!([1]))).unwrap();
    let mut never = Scripted { f: |_: &Value, _| panic!("track B ran"), calls: Cell::new(0) };
    let a = answer(&req, &fight_board(two_enemies()), &Fixed(Some(vec![0.0, 4.0, 1.0, 0.5, 0.1])), Some(&mut never));
    assert_eq!(a["best"]["cand"], json!(2));
    assert!(a["options"].as_array().unwrap().iter().all(|o| o["cand"] != json!(1)));
    assert_eq!(a["track_b"]["status"], json!("off"));
}

#[test]
fn a_board_without_uids_skips_track_b() {
    let (req, _) = fight();
    let mut board = fight_board(two_enemies());
    board["hand"][0]["uid"] = Value::Null;
    let mut never = Scripted { f: |_: &Value, _| panic!("track B ran"), calls: Cell::new(0) };
    let a = answer(&req, &board, &Fixed(None), Some(&mut never));
    assert_eq!(a["track_b"]["status"], json!("skipped"));
    assert!(a["track_b"]["why"].as_str().unwrap().starts_with("uid_missing"));
}

#[test]
fn a_track_b_move_no_handle_names_is_set_aside() {
    let (req, _) = fight();
    let mut runner = Scripted {
        f: |_: &Value, _| line(json!({"action": "potion", "slot": 0}), false),
        calls: Cell::new(0),
    };
    let a = answer(&req, &fight_board(two_enemies()), &Fixed(Some(vec![3.0, 0.0, 0.0, 0.0, 0.0])), Some(&mut runner));
    assert_eq!(a["best"]["cand"], json!(0));
    assert_eq!(a["track_b"]["status"], json!("skipped"));
}

// -- C-OUT ---------------------------------------------------------------------

fn out_ctx() -> OutCtx {
    OutCtx {
        n_cand: 3,
        logits: vec![0.0, 2.0, f32::NEG_INFINITY],
        a_best: Some(1),
        cards: [9].into_iter().collect(),
        targets: [1].into_iter().collect(),
        ..OutCtx::default()
    }
}

#[test]
fn c_out_repairs_what_it_finds() {
    let draft = json!({
        "best": {"cand": 2, "card_index": 4},
        "options": [{"cand": 0, "prob": 0.2, "slot": 1}, {"cand": 0, "prob": 0.2}, {"cand": 9, "prob": 0.1}, {"cand": 1, "prob": 0.2}],
        "plan": [{"cand": 2}, {"k": 2, "card": 77}],
        "estimate": {"p_run": 1.7, "ev": f64::NAN, "milestones": {"win": -0.1, "act1_boss": 0.5}},
        "rules": {"line": [{"target_index": 0, "label": "x"}]},
    });
    let a = check_out(draft, &out_ctx(), Vec::new(), &[]).value().clone();
    assert_eq!(a["best"], json!({"cand": 1}), "C-OUT-1: the scored argmax");
    let opts = a["options"].as_array().unwrap();
    assert_eq!(opts.len(), 2, "C-OUT-3: one row per valid candidate");
    let sum: f64 = opts.iter().map(|o| o["prob"].as_f64().unwrap()).sum();
    assert!((sum - 1.0).abs() < 1e-9);
    assert_eq!(a["plan"], json!([{"cand": 1}]), "C-OUT-4");
    assert!(a["estimate"]["p_run"].is_null() && a["estimate"]["milestones"]["win"].is_null());
    assert_eq!(a["estimate"]["milestones"]["act1_boss"], json!(0.5));
    assert!(!a.to_string().contains("card_index") && !a.to_string().contains("target_index"));
    let found: Vec<&str> = a["contract"]["violations"].as_array().unwrap().iter().map(|v| v["id"].as_str().unwrap()).collect();
    for id in ["C-OUT-1", "C-OUT-3", "C-OUT-4", "C-OUT-5", "C-OUT-6"] {
        assert!(found.contains(&id), "{id}: {found:?}");
    }
    assert_eq!(a["contract"]["ok"], json!(false));
}

#[test]
fn c_out_reverts_a_track_b_move_that_keys_onto_no_handle() {
    let mut ctx = out_ctx();
    ctx.b_changed = true;
    ctx.b_unique = false;
    let a = check_out(json!({"best": {"cand": 0}, "plan": [{"cand": 0}]}), &ctx, Vec::new(), &[]).value().clone();
    assert_eq!(a["best"]["cand"], json!(1));
    assert_eq!(a["contract"]["violations"][0]["id"], json!("C-OUT-2"));
}

#[test]
fn c_out_keeps_a_clean_answer_and_its_uid_plan() {
    let draft = json!({"best": {"cand": 1}, "options": [{"cand": 1, "prob": 0.9}, {"cand": 0, "prob": 0.1}],
        "plan": [{"cand": 1}, {"k": 2, "card": 9, "tgt": 1}, {"k": 2, "card_id": "JOY"}, {"k": 1}],
        "estimate": {"p_run": 0.3, "ev": 2.1}});
    let a = check_out(draft.clone(), &out_ctx(), Vec::new(), &[]).value().clone();
    assert_eq!(a["contract"], json!({"ok": true, "violations": []}));
    assert_eq!(a["plan"], draft["plan"]);
    assert_eq!(a["options"][0]["is_best"], json!(true));
    let hb = check_out(json!({"best": {"cand": 2}}), &OutCtx { n_cand: 1, logits: vec![f32::NEG_INFINITY], ..OutCtx::default() }, Vec::new(), &[]);
    assert_eq!(hb.value()["hand_back"], json!(true));
}

// -- Wave 2: every decision kind on track A, the annotation lane (W2-4) --------

/// A frame answer off a fight turn: track B must not run.
fn answer_a_only(req: &FrameReq, logits: Vec<f32>) -> Value {
    let mut never = Scripted { f: |_: &Value, _| panic!("track B ran off a fight turn"), calls: Cell::new(0) };
    let a = answer(req, &json!({"run_state": {"hp": 40, "max_hp": 70}}), &Fixed(Some(logits)), Some(&mut never));
    assert_eq!(never.calls.get(), 0);
    a
}

/// A clean track A answer of `n` candidates, `best` first, track B skipped
/// for a `kind` decision.
fn assert_track_a(a: &Value, best: usize, n: usize, kind: &str) {
    assert_eq!(a["v"], json!(6));
    assert_eq!(a["best"]["cand"], json!(best), "{a}");
    assert_eq!(a["plan"], json!([{"cand": best}]));
    assert_eq!(a["options"].as_array().unwrap().len(), n);
    assert_eq!(a["options"][0]["cand"], json!(best));
    assert_eq!(a["track_b"]["status"], json!("skipped"));
    assert!(a["track_b"]["why"].as_str().unwrap().contains(kind), "{}", a["track_b"]);
    assert_eq!(a["contract"]["ok"], json!(true), "{}", a["contract"]);
    assert!(a["estimate"]["v_pub"].as_f64().is_some());
    assert!(a["estimate"]["p_fight"].is_null());
    assert!(!a["note"].as_str().unwrap().contains("track B"), "{}", a["note"]);
    for key in contract::POSITION_KEYS {
        assert!(!a.to_string().contains(&format!("\"{key}\"")), "{key}");
    }
}

/// The handles of `cands`: their kinds (a screen's handles carry no UIDs).
fn kinds(cands: &[(i32, i32, i32)]) -> Value {
    Value::Array(cands.iter().map(|c| json!({"k": c.0})).collect())
}

/// A card select in a fight (bugs 2 and 3's kind): track A answers it; the
/// mod's count of a reachable map node asks no route summary of it (the
/// encoder writes none in a fight).
#[test]
fn w2_a_card_select_in_a_fight_answers_on_track_a() {
    let toks = [(Tok::Global, 3, Zone::None, -1), (Tok::Creature, 10, Zone::Ally, -1), (Tok::Creature, 11, Zone::Enemy, -1),
        (Tok::SelectPrompt, 7, Zone::None, -1), (Tok::Card, 30, Zone::Hand, -1), (Tok::Card, 31, Zone::Hand, -1),
        (Tok::Card, 32, Zone::Hand, -1)];
    let cands = [(5, 4, -1), (5, 5, -1), (5, 6, -1), (6, -1, -1)];
    let (_, mut v) = frame_req_in(2, true, &toks, &cands, kinds(&cands));
    v["expect_route"] = json!(true);
    v["combat"] = json!({"combat_uid": 4, "round": 2, "turn": 2});
    let req = FrameReq::of(&v, None).unwrap();
    let a = answer_a_only(&req, vec![0.1, 0.2, 2.5, 0.3]);
    assert_track_a(&a, 2, 4, "card_select decision in a fight");
    assert!(a["estimate"]["ev"].as_f64().is_some(), "in a fight the value reads on the fight's scale");
    // The same select out of a fight (a removal): the value is on its own scale.
    let (req, _) = frame_req_in(2, false, &toks, &cands, kinds(&cands));
    let a = answer_a_only(&req, vec![0.1, 0.2, 2.5, 0.3]);
    assert_track_a(&a, 2, 4, "card_select decision out of a fight");
    assert!(a["estimate"]["ev"].is_null());
}

/// The live G1 map screen: a usable potion beside the moves
/// (`use_potion_ooc`, which the old path refused as "unexpected map move").
/// On the frame lane it is one more candidate number, whichever wins.
#[test]
fn w2_a_map_with_a_potion_answers_by_candidate_number() {
    let toks = [(Tok::Global, 3, Zone::None, -1), (Tok::MapNode, 40, Zone::None, -1), (Tok::MapNode, 40, Zone::None, -1),
        (Tok::RouteSummary, 40, Zone::None, -1), (Tok::RouteSummary, 40, Zone::None, -1), (Tok::Potion, 60, Zone::Ally, -1)];
    let cands = [(15, 1, 3), (15, 2, 4), (3, 5, -1)];
    let (_, mut v) = frame_req(11, &toks, &cands, json!([{"k": 15}, {"k": 15}, {"k": 3, "slot": 0}]));
    v["expect_route"] = json!(true);
    v["labels"] = json!(["Monster (5, 11)", "Monster (6, 11)", "Entropic Brew"]);
    let req = FrameReq::of(&v, None).unwrap();
    let a = answer_a_only(&req, vec![0.1, 0.2, 3.0]);
    assert_track_a(&a, 2, 3, "map decision out of a fight");
    assert_eq!(a["best"]["label"], json!("Entropic Brew"));
    let a = answer_a_only(&req, vec![0.1, 2.0, 0.5]);
    assert_track_a(&a, 1, 3, "map");
    // The mod could not drink it (a re-ask): the next legal move.
    let req = FrameReq::of(&v, Some(&json!([2]))).unwrap();
    let a = answer_a_only(&req, vec![0.1, 0.2, 3.0]);
    assert_eq!(a["best"]["cand"], json!(1));
    assert_eq!(a["options"].as_array().unwrap().len(), 2);
}

/// A map frame with moves needs its route summary whatever the mod
/// counted (`expect_route` false here): bug 1 is caught on the frame alone.
#[test]
fn w2_a_map_frame_needs_its_route_summary_whatever_the_mod_counted() {
    let toks = [(Tok::Global, 3, Zone::None, -1), (Tok::MapNode, 40, Zone::None, -1), (Tok::MapNode, 41, Zone::None, -1)];
    let cands = [(15, 1, -1), (15, 2, -1)];
    let (req, _) = frame_req(11, &toks, &cands, kinds(&cands));
    assert!(!req.expect_route);
    assert_eq!(ids(&lane().admit(&req).unwrap_err()), ["C-IN-4"]);
    // An event with a reachable node and no route summary: refused too.
    let (_, mut v) = frame_req(6, &[(Tok::Global, 3, Zone::None, -1), (Tok::Option, 70, Zone::None, -1)], &[(12, 1, -1)], json!([{"k": 12}]));
    v["expect_route"] = json!(true);
    assert_eq!(ids(&lane().admit(&FrameReq::of(&v, None).unwrap()).unwrap_err()), ["C-IN-4"]);
    // Route summaries the mod did not expect: a note, not a refusal.
    let (_, v) = frame_req(6, &[(Tok::Global, 3, Zone::None, -1), (Tok::Option, 70, Zone::None, -1),
        (Tok::RouteSummary, 40, Zone::None, -1)], &[(12, 1, -1)], json!([{"k": 12}]));
    let adm = lane().admit(&FrameReq::of(&v, None).unwrap()).unwrap();
    assert_eq!(ids(&adm.notes), ["C-IN-1", "C-IN-4"]);
}

/// Every out-of-fight screen kind answers on track A, in its candidate numbers.
#[test]
fn w2_every_screen_kind_answers_on_track_a() {
    let g = (Tok::Global, 3, Zone::None, -1);
    let route = (Tok::RouteSummary, 40, Zone::None, -1);
    type Case = (i64, &'static str, Vec<(Tok, i32, Zone, i32)>, Vec<(i32, i32, i32)>);
    let cases: Vec<Case> = vec![
        (3, "card_reward", vec![g, (Tok::Card, 30, Zone::Offer, -1), (Tok::Card, 31, Zone::Offer, -1), (Tok::Card, 32, Zone::Offer, -1), route],
            vec![(7, 1, -1), (7, 2, -1), (7, 3, -1), (8, -1, -1)]),
        (6, "event", vec![g, (Tok::Option, 70, Zone::None, -1), (Tok::Option, 71, Zone::None, -1), (Tok::Potion, 60, Zone::Ally, -1), route],
            vec![(12, 1, -1), (12, 2, -1), (3, 3, -1)]),
        (8, "shop", vec![g, (Tok::Card, 30, Zone::Offer, -1), (Tok::Relic, 80, Zone::Offer, -1), (Tok::Potion, 60, Zone::Ally, -1), route],
            vec![(14, 1, -1), (14, 2, -1), (11, -1, -1), (3, 3, -1), (4, 3, -1)]),
        (7, "rest", vec![g, (Tok::Option, 72, Zone::None, -1), (Tok::Option, 73, Zone::None, -1), route],
            vec![(13, 1, -1), (13, 2, -1)]),
        (9, "treasure", vec![g, (Tok::Relic, 80, Zone::Offer, -1), (Tok::Relic, 81, Zone::Offer, -1), route],
            vec![(16, 1, -1), (16, 2, -1), (17, -1, -1)]),
        (5, "rewards", vec![g, (Tok::Option, 74, Zone::Offer, -1), (Tok::Potion, 61, Zone::Offer, -1), route],
            vec![(10, 1, -1), (10, 2, -1), (11, -1, -1)]),
        (4, "bundle", vec![g, (Tok::Card, 30, Zone::Offer, -1), (Tok::Card, 33, Zone::Offer, -1), route],
            vec![(9, 1, -1), (9, 2, -1)]),
        (10, "crystal_sphere", vec![g, (Tok::SphereCell, 90, Zone::None, -1), (Tok::SphereCell, 90, Zone::None, -1), route],
            vec![(18, -1, 1), (18, -1, 2)]),
    ];
    for (kind, name, toks, cands) in cases {
        let (_, mut v) = frame_req(kind, &toks, &cands, kinds(&cands));
        v["expect_route"] = json!(true);
        let req = FrameReq::of(&v, None).unwrap();
        let n = cands.len();
        // The last candidate wins, then the first.
        let mut logits = vec![0.0; n];
        logits[n - 1] = 2.0;
        assert_track_a(&answer_a_only(&req, logits.clone()), n - 1, n, name);
        logits[0] = 4.0;
        assert_track_a(&answer_a_only(&req, logits), 0, n, name);
    }
}

/// A crystal sphere frame of 194 candidates (97 hidden cells, two tools;
/// W2-5's round trip on the kit's frames): the rows' probabilities, rounded
/// to 4 places, sum to 1 only within the rounding (194 x 1/194 rounds to
/// 194 x 0.0052 = 1.0088). That is not a C-OUT-3 violation; a real gap is.
#[test]
fn w2_c_out_3_allows_the_rounding_of_many_rows() {
    let mut toks = vec![(Tok::Global, 3, Zone::None, -1)];
    toks.extend((0..97).map(|_| (Tok::SphereCell, 90, Zone::None, -1)));
    toks.push((Tok::RouteSummary, 40, Zone::None, -1));
    let cands: Vec<(i32, i32, i32)> = (1..=97).flat_map(|t| [(18, -1, t), (18, -1, t)]).collect();
    let (_, mut v) = frame_req(10, &toks, &cands, kinds(&cands));
    v["expect_route"] = json!(true);
    let req = FrameReq::of(&v, None).unwrap();
    let mut logits = vec![0.0; cands.len()];
    logits[5] = 1e-3;
    let a = answer_a_only(&req, logits);
    assert_track_a(&a, 5, 194, "crystal_sphere");
    let sum: f64 = a["options"].as_array().unwrap().iter().map(|o| o["prob"].as_f64().unwrap()).sum();
    assert!((sum - 1.0).abs() > contract::PROB_SUM_TOL, "the rounding moved the sum: {sum}");
}

/// C-IN-3 holds each decision kind to its own moves and objects, and header
/// 11 to the kind.
#[test]
fn w2_c_in_3_holds_each_kind_to_its_own_moves() {
    let g = (Tok::Global, 3, Zone::None, -1);
    let route = (Tok::RouteSummary, 40, Zone::None, -1);
    let map = vec![g, (Tok::MapNode, 40, Zone::None, -1), (Tok::Card, 30, Zone::Offer, -1), route];
    let cases: Vec<(i64, bool, Vec<(Tok, i32, Zone, i32)>, Vec<(i32, i32, i32)>, &str)> = vec![
        (11, false, map.clone(), vec![(15, 1, 3), (1, -1, -1)], "end turn on the map"),
        (11, false, map.clone(), vec![(15, 2, 3)], "a move to a card"),
        (11, false, map.clone(), vec![(15, 1, 2)], "a move whose B is not its route"),
        (11, true, map.clone(), vec![(15, 1, 3)], "a map in a fight"),
        (8, false, map.clone(), vec![(5, 2, -1)], "a select in the shop"),
        (3, false, map.clone(), vec![(7, 1, -1)], "a card reward of a map node"),
        (4, false, map.clone(), vec![(3, 2, -1)], "a potion on a bundle"),
        (1, false, vec![g, (Tok::Card, 30, Zone::Hand, -1)], vec![(2, 1, -1)], "a fight turn out of a fight"),
    ];
    for (kind, fight, toks, cands, what) in cases {
        let (req, _) = frame_req_in(kind, fight, &toks, &cands, kinds(&cands));
        let got = lane().admit(&req).unwrap_err();
        assert!(ids(&got).contains(&"C-IN-3"), "{what}: {got:?}");
    }
}

/// C-IN-5 on a screen: a handle of another kind than its candidate is
/// recorded (the answer is not ok); track A still answers.
#[test]
fn w2_c_in_5_a_screen_handle_of_another_kind_is_recorded() {
    let toks = [(Tok::Global, 3, Zone::None, -1), (Tok::Option, 70, Zone::None, -1), (Tok::Option, 71, Zone::None, -1)];
    let (req, _) = frame_req(6, &toks, &[(12, 1, -1), (12, 2, -1)], json!([{"k": 12}, {"k": 3}]));
    let adm = lane().admit(&req).unwrap();
    assert_eq!(ids(&adm.no_track_b), ["C-IN-5"]);
    let a = answer_a_only(&req, vec![0.0, 1.0]);
    assert_eq!(a["best"]["cand"], json!(1));
    assert_eq!(a["contract"]["ok"], json!(false));
    assert_eq!(a["contract"]["violations"][0]["id"], json!("C-IN-5"));
}

/// A kit that leaves its format to the frame: the widths the model reads are
/// read off the frame's stated `obs_format`, and the surface table notes a
/// request whose `advice_for` does not carry the frame's kind.
#[test]
fn w2_c_in_reads_the_widths_off_the_frames_format_and_notes_the_surface() {
    let (_, mut v) = fight();
    v["kit"] = json!({"game": "v0.114.0", "header_ints": 34, "vocab_n": 2559, "vocab_sha": manifest_json()["vocab_sha"],
        "route_summary": true, "privileged": false});
    let adm = lane().admit(&FrameReq::of(&v, None).unwrap()).unwrap();
    assert_eq!(ids(&adm.notes), ["C-IN-1"], "only obs_format is unstated: {:?}", adm.notes);
    assert!(adm.notes[0].why.contains("obs_format"));
    assert!(contract::surface_note("map_select", 11).is_none());
    assert!(contract::surface_note("card_reward", 2).is_none());
    assert!(contract::surface_note("combat_action", 2).is_some());
    assert!(contract::surface_note("map_select", 6).unwrap().why.contains("event"));
    assert!(contract::surface_note("something_new", 6).is_none());
}

// -- the annotation lane ---------------------------------------------------------

/// An event frame and its checked answer (track A: option 1).
fn event_answer() -> (FrameReq, Frame, contract::Checked) {
    let toks = [(Tok::Global, 3, Zone::None, -1), (Tok::Option, 70, Zone::None, -1), (Tok::Option, 71, Zone::None, -1),
        (Tok::Potion, 60, Zone::Ally, -1)];
    let cands = [(12, 1, -1), (12, 2, -1), (3, 3, -1)];
    let (req, _) = frame_req(6, &toks, &cands, kinds(&cands));
    let lane = lane();
    let adm = lane.admit(&req).unwrap();
    let kit = frame_codec::copy(&adm.frame);
    let checked = lane.answer_checked(&Fixed(Some(vec![0.0, 2.0, 0.5])), &json!({}), &req, adm, None, "t").unwrap();
    (req, kit, checked)
}

fn rebuild(frame: Frame) -> annotate::Rebuild {
    annotate::Rebuild {
        frame,
        value: 3.0,
        next: Some(vec![Some((3.5, "MAP".into())), Some((2.0, "CARD_SELECT".into())), None]),
        path: Some(json!([{"col": 5, "row": 11, "index": 0, "label": "Monster"}])),
        path_note: Some(" · route M → R".into()),
        ..annotate::Rebuild::default()
    }
}

/// The values ahead and the route reach the answer only through the gate,
/// and never change what the contract checked.
#[test]
fn w2_annotate_adds_values_ahead_only_through_its_gate() {
    let (_, kit, checked) = event_answer();
    let plain = reply::send(checked.clone());
    let ann = annotate::annotate(annotate::Outcome::Read(Box::new(rebuild(frame_codec::copy(&kit)))), &kit);
    let a = reply::send(annotate::attach(checked.clone(), &ann));
    assert_eq!(a["annotate"]["status"], json!("ok"), "{}", a["annotate"]);
    assert_eq!(a["annotate"]["options"], json!(2));
    for k in ["best", "plan", "estimate", "contract", "track_b"] {
        assert_eq!(a[k], plain[k], "{k}");
    }
    let row = |a: &Value, c: u64| a["options"].as_array().unwrap().iter().find(|o| o["cand"] == json!(c)).unwrap().clone();
    assert_eq!(row(&a, 0)["dv"], json!(0.5));
    assert_eq!(row(&a, 0)["ev_at"], json!("MAP"));
    assert_eq!(row(&a, 1)["dv"], json!(-1.0));
    assert!(row(&a, 2).get("dv").is_none(), "no value ahead for the potion");
    assert_eq!(row(&a, 1)["prob"], row(&plain, 1)["prob"]);
    assert_eq!(a["path"], json!([{"col": 5, "row": 11, "label": "Monster"}]));
    assert!(a["note"].as_str().unwrap().ends_with(" · route M → R"));
    // The rebuild's frame differs (a candidate's features): nothing shows.
    let mut other = frame_codec::copy(&kit);
    other.cf[0] += 1.0;
    let ann = annotate::annotate(annotate::Outcome::Read(Box::new(rebuild(other))), &kit);
    let a = reply::send(annotate::attach(checked, &ann));
    assert_eq!(a["annotate"]["status"], json!("skipped"));
    assert!(a["annotate"]["why"].as_str().unwrap().starts_with("G-A"));
    assert!(a["options"].as_array().unwrap().iter().all(|o| o.get("dv").is_none()));
    assert!(a.get("path").is_none());
    assert_eq!(a["note"], plain["note"]);
    assert_eq!(a["best"], plain["best"]);
}

/// The old path failing, panicking or switched off empties the annotation
/// and nothing else.
#[test]
fn w2_annotate_failure_never_touches_the_answer() {
    let (_, kit, checked) = event_answer();
    let plain = reply::send(checked.clone());
    for (outcome, status) in [
        (annotate::Outcome::Failed("unexpected map move use_potion_ooc".into()), "failed"),
        (annotate::Outcome::Failed("engine_panic".into()), "failed"),
        (annotate::Outcome::Off("in a fight".into()), "off"),
    ] {
        let ann = annotate::annotate(outcome, &kit);
        let mut a = reply::send(annotate::attach(checked.clone(), &ann));
        assert_eq!(a["annotate"]["status"], json!(status));
        a.as_object_mut().unwrap().remove("annotate");
        assert_eq!(a, plain);
    }
}

/// A gate-passing rebuild whose values name candidates the answer does not
/// have (or would overwrite track A's own row fields) changes nothing it
/// should not.
#[test]
fn w2_annotate_cannot_reach_the_checked_fields() {
    let (_, kit, checked) = event_answer();
    let plain = reply::send(checked.clone());
    let mut ann = annotate::annotate(annotate::Outcome::Read(Box::new(rebuild(frame_codec::copy(&kit)))), &kit);
    let mut bad = serde_json::Map::new();
    bad.insert("prob".into(), json!(0.99));
    ann.options.push((7, bad.clone()));
    ann.options[0].1.insert("prob".into(), json!(0.99));
    let a = reply::send(annotate::attach(checked, &ann));
    assert_eq!(a["annotate"]["status"], json!("failed"), "{}", a["annotate"]);
    assert_eq!(a["options"], plain["options"]);
    assert_eq!(a["best"], plain["best"]);
}

// -- the live G1 map screen through the brain (model-backed) ------------------------

/// `tests/fixtures/live_g1_map_potion.json`: the G1 game's map request
/// `a107` (2026-12-07), Entropic Brew usable on the map. The old path
/// refused it ("unexpected map move use_potion_ooc"); with its frame (the
/// rebuild's own frame of it, encoded as the kit sends one) the lane answers
/// in candidate numbers and the annotation shows the values ahead. Needs
/// `STS2_AD_LIVE_MODEL` (the `.onnx` with its manifest beside it).
#[test]
fn w2_g1_map_with_a_potion_through_the_brain() {
    use sts2_advisor::display_names::Names;
    use sts2_advisor::instinct_advisor::{Context, ExternalBrain};
    let Ok(model) = std::env::var("STS2_AD_LIVE_MODEL") else {
        eprintln!("STS2_AD_LIVE_MODEL unset: skipped");
        return;
    };
    let state: Value = serde_json::from_str(include_str!("fixtures/live_g1_map_potion.json")).unwrap();
    let names = Names::default();
    let ctx = || Context { names: &names, cfg: None, mirror: None, session: None, sims: None };
    let old = AlphaDefect::new(model.clone().into()).advise(&state, "map_select", ctx(), &mut Vec::new());
    eprintln!("old path: {old:?}");
    let read = AlphaDefect::new(model.clone().into()).screen_read(&state, "map_select").expect("the rebuild reads the map");
    let f = sts2_alphadefect::backend::frame_of_copy(&read.frame);
    let acts: Vec<i32> = f.ci.chunks(5).map(|r| r[0]).collect();
    assert!(acts.contains(&3), "the rebuild offers the potion: {acts:?}");
    let with_frame = |f: &Frame| {
        let bytes = frame_codec::encode(f);
        let mut s = state.clone();
        s["frame"] = json!({"v": 1, "kind": f.header[H_KIND], "obs_format": f.header[H_FORMAT],
            "n_tok": f.num_tokens(), "n_cand": f.num_cands(), "b64": frame_codec::b64_encode(&bytes),
            "crc32": frame_codec::crc32(&bytes), "expect_route": true,
            "handles": f.ci.chunks(5).map(|r| json!({"k": r[0]})).collect::<Vec<_>>()});
        s
    };
    let mut log = Vec::new();
    let a = AlphaDefect::new(model.clone().into())
        .advise(&with_frame(&f), "map_select", ctx(), &mut log)
        .unwrap_or_else(|e| panic!("{e:?} {log:?}"));
    eprintln!("v6: best {} annotate {} note {}", a["best"], a["annotate"], a["note"]);
    assert_eq!(a["v"], json!(6), "{a}");
    assert!(a["best"]["cand"].as_u64().unwrap() < acts.len() as u64);
    assert_eq!(a["options"].as_array().unwrap().len(), acts.len());
    assert_eq!(a["track_b"]["status"], json!("skipped"));
    assert_eq!(a["contract"]["ok"], json!(true), "{}", a["contract"]);
    assert_eq!(a["annotate"]["status"], json!("ok"), "{}", a["annotate"]);
    // A frame the rebuild does not match: the same answer, no values ahead.
    let mut g = frame_codec::copy(&f);
    let at = g.cf.len() - 1;
    g.cf[at] += 1.0;
    let b = AlphaDefect::new(model.into())
        .advise(&with_frame(&g), "map_select", ctx(), &mut Vec::new())
        .unwrap();
    assert_eq!(b["v"], json!(6));
    assert_eq!(b["annotate"]["status"], json!("skipped"), "{}", b["annotate"]);
    assert!(b["options"].as_array().unwrap().iter().all(|o| o.get("dv").is_none()));
}
