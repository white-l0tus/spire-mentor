//! What a model's ONNX reads is told by its input names, and each backend
//! feeds it: two tiny graphs with the inputs of a v3 export and of one with
//! the domain and tactical calculators, whose outputs read the inputs back
//! (`tests/support/signature_onnx.rs`).

#[path = "support/signature_onnx.rs"]
mod signature_onnx;

use fool_alphadefect_adapter::obs::{
    tac, Frame, Tok, Zone, CAND_FEATS, CAND_INTS, FORMAT_VERSION, TOK_FEATS, TOK_INTS,
};
use sts2_alphadefect::aoti::domain_calc::{Calc, Obs};
use sts2_alphadefect::model::{Model, Output};

use signature_onnx::Graph;

/// Out of a fight: a global record and two cards of the deck; three
/// candidates, the first two of which nothing observable tells apart, though
/// their tactical rows differ.
fn frame() -> Frame {
    let mut f = Frame::default();
    f.header[0] = FORMAT_VERSION;
    f.header[9] = 70;
    let tok = |kind: Tok, zone: i32| {
        let mut t = [0i32; TOK_INTS];
        (t[0], t[1], t[2], t[3]) = (kind as i32, 1, zone, -1);
        t
    };
    f.ti = [
        tok(Tok::Global, 0),
        tok(Tok::Card, Zone::Deck as i32),
        tok(Tok::Card, Zone::Deck as i32),
    ]
    .concat();
    f.tf = vec![0.0; 3 * TOK_FEATS];
    f.ci = [[1, 1, -1, 1, 0], [1, 1, -1, 1, 0], [2, -1, -1, 0, 0]].concat();
    assert_eq!(f.ci.len(), 3 * CAND_INTS);
    f.cf = vec![0.0; 3 * CAND_FEATS];
    f.cf[2 * CAND_FEATS] = 0.5;
    f.xg = (0..tac::GLOB).map(|i| i as f32 / 8.0).collect();
    f.xc = (0..3 * tac::CAND).map(|i| i as f32 / 16.0).collect();
    f
}

fn without_tactical_block(mut f: Frame) -> Frame {
    f.xg.clear();
    f.xc.clear();
    f
}

fn bits(o: &Output) -> Vec<u32> {
    let mut v = o.logits.clone();
    v.push(o.value);
    v.extend(o.aux);
    v.extend(o.fh.concat());
    v.into_iter().map(f32::to_bits).collect()
}

fn check_v3(model: &Model) {
    assert!(!model.tactical_calc());
    let f = frame();
    let o = model.eval(&f).expect("eval");
    // Two classes scattered back to three candidates; value sums their sizes.
    assert_eq!(o.logits, [0.0, 0.0, 0.5]);
    assert_eq!(o.value, 3.0);
    // A v3 export reads no tactical block, present or not.
    let bare = model.eval(&without_tactical_block(frame())).expect("eval");
    assert_eq!(bits(&o), bits(&bare));
}

fn check_dc_tc(model: &Model) {
    assert!(model.tactical_calc());
    let f = frame();
    let o = model.eval(&f).expect("eval");
    let mut calc = Calc::default();
    calc.compute(&Obs::of(&f).expect("obs"));
    let close = |a: f32, b: f32| assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    let glob_dc: f32 = calc.glob.iter().sum();
    let glob_tc: f32 = f.xg.iter().sum();
    assert!(glob_dc > 0.0 && calc.cand[0].iter().sum::<f32>() > 0.0);
    close(o.aux[0], glob_dc);
    close(o.aux[1], glob_tc);
    close(o.value, glob_dc + glob_tc);
    // Each class reads its first candidate's rows (0 and 2).
    for (i, rep) in [(0, 0), (1, 0), (2, 2)] {
        let tc = &f.xc[rep * tac::CAND..(rep + 1) * tac::CAND];
        close(
            o.logits[i],
            calc.cand[rep].iter().sum::<f32>() + tc.iter().sum::<f32>(),
        );
        assert_eq!(o.fh[i], tc[..5]);
    }
    // No block, or one of another size, is an error rather than zeros.
    for bad in [without_tactical_block(frame()), {
        let mut f = frame();
        f.xc.pop();
        f
    }] {
        let why = model.eval(&bad).unwrap_err();
        assert!(why.contains("tactical block"), "{why}");
    }
}

#[test]
fn tract_reads_the_inputs_the_export_names() {
    let v3 = signature_onnx::write(Graph::V3);
    check_v3(&Model::open("tract", v3.path()).expect("v3"));
    let dc_tc = signature_onnx::write(Graph::DcTc);
    check_dc_tc(&Model::open("tract", dc_tc.path()).expect("dc tc"));
}

#[test]
fn a_silent_runs_frames_feed_both_calculators() {
    runs_feed_both_calculators(sts2_core::potions::CharacterId::Silent, "SILENTDCTC");
}

#[test]
fn a_regents_runs_frames_feed_both_calculators() {
    runs_feed_both_calculators(sts2_core::potions::CharacterId::Regent, "REGENTDCTC");
}

/// Whole runs through a model that reads both calculators: every frame is
/// taken, and what comes back is finite.
fn runs_feed_both_calculators(who: sts2_core::potions::CharacterId, seed: &str) {
    use fool_alphadefect_adapter::{obs::ObsState, Host, RunConfig};
    use sts2_core::{GameMode, GameVersion};
    let _scope = sts2_e2e::build::Scope::enter(GameVersion::V0_115_0);
    sts2_core::event_log::arm_new_combats(true);
    let file = signature_onnx::write(Graph::DcTc);
    let model = Model::open("tract", file.path()).expect("dc tc");
    for mode in [GameMode::Standard, GameMode::Dread] {
        let mut carry = ObsState::default();
        model.tactical().arm(&mut carry);
        let cfg = RunConfig {
            seed: seed.into(),
            ascension: 10,
            stall_turns: 20,
            loop_cut: true,
            route_summary: true,
        };
        let (mut host, mut rm) =
            Host::new_run_as(carry, &cfg, mode, who).expect("a run");
        let (mut fights, mut stepped) = (0, false);
        for k in 0..600usize {
            let f = host.observe(&mut rm, stepped).expect("a frame");
            let n = f.choices.len();
            if n == 0 || f.frame.header[4] != 0 {
                break;
            }
            let o = model.eval(&f.frame).expect("eval");
            assert_eq!(o.logits.len(), n);
            assert!(o.value.is_finite() && o.logits.iter().chain(&o.aux).all(|x| x.is_finite()));
            fights += usize::from(f.kind == "Combat");
            host.step(&mut rm, (k * 7 + 3) % n).expect("a step");
            stepped = true;
        }
        assert!(fights > 20, "{mode:?}: {fights} fight decisions");
    }
}

#[test]
#[ignore = "requires ORT_DYLIB_PATH"]
fn ort_reads_the_inputs_the_export_names() {
    for (graph, check) in [
        (Graph::V3, check_v3 as fn(&Model)),
        (Graph::DcTc, check_dc_tc),
    ] {
        let file = signature_onnx::write(graph);
        let model = Model::open("ort-cpu", file.path()).expect("ort-cpu");
        check(&model);
        assert_eq!(model.backend(), "ort-cpu");
    }
}
