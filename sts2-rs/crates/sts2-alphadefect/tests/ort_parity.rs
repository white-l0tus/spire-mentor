//! ONNX Runtime's CPU provider against tract on the same frames: every
//! decision of a few greedy Fool A10 runs (tract's pick played), one by one
//! and as one `eval_many` batch.
//!
//! ```text
//! STS2_AD_LIVE_MODEL=fool_v4_v5000.onnx ORT_DYLIB_PATH=libonnxruntime.so \
//!     cargo test --test ort_parity -- --ignored --nocapture
//! ```

use std::path::Path;

use fool_alphadefect_adapter::obs::Frame;
use fool_alphadefect_adapter::{Host, RunConfig};
use sts2_alphadefect::model::{Model, Output};

/// Largest absolute difference allowed on any output.
const TOL: f32 = 1e-4;

/// Worst absolute difference per output: logits, value, aux, fh, surv.
fn worst(a: &Output, b: &Output, w: &mut [f32; 5]) {
    let m = |x: &[f32], y: &[f32]| {
        assert_eq!(x.len(), y.len());
        x.iter()
            .zip(y)
            .map(|(p, q)| (p - q).abs())
            .fold(0f32, f32::max)
    };
    let d = [
        m(&a.logits, &b.logits),
        (a.value - b.value).abs(),
        m(&a.aux, &b.aux),
        m(a.fh.as_flattened(), b.fh.as_flattened()),
        m(
            a.surv.as_deref().unwrap_or(&[]),
            b.surv.as_deref().unwrap_or(&[]),
        ),
    ];
    for (w, d) in w.iter_mut().zip(d) {
        assert!(d.is_finite());
        *w = w.max(d);
    }
}

/// Every decision of greedy runs on `seeds`, up to `per_run` each.
fn frames(tract: &Model, seeds: &[&str], per_run: usize) -> Vec<Frame> {
    let mut out = Vec::new();
    for seed in seeds {
        let (mut host, mut rm) = Host::new_run(&RunConfig {
            seed: (*seed).into(),
            ascension: 10,
            stall_turns: 20,
            loop_cut: true,
            route_summary: true,
        })
        .expect("run");
        let mut stepped = false;
        for _ in 0..per_run {
            let f = host.observe(&mut rm, stepped).expect("observe");
            if f.choices.is_empty() || f.frame.header[4] != 0 {
                break;
            }
            let pick = tract.eval(&f.frame).expect("tract").argmax();
            out.push(f.frame);
            host.step(&mut rm, pick).expect("step");
            stepped = true;
        }
    }
    out
}

#[test]
#[ignore = "requires STS2_AD_LIVE_MODEL and ORT_DYLIB_PATH"]
fn ort_cpu_matches_tract() {
    let path = std::env::var("STS2_AD_LIVE_MODEL").expect("STS2_AD_LIVE_MODEL");
    let path = Path::new(&path);
    let _scope = sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0);
    sts2_core::event_log::arm_new_combats(true);
    let tract = Model::open("tract", path).expect("tract");
    let ort = Model::open("ort-cpu", path).expect("ort-cpu");
    assert_eq!(ort.backend(), "ort-cpu");
    tract.set_cache(false);
    ort.set_cache(false);

    let frames = frames(&tract, &["LS02560", "LS02561", "LS02562"], 200);
    assert!(frames.len() > 300, "{} frames", frames.len());
    let t = std::time::Instant::now();
    let want: Vec<Output> = frames
        .iter()
        .map(|f| tract.eval(f).expect("tract"))
        .collect();
    let tract_one = t.elapsed();

    let mut w = [0f32; 5];
    let mut flips = 0;
    let t = std::time::Instant::now();
    let got: Vec<Output> = frames.iter().map(|f| ort.eval(f).expect("ort")).collect();
    let ort_one = t.elapsed();
    for (a, b) in want.iter().zip(&got) {
        worst(a, b, &mut w);
        flips += usize::from(a.argmax() != b.argmax());
    }
    // Side by side, in batches of seven (the AD search's width): the same
    // answers, in the batch's order.
    let fs: Vec<&Frame> = frames.iter().collect();
    let t = std::time::Instant::now();
    for c in fs.chunks(7) {
        tract.eval_many(c).expect("tract eval_many");
    }
    let tract_many = t.elapsed();
    let t = std::time::Instant::now();
    let batched: Vec<Output> = fs
        .chunks(7)
        .flat_map(|c| ort.eval_many(c).expect("ort eval_many"))
        .collect();
    let ort_many = t.elapsed();
    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3 / frames.len() as f64;
    eprintln!(
        "ms per frame: one by one tract {:.2} ort-cpu {:.2}; eval_many by 7 tract {:.2} ort-cpu {:.2}",
        ms(tract_one),
        ms(ort_one),
        ms(tract_many),
        ms(ort_many)
    );
    for (a, b) in want.iter().zip(&batched) {
        worst(a, b, &mut w);
        flips += usize::from(a.argmax() != b.argmax());
    }
    eprintln!(
        "ort-cpu vs tract over {} frames (x2): max abs diff logits {:.3e} value {:.3e} aux {:.3e} fh {:.3e} surv {:.3e}, top-1 flips {flips}",
        frames.len(),
        w[0], w[1], w[2], w[3], w[4]
    );
    assert!(w.iter().all(|&d| d <= TOL), "{w:?}");
    assert_eq!(flips, 0);
    assert_eq!(ort.backend(), "ort-cpu", "no run failed over to tract");
}
