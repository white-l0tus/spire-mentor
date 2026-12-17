//! An export on the engine's own frames: every decision of greedy Fool A10
//! runs (standard and Dread, tract's pick played) through tract and, when
//! `ORT_DYLIB_PATH` is set, ONNX Runtime's CPU provider, one by one and as
//! `eval_many` batches. `STS2_PARITY_DUMP=DIR` writes each backend's output
//! bits (and, for a model with the tactical block, the frames) for
//! `experiments/advisor/check_framenet_v5.py`, which compares them with
//! PyTorch's `forward_all`.
//!
//! ```text
//! STS2_AD_LIVE_MODEL=fool_v5_v10200.onnx ORT_DYLIB_PATH=libonnxruntime.so STS2_PARITY_DUMP=/tmp/parity \
//!     cargo nextest run --test onnx_engine_parity --run-ignored ignored-only --no-capture
//! ```
//!
//! `STS2_PARITY_VERSION` (v0.115.0) and `STS2_PARITY_PER_RUN` (200 decisions)
//! change what is played.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use fool_alphadefect_adapter::obs::{Frame, ObsState};
use fool_alphadefect_adapter::{Host, RunConfig};
use sts2_alphadefect::model::{Model, Output};
use sts2_core::{GameMode, GameVersion};

/// Largest absolute difference allowed between the backends: logits, value,
/// aux, fh, surv. A v5 network's logits and aux reach tens, where float32
/// itself is off by 2.6e-4 from float64 (`check_framenet_v5.py --float64`),
/// so only the value is held to 1e-4.
const TOL: [f32; 5] = [5e-4, 1e-4, 5e-4, 5e-4, 5e-4];

fn parts(o: &Output) -> [Vec<f32>; 5] {
    [
        o.logits.clone(),
        vec![o.value],
        o.aux.to_vec(),
        o.fh.concat(),
        o.surv.clone().unwrap_or_default(),
    ]
}

/// Every decision of greedy runs, up to `per_run` each.
fn frames(tract: &Model, per_run: usize) -> Vec<Frame> {
    let mut out = Vec::new();
    for (seed, mode) in [
        ("LS02560", GameMode::Standard),
        ("LS02561", GameMode::Dread),
        ("LS02562", GameMode::Standard),
        ("LS02563", GameMode::Dread),
        ("LS02564", GameMode::Standard),
        ("LS02565", GameMode::Dread),
    ] {
        let cfg = RunConfig {
            seed: seed.into(),
            ascension: 10,
            stall_turns: 20,
            loop_cut: true,
            route_summary: true,
        };
        let mut carry = ObsState::default();
        tract.tactical().arm(&mut carry);
        let (mut host, mut rm) = Host::new_run_after_mode(carry, &cfg, mode).expect("run");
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

/// One line per frame: the five outputs as f32 bits.
fn dump(path: &Path, outs: &[Output]) {
    let mut file = std::io::BufWriter::new(std::fs::File::create(path).expect("dump file"));
    for o in outs {
        let bits = parts(o).map(|p| p.into_iter().map(f32::to_bits).collect::<Vec<_>>());
        writeln!(file, "{}", serde_json::to_string(&bits).expect("json")).expect("write");
    }
}

#[test]
#[ignore = "requires STS2_AD_LIVE_MODEL"]
fn backends_agree_on_engine_frames() {
    let path = PathBuf::from(std::env::var("STS2_AD_LIVE_MODEL").expect("STS2_AD_LIVE_MODEL"));
    let var = |name: &str| std::env::var(name).ok();
    let version: GameVersion = var("STS2_PARITY_VERSION")
        .unwrap_or_else(|| "v0.115.0".into())
        .parse()
        .unwrap_or_else(|_| panic!("STS2_PARITY_VERSION"));
    let per_run = var("STS2_PARITY_PER_RUN").map_or(200, |v| v.parse().expect("a count"));
    let out_dir = var("STS2_PARITY_DUMP").map(PathBuf::from);
    let _scope = sts2_e2e::build::Scope::enter(version);
    sts2_core::event_log::arm_new_combats(true);

    let tract = Model::open("tract", &path).expect("tract");
    let frames = frames(&tract, per_run);
    let combat = frames.iter().filter(|f| f.header[11] != 0).count();
    let fs: Vec<&Frame> = frames.iter().collect();
    let mut backends = vec![("tract", tract)];
    if var("ORT_DYLIB_PATH").is_some() {
        backends.push(("ort", Model::open("ort-cpu", &path).expect("ort-cpu")));
    }
    if let Some(dir) = &out_dir {
        std::fs::create_dir_all(dir).expect("dump dir");
        if backends[0].1.tactical_calc() {
            let mut bytes = Vec::new();
            for f in &frames {
                sts2_alphadefect::aoti::frames::write(&mut bytes, f);
            }
            std::fs::write(dir.join("frames.bin"), bytes).expect("frames");
        }
    }

    let mut want: Vec<Output> = Vec::new();
    for (name, model) in &backends {
        model.set_cache(false);
        let t = std::time::Instant::now();
        let got: Vec<Output> = frames
            .iter()
            .map(|f| model.eval(f).expect("eval"))
            .collect();
        let ms = t.elapsed().as_secs_f64() * 1e3 / frames.len() as f64;
        let batched: Vec<Output> = fs
            .chunks(7)
            .flat_map(|c| model.eval_many(c).expect("eval_many"))
            .collect();
        if let Some(dir) = &out_dir {
            dump(&dir.join(format!("{name}.jsonl")), &got);
        }
        if want.is_empty() {
            want = got.clone();
        }
        let mut worst = [0f32; 5];
        let mut flips = 0;
        for set in [&got, &batched] {
            for (a, b) in want.iter().zip(set.iter()) {
                flips += usize::from(a.argmax() != b.argmax());
                for (w, (x, y)) in worst.iter_mut().zip(parts(a).iter().zip(parts(b).iter())) {
                    assert_eq!(x.len(), y.len());
                    for (p, q) in x.iter().zip(y) {
                        // Hazard exports hold -1e9 in the floors already passed.
                        let d = (p - q).abs();
                        assert!(d.is_finite());
                        *w = w.max(d);
                    }
                }
            }
        }
        eprintln!(
            "{name} vs tract over {} frames ({combat} in a fight, x2), tactical {}: max abs diff logits {:.3e} value {:.3e} aux {:.3e} fh {:.3e} surv {:.3e}, top-1 flips {flips}; {ms:.1} ms per frame",
            frames.len(),
            model.tactical_calc(),
            worst[0], worst[1], worst[2], worst[3], worst[4]
        );
        assert!(worst.iter().zip(TOL).all(|(&d, tol)| d <= tol), "{worst:?}");
        assert_eq!(flips, 0);
    }
}
