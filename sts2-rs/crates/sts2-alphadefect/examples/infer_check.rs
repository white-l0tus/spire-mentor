//! Numerical agreement of a remote inference server with tract: the same
//! frames through both, the worst absolute difference per output and the
//! argmax agreement (an argmax flip is reported with its top-two gap, so an
//! exact tie between equal candidates reads as one).
//!
//! The frames are a JSON file of saved frames (`--frames`, the
//! `check_framenet.py` layout: header, tok_ints, tok_feats, cand_ints,
//! cand_feats; the privileged features are zeroed, as both backends do),
//! and every decision of `--runs N` greedy Fool A10 runs on the Rust engine
//! (`--seeds`, from `--start`; tract's pick is played).
//!
//! ```text
//! cargo +1.99.1 run --release --example infer_check -- --model fool_v32260.onnx \
//!     --infer remote:/tmp/ad0.sock --frames frames.json --seeds RV1.json --runs 3
//! ```

use std::path::PathBuf;

use fool_alphadefect_adapter::obs::{Frame, HEADER_INTS};
use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::Value;
use sts2_alphadefect::model::{Model, Output};
use sts2_core::GameVersion;

#[derive(Default)]
struct Diff {
    frames: usize,
    agree: usize,
    logits: f32,
    value: f32,
    aux: f32,
    fh: f32,
    flips: Vec<String>,
}

impl Diff {
    fn add(&mut self, what: &str, a: &Output, b: &Output) {
        let m = |x: &[f32], y: &[f32]| {
            x.iter()
                .zip(y)
                .map(|(p, q)| (p - q).abs())
                .fold(0f32, f32::max)
        };
        assert_eq!(a.logits.len(), b.logits.len(), "{what}: candidate counts");
        self.frames += 1;
        self.logits = self.logits.max(m(&a.logits, &b.logits));
        self.value = self.value.max((a.value - b.value).abs());
        self.aux = self.aux.max(m(&a.aux, &b.aux));
        self.fh = self.fh.max(m(a.fh.as_flattened(), b.fh.as_flattened()));
        let (ia, ib) = (a.argmax(), b.argmax());
        if ia == ib {
            self.agree += 1;
        } else {
            self.flips.push(format!(
                "{what}: tract {ia} ({:.6}) remote {ib} ({:.6}); tract's gap {:.2e}",
                a.logits[ia],
                b.logits[ib],
                a.logits[ia] - a.logits[ib]
            ));
        }
    }

    fn report(&self, name: &str) {
        println!(
            "{name}: {} frames, argmax agree {}/{} ({:.3}%), max abs diff logits {:.3e} value {:.3e} aux {:.3e} fh {:.3e}",
            self.frames,
            self.agree,
            self.frames,
            100.0 * self.agree as f64 / self.frames.max(1) as f64,
            self.logits,
            self.value,
            self.aux,
            self.fh
        );
        for f in self.flips.iter().take(20) {
            println!("  flip {f}");
        }
    }
}

fn ints(v: &Value) -> Vec<i32> {
    v.as_array()
        .into_iter()
        .flatten()
        .flat_map(|r| r.as_array().cloned().unwrap_or_else(|| vec![r.clone()]))
        .map(|x| i32::try_from(x.as_i64().expect("int")).expect("i32"))
        .collect()
}

fn floats(v: &Value) -> Vec<f32> {
    v.as_array()
        .into_iter()
        .flatten()
        .flat_map(|r| r.as_array().cloned().unwrap_or_else(|| vec![r.clone()]))
        .map(|x| x.as_f64().expect("float") as f32)
        .collect()
}

fn frame_of(j: &Value) -> Frame {
    let mut f = Frame::default();
    let h = ints(&j["header"]);
    f.header[..h.len().min(HEADER_INTS)].copy_from_slice(&h[..h.len().min(HEADER_INTS)]);
    f.ti = ints(&j["tok_ints"]);
    f.tf = floats(&j["tok_feats"]);
    f.ci = ints(&j["cand_ints"]);
    f.cf = floats(&j["cand_feats"]);
    f
}

fn main() {
    let mut model = PathBuf::from("fool_v32260.onnx");
    let mut infer = String::new();
    let mut frames: Option<PathBuf> = None;
    let mut seeds: Option<PathBuf> = None;
    let (mut start, mut runs) = (0usize, 0usize);
    let v: Vec<String> = std::env::args().skip(1).collect();
    for k in (0..v.len()).step_by(2) {
        let x = v.get(k + 1).cloned().unwrap_or_default();
        match v[k].as_str() {
            "--model" => model = x.into(),
            "--infer" => infer = x,
            "--frames" => frames = Some(x.into()),
            "--seeds" => seeds = Some(x.into()),
            "--start" => start = x.parse().expect("--start"),
            "--runs" => runs = x.parse().expect("--runs"),
            o => panic!("unknown flag {o}"),
        }
    }
    let tract = Model::load(&model).expect("tract model");
    let remote = Model::open(&infer, &model).expect("--infer");
    if let Some(p) = frames {
        let j: Value =
            serde_json::from_str(&std::fs::read_to_string(p).expect("frames")).expect("json");
        let mut d = Diff::default();
        for (i, fj) in j.as_array().expect("frames array").iter().enumerate() {
            let f = frame_of(fj);
            d.add(
                &format!("saved frame {i}"),
                &tract.eval(&f).expect("tract"),
                &remote.eval(&f).expect("remote"),
            );
        }
        d.report("saved frames");
    }
    if runs > 0 {
        let _scope = sts2_e2e::build::Scope::enter(GameVersion::V0_114_0);
        sts2_core::event_log::arm_new_combats(true);
        let raw = std::fs::read_to_string(seeds.expect("--seeds")).expect("seeds");
        let j: Value = serde_json::from_str(&raw).expect("seeds json");
        let list: Vec<String> = j
            .get("seeds")
            .unwrap_or(&j)
            .as_array()
            .expect("seeds")
            .iter()
            .map(|s| s.as_str().expect("seed").to_string())
            .collect();
        let mut d = Diff::default();
        for seed in list.iter().skip(start).take(runs) {
            let (mut host, mut rm) = Host::new_run(&RunConfig {
                seed: seed.clone(),
                ascension: 10,
                stall_turns: 20,
                loop_cut: true,
                route_summary: true,
            })
            .expect("run");
            let mut stepped = false;
            let mut floor = 0;
            for step in 0..6000 {
                let f = host.observe(&mut rm, stepped).expect("observe");
                floor = f.frame.header[7];
                if f.choices.is_empty() || f.frame.header[4] != 0 {
                    break;
                }
                let a = tract.eval(&f.frame).expect("tract");
                let b = remote.eval(&f.frame).expect("remote");
                d.add(&format!("{seed} step {step}"), &a, &b);
                host.step(&mut rm, a.argmax()).expect("step");
                stepped = true;
            }
            println!("{seed}: floor {floor} (frames so far {})", d.frames);
        }
        d.report("live frames");
    }
}
