//! `--infer aoti:` end to end over a stand-in library (`fixtures/aoti/
//! mock.c`, built here with the C compiler that links this test): opening it,
//! the buckets, the batches of several threads, whole games.

#![cfg(target_os = "linux")]

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use fool_alphadefect_adapter::obs::{Frame, ObsState};
use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_alphadefect::aoti::{frames, Aoti};
use sts2_alphadefect::model::{Model, ObsFormat, Output, Tactical};
use sts2_core::{GameMode, GameVersion};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/aoti");

/// A model directory with the stand-in library beside its manifest.
fn export(name: &str, buckets: &[[usize; 5]]) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("aoti-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    static LIB: OnceLock<Vec<u8>> = OnceLock::new();
    let lib = LIB.get_or_init(|| {
        let out = dir.join("built.so");
        let cc = Command::new(std::env::var_os("CC").unwrap_or("cc".into()))
            .args(["-shared", "-fPIC", "-O1", "-Wall", "-Werror", "-o"])
            .arg(&out)
            .arg(format!("{FIXTURES}/mock.c"))
            .arg("-lm")
            .status()
            .expect("a C compiler");
        assert!(cc.success());
        std::fs::read(out).unwrap()
    });
    std::fs::write(dir.join("libsts2_aoti.so"), lib).unwrap();
    let spec = |n: &str, t: &str, r: usize| json!({"name": n, "dtype": t, "rank": r});
    let buckets: Vec<Value> = buckets
        .iter()
        .enumerate()
        .map(|(i, &[b, k, w, s, m])| {
            let file = format!("bucket_b{i}.pt2");
            std::fs::write(dir.join(&file), "").unwrap();
            json!({"id": format!("b{i}"), "file": file, "dims": [b, k, w, s, m],
                "input_shapes": {"tok_feats": [s + 1, 30], "glob_tok": [s], "cand_ints": [b * m, 5],
                    "cand_step": [b * m], "cand_slot": [b * m], "glob_dc": [s, 32]},
                "output_shapes": {"logits": [b + 1, m], "v_pub": [b + 1]}})
        })
        .collect();
    let manifest = json!({
        "schema_version": 1, "device": "cpu", "precision": "fp32_strict", "skip_aux": true,
        "contract": {"attend": false, "dedup": "all", "xmem": true, "domain_calc": true, "tactical_calc": true},
        "input_specs": [spec("tok_feats", "f32", 2), spec("glob_tok", "i64", 1), spec("cand_ints", "i64", 2),
            spec("cand_step", "i64", 1), spec("cand_slot", "i64", 1), spec("glob_dc", "f32", 2)],
        "output_specs": [spec("logits", "f32", 2), spec("v_pub", "f32", 1)],
        "buckets": buckets});
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    dir
}

/// Rewrite the manifest in `dir`.
fn edit_manifest(dir: &Path, edit: impl Fn(&mut Value)) {
    let path = dir.join("manifest.json");
    let mut m: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    edit(&mut m);
    std::fs::write(path, m.to_string()).unwrap();
}

/// The parity fixture's frames, as many as there are.
fn real_frames() -> Vec<Frame> {
    let gz = std::fs::File::open(format!("{FIXTURES}/parity.gz")).unwrap();
    let mut b = Vec::new();
    flate2::read::GzDecoder::new(gz)
        .read_to_end(&mut b)
        .unwrap();
    let n = 4 + u32::from_le_bytes(b[..4].try_into().unwrap()) as usize;
    let head: Value = serde_json::from_slice(&b[4..n]).unwrap();
    frames::read(&b[n..n + head["frames"].as_u64().unwrap() as usize], 1).unwrap()
}

/// The stand-in's loads, frees and runs (of the copy of it in `dir`).
fn counts(dir: &Path) -> [i32; 3] {
    // SAFETY: the function has this type in mock.c.
    unsafe {
        let lib = libloading::Library::new(dir.join("libsts2_aoti.so")).unwrap();
        let f = lib
            .get::<unsafe extern "C" fn(i32) -> i32>(b"mock_count\0")
            .unwrap();
        [f(0), f(1), f(2)]
    }
}

fn same(a: &Output, b: &Output) -> bool {
    a.logits == b.logits && a.value == b.value
}

const BUCKETS: [[usize; 5]; 3] = [
    [1, 128, 192, 320, 64],
    [1, 128, 192, 320, 256],
    [8, 128, 192, 1024, 64],
];

/// A frame's answer is its own, and the same alone, in a call of many, and in
/// the batches that 8 threads' calls make; every package is freed.
#[test]
fn answers_do_not_depend_on_the_batch() {
    let dir = export("batches", &BUCKETS);
    let spec = dir.to_str().unwrap();
    let frames = real_frames();
    let alone = Aoti::open(spec, 1).unwrap().remove(0);
    assert_eq!(alone.tactical(), Tactical::unstated(true));
    let want: Vec<Output> = frames
        .iter()
        .map(|f| alone.eval_many(&[f]).unwrap().remove(0))
        .collect();
    assert_eq!(alone.trips(), (frames.len() as u64, frames.len() as u64));
    let mut duplicates = 0;
    for (f, o) in frames.iter().zip(&want) {
        assert_eq!((o.logits.len(), o.fh.len()), (f.num_cands(), f.num_cands()));
        assert!(o.logits[0].is_finite() && o.value.is_finite());
        duplicates += o.logits.iter().filter(|x| **x == f32::NEG_INFINITY).count();
    }
    assert!(duplicates > 50, "{duplicates} duplicate candidates");
    let values: std::collections::BTreeSet<u32> = want.iter().map(|o| o.value.to_bits()).collect();
    assert!(
        values.len() > frames.len() / 2,
        "the stand-in tells frames apart"
    );

    // One call of every frame: split over the buckets, the answers in order.
    let all: Vec<&Frame> = frames.iter().collect();
    let got = alone.eval_many(&all).unwrap();
    assert!(got.iter().zip(&want).all(|(a, b)| same(a, b)));
    let calls = alone.trips().0 - frames.len() as u64;
    assert!(calls > 30 && calls < 120, "{calls} calls");
    assert!(alone.eval_many(&[]).unwrap().is_empty());
    drop(alone);

    // Eight threads, calls of 1 to 5 frames, some threads leaving early.
    let seats = Aoti::open(spec, 8).unwrap();
    let before = counts(&dir);
    std::thread::scope(|s| {
        for (w, seat) in seats.into_iter().enumerate() {
            let (frames, want) = (&frames, &want);
            s.spawn(move || {
                for i in 0..100 * (w + 1) {
                    let pick: Vec<usize> = (0..1 + (i + w) % 5)
                        .map(|k| (i * 37 + w * 11 + k * 5) % frames.len())
                        .collect();
                    let call: Vec<&Frame> = pick.iter().map(|&k| &frames[k]).collect();
                    let got = seat.eval_many(&call).unwrap();
                    assert!(
                        got.len() == pick.len()
                            && got.iter().zip(&pick).all(|(o, &k)| same(o, &want[k]))
                    );
                }
                if w == 7 {
                    let (trips, n) = seat.trips();
                    assert!(n as f64 / trips as f64 > 2.0, "{n} frames in {trips} calls");
                }
            });
        }
    });
    let [loads, frees, runs] = counts(&dir);
    assert!(runs > before[2]);
    assert_eq!(loads, frees, "every package is freed");
    assert!(loads >= 4, "the buckets load as they are needed");
}

/// A frame with more candidates than any bucket is taken when its distinct
/// ones fit: the logits are placed by their numbers all the same.
#[test]
fn duplicates_make_room() {
    let wide = Aoti::open(export("wide", &BUCKETS).to_str().unwrap(), 1)
        .unwrap()
        .remove(0);
    let narrow = Aoti::open(
        export("narrow", &[[4, 128, 192, 1024, 4]])
            .to_str()
            .unwrap(),
        1,
    )
    .unwrap()
    .remove(0);
    let mut squeezed = 0;
    for f in real_frames() {
        let want = wide.eval_many(&[&f]).unwrap().remove(0);
        let distinct = want.logits.iter().filter(|x| x.is_finite()).count();
        if f.num_cands() > 4 && distinct <= 4 {
            assert!(same(&narrow.eval_many(&[&f]).unwrap()[0], &want));
            squeezed += 1;
        }
    }
    assert!(squeezed > 0);
}

/// A failed call fails for every thread, and from then on; none waits.
#[test]
fn a_failure_is_everyones() {
    let dir = export("failure", &[[2, 4, 4, 8, 2]]);
    let frames = real_frames();
    std::thread::scope(|s| {
        for seat in Aoti::open(dir.to_str().unwrap(), 4).unwrap() {
            let f = &frames[0];
            s.spawn(move || {
                for _ in 0..3 {
                    assert!(seat.eval_many(&[f]).unwrap_err().contains("fits no bucket"));
                }
            });
        }
    });
    let e = |spec: String| Model::open(&spec, Path::new("")).unwrap_err();
    assert!(e(format!("aoti:{}/none", dir.display())).contains("manifest.json"));
    std::fs::remove_file(dir.join("bucket_b0.pt2")).unwrap();
    assert!(e(format!("aoti:{}", dir.display())).contains("bucket_b0.pt2"));
}

/// Greedy games through [`Model`], as `run_eval` plays them: the same
/// decisions four at a time as one at a time.
#[test]
fn games_are_the_same_four_at_a_time() {
    let dir = export("games", &BUCKETS);
    let spec = format!("aoti:{}:cpu", dir.display());
    let play = |model: &Model, n: usize| -> Vec<(usize, u32)> {
        let _scope = sts2_e2e::build::Scope::enter(GameVersion::V0_115_0);
        let cfg = RunConfig {
            seed: format!("MOCK{n}"),
            ascension: 10,
            stall_turns: 20,
            loop_cut: true,
            route_summary: true,
        };
        let mut latches = ObsState::default();
        model.tactical().arm(&mut latches);
        let (mut host, mut rm) =
            Host::new_run_after_mode(latches, &cfg, GameMode::Standard).unwrap();
        let mut out = Vec::new();
        for step in 0..400 {
            let f = host.observe(&mut rm, step > 0).unwrap();
            if f.frame.num_cands() == 0 || f.frame.header[4] != 0 {
                break;
            }
            let o = model.eval(&f.frame).unwrap();
            out.push((o.argmax(), o.value.to_bits()));
            host.step(&mut rm, o.argmax()).unwrap();
        }
        out
    };
    let on_big_stack = |f: &mut (dyn FnMut() + Send)| {
        std::thread::scope(|s| {
            std::thread::Builder::new()
                .stack_size(16 << 20)
                .spawn_scoped(s, f)
                .unwrap()
                .join()
                .unwrap();
        });
    };
    let mut want = Vec::new();
    on_big_stack(&mut || {
        let one = Model::open(&spec, Path::new("")).unwrap();
        assert_eq!(one.backend(), spec);
        want = (0..4).map(|n| play(&one, n)).collect();
    });
    assert!(want.iter().all(|g| g.len() > 20));
    let models = Model::open_shared(&spec, 4).unwrap();
    std::thread::scope(|s| {
        for (n, m) in models.into_iter().enumerate() {
            let (want, play) = (&want, &play);
            std::thread::Builder::new()
                .stack_size(16 << 20)
                .spawn_scoped(s, move || assert_eq!(play(&m, n), want[n], "game {n}"))
                .unwrap();
        }
    });
    let [loads, frees, _] = counts(&dir);
    assert_eq!(loads, frees);
}

/// The observation format through [`Model`]: a manifest's `obs_format` is held
/// to, one without it is format 27 until the caller says 28, and every seat of
/// a shared model takes frames of the format it was given. (`Model::eval` ends
/// the process on a frame it cannot take, so the refusals are read off
/// [`Aoti`].)
#[test]
fn the_observation_format_is_the_manifests_or_the_callers() {
    let dir = export("obs-format", &BUCKETS);
    let spec = format!("aoti:{}", dir.display());
    let refused = |f: &Frame| {
        let aoti = Aoti::open(dir.to_str().unwrap(), 1).unwrap().remove(0);
        aoti.eval_many(&[f]).unwrap_err()
    };
    let old = real_frames().remove(0);
    assert_eq!(old.header[0], 27);
    let mut new = real_frames().remove(0);
    new.header[0] = 28;

    // No `obs_format`: 27, or what is asked.
    assert!(refused(&new).contains("format 28, want 27"));
    for mut model in Model::open_shared(&spec, 2).unwrap() {
        model.set_cache(false);
        assert_eq!(model.obs_format(), ObsFormat::default());
        model.eval(&old).unwrap();
        assert!(model.ask_obs_format(29).is_err());
        model.ask_obs_format(28).unwrap();
        assert_eq!(
            model.obs_format(),
            ObsFormat {
                ver: 28,
                stated: false
            }
        );
        // This would end the process had the seat's contract stayed at 27.
        model.eval(&new).unwrap();
    }

    edit_manifest(&dir, |m| m["obs_format"] = 28.into());
    assert!(refused(&old).contains("format 27, want 28"));
    let mut model = Model::open(&spec, Path::new("")).unwrap();
    assert_eq!(
        model.obs_format(),
        ObsFormat {
            ver: 28,
            stated: true
        }
    );
    model.eval(&new).unwrap();
    assert_eq!(
        model.ask_obs_format(27).unwrap_err(),
        "observation format 27 for a model of format 28"
    );
    model.ask_obs_format(28).unwrap();
    assert_eq!(
        model.obs_format(),
        ObsFormat {
            ver: 28,
            stated: true
        }
    );

    edit_manifest(&dir, |m| m["obs_format"] = 29.into());
    let e = Model::open(&spec, Path::new("")).unwrap_err();
    assert!(e.contains("observation format 29"), "{e}");
}
