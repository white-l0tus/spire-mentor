//! The compiled model against the Python reference, on real frames.
//!
//! * `dump --out FRAMES [--frames 240] [--runs 24] [--seed 0]
//!   [--tactical-calc 1|2|3]`: random Fool
//!   A10 runs (both builds and both modes, the player kept alive for most of
//!   them, so that every act is reached), and a sample of their decisions
//!   spread over the decision kinds and acts
//!   (`sts2_alphadefect::aoti::frames`). `scripts/aoti_fixture.py` makes the
//!   reference tensors, or the reference outputs, from the file.
//! * `eval --infer aoti:DIR[:GPU] --frames FRAMES --out JSONL [--threads 1]
//!   [--repeat 1]`: every frame through the model, a line `{"logits", "value"}`
//!   each (no logit: null), and the time.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use fool_alphadefect_adapter::obs::{Frame, ObsState, Tok, Zone, TOK_FEATS, TOK_INTS};
use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_alphadefect::aoti::frames;
use sts2_alphadefect::model::{Model, Output};
use sts2_core::run_manager::RunAction;
use sts2_core::{GameMode, GameVersion};

fn next(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x >> 8
}

/// Frames by decision kind, act, and whether they have one of the rare inputs.
type Kinds = BTreeMap<(i32, i32, bool), Vec<Frame>>;

/// A relic trader's offer, or a potion held after the first of two bosses.
fn rare(f: &Frame) -> bool {
    let rows = || {
        f.ti.as_chunks::<TOK_INTS>()
            .0
            .iter()
            .zip(f.tf.as_chunks::<TOK_FEATS>().0)
    };
    rows().any(|(t, x)| t[0] == Tok::Option as i32 && x[15] > 0.0)
        || f.header[17] > 0
            && f.header[24] > 0
            && rows().any(|(t, x)| {
                t[0] == Tok::Potion as i32 && t[2] == Zone::Ally as i32 && x[0] >= 0.0
            })
}

/// One random run's frames, with the tactical block of version `tactical`.
fn play(n: u64, tactical: u32, out: &mut Kinds) -> Result<(), String> {
    let mode = if n % 4 == 3 {
        GameMode::Dread
    } else {
        GameMode::Standard
    };
    let cfg = RunConfig {
        seed: format!("AOTI{n}"),
        ascension: 10,
        stall_turns: 20,
        loop_cut: true,
        route_summary: true,
    };
    let mut latches = ObsState::default();
    latches.set_tactical(tactical);
    let (mut host, mut rm) = Host::new_run_after_mode(latches, &cfg, mode)?;
    let mut x = (n + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    // One run in four is the player's own; in the others every decision finds
    // them at some HP of a large maximum.
    let alive = !n.is_multiple_of(4);
    let mut stepped = false;
    for _ in 0..4000 {
        if alive {
            let hp = 150 + (next(&mut x) % 150) as i32;
            rm.run_state.max_hp = 300;
            rm.run_state.current_hp = hp;
            if let Some(c) = rm.combat.as_mut().filter(|c| !c.is_over) {
                c.player.max_hp = 300;
                c.player.current_hp = hp;
                let me = c.player.creature_uid;
                if let Some(p) = c
                    .creatures
                    .iter_mut()
                    .find(|p| me.is_some_and(|m| m.0 == p.id))
                {
                    p.max_hp = 300;
                    p.current_hp = hp;
                }
            }
        }
        let f = host.observe(&mut rm, stepped)?;
        let count = f.frame.num_cands();
        if count == 0 || f.frame.header[4] != 0 {
            break;
        }
        let plays: Vec<usize> = (0..count)
            .filter(|&i| matches!(host.actions().get(i), Some(RunAction::PlayCard { .. })))
            .collect();
        let i = if !plays.is_empty() && !next(&mut x).is_multiple_of(10) {
            plays[next(&mut x) as usize % plays.len()]
        } else {
            next(&mut x) as usize % count
        };
        let key = (f.frame.header[1], f.frame.header[6], rare(&f.frame));
        out.entry(key).or_default().push(f.frame);
        host.step(&mut rm, i)?;
        stepped = true;
    }
    Ok(())
}

fn dump(arg: &dyn Fn(&str, &str) -> String) {
    let num = |k: &str, or: &str| arg(k, or).parse::<u64>().expect("a number");
    let (want, runs, seed) = (
        num("--frames", "240") as usize,
        num("--runs", "24"),
        num("--seed", "0"),
    );
    let mut kinds = Kinds::new();
    for n in seed..seed + runs {
        let v = if n % 2 == 0 {
            GameVersion::V0_114_0
        } else {
            GameVersion::V0_115_0
        };
        let _scope = sts2_e2e::build::Scope::enter(v);
        if let Err(e) = play(n, num("--tactical-calc", "1") as u32, &mut kinds) {
            eprintln!("run {n}: {e}");
        }
    }
    let seen: usize = kinds.values().map(Vec::len).sum();
    let mut x = seed | 1 << 40;
    let (mut bytes, mut taken, mut counts) = (Vec::new(), 0, BTreeMap::new());
    while taken < want.min(seen) {
        for (k, pool) in &mut kinds {
            // Fight decisions vary the most: four to one of the others.
            for _ in 0..if k.0 == 1 { 4 } else { 1 } {
                if taken == want || pool.is_empty() {
                    break;
                }
                let f = pool.swap_remove(next(&mut x) as usize % pool.len());
                frames::write(&mut bytes, &f);
                *counts.entry(*k).or_insert(0) += 1;
                taken += 1;
            }
        }
    }
    std::fs::write(arg("--out", "frames.bin"), bytes).expect("write");
    eprintln!("{taken} of {seen} frames; (decision, act, rare): {counts:?}");
}

fn eval(arg: &dyn Fn(&str, &str) -> String) {
    let bytes = std::fs::read(arg("--frames", "frames.bin")).expect("--frames");
    let num = |k: &str| arg(k, "1").parse::<usize>().expect("a number").max(1);
    let (threads, repeat) = (num("--threads"), num("--repeat"));
    let models = Model::open_shared(&arg("--infer", ""), threads).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2)
    });
    // The file is of the model's version, or its frames do not parse.
    let ver = models[0].tactical().ver.max(1);
    let frames = frames::read(&bytes, ver).expect("--frames");
    let outs: Mutex<Vec<Option<Output>>> = Mutex::new(vec![None; frames.len()]);
    let at = AtomicUsize::new(0);
    let trips = Mutex::new((0, 0));
    let t = std::time::Instant::now();
    std::thread::scope(|s| {
        for m in models {
            let (frames, outs, at, trips) = (&frames, &outs, &at, &trips);
            s.spawn(move || {
                m.set_cache(false);
                loop {
                    let i = at.fetch_add(1, Ordering::Relaxed);
                    if i >= frames.len() * repeat {
                        break;
                    }
                    let i = i % frames.len();
                    let o = m.eval(&frames[i]).expect("a frame with candidates");
                    outs.lock().expect("no panic")[i] = Some(o);
                }
                let mut best = trips.lock().expect("no panic");
                *best = (*best).max(m.shared_trips().unwrap_or_default());
            });
        }
    });
    let s = t.elapsed().as_secs_f64();
    let (trips, n) = trips.into_inner().expect("no panic");
    eprintln!(
        "{n} frames in {trips} calls, {s:.2} s, {:.0} frames/s",
        n as f64 / s
    );
    let lines: String = outs
        .into_inner()
        .expect("no panic")
        .into_iter()
        .map(|o| {
            let o = o.expect("every frame");
            let logits: Vec<Value> = o
                .logits
                .iter()
                .map(|&x| json!(x.is_finite().then_some(x)))
                .collect();
            format!("{}\n", json!({"logits": logits, "value": o.value}))
        })
        .collect();
    std::fs::write(arg("--out", "outputs.jsonl"), lines).expect("write");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |key: &str, or: &str| -> String {
        let at = args.iter().position(|a| a == key);
        at.and_then(|i| args.get(i + 1))
            .map_or_else(|| or.to_string(), Clone::clone)
    };
    match args.first().map(String::as_str) {
        Some("dump") => dump(&arg),
        Some("eval") => eval(&arg),
        _ => {
            eprintln!("aoti_check dump --out FRAMES [--frames N] [--runs N] [--seed N] | eval --infer aoti:DIR --frames FRAMES --out JSONL [--threads N] [--repeat N]");
            std::process::exit(2)
        }
    }
}
