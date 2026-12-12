//! Replay the tapes of `run_eval --telemetry --record-actions` records and
//! check each document against its record (`sts2_wasm::verify`).
//!
//! ```text
//! cargo +1.99.1 run --release --example verify_tapes -- [--dread] \
//!     [--out DIR] records.jsonl ...
//! ```
//!
//! `--out DIR` keeps each document (`SEED.json`) and tape (`SEED.tape.json`)
//! for `scripts/replay_node.mjs`. Exits 1 on any mismatch.

use std::path::PathBuf;

use serde_json::Value;
use sts2_wasm::verify::check_record;

fn main() {
    let mut dread = false;
    let mut out: Option<PathBuf> = None;
    let mut files = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--dread" => dread = true,
            "--out" => out = args.next().map(PathBuf::from),
            _ => files.push(a),
        }
    }
    if let Some(d) = &out {
        std::fs::create_dir_all(d).expect("out dir");
    }
    let (mut runs, mut wins, mut failed) = (0usize, 0usize, 0usize);
    let (mut secs, mut bytes, mut scenes) = (0.0f64, 0usize, 0usize);
    for file in files {
        for line in std::fs::read_to_string(&file).expect("records").lines() {
            let record: Value = serde_json::from_str(line).expect("record");
            let seed = record["seed"].as_str().expect("seed");
            let tape = record["actions"].to_string();
            let t = std::time::Instant::now();
            // Records of builds after v0.114.0 name theirs.
            let version = record["game_version"].as_str().map(str::to_owned);
            let text = sts2_wasm::replay_run_json(seed, "FOOL", dread, &tape, version);
            secs += t.elapsed().as_secs_f64();
            let doc: Value = serde_json::from_str(&text).expect("a JSON document");
            runs += 1;
            wins += usize::from(doc["status"] == "victory");
            bytes += text.len();
            scenes += doc["scenes"].as_array().map_or(0, Vec::len);
            let bad = check_record(&record, &doc);
            if !bad.is_empty() {
                failed += 1;
                println!("{file} {seed}:");
                for b in bad.iter().take(8) {
                    println!("  {b}");
                }
            }
            if let Some(d) = &out {
                let name = format!("{seed}{}", if dread { ".dread" } else { "" });
                std::fs::write(d.join(format!("{name}.json")), &text).expect("document");
                std::fs::write(d.join(format!("{name}.tape.json")), &tape).expect("tape");
            }
        }
    }
    let n = runs.max(1);
    println!(
        "{runs} runs ({wins} wins), {failed} mismatched; mean {:.0} ms, {} KB, {} scenes",
        secs * 1000.0 / n as f64,
        bytes / n / 1024,
        scenes / n
    );
    std::process::exit(i32::from(failed > 0 || runs == 0));
}
