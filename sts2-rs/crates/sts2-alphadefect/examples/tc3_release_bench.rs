//! `--release` latency bench of the `tc=3` columns. The body lives in
//! `experiments/tc3_release_bench/src/bench.rs`; see REPORT.md next to it.
#![allow(clippy::all, clippy::pedantic, dead_code, unused_imports)]
#![recursion_limit = "512"]

#[path = "/home/bluearan/sts2/experiments/tc3_release_bench/src/bench.rs"]
mod bench;

fn main() {
    bench::main()
}
