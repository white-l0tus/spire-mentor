//! Native GPU inference without Python (`run_eval --infer aoti:DIR[:GPU]`):
//! the checkpoint's public policy and value, compiled ahead of time
//! (`python -m sts2eval.export_aoti`), behind a C library.
//!
//! * [`domain_calc`], [`collate`]: one observation frame to what the model
//!   reads of it, as `sts2rl`'s `domain_calc.compute` and `collate_ragged`
//!   make it.
//! * [`bucket`]: the manifest, and a batch of frames padded into one of its
//!   fixed sizes, as `actor_cg.StaticBatch` makes it.
//! * [`ffi`]: `libsts2_aoti`, opened at run time (no libtorch to build).
//! * [`frames`]: frames in a file, to compare with the Python reference
//!   (`scripts/aoti_fixture.py`, `examples/aoti_check.rs`).
//! * [`runner`]: the batches of many run threads.

pub mod bucket;
pub mod collate;
pub mod domain_calc;
pub mod ffi;
pub mod frames;
pub mod runner;

#[cfg(test)]
mod tests;

pub use runner::Aoti;
