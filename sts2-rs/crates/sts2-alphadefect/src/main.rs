//! `SimAdvisor` with the AlphaDefect Fool brain linked in: the same command
//! line as the plain binary (`sim_advisor::cli`), plus `--alphadefect-model`.
#![allow(unsafe_code)]

use std::ffi::{c_int, c_long};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const MI_OPTION_PURGE_DELAY: c_int = 15;

extern "C" {
    fn mi_option_set(option: c_int, value: c_long);
}

fn main() -> std::process::ExitCode {
    // SAFETY: as `sim-advisor`'s allocator: an in-range option index, set
    // before any other thread exists.
    unsafe { mi_option_set(MI_OPTION_PURGE_DELAY, -1) };
    sim_advisor::set_external_brain(sts2_alphadefect::factory);
    sim_advisor::cli::main()
}
