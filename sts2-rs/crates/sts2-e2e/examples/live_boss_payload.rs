//! Capture compact payloads while evaluating new boss pairs.
#[cfg(feature = "boss-state")]
#[path = "support/live_boss_payload.rs"]
mod forward;
#[cfg(feature = "boss-state")]
#[path = "support/gpu_pick.rs"]
mod gpu;
#[cfg(feature = "boss-state")]
fn main() {
    forward::run();
}
#[cfg(not(feature = "boss-state"))]
fn main() {
    eprintln!("build with --features boss-state");
    std::process::exit(2);
}
