//! The Direct Frame Bridge's Rust side (design
//! `fable_simadvisor_direct_frame_design_20261207.md` §4, Wave 1): a
//! request that carries the kit's frame (`frame`, protocol v6) is answered
//! from that frame, in candidate numbers.
//!
//! ```text
//! wire ─▶ contract (C-IN) ─▶ instinct (track A: the kit's frame through the model)
//!                               │
//!                               ├─ sync    board -> EntityMap (UIDs), handles -> keys
//!                               ├─ tactics track B: the rebuild's rules and search,
//!                               │          only through the gate (G-B1), track A's prior
//!                               └─ contract (C-OUT) ─▶ reply (v6 advice)
//! ```
//!
//! Track A answers every frame. Track B may only improve a fight turn's
//! move; any failure of it (an unknown id, a board without UIDs, candidates
//! that do not pair) skips it and track A's move goes out as it was. A
//! request without `frame` never reaches this module.

pub mod contract;
pub mod frame_codec;
pub mod instinct;
pub mod reply;
pub mod wire;
