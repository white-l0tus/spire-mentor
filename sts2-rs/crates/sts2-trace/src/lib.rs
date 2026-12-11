//! Codec for S2T v1 trace segments (`.s2t` / `.s2x`).
//!
//! A segment is a standard zstd stream: a skippable `FileHead`, blocks of
//! `BlockHead` + zstd frames, and a skippable `Footer` once sealed. The byte
//! layout is specified in `FORMAT.md` next to this crate; the Python
//! implementation (`sts2trace`) is checked against the vectors in
//! `tests/vectors/`.
//!
//! This crate knows nothing about the game engine. It stores what it is given
//! and checks only the container, the record framing and the internal
//! references (dictionary ids, parallel-array lengths, tape hash).
//!
//! ```no_run
//! use sts2_trace::{ActionTape, RunCore, RunRecord, SegmentHeader, SegmentReader, SegmentWriter, WriterOptions};
//!
//! # fn main() -> sts2_trace::Result<()> {
//! let header = SegmentHeader { dataset_fp: 1, writer_id: 0, seq: 0, created_ms: 0 };
//! let mut writer = SegmentWriter::create("seg/w000-000.s2t", header, WriterOptions::default())?;
//! let core = RunCore { seed: "JL5YZ9VYSL".into(), character: writer.intern("FOOL")?, ..RunCore::default() };
//! writer.push(RunRecord::new(core, ActionTape::from_actions(vec![0, 2, 1]), vec![])?)?;
//! writer.seal(0)?;
//!
//! let reader = SegmentReader::open("seg/w000-000.s2t")?;
//! for run in reader.runs() {
//!     let run = run?;
//!     assert_eq!(run.tape.actions, [0, 2, 1]);
//! }
//! # Ok(())
//! # }
//! ```

mod acts;
mod codes;
mod container;
mod error;
mod ext;
mod hash;
mod meta;
pub mod proto;
mod reader;
mod record;
mod varint;
mod writer;

pub use acts::{op, ActionTape, Control, ControlEvent};
pub use codes::{flags, EncOutcome, EncRoom, MapRoom, SeedClass};
pub use container::{
    BlockFooterEntry, BlockKind, Footer, SegmentHeader, CONTAINER_VERSION, SKIP_BLOCK_HEAD,
    SKIP_FILE_HEAD, SKIP_FOOTER,
};
pub use error::{Error, Result};
pub use ext::{ns, Codec, ExtRecord, SideRecord};
pub use hash::{blob_hash, hash64, hex64, parse_hex64, BlobHash};
pub use meta::{
    canonical_json, compute_key_hash, compute_obs_fp, compute_replay_fp, fingerprint, EngineEntry,
    IfaceEntry, KeyParts, MetaBlock, ModelCard, ObsEntry, ProducerEntry, SeedPolicy, META_SCHEMA,
};
pub use proto::{Cause, Kind, Origin, OriginKind, Result as RunResult, RunCore};
pub use reader::{
    read_run_block_at, recover, BlockInfo, Recovery, Sections, SegmentReader, TailDamage,
};
pub use record::RunRecord;
pub use writer::{SegmentWriter, WriterOptions};
