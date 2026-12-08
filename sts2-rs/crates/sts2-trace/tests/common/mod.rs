//! Shared fixtures for the integration tests.

#![allow(dead_code, unreachable_pub)] // each test crate uses a part of this

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use sts2_trace::{
    ActionTape, BlockKind, RunCore, RunRecord, Sections, SegmentHeader, SegmentReader,
    SegmentWriter, WriterOptions,
};

/// A directory removed on drop.
#[derive(Debug)]
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let path = std::env::temp_dir().join(format!(
            "sts2-trace-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub const HEADER: SegmentHeader = SegmentHeader {
    dataset_fp: 0x0123_4567_89ab_cdef,
    writer_id: 3,
    seq: 7,
    created_ms: 1_796_688_000_000,
};

/// Block boundaries that depend only on the input.
pub fn manual() -> WriterOptions {
    WriterOptions {
        level: 3,
        max_records: usize::MAX,
        max_raw_bytes: usize::MAX,
        max_delay: None,
        fsync_interval: None,
    }
}

pub fn small_run(i: u32) -> RunRecord {
    let core = RunCore {
        key_hash: u64::from(i) + 1,
        seed: format!("SEED{i}"),
        steps: 5,
        ..RunCore::default()
    };
    RunRecord::new(
        core,
        ActionTape::from_actions(vec![i, 1, 0, 2, 200]),
        vec![],
    )
    .unwrap()
}

/// Writes `blocks` blocks of two runs each (after one `META` block).
pub fn write_segment(path: &Path, blocks: u32, seal: bool) {
    let mut w = SegmentWriter::create(path, HEADER, manual()).unwrap();
    w.intern("FOOL").unwrap();
    w.flush().unwrap();
    for b in 0..blocks {
        for i in 0..2 {
            w.push(small_run(b * 2 + i)).unwrap();
        }
        w.flush().unwrap();
    }
    if seal {
        w.seal(1_796_688_000_500).unwrap();
    }
}

/// Block-by-block copy through the public API.
pub fn rewrite(reader: &SegmentReader, path: &Path) {
    let mut w = SegmentWriter::create(path, *reader.header(), manual()).unwrap();
    for (i, block) in reader.blocks().iter().enumerate() {
        match block.kind {
            BlockKind::Meta => w
                .write_meta_bytes(&reader.meta_block_bytes(i).unwrap())
                .unwrap(),
            BlockKind::Blob => {
                let blobs = reader.blob_block(i).unwrap();
                let contents: Vec<&[u8]> = blobs.iter().map(|(_, c)| c.as_slice()).collect();
                w.add_blobs(&contents).unwrap();
            }
            BlockKind::Runs => {
                for run in reader.run_block(i, Sections::ALL).unwrap() {
                    w.push(run).unwrap();
                }
                w.flush().unwrap();
            }
            BlockKind::Side => {
                for record in reader.side_block(i).unwrap() {
                    w.push_side(&record).unwrap();
                }
                w.flush().unwrap();
            }
        }
    }
    if let Some(footer) = reader.footer() {
        w.seal(footer.sealed_ms).unwrap();
    }
}
