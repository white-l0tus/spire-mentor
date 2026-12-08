//! Append-only segment writer. Every block is assembled in memory and handed to
//! one `write` on an `O_APPEND` file.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::path::Path;
use std::time::{Duration, Instant};

use prost::Message as _;

use crate::acts::{Control, ControlEvent};
use crate::codes::flags;
use crate::container::{
    BlockFooterEntry, BlockHead, BlockKind, Footer, Records, SegmentHeader, ACTS, CORE, EXT,
    MAX_FRAME_RAW,
};
use crate::error::{Error, Result};
use crate::ext::{encode_ext, ExtRecord, SideRecord};
use crate::hash::{blob_hash, BlobHash};
use crate::meta::MetaBlock;
use crate::proto::{Origin, RunCore};
use crate::reader::SegmentReader;
use crate::record::RunRecord;

/// Flush and compression policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WriterOptions {
    /// zstd level.
    pub level: i32,
    /// Runs (or sidecar records) per block.
    pub max_records: usize,
    /// Flush once the buffered frames reach this size before compression.
    pub max_raw_bytes: usize,
    /// Flush this long after the first buffered record. Checked on `push` and
    /// [`SegmentWriter::tick`]; there is no timer thread.
    pub max_delay: Option<Duration>,
    /// `fsync` at most this often; `None` syncs only on seal.
    pub fsync_interval: Option<Duration>,
}

impl Default for WriterOptions {
    /// 64 runs, 256 KiB or 5 s per block, zstd-3, `fsync` every 5 s.
    fn default() -> Self {
        Self {
            level: 3,
            max_records: 64,
            max_raw_bytes: 256 << 10,
            max_delay: Some(Duration::from_secs(5)),
            fsync_interval: Some(Duration::from_secs(5)),
        }
    }
}

impl WriterOptions {
    /// Full recording during training: 256 runs per block.
    pub fn training() -> Self {
        Self {
            max_records: 256,
            max_raw_bytes: 1 << 20,
            ..Self::default()
        }
    }

    /// Compaction and finalization: 256 runs, zstd-19, block boundaries that
    /// depend only on the input.
    pub fn compaction() -> Self {
        Self {
            level: 19,
            max_records: 256,
            max_raw_bytes: usize::MAX,
            max_delay: None,
            fsync_interval: None,
        }
    }
}

#[derive(Debug, Default)]
struct PendingRuns {
    core: Records,
    acts: Records,
    ext: Records,
    any_ext: bool,
}

impl PendingRuns {
    fn raw_len(&self) -> usize {
        self.core.raw_len() + self.acts.raw_len() + self.ext.raw_len()
    }
}

/// Writer of one segment. One writer per file.
///
/// Dropping an unsealed writer flushes the buffered records and leaves the
/// segment unsealed. After a failed write the writer refuses further work;
/// [`SegmentWriter::resume`] continues the file.
pub struct SegmentWriter {
    file: File,
    header: SegmentHeader,
    options: WriterOptions,
    compressor: zstd::bulk::Compressor<'static>,
    len: u64,
    index: Vec<BlockFooterEntry>,
    n_runs: u64,
    /// Everything declared so far, including strings not yet on disk.
    meta: MetaBlock,
    ids: BTreeMap<String, u32>,
    new_strings: BTreeMap<u32, String>,
    blobs: BTreeSet<BlobHash>,
    runs: PendingRuns,
    side: Records,
    buffered_since: Option<Instant>,
    synced_at: Instant,
    closed: bool,
}

impl fmt::Debug for SegmentWriter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SegmentWriter")
            .field("header", &self.header)
            .field("len", &self.len)
            .field("n_runs", &self.n_runs)
            .field("buffered_runs", &self.runs.core.len())
            .finish_non_exhaustive()
    }
}

impl SegmentWriter {
    fn new(file: File, header: SegmentHeader, options: WriterOptions, len: u64) -> Result<Self> {
        let mut compressor = zstd::bulk::Compressor::new(options.level)?;
        compressor.include_checksum(true)?;
        Ok(Self {
            file,
            header,
            options,
            compressor,
            len,
            index: Vec::new(),
            n_runs: 0,
            meta: MetaBlock::default(),
            ids: BTreeMap::new(),
            new_strings: BTreeMap::new(),
            blobs: BTreeSet::new(),
            runs: PendingRuns::default(),
            side: Records::default(),
            buffered_since: None,
            synced_at: Instant::now(),
            closed: false,
        })
    }

    /// Creates a new segment; fails if the file exists.
    pub fn create(
        path: impl AsRef<Path>,
        header: SegmentHeader,
        options: WriterOptions,
    ) -> Result<Self> {
        let mut file = OpenOptions::new()
            .append(true)
            .create_new(true)
            .open(path)?;
        let head = header.to_frame();
        file.write_all(&head)?;
        Self::new(file, header, options, head.len() as u64)
    }

    /// Continues an unsealed segment, first truncating a damaged tail. Fails on
    /// a sealed segment and on damage in front of intact blocks.
    pub fn resume(path: impl AsRef<Path>, options: WriterOptions) -> Result<Self> {
        let path = path.as_ref();
        let reader = SegmentReader::open_tolerant(path)?;
        if reader.is_sealed() {
            return Err(Error::invalid("segment is sealed"));
        }
        let file = OpenOptions::new().append(true).open(path)?;
        let len = reader.valid_len();
        if reader.tail_damage().is_some() {
            file.set_len(len)?;
            file.sync_all()?;
        }
        let mut writer = Self::new(file, *reader.header(), options, len)?;
        writer.n_runs = reader.run_count();
        writer.meta = reader.meta().clone();
        for (&id, s) in &writer.meta.strings {
            writer.ids.entry(s.clone()).or_insert(id);
        }
        for (i, block) in reader.blocks().iter().enumerate() {
            writer.index.push(BlockFooterEntry {
                offset: block.offset,
                n_records: block.n_records,
                kind: block.kind,
            });
            if block.kind == BlockKind::Blob {
                writer
                    .blobs
                    .extend(reader.blob_block(i)?.into_iter().map(|(h, _)| h));
            }
        }
        Ok(writer)
    }

    pub fn header(&self) -> &SegmentHeader {
        &self.header
    }

    /// Runs accepted so far, buffered ones included.
    pub fn run_count(&self) -> u64 {
        self.n_runs + self.runs.core.len() as u64
    }

    /// Everything declared so far.
    pub fn meta(&self) -> &MetaBlock {
        &self.meta
    }

    fn check_open(&self) -> Result<()> {
        if self.closed {
            return Err(Error::invalid(
                "writer is closed after a failed write; resume the segment",
            ));
        }
        Ok(())
    }

    /// Dictionary id of `s`, defining it if new. New strings reach the disk in
    /// a `META` block before the next block that could use them.
    pub fn intern(&mut self, s: &str) -> Result<u32> {
        if let Some(&id) = self.ids.get(s) {
            return Ok(id);
        }
        let id = self
            .meta
            .strings
            .keys()
            .next_back()
            .map_or(Some(1), |&max| max.checked_add(1))
            .ok_or_else(|| Error::invalid("dictionary is full"))?;
        self.ids.insert(s.to_owned(), id);
        self.meta.strings.insert(id, s.to_owned());
        self.new_strings.insert(id, s.to_owned());
        Ok(id)
    }

    /// Writes a `META` block now (together with any strings still pending).
    pub fn write_meta(&mut self, block: &MetaBlock) -> Result<()> {
        self.check_open()?;
        let mut merged = self.meta.clone();
        merged.merge(block)?;
        let mut out = block.clone();
        out.strings
            .extend(self.new_strings.iter().map(|(&k, v)| (k, v.clone())));
        self.put_meta(&out)?;
        for (&id, s) in &block.strings {
            self.ids.entry(s.clone()).or_insert(id);
        }
        self.meta = merged;
        self.new_strings.clear();
        Ok(())
    }

    /// Writes a `META` record taken from another segment
    /// ([`SegmentReader::meta_block_bytes`]) without re-serializing it, so that
    /// explicit nulls and number spellings of the original writer survive.
    pub fn write_meta_bytes(&mut self, record: &[u8]) -> Result<()> {
        self.check_open()?;
        let block = MetaBlock::from_bytes(record)?;
        self.flush_strings()?;
        let mut merged = self.meta.clone();
        merged.merge(&block)?;
        self.put_meta_record(record)?;
        for (&id, s) in &block.strings {
            self.ids.entry(s.clone()).or_insert(id);
        }
        self.meta = merged;
        Ok(())
    }

    fn put_meta(&mut self, block: &MetaBlock) -> Result<()> {
        let bytes = block.to_bytes()?;
        MetaBlock::from_bytes(&bytes)?;
        self.put_meta_record(&bytes)
    }

    fn put_meta_record(&mut self, bytes: &[u8]) -> Result<()> {
        if bytes.len() > MAX_FRAME_RAW / 2 {
            return Err(Error::invalid("META record too large"));
        }
        let mut records = Records::default();
        records.push(bytes);
        self.write_block(BlockKind::Meta, [Some(&records), None, None])
    }

    fn flush_strings(&mut self) -> Result<()> {
        if self.new_strings.is_empty() {
            return Ok(());
        }
        let block = MetaBlock {
            strings: self.new_strings.clone(),
            ..MetaBlock::default()
        };
        self.put_meta(&block)?;
        self.new_strings.clear();
        Ok(())
    }

    /// Stores content-addressed blobs, skipping those the segment already
    /// holds, as one `BLOB` block written now.
    pub fn add_blobs(&mut self, contents: &[&[u8]]) -> Result<Vec<BlobHash>> {
        self.check_open()?;
        let mut records = Records::default();
        let mut added = BTreeSet::new();
        let mut hashes = Vec::with_capacity(contents.len());
        for content in contents {
            let hash = blob_hash(content);
            hashes.push(hash);
            if self.blobs.contains(&hash) || !added.insert(hash) {
                continue;
            }
            if records.raw_len().saturating_add(content.len() + 20) > MAX_FRAME_RAW {
                return Err(Error::invalid("blob block too large"));
            }
            let mut record = hash.to_vec();
            record.extend_from_slice(content);
            records.push(&record);
        }
        if !records.is_empty() {
            self.write_block(BlockKind::Blob, [Some(&records), None, None])?;
            self.blobs.extend(added);
        }
        Ok(hashes)
    }

    pub fn add_blob(&mut self, content: &[u8]) -> Result<BlobHash> {
        Ok(self.add_blobs(&[content])?[0])
    }

    fn check_string(&self, id: u32, what: &str) -> Result<&str> {
        self.meta
            .strings
            .get(&id)
            .map(String::as_str)
            .ok_or_else(|| Error::invalid(format!("{what}: undefined string id {id}")))
    }

    fn check_run(&self, core: &RunCore, controls: &[ControlEvent]) -> Result<()> {
        core.check_shape()?;
        for (what, ids) in [
            ("character", std::slice::from_ref(&core.character)),
            ("enc_id", &core.enc_id),
            ("dominion", &core.dominion),
        ] {
            for &id in ids.iter().filter(|&&id| id != 0) {
                self.check_string(id, what)?;
            }
        }
        for c in controls {
            if let Some(Control::Resolve { potions, .. }) = c.decode()? {
                for id in potions {
                    self.check_string(id, "resolve potion")?;
                }
            }
        }
        Ok(())
    }

    /// Extensions in canonical order: by namespace string, no duplicates.
    fn sorted_ext<'a>(&self, ext: &'a [ExtRecord]) -> Result<Vec<&'a ExtRecord>> {
        let mut named = ext
            .iter()
            .map(|e| Ok((self.check_string(e.ns, "ext namespace")?, e)))
            .collect::<Result<Vec<_>>>()?;
        named.sort_by_key(|&(name, _)| name);
        if let Some(w) = named.windows(2).find(|w| w[0].0 == w[1].0) {
            return Err(Error::invalid(format!("duplicate extension {}", w[0].0)));
        }
        Ok(named.into_iter().map(|(_, e)| e).collect())
    }

    /// Buffers one run and flushes if a limit is reached. The record is checked
    /// first: parallel arrays, dictionary references, `steps` and `tape_hash`.
    pub fn push(&mut self, run: RunRecord) -> Result<()> {
        self.check_open()?;
        let RunRecord {
            mut core,
            tape,
            ext,
        } = run;
        self.check_run(&core, &tape.controls)?;
        if core.flags & flags::NO_TAPE != 0 {
            // Imported summary: any tape_hash is the original one.
            if !tape.actions.is_empty() || !tape.controls.is_empty() {
                return Err(Error::invalid("run flagged NO_TAPE has a tape"));
            }
        } else {
            if !tape.actions.is_empty() && core.steps as usize != tape.actions.len() {
                return Err(Error::invalid("steps does not match the number of actions"));
            }
            if let Some(stored) = core.tape_hash {
                if stored != tape.tape_hash(&self.meta.strings)? {
                    return Err(Error::invalid("tape_hash does not match the tape"));
                }
            }
        }
        core.origin.get_or_insert_with(Origin::default);

        let core_record = core.encode_to_vec();
        let mut acts_record = Vec::new();
        tape.encode(&mut acts_record)?;
        let mut ext_record = Vec::new();
        encode_ext(&self.sorted_ext(&ext)?, &mut ext_record);

        let added = core_record.len() + acts_record.len() + ext_record.len() + 12;
        if added > MAX_FRAME_RAW / 2 {
            return Err(Error::invalid("run record too large"));
        }
        if self.runs.raw_len().saturating_add(added) > MAX_FRAME_RAW {
            self.flush()?;
        }
        self.runs.core.push(&core_record);
        self.runs.acts.push(&acts_record);
        self.runs.ext.push(&ext_record);
        self.runs.any_ext |= !ext_record.is_empty();
        self.after_push()
    }

    /// Buffers one sidecar record.
    pub fn push_side(&mut self, record: &SideRecord) -> Result<()> {
        self.check_open()?;
        self.check_string(record.ns, "side namespace")?;
        let mut bytes = Vec::new();
        record.encode(&mut bytes);
        if bytes.len() > MAX_FRAME_RAW / 2 {
            return Err(Error::invalid("sidecar record too large"));
        }
        if self.side.raw_len().saturating_add(bytes.len() + 4) > MAX_FRAME_RAW {
            self.flush()?;
        }
        self.side.push(&bytes);
        self.after_push()
    }

    fn after_push(&mut self) -> Result<()> {
        self.buffered_since.get_or_insert_with(Instant::now);
        if self.runs.core.len().max(self.side.len()) >= self.options.max_records
            || self.runs.raw_len().max(self.side.raw_len()) >= self.options.max_raw_bytes
        {
            return self.flush();
        }
        self.tick()
    }

    /// Flushes if the buffered records are older than `max_delay`.
    pub fn tick(&mut self) -> Result<()> {
        match (self.buffered_since, self.options.max_delay) {
            (Some(since), Some(delay)) if since.elapsed() >= delay => self.flush(),
            _ => Ok(()),
        }
    }

    /// Writes pending strings and buffered records. A failure closes the
    /// writer, so that a later `seal` cannot hide lost records.
    pub fn flush(&mut self) -> Result<()> {
        self.check_open()?;
        let result = self.write_pending();
        if result.is_err() {
            self.closed = true;
        }
        result
    }

    fn write_pending(&mut self) -> Result<()> {
        self.flush_strings()?;
        if !self.runs.core.is_empty() {
            let runs = std::mem::take(&mut self.runs);
            let ext = runs.any_ext.then_some(&runs.ext);
            self.write_block(BlockKind::Runs, [Some(&runs.core), Some(&runs.acts), ext])?;
        }
        if !self.side.is_empty() {
            let side = std::mem::take(&mut self.side);
            self.write_block(BlockKind::Side, [Some(&side), None, None])?;
        }
        self.buffered_since = None;
        if let Some(interval) = self.options.fsync_interval {
            if self.synced_at.elapsed() >= interval {
                self.sync()?;
            }
        }
        Ok(())
    }

    /// `fsync`s what has been written (not what is still buffered).
    pub fn sync(&mut self) -> Result<()> {
        self.file.sync_data()?;
        self.synced_at = Instant::now();
        Ok(())
    }

    fn write_block(&mut self, kind: BlockKind, frames: [Option<&Records>; 3]) -> Result<()> {
        let mut head = BlockHead {
            kind,
            n_records: frames[CORE].map_or(0, Records::len) as u32,
            first_ordinal: self.n_runs,
            frames: [(0, 0); 3],
            body_crc: 0,
        };
        let mut body = Vec::new();
        for i in [CORE, ACTS, EXT] {
            let Some(records) = frames[i] else { continue };
            let raw = records.to_raw();
            let compressed = self.compressor.compress(&raw)?;
            head.frames[i] = (
                u32::try_from(compressed.len()).map_err(|_| Error::invalid("frame too large"))?,
                raw.len() as u32,
            );
            body.extend_from_slice(&compressed);
        }
        head.body_crc = crc32c::crc32c(&body);
        let mut block = head.to_frame();
        block.append(&mut body);

        if let Err(e) = self.file.write_all(&block) {
            // Cut off a partial block; nothing may be appended behind it.
            let _ = self.file.set_len(self.len);
            self.closed = true;
            return Err(e.into());
        }
        self.index.push(BlockFooterEntry {
            offset: self.len,
            n_records: head.n_records,
            kind,
        });
        self.len += block.len() as u64;
        if kind == BlockKind::Runs {
            self.n_runs += u64::from(head.n_records);
        }
        Ok(())
    }

    /// Flushes, writes the footer and `fsync`s. Returns the number of runs.
    pub fn seal(mut self, sealed_ms: u64) -> Result<u64> {
        self.flush()?;
        let footer = Footer {
            blocks: std::mem::take(&mut self.index),
            total_runs: self.n_runs,
            sealed_ms,
        };
        self.closed = true;
        let frame = footer.to_frame();
        if let Err(e) = self.file.write_all(&frame) {
            let _ = self.file.set_len(self.len);
            return Err(e.into());
        }
        self.file.sync_all()?;
        Ok(self.n_runs)
    }
}

impl Drop for SegmentWriter {
    fn drop(&mut self) {
        if !self.closed {
            // Best effort; call `flush` or `seal` to see errors.
            let _ = self.flush();
        }
    }
}
