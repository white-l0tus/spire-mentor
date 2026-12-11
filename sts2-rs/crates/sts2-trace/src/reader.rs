//! Segment reader and crash recovery.
//!
//! Opening a segment checks every header and body CRC. Damage with an intact
//! block header or footer behind it is an error in every mode: a sealed segment
//! is never cut. Otherwise it is a torn tail (a damaged last block of an
//! unsealed segment, or a damaged footer):
//! [`SegmentReader::open_tolerant`] reports it and serves the blocks in front.

use std::fs::{File, OpenOptions};
use std::io::{Read as _, Seek as _, SeekFrom};
use std::path::Path;

use prost::Message as _;

use crate::acts::ActionTape;
use crate::container::{
    parse_frame, split_records, BlockHead, BlockKind, Footer, Frame, SegmentHeader, ACTS,
    BLOCK_HEAD_FRAME, CORE, EXT, FILE_HEAD_FRAME, SKIP_BLOCK_HEAD, SKIP_FOOTER,
};
use crate::error::{Error, Result};
use crate::ext::{decode_ext, SideRecord};
use crate::hash::{blob_hash, BlobHash};
use crate::meta::MetaBlock;
use crate::proto::RunCore;
use crate::record::RunRecord;

/// Position and shape of one block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockInfo {
    /// File offset of the `BlockHead` frame.
    pub offset: u64,
    /// Length of head and frames.
    pub len: u64,
    pub kind: BlockKind,
    pub n_records: u32,
    /// Number of runs in the blocks before this one.
    pub first_ordinal: u64,
}

/// A torn or damaged end of file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TailDamage {
    pub offset: u64,
    pub reason: String,
}

/// Which frames to decompress besides `CORE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sections {
    pub acts: bool,
    pub ext: bool,
}

impl Sections {
    pub const ALL: Self = Self {
        acts: true,
        ext: true,
    };
    pub const CORE_ONLY: Self = Self {
        acts: false,
        ext: false,
    };
    pub const REPLAY: Self = Self {
        acts: true,
        ext: false,
    };
}

/// A segment loaded into memory. It is `Sync`: blocks can be decoded in
/// parallel.
#[derive(Debug)]
pub struct SegmentReader {
    data: Vec<u8>,
    header: SegmentHeader,
    blocks: Vec<BlockInfo>,
    heads: Vec<BlockHead>,
    meta: MetaBlock,
    footer: Option<Footer>,
    tail: Option<TailDamage>,
    valid_len: u64,
}

fn corrupt_at(offset: u64) -> impl Fn(Error) -> Error {
    move |e| match e {
        Error::Invalid(reason) => Error::corrupt(offset, reason),
        other => other,
    }
}

/// Whether an intact `BlockHead` or `Footer` starts anywhere in `data`.
fn has_intact_head(data: &[u8]) -> bool {
    let magics = [SKIP_BLOCK_HEAD.to_le_bytes(), SKIP_FOOTER.to_le_bytes()];
    data.windows(4)
        .enumerate()
        .any(|(i, w)| magics.iter().any(|m| w == m) && parse_frame(&data[i..]).is_ok())
}

fn decompress(head: &BlockHead, body: &[u8], i: usize) -> Result<Vec<u8>> {
    let start: usize = head.frames[..i].iter().map(|&(c, _)| c as usize).sum();
    let (compressed, raw_len) = head.frames[i];
    let raw = zstd::bulk::decompress(&body[start..start + compressed as usize], raw_len as usize)
        .map_err(|e| Error::invalid(format!("zstd: {e}")))?;
    if raw.len() != raw_len as usize {
        return Err(Error::invalid("frame length mismatch"));
    }
    Ok(raw)
}

/// The records of frame `i`, or `n` empty records if the frame is absent.
fn with_frame<T>(
    head: &BlockHead,
    body: &[u8],
    i: usize,
    mut decode: impl FnMut(&[u8]) -> Result<T>,
) -> Result<Vec<T>>
where
    T: Default,
{
    let n = head.n_records as usize;
    if head.frames[i].0 == 0 {
        return Ok(std::iter::repeat_with(T::default).take(n).collect());
    }
    let raw = decompress(head, body, i)?;
    split_records(&raw, n)?
        .into_iter()
        .map(&mut decode)
        .collect()
}

fn decode_runs(head: &BlockHead, body: &[u8], sections: Sections) -> Result<Vec<RunRecord>> {
    if head.kind != BlockKind::Runs {
        return Err(Error::invalid("not a RUNS block"));
    }
    // CORE comes first: it bounds `n_records` by real data.
    let raw = decompress(head, body, CORE)?;
    let mut runs = split_records(&raw, head.n_records as usize)?
        .into_iter()
        .map(|r| {
            let core = RunCore::decode(r).map_err(|e| Error::invalid(format!("RunCore: {e}")))?;
            Ok(RunRecord {
                core,
                ..RunRecord::default()
            })
        })
        .collect::<Result<Vec<_>>>()?;
    if sections.acts {
        let tapes = with_frame(head, body, ACTS, ActionTape::decode)?;
        for (run, tape) in runs.iter_mut().zip(tapes) {
            run.tape = tape;
        }
    }
    if sections.ext {
        let exts = with_frame(head, body, EXT, decode_ext)?;
        for (run, ext) in runs.iter_mut().zip(exts) {
            run.ext = ext;
        }
    }
    Ok(runs)
}

/// The records of a single-frame block (`META`, `BLOB`, `SIDE`).
fn single_frame<T>(
    head: &BlockHead,
    body: &[u8],
    kind: BlockKind,
    decode: impl FnMut(&[u8]) -> Result<T>,
) -> Result<Vec<T>> {
    if head.kind != kind {
        return Err(Error::invalid(format!("not a {kind:?} block")));
    }
    let raw = decompress(head, body, CORE)?;
    split_records(&raw, head.n_records as usize)?
        .into_iter()
        .map(decode)
        .collect()
}

fn meta_record(head: &BlockHead, body: &[u8]) -> Result<Vec<u8>> {
    let mut records = single_frame(head, body, BlockKind::Meta, |r| Ok(r.to_vec()))?;
    match (records.pop(), records.is_empty()) {
        (Some(record), true) => Ok(record),
        _ => Err(Error::invalid("META block must hold one record")),
    }
}

fn decode_meta(head: &BlockHead, body: &[u8]) -> Result<MetaBlock> {
    MetaBlock::from_bytes(&meta_record(head, body)?)
}

impl SegmentReader {
    /// Reads a segment; any damage is an error. An unsealed segment without
    /// damage is accepted.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_bytes(std::fs::read(path)?)
    }

    /// Like [`SegmentReader::open`] but serves the intact blocks of a segment
    /// with a damaged tail (a crashed or still active writer).
    pub fn open_tolerant(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_bytes_tolerant(std::fs::read(path)?)
    }

    pub fn from_bytes(data: Vec<u8>) -> Result<Self> {
        let reader = Self::from_bytes_tolerant(data)?;
        match &reader.tail {
            Some(t) => Err(Error::corrupt(t.offset, t.reason.clone())),
            None => Ok(reader),
        }
    }

    pub fn from_bytes_tolerant(data: Vec<u8>) -> Result<Self> {
        let header = SegmentHeader::parse(&data)?;
        let mut reader = Self {
            data,
            header,
            blocks: Vec::new(),
            heads: Vec::new(),
            meta: MetaBlock::default(),
            footer: None,
            tail: None,
            valid_len: FILE_HEAD_FRAME as u64,
        };
        reader.scan()?;
        Ok(reader)
    }

    fn scan(&mut self) -> Result<()> {
        let len = self.data.len();
        let mut pos = FILE_HEAD_FRAME;
        let mut runs = 0u64;
        while pos < len {
            let offset = pos as u64;
            // `resume` is where an intact header would prove mid-file damage.
            let (reason, resume) = match parse_frame(&self.data[pos..]) {
                Ok(Frame::Footer(footer, size)) => {
                    if pos + size != len {
                        return Err(Error::corrupt(offset, "bytes after the footer"));
                    }
                    self.check_footer(offset, &footer, runs)?;
                    self.footer = Some(footer);
                    self.valid_len = len as u64;
                    return Ok(());
                }
                Ok(Frame::Block(head)) => {
                    let start = pos + BLOCK_HEAD_FRAME;
                    if head.body_len() > (len - start) as u64 {
                        // The head is intact, so nothing can follow.
                        ("block extends past the end of file".to_owned(), len)
                    } else {
                        let end = start + head.body_len() as usize;
                        let body = &self.data[start..end];
                        if crc32c::crc32c(body) == head.body_crc {
                            if head.first_ordinal != runs {
                                return Err(Error::corrupt(
                                    offset,
                                    "block ordinal out of sequence",
                                ));
                            }
                            if head.kind == BlockKind::Meta {
                                let meta = decode_meta(&head, body).map_err(corrupt_at(offset))?;
                                self.meta.merge(&meta).map_err(corrupt_at(offset))?;
                            } else if head.kind == BlockKind::Runs {
                                runs += u64::from(head.n_records);
                            }
                            self.blocks.push(BlockInfo {
                                offset,
                                len: (end - pos) as u64,
                                kind: head.kind,
                                n_records: head.n_records,
                                first_ordinal: head.first_ordinal,
                            });
                            self.heads.push(head);
                            pos = end;
                            self.valid_len = end as u64;
                            continue;
                        }
                        ("body CRC mismatch".to_owned(), end)
                    }
                }
                Err(e) => (e.to_string(), pos + 1),
            };
            if has_intact_head(&self.data[resume..]) {
                return Err(Error::corrupt(
                    offset,
                    format!("{reason}, with intact data behind it"),
                ));
            }
            self.tail = Some(TailDamage { offset, reason });
            return Ok(());
        }
        Ok(())
    }

    fn check_footer(&self, offset: u64, footer: &Footer, runs: u64) -> Result<()> {
        let matches =
            footer.total_runs == runs
                && footer.blocks.len() == self.blocks.len()
                && footer.blocks.iter().zip(&self.blocks).all(|(f, b)| {
                    (f.offset, f.n_records, f.kind) == (b.offset, b.n_records, b.kind)
                });
        if matches {
            Ok(())
        } else {
            Err(Error::corrupt(offset, "footer does not match the blocks"))
        }
    }

    pub fn header(&self) -> &SegmentHeader {
        &self.header
    }

    /// All `META` blocks merged.
    pub fn meta(&self) -> &MetaBlock {
        &self.meta
    }

    /// Dictionary lookup.
    pub fn string(&self, id: u32) -> Option<&str> {
        self.meta.strings.get(&id).map(String::as_str)
    }

    pub fn is_sealed(&self) -> bool {
        self.footer.is_some()
    }

    pub fn footer(&self) -> Option<&Footer> {
        self.footer.as_ref()
    }

    pub fn tail_damage(&self) -> Option<&TailDamage> {
        self.tail.as_ref()
    }

    /// Length of the intact prefix of the file.
    pub fn valid_len(&self) -> u64 {
        self.valid_len
    }

    pub fn blocks(&self) -> &[BlockInfo] {
        &self.blocks
    }

    pub fn run_count(&self) -> u64 {
        self.blocks
            .iter()
            .filter(|b| b.kind == BlockKind::Runs)
            .map(|b| u64::from(b.n_records))
            .sum()
    }

    fn block(&self, i: usize) -> Result<(&BlockInfo, &BlockHead, &[u8])> {
        let info = self
            .blocks
            .get(i)
            .ok_or_else(|| Error::invalid(format!("no block {i}")))?;
        let start = info.offset as usize + BLOCK_HEAD_FRAME;
        let end = (info.offset + info.len) as usize;
        Ok((info, &self.heads[i], &self.data[start..end]))
    }

    /// Indices of the `RUNS` blocks: the unit of parallel work.
    pub fn run_blocks(&self) -> impl Iterator<Item = usize> + '_ {
        self.of_kind(BlockKind::Runs)
    }

    fn of_kind(&self, kind: BlockKind) -> impl Iterator<Item = usize> + '_ {
        self.blocks
            .iter()
            .enumerate()
            .filter_map(move |(i, b)| (b.kind == kind).then_some(i))
    }

    /// Decodes `RUNS` block `i`. Skipped sections are left empty.
    pub fn run_block(&self, i: usize, sections: Sections) -> Result<Vec<RunRecord>> {
        let (info, head, body) = self.block(i)?;
        decode_runs(head, body, sections).map_err(corrupt_at(info.offset))
    }

    /// All runs in file order.
    pub fn runs(&self) -> impl Iterator<Item = Result<RunRecord>> + '_ {
        self.runs_with(Sections::ALL)
    }

    pub fn runs_with(&self, sections: Sections) -> impl Iterator<Item = Result<RunRecord>> + '_ {
        self.run_blocks()
            .flat_map(move |i| match self.run_block(i, sections) {
                Ok(runs) => runs.into_iter().map(Ok).collect(),
                Err(e) => vec![Err(e)],
            })
    }

    /// Core summaries only (decompresses just the `CORE` frames).
    pub fn cores(&self) -> impl Iterator<Item = Result<RunCore>> + '_ {
        self.runs_with(Sections::CORE_ONLY)
            .map(|r| r.map(|r| r.core))
    }

    /// The content of `META` block `i` alone.
    pub fn meta_block(&self, i: usize) -> Result<MetaBlock> {
        let (info, head, body) = self.block(i)?;
        decode_meta(head, body).map_err(corrupt_at(info.offset))
    }

    /// The stored JSON of `META` block `i`.
    pub fn meta_block_bytes(&self, i: usize) -> Result<Vec<u8>> {
        let (info, head, body) = self.block(i)?;
        meta_record(head, body).map_err(corrupt_at(info.offset))
    }

    /// The blobs of `BLOB` block `i`, content hashes verified.
    pub fn blob_block(&self, i: usize) -> Result<Vec<(BlobHash, Vec<u8>)>> {
        let (info, head, body) = self.block(i)?;
        single_frame(head, body, BlockKind::Blob, |r| {
            let (hash, content) = r
                .split_first_chunk::<16>()
                .ok_or_else(|| Error::invalid("blob record shorter than its hash"))?;
            if blob_hash(content) != *hash {
                return Err(Error::invalid("blob hash mismatch"));
            }
            Ok((*hash, content.to_vec()))
        })
        .map_err(corrupt_at(info.offset))
    }

    /// Looks a blob up by content hash.
    pub fn blob(&self, hash: &BlobHash) -> Result<Option<Vec<u8>>> {
        for i in self.of_kind(BlockKind::Blob) {
            if let Some((_, content)) = self.blob_block(i)?.into_iter().find(|(h, _)| h == hash) {
                return Ok(Some(content));
            }
        }
        Ok(None)
    }

    /// The records of `SIDE` block `i`.
    pub fn side_block(&self, i: usize) -> Result<Vec<SideRecord>> {
        let (info, head, body) = self.block(i)?;
        single_frame(head, body, BlockKind::Side, SideRecord::decode)
            .map_err(corrupt_at(info.offset))
    }

    pub fn side_records(&self) -> impl Iterator<Item = Result<SideRecord>> + '_ {
        self.of_kind(BlockKind::Side)
            .flat_map(move |i| match self.side_block(i) {
                Ok(records) => records.into_iter().map(Ok).collect(),
                Err(e) => vec![Err(e)],
            })
    }
}

/// Random access: reads only the `RUNS` block at `offset` (from
/// [`BlockInfo::offset`] or the footer). Dictionary ids are resolved with the
/// segment's `META`, which the caller keeps.
pub fn read_run_block_at(
    path: impl AsRef<Path>,
    offset: u64,
    sections: Sections,
) -> Result<Vec<RunRecord>> {
    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();
    file.seek(SeekFrom::Start(offset))?;
    let mut head_bytes = [0; BLOCK_HEAD_FRAME];
    file.read_exact(&mut head_bytes)?;
    let head = match parse_frame(&head_bytes).map_err(corrupt_at(offset))? {
        Frame::Block(head) => head,
        Frame::Footer(..) => return Err(Error::corrupt(offset, "not a block")),
    };
    if head.body_len() > file_len.saturating_sub(offset + BLOCK_HEAD_FRAME as u64) {
        return Err(Error::corrupt(offset, "block extends past the end of file"));
    }
    let mut body = vec![0; head.body_len() as usize];
    file.read_exact(&mut body)?;
    if crc32c::crc32c(&body) != head.body_crc {
        return Err(Error::corrupt(offset, "body CRC mismatch"));
    }
    decode_runs(&head, &body, sections).map_err(corrupt_at(offset))
}

/// What [`recover`] did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recovery {
    /// File length afterwards.
    pub valid_len: u64,
    pub removed_bytes: u64,
    pub damage: Option<TailDamage>,
    /// Runs that survived.
    pub runs: u64,
    pub sealed: bool,
}

/// Truncates a damaged tail. Only for a segment whose writer is gone. Damage
/// in front of an intact block or footer is an error and nothing is changed.
pub fn recover(path: impl AsRef<Path>) -> Result<Recovery> {
    let path = path.as_ref();
    let reader = SegmentReader::open_tolerant(path)?;
    let old_len = reader.data.len() as u64;
    if reader.tail.is_some() {
        let file = OpenOptions::new().write(true).open(path)?;
        file.set_len(reader.valid_len)?;
        file.sync_all()?;
    }
    Ok(Recovery {
        valid_len: reader.valid_len,
        removed_bytes: old_len - reader.valid_len,
        damage: reader.tail.clone(),
        runs: reader.run_count(),
        sealed: reader.is_sealed(),
    })
}
