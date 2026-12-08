//! Byte layout of the segment container (`FORMAT.md`, section 1).

use crate::error::{Error, Result};
use crate::varint::Cursor;

pub const CONTAINER_VERSION: u16 = 1;
pub const SKIP_FILE_HEAD: u32 = 0x184D_2A50;
pub const SKIP_BLOCK_HEAD: u32 = 0x184D_2A51;
pub const SKIP_FOOTER: u32 = 0x184D_2A52;

const FILE_MAGIC: &[u8; 4] = b"S2T1";
const FOOTER_MAGIC: &[u8; 4] = b"S2TF";
/// Skippable frame magic and length field.
pub(crate) const SKIP_OVERHEAD: usize = 8;
const FILE_HEAD_PAYLOAD: usize = 36;
pub(crate) const BLOCK_HEAD_PAYLOAD: usize = 52;
pub(crate) const FILE_HEAD_FRAME: usize = SKIP_OVERHEAD + FILE_HEAD_PAYLOAD;
pub(crate) const BLOCK_HEAD_FRAME: usize = SKIP_OVERHEAD + BLOCK_HEAD_PAYLOAD;
/// Upper bound on the decompressed size of one frame.
pub(crate) const MAX_FRAME_RAW: usize = 1 << 30;

pub(crate) const CORE: usize = 0;
pub(crate) const ACTS: usize = 1;
pub(crate) const EXT: usize = 2;

/// Identity of a segment, stored in `FileHead`. Times are given by the caller
/// so that the same input gives the same bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SegmentHeader {
    pub dataset_fp: u64,
    pub writer_id: u32,
    pub seq: u32,
    pub created_ms: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BlockKind {
    Runs = 1,
    Meta = 2,
    Blob = 3,
    Side = 4,
}

impl BlockKind {
    fn from_code(code: u8) -> Result<Self> {
        Ok(match code {
            1 => Self::Runs,
            2 => Self::Meta,
            3 => Self::Blob,
            4 => Self::Side,
            _ => return Err(Error::invalid(format!("unknown block kind {code}"))),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BlockHead {
    pub kind: BlockKind,
    pub n_records: u32,
    pub first_ordinal: u64,
    /// (compressed, raw) length of CORE, ACTS, EXT; (0, 0) when absent.
    pub frames: [(u32, u32); 3],
    pub body_crc: u32,
}

impl BlockHead {
    pub(crate) fn body_len(&self) -> u64 {
        self.frames.iter().map(|&(c, _)| u64::from(c)).sum()
    }

    fn frame_mask(&self) -> u8 {
        (0..3).fold(0, |m, i| m | (u8::from(self.frames[i].0 != 0) << i))
    }

    pub(crate) fn to_frame(self) -> Vec<u8> {
        let mut p = Vec::with_capacity(BLOCK_HEAD_PAYLOAD);
        p.push(self.kind as u8);
        p.push(self.frame_mask());
        p.extend_from_slice(&0u16.to_le_bytes());
        p.extend_from_slice(&self.n_records.to_le_bytes());
        p.extend_from_slice(&self.first_ordinal.to_le_bytes());
        p.extend_from_slice(&0u32.to_le_bytes()); // dictionary id
        for (compressed, raw) in self.frames {
            p.extend_from_slice(&compressed.to_le_bytes());
            p.extend_from_slice(&raw.to_le_bytes());
        }
        p.extend_from_slice(&self.body_crc.to_le_bytes());
        seal_head(SKIP_BLOCK_HEAD, p)
    }

    /// Parses a CRC-checked `BlockHead` payload.
    fn parse(body: &[u8]) -> Result<Self> {
        let mut cur = Cursor::new(body);
        let kind = BlockKind::from_code(cur.u8()?)?;
        let mask = cur.u8()?;
        let reserved = cur.u16le()?;
        let n_records = cur.u32le()?;
        let first_ordinal = cur.u64le()?;
        let dict_id = cur.u32le()?;
        let mut frames = [(0, 0); 3];
        for f in &mut frames {
            *f = (cur.u32le()?, cur.u32le()?);
        }
        let head = Self {
            kind,
            n_records,
            first_ordinal,
            frames,
            body_crc: cur.u32le()?,
        };
        cur.finish()?;
        if reserved != 0 || dict_id != 0 {
            return Err(Error::invalid("unsupported block feature"));
        }
        if mask != head.frame_mask() || mask & 1 == 0 {
            return Err(Error::invalid("inconsistent frame mask"));
        }
        if frames.iter().any(|&(_, raw)| raw as usize > MAX_FRAME_RAW) {
            return Err(Error::invalid("frame too large"));
        }
        Ok(head)
    }
}

/// One entry of the footer's block index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockFooterEntry {
    /// File offset of the `BlockHead` skippable frame.
    pub offset: u64,
    pub n_records: u32,
    pub kind: BlockKind,
}

/// Written when a segment is sealed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Footer {
    pub blocks: Vec<BlockFooterEntry>,
    pub total_runs: u64,
    pub sealed_ms: u64,
}

impl Footer {
    pub(crate) fn to_frame(&self) -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(FOOTER_MAGIC);
        p.extend_from_slice(&(self.blocks.len() as u32).to_le_bytes());
        for b in &self.blocks {
            p.extend_from_slice(&b.offset.to_le_bytes());
            p.extend_from_slice(&b.n_records.to_le_bytes());
            p.push(b.kind as u8);
            p.extend_from_slice(&[0; 3]);
        }
        p.extend_from_slice(&self.total_runs.to_le_bytes());
        p.extend_from_slice(&self.sealed_ms.to_le_bytes());
        seal_head(SKIP_FOOTER, p)
    }

    fn parse(body: &[u8]) -> Result<Self> {
        let mut cur = Cursor::new(body);
        if &cur.array::<4>()? != FOOTER_MAGIC {
            return Err(Error::invalid("bad footer magic"));
        }
        let n = cur.u32le()? as usize;
        if n > cur.remaining() / 16 {
            return Err(Error::invalid("bad footer block count"));
        }
        let mut blocks = Vec::with_capacity(n);
        for _ in 0..n {
            let offset = cur.u64le()?;
            let n_records = cur.u32le()?;
            let kind = BlockKind::from_code(cur.u8()?)?;
            if cur.array::<3>()? != [0; 3] {
                return Err(Error::invalid("bad footer padding"));
            }
            blocks.push(BlockFooterEntry {
                offset,
                n_records,
                kind,
            });
        }
        let footer = Self {
            blocks,
            total_runs: cur.u64le()?,
            sealed_ms: cur.u64le()?,
        };
        cur.finish()?;
        Ok(footer)
    }
}

/// Appends the CRC32C of `payload` and wraps it in a skippable frame.
fn seal_head(magic: u32, mut payload: Vec<u8>) -> Vec<u8> {
    let crc = crc32c::crc32c(&payload);
    payload.extend_from_slice(&crc.to_le_bytes());
    let mut out = Vec::with_capacity(SKIP_OVERHEAD + payload.len());
    out.extend_from_slice(&magic.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.append(&mut payload);
    out
}

/// Reads the skippable frame at the start of `data`; returns its magic, the
/// payload without the CRC, and the frame length.
fn open_head(data: &[u8]) -> Result<(u32, &[u8], usize)> {
    let mut cur = Cursor::new(data);
    let magic = cur.u32le()?;
    if !matches!(magic, SKIP_FILE_HEAD | SKIP_BLOCK_HEAD | SKIP_FOOTER) {
        return Err(Error::invalid("bad frame magic"));
    }
    let len = cur.u32le()? as usize;
    if len < 4 {
        return Err(Error::invalid("bad header length"));
    }
    let payload = cur.take(len)?;
    let (body, crc) = payload.split_at(len - 4);
    if crc32c::crc32c(body).to_le_bytes() != crc {
        return Err(Error::invalid("header CRC mismatch"));
    }
    Ok((magic, body, SKIP_OVERHEAD + len))
}

/// A header frame that may start a block position.
pub(crate) enum Frame {
    Block(BlockHead),
    Footer(Footer, usize),
}

pub(crate) fn parse_frame(data: &[u8]) -> Result<Frame> {
    match open_head(data)? {
        (SKIP_BLOCK_HEAD, body, len) if len == BLOCK_HEAD_FRAME => {
            Ok(Frame::Block(BlockHead::parse(body)?))
        }
        (SKIP_FOOTER, body, len) => Ok(Frame::Footer(Footer::parse(body)?, len)),
        _ => Err(Error::invalid("unexpected frame")),
    }
}

impl SegmentHeader {
    pub(crate) fn to_frame(self) -> Vec<u8> {
        let mut p = Vec::with_capacity(FILE_HEAD_PAYLOAD);
        p.extend_from_slice(FILE_MAGIC);
        p.extend_from_slice(&CONTAINER_VERSION.to_le_bytes());
        p.extend_from_slice(&0u16.to_le_bytes()); // flags
        p.extend_from_slice(&self.dataset_fp.to_le_bytes());
        p.extend_from_slice(&self.writer_id.to_le_bytes());
        p.extend_from_slice(&self.seq.to_le_bytes());
        p.extend_from_slice(&self.created_ms.to_le_bytes());
        seal_head(SKIP_FILE_HEAD, p)
    }

    pub(crate) fn parse(data: &[u8]) -> Result<Self> {
        let not = |why: &str| Error::NotSegment(why.to_owned());
        let (magic, body, len) = open_head(data).map_err(|e| Error::NotSegment(e.to_string()))?;
        if magic != SKIP_FILE_HEAD || len != FILE_HEAD_FRAME {
            return Err(not("no FileHead"));
        }
        let mut cur = Cursor::new(body);
        if &cur.array::<4>()? != FILE_MAGIC {
            return Err(not("bad magic"));
        }
        if cur.u16le()? != CONTAINER_VERSION || cur.u16le()? != 0 {
            return Err(not("unsupported container version or flags"));
        }
        Ok(Self {
            dataset_fp: cur.u64le()?,
            writer_id: cur.u32le()?,
            seq: cur.u32le()?,
            created_ms: cur.u64le()?,
        })
    }
}

/// The records of one frame under construction: `u32 offsets[n+1]` + data.
#[derive(Debug)]
pub(crate) struct Records {
    offsets: Vec<u32>,
    data: Vec<u8>,
}

impl Default for Records {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            data: Vec::new(),
        }
    }
}

impl Records {
    pub(crate) fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Size of the decompressed frame.
    pub(crate) fn raw_len(&self) -> usize {
        self.offsets.len() * 4 + self.data.len()
    }

    pub(crate) fn push(&mut self, record: &[u8]) {
        self.data.extend_from_slice(record);
        self.offsets.push(self.data.len() as u32);
    }

    pub(crate) fn to_raw(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.raw_len());
        for &o in &self.offsets {
            out.extend_from_slice(&o.to_le_bytes());
        }
        out.extend_from_slice(&self.data);
        out
    }
}

/// Splits a decompressed frame into its `n` records.
pub(crate) fn split_records(raw: &[u8], n: usize) -> Result<Vec<&[u8]>> {
    let table = n
        .checked_add(1)
        .and_then(|k| k.checked_mul(4))
        .filter(|&t| t <= raw.len())
        .ok_or_else(|| Error::invalid("frame shorter than its offset table"))?;
    let (table, data) = raw.split_at(table);
    let offsets: Vec<usize> = table
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c) as usize)
        .collect();
    if offsets[0] != 0 || offsets[n] != data.len() || offsets.windows(2).any(|w| w[0] > w[1]) {
        return Err(Error::invalid("bad offset table"));
    }
    Ok(offsets.windows(2).map(|w| &data[w[0]..w[1]]).collect())
}
