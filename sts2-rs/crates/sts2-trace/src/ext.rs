//! Extension records (`EXT`) and sidecar records (`SIDE`).

use crate::error::Result;
use crate::varint::{put_bytes, put_uvarint, Cursor};

/// Registered namespaces (design document 5.4).
pub mod ns {
    pub const OOC_CHOICES: &str = "ooc.choices/1";
    pub const DECK_FINAL: &str = "deck.final/1";
    pub const HC_RESTART: &str = "hc.restart/1";
    pub const SEARCH_AD: &str = "search.ad/1";
    pub const SEARCH_MCGS: &str = "search.mcgs/1";
    pub const SEARCH_OOC: &str = "search.ooc/1";
    pub const VALUE_PUB: &str = "value.pub/1";
    pub const POLICY_TOPK: &str = "policy.topk/1";
    pub const RULES_DOMINANCE: &str = "rules.dominance/1";
    pub const CHK_PUB: &str = "chk.pub/1";
    pub const SEM_ACT: &str = "sem.act/1";
    pub const SEM_SMWIRE: &str = "sem.smwire/1";
    pub const OBS_FRAME_27: &str = "obs.frame/27";
    pub const OBS_DESCRIBE_13: &str = "obs.describe/13";
    pub const HUMAN_NOTE: &str = "human.note/1";
    pub const LIVE_ADVICE: &str = "live.advice/1";
    pub const LIVE_SESSION: &str = "live.session/1";
    /// `sts2eval` hook outputs are `hook.<name>/<version>`.
    pub const HOOK_PREFIX: &str = "hook.";
}

/// Payload encoding of an extension. Unknown values are preserved.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Codec(pub u8);

impl Codec {
    pub const RAW: Self = Self(0);
    pub const JSON: Self = Self(1);
    pub const CBOR: Self = Self(2);
    pub const PROTOBUF: Self = Self(3);
}

/// One extension of a run record. The codec keeps the bytes opaque.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtRecord {
    /// Segment dictionary id of the namespace string.
    pub ns: u32,
    pub codec: Codec,
    pub bytes: Vec<u8>,
}

/// One step-level record of a sidecar stream, joined by `(key_hash, step)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SideRecord {
    pub key_hash: u64,
    pub step: u32,
    /// Segment dictionary id of the namespace string.
    pub ns: u32,
    pub codec: Codec,
    pub bytes: Vec<u8>,
}

fn put_payload(out: &mut Vec<u8>, ns: u32, codec: Codec, bytes: &[u8]) {
    put_uvarint(out, u64::from(ns));
    out.push(codec.0);
    put_bytes(out, bytes);
}

fn payload(cur: &mut Cursor<'_>) -> Result<(u32, Codec, Vec<u8>)> {
    Ok((cur.uvarint32()?, Codec(cur.u8()?), cur.bytes()?.to_vec()))
}

/// `EXT` record: entries back to back until the end of the record.
pub(crate) fn encode_ext(entries: &[&ExtRecord], out: &mut Vec<u8>) {
    for e in entries {
        put_payload(out, e.ns, e.codec, &e.bytes);
    }
}

pub(crate) fn decode_ext(record: &[u8]) -> Result<Vec<ExtRecord>> {
    let mut cur = Cursor::new(record);
    let mut out = Vec::new();
    while cur.remaining() > 0 {
        let (ns, codec, bytes) = payload(&mut cur)?;
        out.push(ExtRecord { ns, codec, bytes });
    }
    Ok(out)
}

impl SideRecord {
    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.key_hash.to_le_bytes());
        put_uvarint(out, u64::from(self.step));
        put_payload(out, self.ns, self.codec, &self.bytes);
    }

    pub(crate) fn decode(record: &[u8]) -> Result<Self> {
        let mut cur = Cursor::new(record);
        let key_hash = cur.u64le()?;
        let step = cur.uvarint32()?;
        let (ns, codec, bytes) = payload(&mut cur)?;
        cur.finish()?;
        Ok(Self {
            key_hash,
            step,
            ns,
            codec,
            bytes,
        })
    }
}
