//! Decision tape and sparse control events (`ACTS` records).

use std::collections::BTreeMap;

use crate::error::{Error, Result};
use crate::hash::hash64;
use crate::varint::{put_bytes, put_uvarint, Cursor};

/// Control operation codes.
pub mod op {
    pub const RESEED: u32 = 1;
    pub const BRANCH: u32 = 2;
    pub const RESEED_OOC: u32 = 3;
    pub const RESOLVE: u32 = 4;
}

/// One engine manipulation between decisions: applied after `actions[..pos]`
/// and before `actions[pos]`. For `Prefix` and `Ref` origins `pos` counts from
/// the start of the full decision sequence, prefix included.
///
/// `op`, `arg` and `blob` are kept raw so that unknown operations survive a
/// rewrite; [`ControlEvent::decode`] gives the typed view.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ControlEvent {
    pub pos: u32,
    pub op: u32,
    pub arg: u64,
    pub blob: Vec<u8>,
}

/// Typed view of a [`ControlEvent`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Control {
    /// Combat determinization.
    Reseed {
        seed: u32,
        keep_top: bool,
        rewards: bool,
    },
    /// Out-of-combat fair redraw of the hidden future.
    Branch {
        salt: u32,
    },
    ReseedOoc {
        seed: u32,
    },
    /// Skip a won fight; `potions` are segment dictionary ids.
    Resolve {
        hp: u32,
        potions: Vec<u32>,
    },
}

impl ControlEvent {
    pub fn new(pos: u32, control: &Control) -> Self {
        let (op, arg, blob) = match control {
            Control::Reseed {
                seed,
                keep_top,
                rewards,
            } => (
                op::RESEED,
                u64::from(*seed),
                vec![u8::from(*keep_top), u8::from(*rewards)],
            ),
            Control::Branch { salt } => (op::BRANCH, u64::from(*salt), Vec::new()),
            Control::ReseedOoc { seed } => (op::RESEED_OOC, u64::from(*seed), Vec::new()),
            Control::Resolve { hp, potions } => {
                let mut blob = Vec::new();
                put_uvarint(&mut blob, potions.len() as u64);
                for &id in potions {
                    put_uvarint(&mut blob, u64::from(id));
                }
                (op::RESOLVE, u64::from(*hp), blob)
            }
        };
        Self { pos, op, arg, blob }
    }

    /// `Ok(None)` for an operation this version does not know.
    pub fn decode(&self) -> Result<Option<Control>> {
        let arg = || {
            u32::try_from(self.arg).map_err(|_| Error::invalid("control argument exceeds 32 bits"))
        };
        let empty = || {
            if self.blob.is_empty() {
                Ok(())
            } else {
                Err(Error::invalid("unexpected control blob"))
            }
        };
        Ok(Some(match self.op {
            op::RESEED => match self.blob[..] {
                [keep_top @ (0 | 1), rewards @ (0 | 1)] => Control::Reseed {
                    seed: arg()?,
                    keep_top: keep_top == 1,
                    rewards: rewards == 1,
                },
                _ => return Err(Error::invalid("RESEED blob must be two booleans")),
            },
            op::BRANCH => {
                empty()?;
                Control::Branch { salt: arg()? }
            }
            op::RESEED_OOC => {
                empty()?;
                Control::ReseedOoc { seed: arg()? }
            }
            op::RESOLVE => {
                let mut cur = Cursor::new(&self.blob);
                let n = cur.count(1)?;
                let potions = (0..n).map(|_| cur.uvarint32()).collect::<Result<_>>()?;
                cur.finish()?;
                Control::Resolve {
                    hp: arg()?,
                    potions,
                }
            }
            _ => return Ok(None),
        }))
    }

    /// The blob as it enters the tape hash: potion dictionary ids are replaced
    /// by their strings, so the hash does not depend on the segment dictionary.
    fn hash_blob(&self, strings: &BTreeMap<u32, String>) -> Result<Vec<u8>> {
        if self.op != op::RESOLVE {
            return Ok(self.blob.clone());
        }
        let Some(Control::Resolve { potions, .. }) = self.decode()? else {
            return Err(Error::invalid("malformed RESOLVE event"));
        };
        let mut out = Vec::new();
        put_uvarint(&mut out, potions.len() as u64);
        for id in potions {
            let name = strings
                .get(&id)
                .ok_or_else(|| Error::invalid(format!("undefined potion string id {id}")))?;
            put_bytes(&mut out, name.as_bytes());
        }
        Ok(out)
    }
}

/// The decision sequence of one episode: chosen candidate indices plus control
/// events sorted by position.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ActionTape {
    pub actions: Vec<u32>,
    pub controls: Vec<ControlEvent>,
}

impl ActionTape {
    pub fn from_actions(actions: Vec<u32>) -> Self {
        Self {
            actions,
            controls: Vec::new(),
        }
    }

    /// Appends `varint n_ctl` and the events, with `blob_of` choosing the blob.
    fn put_controls(
        &self,
        out: &mut Vec<u8>,
        mut blob_of: impl FnMut(&ControlEvent) -> Result<Vec<u8>>,
    ) -> Result<()> {
        put_uvarint(out, self.controls.len() as u64);
        let mut prev = 0;
        for c in &self.controls {
            let delta = c
                .pos
                .checked_sub(prev)
                .ok_or_else(|| Error::invalid("control events are not sorted by position"))?;
            prev = c.pos;
            put_uvarint(out, u64::from(delta));
            put_uvarint(out, u64::from(c.op));
            put_uvarint(out, c.arg);
            put_bytes(out, &blob_of(c)?);
        }
        Ok(())
    }

    /// Appends the `ACTS` record.
    pub fn encode(&self, out: &mut Vec<u8>) -> Result<()> {
        put_uvarint(out, self.actions.len() as u64);
        for &a in &self.actions {
            put_uvarint(out, u64::from(a));
        }
        self.put_controls(out, |c| Ok(c.blob.clone()))
    }

    pub fn decode(record: &[u8]) -> Result<Self> {
        let mut cur = Cursor::new(record);
        let n = cur.count(1)?;
        let mut actions = Vec::with_capacity(n);
        for _ in 0..n {
            actions.push(cur.uvarint32()?);
        }
        // step_delta, op, arg, blob_len: at least four bytes per event
        let n_ctl = cur.count(4)?;
        let mut controls = Vec::with_capacity(n_ctl);
        let mut pos = 0u32;
        for _ in 0..n_ctl {
            pos = pos
                .checked_add(cur.uvarint32()?)
                .ok_or_else(|| Error::invalid("control position overflow"))?;
            let op = cur.uvarint32()?;
            let arg = cur.uvarint()?;
            let blob = cur.bytes()?.to_vec();
            controls.push(ControlEvent { pos, op, arg, blob });
        }
        cur.finish()?;
        Ok(Self { actions, controls })
    }

    /// `sts2eval.sink.trace_hash` over the actions as signed 32-bit
    /// little-endian; with control events, their canonical bytes are appended.
    /// `strings` is the segment dictionary (needed only for `RESOLVE`).
    pub fn tape_hash(&self, strings: &BTreeMap<u32, String>) -> Result<u64> {
        let mut bytes = Vec::with_capacity(self.actions.len() * 4);
        for &a in &self.actions {
            let a = i32::try_from(a).map_err(|_| Error::invalid("action index exceeds i32"))?;
            bytes.extend_from_slice(&a.to_le_bytes());
        }
        if !self.controls.is_empty() {
            self.put_controls(&mut bytes, |c| c.hash_blob(strings))?;
        }
        Ok(hash64(&bytes))
    }
}
