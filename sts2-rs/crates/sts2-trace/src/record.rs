use std::collections::BTreeMap;

use crate::acts::{op, ActionTape};
use crate::codes::flags;
use crate::error::{Error, Result};
use crate::ext::ExtRecord;
use crate::proto::RunCore;

/// One episode: core summary, decision tape and extensions.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunRecord {
    pub core: RunCore,
    pub tape: ActionTape,
    pub ext: Vec<ExtRecord>,
}

impl RunRecord {
    /// Assembles a record. Fills `core.steps` from the tape when it is 0, and
    /// `core.tape_hash` when it is unset, the run is not flagged `NO_TAPE`, and
    /// the tape has no `RESOLVE` event (its hash needs the segment dictionary:
    /// set it with [`ActionTape::tape_hash`]).
    pub fn new(mut core: RunCore, tape: ActionTape, ext: Vec<ExtRecord>) -> Result<Self> {
        if core.steps == 0 {
            core.steps =
                u32::try_from(tape.actions.len()).map_err(|_| Error::invalid("tape too long"))?;
        }
        if core.tape_hash.is_none()
            && core.flags & flags::NO_TAPE == 0
            && tape.controls.iter().all(|c| c.op != op::RESOLVE)
        {
            core.tape_hash = Some(tape.tape_hash(&BTreeMap::new())?);
        }
        Ok(Self { core, tape, ext })
    }
}
