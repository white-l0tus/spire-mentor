//! The `sts2trace.v1` protobuf schema (design document, appendix B), written
//! by hand with `prost` derives. Field numbers are never reused.
//!
//! `optional` fields distinguish "unknown" from 0 (imports of old records,
//! values that only finalization can fill). An empty repeated field means the
//! column is unknown; otherwise all `enc_*` (and all `map_*`) arrays have the
//! same length.

use crate::error::{Error, Result as CodecResult};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, prost::Enumeration)]
#[repr(i32)]
pub enum Kind {
    Combat = 0,
    Run = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, prost::Enumeration)]
#[repr(i32)]
pub enum Result {
    Unset = 0,
    Win = 1,
    Loss = 2,
    Stuck = 3,
    Truncated = 4,
    Error = 5,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, prost::Enumeration)]
#[repr(i32)]
pub enum Cause {
    Unset = 0,
    Victory = 1,
    DeathCombat = 2,
    DeathOther = 3,
    StallLoss = 4,
    EngineStuck = 5,
    StepCap = 6,
    FightCap = 7,
    TimeCap = 8,
    EngineError = 9,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, prost::Enumeration)]
#[repr(i32)]
pub enum OriginKind {
    Seed = 0,
    Prefix = 1,
    Ref = 2,
    Snapshot = 3,
    CombatSpec = 4,
    Live = 5,
}

#[derive(Clone, PartialEq, Eq, prost::Message)]
pub struct Origin {
    #[prost(enumeration = "OriginKind", tag = "1")]
    pub kind: i32,
    /// 16-byte content hash of a `BLOB` record (`Snapshot`, `CombatSpec`).
    #[prost(bytes = "vec", tag = "2")]
    pub blob: Vec<u8>,
    #[prost(fixed64, tag = "3")]
    pub parent_dataset: u64,
    #[prost(fixed64, tag = "4")]
    pub parent_key: u64,
    #[prost(uint32, tag = "5")]
    pub prefix_len: u32,
    #[prost(fixed64, tag = "6")]
    pub prefix_hash: u64,
    /// Index of this episode's first own decision.
    #[prost(uint32, tag = "7")]
    pub own_from: u32,
}

#[derive(Clone, PartialEq, prost::Message)]
pub struct RunCore {
    // Identity
    #[prost(fixed64, tag = "1")]
    pub key_hash: u64,
    #[prost(uint32, tag = "2")]
    pub producer: u32,
    #[prost(uint32, tag = "3")]
    pub iface: u32,
    #[prost(uint32, tag = "4")]
    pub obs: u32,
    #[prost(enumeration = "Kind", tag = "5")]
    pub kind: i32,
    #[prost(string, tag = "6")]
    pub seed: String,
    #[prost(uint32, tag = "7")]
    pub ascension: u32,
    /// Segment dictionary id.
    #[prost(uint32, tag = "8")]
    pub character: u32,
    /// JSON bytes.
    #[prost(bytes = "vec", tag = "9")]
    pub tag: Vec<u8>,
    /// Always present on the wire; the writer fills in a `Seed` origin.
    #[prost(message, optional, tag = "10")]
    pub origin: Option<Origin>,
    #[prost(fixed64, tag = "11")]
    pub parent_key: u64,
    /// See [`crate::SeedClass`].
    #[prost(uint32, tag = "12")]
    pub seed_class: u32,

    // Result and terminal state
    #[prost(enumeration = "Result", tag = "16")]
    pub result: i32,
    #[prost(enumeration = "Cause", tag = "17")]
    pub cause: i32,
    /// 0-based.
    #[prost(uint32, optional, tag = "18")]
    pub act: Option<u32>,
    #[prost(uint32, optional, tag = "19")]
    pub floor: Option<u32>,
    #[prost(uint32, optional, tag = "20")]
    pub floor_in_act: Option<u32>,
    #[prost(uint32, optional, tag = "21")]
    pub boss_ord: Option<u32>,
    #[prost(uint32, tag = "22")]
    pub steps: u32,
    #[prost(sint32, optional, tag = "23")]
    pub hp_start: Option<i32>,
    #[prost(sint32, optional, tag = "24")]
    pub max_hp_start: Option<i32>,
    #[prost(sint32, optional, tag = "25")]
    pub hp_end: Option<i32>,
    #[prost(sint32, optional, tag = "26")]
    pub max_hp_end: Option<i32>,
    #[prost(uint32, optional, tag = "27")]
    pub gold_end: Option<u32>,
    #[prost(uint32, optional, tag = "28")]
    pub deck_end: Option<u32>,
    #[prost(uint32, optional, tag = "29")]
    pub relics_end: Option<u32>,
    #[prost(uint32, optional, tag = "30")]
    pub potions_end: Option<u32>,
    #[prost(uint32, optional, tag = "31")]
    pub potion_slots: Option<u32>,
    /// 0 = did not die, k ≥ 1 = died in encounter k−1, −1 = died outside combat.
    #[prost(sint32, optional, tag = "32")]
    pub death_enc: Option<i32>,
    /// 0 standard, 1 dread.
    #[prost(uint32, tag = "33")]
    pub game_mode: u32,
    /// Segment dictionary ids, one per act.
    #[prost(uint32, repeated, tag = "34")]
    pub dominion: Vec<u32>,
    /// See [`crate::flags`].
    #[prost(uint32, tag = "35")]
    pub flags: u32,
    #[prost(uint32, optional, tag = "36")]
    pub loop_cuts: Option<u32>,
    #[prost(string, tag = "37")]
    pub err: String,

    // Per encounter, parallel arrays
    /// Delta coded, see [`RunCore::enc_step0_abs`].
    #[prost(uint32, repeated, tag = "48")]
    pub enc_step0: Vec<u32>,
    #[prost(uint32, repeated, tag = "49")]
    pub enc_steps: Vec<u32>,
    #[prost(uint32, repeated, tag = "50")]
    pub enc_turns: Vec<u32>,
    #[prost(uint32, repeated, tag = "51")]
    pub enc_floor: Vec<u32>,
    #[prost(uint32, repeated, tag = "52")]
    pub enc_act: Vec<u32>,
    /// See [`crate::EncRoom`].
    #[prost(uint32, repeated, tag = "53")]
    pub enc_room: Vec<u32>,
    /// Segment dictionary ids (`ENCOUNTER.*`).
    #[prost(uint32, repeated, tag = "54")]
    pub enc_id: Vec<u32>,
    /// See [`crate::EncOutcome`].
    #[prost(uint32, repeated, tag = "55")]
    pub enc_outcome: Vec<u32>,
    #[prost(sint32, repeated, tag = "56")]
    pub enc_hp0: Vec<i32>,
    #[prost(sint32, repeated, tag = "57")]
    pub enc_hp1: Vec<i32>,
    #[prost(sint32, repeated, tag = "58")]
    pub enc_max_hp: Vec<i32>,
    #[prost(uint32, repeated, tag = "59")]
    pub enc_pots0: Vec<u32>,
    #[prost(uint32, repeated, tag = "60")]
    pub enc_pots_used: Vec<u32>,
    #[prost(uint32, repeated, tag = "61")]
    pub enc_deck: Vec<u32>,
    #[prost(uint32, repeated, tag = "62")]
    pub enc_relics: Vec<u32>,
    #[prost(uint32, repeated, tag = "63")]
    pub enc_upgrades: Vec<u32>,

    // Per map decision, parallel arrays
    /// Delta coded, see [`RunCore::map_step_abs`].
    #[prost(uint32, repeated, tag = "64")]
    pub map_step: Vec<u32>,
    /// Delta coded, see [`RunCore::map_floor_abs`].
    #[prost(uint32, repeated, tag = "65")]
    pub map_floor: Vec<u32>,
    /// See [`crate::MapRoom`].
    #[prost(uint32, repeated, tag = "66")]
    pub map_room: Vec<u32>,
    #[prost(sint32, repeated, tag = "67")]
    pub map_hp: Vec<i32>,
    /// Bitset, LSB first, see [`RunCore::map_fork_ok_bit`].
    #[prost(bytes = "vec", tag = "68")]
    pub map_fork_ok: Vec<u8>,

    // Integrity
    #[prost(fixed64, optional, tag = "80")]
    pub tape_hash: Option<u64>,
    #[prost(fixed64, optional, tag = "81")]
    pub chk_final: Option<u64>,
    /// One byte per map decision.
    #[prost(bytes = "vec", tag = "82")]
    pub chk_map: Vec<u8>,
    /// 0 none, 1 `run_hash` (bound to the binary), 2 `pub_hash/27`.
    #[prost(uint32, tag = "83")]
    pub chk_kind: u32,

    // Operational (not deterministic; excluded from digests)
    #[prost(uint32, optional, tag = "96")]
    pub worker: Option<u32>,
    #[prost(uint64, optional, tag = "97")]
    pub t_start_ms: Option<u64>,
    #[prost(float, optional, tag = "98")]
    pub secs: Option<f32>,
    #[prost(uint32, optional, tag = "99")]
    pub policy_version: Option<u32>,
}

/// Delta code: the first value as is, then wrapping differences.
fn delta(values: &[u32]) -> Vec<u32> {
    let mut prev = 0u32;
    values
        .iter()
        .map(|&v| {
            let d = v.wrapping_sub(prev);
            prev = v;
            d
        })
        .collect()
}

fn undelta(deltas: &[u32]) -> Vec<u32> {
    let mut acc = 0u32;
    deltas
        .iter()
        .map(|&d| {
            acc = acc.wrapping_add(d);
            acc
        })
        .collect()
}

macro_rules! delta_column {
    ($field:ident, $get:ident, $set:ident) => {
        #[doc = concat!("Absolute values of `", stringify!($field), "`.")]
        pub fn $get(&self) -> Vec<u32> {
            undelta(&self.$field)
        }

        #[doc = concat!("Stores absolute values into `", stringify!($field), "`.")]
        pub fn $set(&mut self, absolute: &[u32]) {
            self.$field = delta(absolute);
        }
    };
}

impl RunCore {
    delta_column!(enc_step0, enc_step0_abs, set_enc_step0_abs);
    delta_column!(map_step, map_step_abs, set_map_step_abs);
    delta_column!(map_floor, map_floor_abs, set_map_floor_abs);

    /// Whether map decision `j` can be forked out of combat; `None` if the
    /// bitset does not cover `j`.
    pub fn map_fork_ok_bit(&self, j: usize) -> Option<bool> {
        self.map_fork_ok.get(j / 8).map(|b| (b >> (j % 8)) & 1 == 1)
    }

    pub fn set_map_fork_ok(&mut self, bits: &[bool]) {
        let mut out = vec![0u8; bits.len().div_ceil(8)];
        for (j, _) in bits.iter().enumerate().filter(|(_, &b)| b) {
            out[j / 8] |= 1 << (j % 8);
        }
        self.map_fork_ok = out;
    }

    /// Number of encounters: the common length of the non-empty `enc_*` arrays.
    pub fn n_encounters(&self) -> usize {
        self.enc_lengths()
            .into_iter()
            .map(|c| c.1)
            .max()
            .unwrap_or(0)
    }

    /// Number of map decisions: the common length of the non-empty `map_*` arrays.
    pub fn n_map_decisions(&self) -> usize {
        self.map_lengths()
            .into_iter()
            .map(|c| c.1)
            .max()
            .unwrap_or(0)
    }

    fn enc_lengths(&self) -> [(&'static str, usize); 16] {
        [
            ("enc_step0", self.enc_step0.len()),
            ("enc_steps", self.enc_steps.len()),
            ("enc_turns", self.enc_turns.len()),
            ("enc_floor", self.enc_floor.len()),
            ("enc_act", self.enc_act.len()),
            ("enc_room", self.enc_room.len()),
            ("enc_id", self.enc_id.len()),
            ("enc_outcome", self.enc_outcome.len()),
            ("enc_hp0", self.enc_hp0.len()),
            ("enc_hp1", self.enc_hp1.len()),
            ("enc_max_hp", self.enc_max_hp.len()),
            ("enc_pots0", self.enc_pots0.len()),
            ("enc_pots_used", self.enc_pots_used.len()),
            ("enc_deck", self.enc_deck.len()),
            ("enc_relics", self.enc_relics.len()),
            ("enc_upgrades", self.enc_upgrades.len()),
        ]
    }

    fn map_lengths(&self) -> [(&'static str, usize); 5] {
        [
            ("map_step", self.map_step.len()),
            ("map_floor", self.map_floor.len()),
            ("map_room", self.map_room.len()),
            ("map_hp", self.map_hp.len()),
            ("chk_map", self.chk_map.len()),
        ]
    }

    /// Checks that the parallel arrays agree in length.
    pub fn check_shape(&self) -> CodecResult<()> {
        let n_enc = self.n_encounters();
        let n_map = self.n_map_decisions();
        for (columns, n) in [
            (&self.enc_lengths()[..], n_enc),
            (&self.map_lengths()[..], n_map),
        ] {
            if let Some((name, len)) = columns.iter().find(|(_, len)| *len != 0 && *len != n) {
                return Err(Error::invalid(format!(
                    "{name} has {len} values, expected 0 or {n}"
                )));
            }
        }
        if !self.map_fork_ok.is_empty() && self.map_fork_ok.len() != n_map.div_ceil(8) {
            return Err(Error::invalid(format!(
                "map_fork_ok has {} bytes for {n_map} map decisions",
                self.map_fork_ok.len()
            )));
        }
        Ok(())
    }
}
