//! The fixed-size batches the compiled model takes: the manifest's buckets,
//! which one a batch fits, how a batch that fits none is split, and the
//! padding (`sts2rl/actor_cg.py:StaticBatch`).
//!
//! A bucket `[B, K, W, S, M]` holds `B` frames of at most `K` attended
//! records, `W` memory records and `M` candidates each, and `S` token records
//! altogether. Row `B` of the per-frame tensors and row `S` of the token
//! tensors are dummies: the padding rows of every index tensor point there,
//! so their additions touch no frame.

use std::ops::Range;
use std::path::Path;

use fool_alphadefect_adapter::obs::{tac, CAND_FEATS, CAND_INTS, TOK_FEATS, TOK_INTS};
use serde_json::Value;

use super::collate::{Contract, Encoded, Ref, POOLS};
use super::domain_calc::{CAND_DC, GLOB_DC};
use crate::model::{ObsFormat, Tactical};

/// The element types of the C interface, with its codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Dtype {
    F32 = 0,
    I64 = 1,
    I32 = 2,
    Bool = 3,
    Bf16 = 4,
}

impl Dtype {
    fn parse(s: &str) -> Result<Self, String> {
        Ok(match s {
            "f32" => Self::F32,
            "i64" => Self::I64,
            "i32" => Self::I32,
            "bool" => Self::Bool,
            "bf16" => Self::Bf16,
            _ => return Err(format!("unknown dtype {s:?}")),
        })
    }
}

/// A bucket's size, or what a batch needs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Dims {
    pub frames: usize,
    pub core: usize,
    pub mem: usize,
    pub tokens: usize,
    pub cands: usize,
}

impl Dims {
    /// A batch that needs `self` fits a bucket of size `b`.
    #[must_use]
    pub fn fits(&self, b: &Self) -> bool {
        self.frames <= b.frames
            && self.core <= b.core
            && self.mem <= b.mem
            && self.tokens <= b.tokens
            && self.cands <= b.cands
            // `mem_off` has a value more than there are frames.
            && self.frames < b.tokens
    }

    /// What the batch needs with one more frame `e`, where the largest bucket
    /// takes `max_cands` candidates: a frame with more of them is packed with
    /// its scored candidates side by side ([`compact`]).
    fn with(&self, e: &Encoded, max_cands: usize) -> Self {
        let cands = if compact(e, max_cands) {
            e.slot.len()
        } else {
            e.cands
        };
        Self {
            frames: self.frames + 1,
            core: self.core.max(e.core.len()).max(1),
            mem: self.mem.max(e.mem.len()).max(1),
            tokens: self.tokens + e.tok_ints.len(),
            cands: self.cands.max(cands).max(1),
        }
    }
}

/// Whether a frame's candidates are packed under their rank among the scored
/// ones and not their own number, which has no place in a bucket of `cands`.
/// The model reads the number only to place the logit, so the logits are the
/// same.
fn compact(e: &Encoded, cands: usize) -> bool {
    e.cands > cands
}

/// A named tensor of a bucket.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spec {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
}

/// A bucket of the manifest.
#[derive(Clone, Debug)]
pub struct Bucket {
    pub id: String,
    /// The compiled package, beside the manifest.
    pub file: String,
    pub dims: Dims,
    pub inputs: Vec<Spec>,
    pub outputs: Vec<Spec>,
}

/// `manifest.json` of an exported model.
#[derive(Clone, Debug)]
pub struct Manifest {
    /// Compiled for a GPU (the packages are device-specific).
    pub cuda: bool,
    pub precision: String,
    pub contract: Contract,
    /// The tactical block the checkpoint reads (`contract.tactical_calc`), in
    /// which version.
    pub tactical: Tactical,
    /// The observation format of the checkpoint (`obs_format`), 27 when the
    /// manifest does not say.
    pub obs_format: ObsFormat,
    /// Smallest first: by frames, then the widths.
    pub buckets: Vec<Bucket>,
}

impl Manifest {
    /// Read and check `dir/manifest.json`.
    ///
    /// # Errors
    ///
    /// No manifest, one this build cannot serve, or a tensor this packer does
    /// not make.
    pub fn load(dir: &Path) -> Result<Self, String> {
        let path = dir.join("manifest.json");
        let at = |e: String| format!("{}: {e}", path.display());
        let text = std::fs::read_to_string(&path).map_err(|e| at(e.to_string()))?;
        let doc = serde_json::from_str(&text).map_err(|e| at(e.to_string()))?;
        Self::parse(&doc).map_err(at)
    }

    /// The manifest in `doc`.
    ///
    /// # Errors
    ///
    /// As [`Self::load`].
    pub fn parse(doc: &Value) -> Result<Self, String> {
        if doc["schema_version"] != 1 {
            return Err(format!("schema_version {}, want 1", doc["schema_version"]));
        }
        let cuda = match doc["device"].as_str() {
            Some("cuda") => true,
            Some("cpu") => false,
            _ => return Err(format!("device {}", doc["device"])),
        };
        let c = &doc["contract"];
        let on = |k: &str| {
            c[k].as_bool()
                .unwrap_or_else(|| c[k].as_i64().is_some_and(|v| v != 0))
        };
        let tactical = parse_tactical(doc)?;
        let obs_format = parse_obs_format(doc)?;
        if on("attend") {
            return Err("contract: attend=true is not supported".into());
        }
        if c["tc_zero"].as_array().is_some_and(|z| !z.is_empty()) {
            return Err("contract: tc_zero is not supported".into());
        }
        let contract = Contract {
            dedup: match c["dedup"].as_str() {
                Some("all") => true,
                None | Some("off") => false,
                Some(d) => return Err(format!("contract: dedup={d:?} is not supported")),
            },
            xmem: on("xmem"),
            domain_calc: on("domain_calc"),
            tactical_calc: tactical.ver,
            obs_format: obs_format.ver,
        };
        let list = |v: &Value, k: &str| -> Result<Vec<Value>, String> {
            match v[k].as_array() {
                Some(a) if !a.is_empty() => Ok(a.clone()),
                _ => Err(format!("{k}: a list is missing")),
            }
        };
        let (input_specs, output_specs) = (list(doc, "input_specs")?, list(doc, "output_specs")?);
        let mut buckets = Vec::new();
        for b in list(doc, "buckets")? {
            let id = b["id"].as_str().unwrap_or("?").to_string();
            let at = |e: String| format!("bucket {id}: {e}");
            let bucket = parse_bucket(&b, &input_specs, &output_specs).map_err(at)?;
            for t in &bucket.inputs {
                check_input(t, &bucket.dims, &contract).map_err(at)?;
            }
            for (name, rank) in [("logits", 2), ("v_pub", 1)] {
                let t = bucket
                    .outputs
                    .iter()
                    .find(|t| t.name == name)
                    .ok_or_else(|| at(format!("no output {name}")))?;
                if t.shape.len() != rank
                    || t.shape[0] < bucket.dims.frames
                    || (rank == 2 && t.shape[1] != bucket.dims.cands)
                    || !matches!(t.dtype, Dtype::F32 | Dtype::Bf16)
                {
                    return Err(at(format!("output {name}: {:?} {:?}", t.dtype, t.shape)));
                }
            }
            buckets.push(bucket);
        }
        buckets.sort_by_key(|b| b.dims);
        Ok(Self {
            cuda,
            precision: doc["precision"].as_str().unwrap_or("?").to_string(),
            contract,
            tactical,
            obs_format,
            buckets,
        })
    }

    /// The most frames one bucket takes.
    #[must_use]
    pub fn max_frames(&self) -> usize {
        self.buckets
            .iter()
            .map(|b| b.dims.frames)
            .max()
            .unwrap_or(0)
    }
}

/// The tactical block of the manifest in `doc`: `tactical_calc` (or
/// `tactical_calc_ver`), at the top or in `contract`, as the schema version or
/// as a switch. A switch alone is version 1: the exports before version 2 have
/// no more than that. `tactical_calc_cap` beside it is the node cap version 3's
/// turn search was trained with, the adapter's default when absent.
fn parse_tactical(doc: &Value) -> Result<Tactical, String> {
    let (mut switch, mut ver, mut cap) = (None, None, None);
    for (at, of) in [("", doc), ("contract: ", &doc["contract"])] {
        for k in ["tactical_calc", "tactical_calc_ver"] {
            let v = &of[k];
            let here = match v {
                Value::Null => continue,
                Value::Bool(on) => Tactical::unstated(*on),
                _ => v
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| format!("{at}{k}={v}"))
                    .and_then(|v| Tactical::stated(v).map_err(|e| format!("{at}{k}: {e}")))?,
            };
            let on = here.ver != 0;
            if *switch.get_or_insert(on) != on
                || (here.stated && *ver.get_or_insert(here) != here)
            {
                return Err(format!(
                    "{at}{k}={v} disagrees with the manifest's other tactical_calc"
                ));
            }
        }
        let v = &of["tactical_calc_cap"];
        if !v.is_null() {
            let here = v.as_u64().ok_or_else(|| format!("{at}tactical_calc_cap={v}"))?;
            if *cap.get_or_insert(here) != here {
                return Err(format!(
                    "{at}tactical_calc_cap={v} disagrees with the manifest's other tactical_calc_cap"
                ));
            }
        }
    }
    let block = ver.unwrap_or_else(|| Tactical::unstated(switch == Some(true)));
    match cap {
        Some(cap) => block.capped(cap).map_err(|e| format!("tactical_calc_cap: {e}")),
        None => Ok(block),
    }
}

/// The observation format of the manifest in `doc`: `obs_format`, at the top
/// or in `contract` (both, if present, must agree).
fn parse_obs_format(doc: &Value) -> Result<ObsFormat, String> {
    let mut format = None;
    for (at, of) in [("", doc), ("contract: ", &doc["contract"])] {
        let v = &of["obs_format"];
        if v.is_null() {
            continue;
        }
        let here = v
            .as_i64()
            .ok_or_else(|| format!("{at}obs_format={v}"))
            .and_then(|v| ObsFormat::stated(v).map_err(|e| format!("{at}obs_format: {e}")))?;
        if *format.get_or_insert(here) != here {
            return Err(format!(
                "{at}obs_format={v} disagrees with the manifest's other obs_format"
            ));
        }
    }
    Ok(format.unwrap_or_default())
}

fn parse_bucket(b: &Value, inputs: &[Value], outputs: &[Value]) -> Result<Bucket, String> {
    let sizes = |v: &Value| -> Option<Vec<usize>> {
        v.as_array()?
            .iter()
            .map(|x| x.as_u64().and_then(|x| usize::try_from(x).ok()))
            .collect()
    };
    let dims = sizes(&b["dims"]).unwrap_or_default();
    let [frames, core, mem, tokens, cands] = dims[..] else {
        return Err(format!("dims {}", b["dims"]));
    };
    if dims.contains(&0) {
        return Err(format!("dims {dims:?}"));
    }
    let specs = |list: &[Value], shapes: &Value| -> Result<Vec<Spec>, String> {
        list.iter()
            .map(|s| {
                let name = s["name"].as_str().ok_or("a tensor without a name")?;
                let shape = sizes(&shapes[name]).ok_or_else(|| format!("{name}: no shape"))?;
                if s["rank"].as_u64().is_some_and(|r| r != shape.len() as u64) {
                    return Err(format!("{name}: shape {shape:?}, rank {}", s["rank"]));
                }
                Ok(Spec {
                    name: name.into(),
                    dtype: Dtype::parse(s["dtype"].as_str().unwrap_or("?"))
                        .map_err(|e| format!("{name}: {e}"))?,
                    shape,
                })
            })
            .collect()
    };
    Ok(Bucket {
        id: b["id"].as_str().ok_or("no id")?.into(),
        file: b["file"].as_str().ok_or("no file")?.into(),
        dims: Dims {
            frames,
            core,
            mem,
            tokens,
            cands,
        },
        inputs: specs(inputs, &b["input_shapes"])?,
        outputs: specs(outputs, &b["output_shapes"])?,
    })
}

/// The inputs this packer makes, by name.
macro_rules! fields {
    ($($name:literal => $field:ident),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Field { $($field),+ }
        impl Field {
            fn of(name: &str) -> Option<Self> {
                match name { $($name => Some(Self::$field),)+ _ => None }
            }
        }
    };
}
fields! {
    "tok_ints" => TokInts, "tok_feats" => TokFeats,
    "pw_src" => PowerSrc, "pw_dst" => PowerDst, "mv_src" => MoveSrc, "mv_dst" => MoveDst,
    "pool_tok" => PoolTok, "pool_dst" => PoolDst, "pool_cnt" => PoolCount,
    "core_idx" => CoreIdx, "core_mask" => CoreMask,
    "cand_ints" => CandInts, "cand_feats" => CandFeats, "cand_step" => CandStep,
    "cand_slot" => CandSlot, "cand_a" => CandA, "cand_b" => CandB, "has_cand" => HasCand,
    "cand_mult" => CandMult, "ca_dense_flat" => DenseFlat, "dense_width_ref" => DenseWidth,
    "decision" => Decision, "mode" => Mode, "macro" => Macro,
    "glob_tok" => GlobTok, "glob_boss" => GlobBoss, "glob_hist" => GlobHist,
    "glob_last" => GlobLast, "glob_stage" => GlobStage, "glob_draw" => GlobDraw,
    "glob_shop" => GlobShop, "glob_v18" => GlobV18, "glob_v19" => GlobV19,
    "gain_tok" => GainTok, "gain_id" => GainId, "enc_src" => EncounterSrc, "enc_dst" => EncounterDst,
    "mem_tok" => MemTok, "mem_role" => MemRole, "mem_owner" => MemOwner, "mem_sub" => MemSub,
    "mem_flat" => MemFlat, "mem_off" => MemOff, "mem_dest" => MemDest,
    "glob_dc" => GlobDc, "cand_dc" => CandDc, "glob_tc" => GlobTc, "cand_tc" => CandTc,
}

/// What a tensor has a row for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rows {
    /// A token record, and the dummy one.
    Tokens,
    /// At most one per token record (the padding's default).
    Sparse,
    /// A frame, and the dummy one.
    Frames,
    /// A candidate.
    Cands,
}

impl Field {
    /// The field's rows, and the values it writes in each under contract `c`.
    fn layout(self, c: &Contract) -> (Rows, usize) {
        use Field as F;
        match self {
            F::TokInts => (Rows::Tokens, TOK_INTS),
            F::TokFeats => (Rows::Tokens, TOK_FEATS),
            F::PoolCount => (Rows::Frames, POOLS),
            F::HasCand | F::Decision | F::Mode | F::Macro | F::CoreIdx | F::CoreMask => {
                (Rows::Frames, 1)
            }
            F::CandInts => (Rows::Cands, CAND_INTS),
            F::CandFeats => (Rows::Cands, CAND_FEATS),
            F::CandDc => (Rows::Cands, CAND_DC),
            F::CandTc => (Rows::Cands, tac::cand_width(c.tactical_calc)),
            F::CandStep | F::CandSlot | F::CandA | F::CandB | F::CandMult | F::DenseFlat => {
                (Rows::Cands, 1)
            }
            F::GlobHist => (Rows::Sparse, 3),
            F::GlobBoss
            | F::GlobLast
            | F::GlobStage
            | F::GlobDraw
            | F::GlobShop
            | F::GlobV18
            | F::GlobV19 => (Rows::Sparse, 2),
            F::GlobDc => (Rows::Sparse, GLOB_DC),
            F::GlobTc => (Rows::Sparse, tac::GLOB),
            _ => (Rows::Sparse, 1),
        }
    }

    /// The padding rows' value: the dummy record or frame, or a position past
    /// the last real one, for the indices the model adds or copies to.
    fn fill(self, d: &Dims) -> f64 {
        use Field as F;
        (match self {
            F::PowerDst | F::MoveDst | F::EncounterDst | F::GainTok | F::GlobTok => d.tokens,
            F::PoolDst => d.frames * POOLS,
            F::CandStep => d.frames,
            F::DenseFlat => d.frames * d.cands,
            F::MemFlat => d.frames * d.mem,
            F::CandMult => 1,
            F::CandA | F::CandB => return -1.0,
            _ => 0,
        }) as f64
    }
}

/// The tensor is one this packer makes, in the shape it makes it.
fn check_input(t: &Spec, d: &Dims, c: &Contract) -> Result<(), String> {
    let field = Field::of(&t.name).ok_or_else(|| format!("unknown input {}", t.name))?;
    let shape = &t.shape[..];
    let ok = match field {
        Field::DenseWidth => shape == [d.cands, 0],
        Field::CoreIdx | Field::CoreMask => shape == [d.frames + 1, d.core],
        _ => {
            let (rows, width) = field.layout(c);
            let rows = match rows {
                Rows::Tokens => d.tokens + 1,
                Rows::Sparse => d.tokens,
                Rows::Frames => d.frames + 1,
                Rows::Cands => d.frames * d.cands,
            };
            match shape {
                [n] => *n == rows && width == 1,
                // A wider row ends in zeros: later formats' columns.
                [n, w] => *n == rows && *w >= width && width > 1,
                _ => false,
            }
        }
    };
    if !ok {
        return Err(format!(
            "input {}: shape {shape:?} in a bucket of {d:?}",
            t.name
        ));
    }
    let made = match t.name.split_once('_') {
        Some(("mem", _)) => c.xmem,
        Some((_, "dc")) => c.domain_calc,
        Some((_, "tc")) => c.tactical_calc != 0,
        _ => true,
    };
    if !made {
        return Err(format!("input {}: the contract does not have it", t.name));
    }
    Ok(())
}

/// The smallest bucket `need` fits.
#[must_use]
pub fn select(buckets: &[Bucket], need: &Dims) -> Option<usize> {
    buckets.iter().position(|b| need.fits(&b.dims))
}

/// A batch, split in order into parts that each fit a bucket (the smallest
/// is chosen per part), as long as each can be.
///
/// # Errors
///
/// A frame that fits no bucket on its own.
pub fn split<'a>(
    buckets: &'a [Bucket],
    frames: &'a [&'a Encoded],
) -> impl Iterator<Item = Result<(Range<usize>, usize), String>> + 'a {
    let max_cands = buckets.iter().map(|b| b.dims.cands).max().unwrap_or(0);
    let mut start = 0;
    std::iter::from_fn(move || {
        if start == frames.len() {
            return None;
        }
        let mut need = Dims::default();
        let mut part = None;
        for (i, e) in frames.iter().enumerate().skip(start) {
            need = need.with(e, max_cands);
            match select(buckets, &need) {
                Some(b) => part = Some((start..i + 1, b)),
                None => break,
            }
        }
        match &part {
            Some((r, _)) => start = r.end,
            None => start = frames.len(),
        }
        Some(part.ok_or_else(|| {
            format!("a frame of {need:?} fits no bucket of the model (export a larger one)")
        }))
    })
}

/// A host buffer of one element type.
#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    F32(Vec<f32>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    Bool(Vec<u8>),
    Bf16(Vec<u16>),
}

/// To the nearest, ties to even.
fn to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return 0x7FC0;
    }
    ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}

impl Data {
    /// A buffer for `t`.
    pub(super) fn zeros(t: &Spec) -> Self {
        Self::filled(t.dtype, t.shape.iter().product(), 0.0)
    }

    fn filled(dtype: Dtype, n: usize, v: f64) -> Self {
        match dtype {
            Dtype::F32 => Self::F32(vec![v as f32; n]),
            Dtype::I64 => Self::I64(vec![v as i64; n]),
            Dtype::I32 => Self::I32(vec![v as i32; n]),
            Dtype::Bool => Self::Bool(vec![u8::from(v != 0.0); n]),
            Dtype::Bf16 => Self::Bf16(vec![to_bf16(v as f32); n]),
        }
    }

    fn fill(&mut self, r: Range<usize>, v: f64) {
        match self {
            Self::F32(d) => d[r].fill(v as f32),
            Self::I64(d) => d[r].fill(v as i64),
            Self::I32(d) => d[r].fill(v as i32),
            Self::Bool(d) => d[r].fill(u8::from(v != 0.0)),
            Self::Bf16(d) => d[r].fill(to_bf16(v as f32)),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::F32(d) => d.len(),
            Self::I64(d) => d.len(),
            Self::I32(d) => d.len(),
            Self::Bool(d) => d.len(),
            Self::Bf16(d) => d.len(),
        }
    }

    /// The buffer, for the C interface (which writes the outputs through it).
    pub(super) fn ptr(&mut self) -> *mut std::ffi::c_void {
        match self {
            Self::F32(d) => d.as_mut_ptr().cast(),
            Self::I64(d) => d.as_mut_ptr().cast(),
            Self::I32(d) => d.as_mut_ptr().cast(),
            Self::Bool(d) => d.as_mut_ptr().cast(),
            Self::Bf16(d) => d.as_mut_ptr().cast(),
        }
    }

    /// Element `i` of a float tensor.
    pub(super) fn float(&self, i: usize) -> f32 {
        match self {
            Self::F32(d) => d[i],
            Self::Bf16(d) => f32::from_bits(u32::from(d[i]) << 16),
            _ => unreachable!("the manifest's outputs are checked to be floats"),
        }
    }
}

/// An input tensor's host buffer, written from its start by every batch.
#[derive(Debug)]
pub struct Input {
    field: Field,
    pub spec: Spec,
    pub data: Data,
    fill: f64,
    /// Elements written so far by this batch, and by the one before: past
    /// the second the padding is still in place.
    pos: usize,
    dirty: usize,
}

impl Input {
    fn new(spec: &Spec, d: &Dims) -> Self {
        let field = Field::of(&spec.name).expect("the manifest's inputs are checked");
        let fill = field.fill(d);
        Self {
            field,
            data: Data::filled(spec.dtype, spec.shape.iter().product(), fill),
            spec: spec.clone(),
            fill,
            pos: 0,
            dirty: 0,
        }
    }

    fn ints(&mut self, it: impl Iterator<Item = i64>) {
        let at = self.pos;
        self.pos += match &mut self.data {
            Data::I64(d) => put(&mut d[at..], it),
            Data::I32(d) => put(&mut d[at..], it.map(|v| v as i32)),
            Data::Bool(d) => put(&mut d[at..], it.map(|v| u8::from(v != 0))),
            Data::F32(d) => put(&mut d[at..], it.map(|v| v as f32)),
            Data::Bf16(d) => put(&mut d[at..], it.map(|v| to_bf16(v as f32))),
        };
    }

    fn floats(&mut self, it: impl Iterator<Item = f32>) {
        let at = self.pos;
        self.pos += match &mut self.data {
            Data::F32(d) => put(&mut d[at..], it),
            Data::Bf16(d) => put(&mut d[at..], it.map(to_bf16)),
            Data::I64(d) => put(&mut d[at..], it.map(|v| v as i64)),
            Data::I32(d) => put(&mut d[at..], it.map(|v| v as i32)),
            Data::Bool(d) => put(&mut d[at..], it.map(|v| u8::from(v != 0.0))),
        };
    }

    /// The rest of a row written up to here: `n` zeros.
    fn pad(&mut self, n: usize) {
        self.data.fill(self.pos..self.pos + n, 0.0);
        self.pos += n;
    }

    fn int_rows<'a, const N: usize>(&mut self, rows: impl Iterator<Item = &'a [i32; N]>) {
        let pad = self.spec.shape[1] - N;
        for r in rows {
            self.ints(r.iter().map(|&v| i64::from(v)));
            self.pad(pad);
        }
    }

    fn float_rows<'a, const N: usize>(&mut self, rows: impl Iterator<Item = &'a [f32; N]>) {
        // A row may end in zeros of its own that the tensor has no room for (a narrower
        // version's tactical block): `check_input` saw to the values that count.
        let keep = N.min(self.spec.shape[1]);
        let pad = self.spec.shape[1] - keep;
        for r in rows {
            self.floats(r[..keep].iter().copied());
            self.pad(pad);
        }
    }

    /// The batch is in: restore the padding the last one wrote over.
    fn end(&mut self) {
        if self.pos < self.dirty {
            self.data.fill(self.pos..self.dirty, self.fill);
        }
        self.dirty = std::mem::take(&mut self.pos);
    }
}

fn put<T>(to: &mut [T], it: impl Iterator<Item = T>) -> usize {
    let mut n = 0;
    for v in it {
        to[n] = v;
        n += 1;
    }
    n
}

/// Where a frame starts in its batch.
#[derive(Clone, Copy, Debug, Default)]
struct At {
    tok: usize,
    mem: usize,
}

/// A bucket's input buffers. Their memory is taken once and written over by
/// every batch.
#[derive(Debug)]
pub struct Packer {
    dims: Dims,
    pub inputs: Vec<Input>,
    at: Vec<At>,
}

impl Packer {
    /// Buffers for `b`, all padding.
    #[must_use]
    pub fn new(b: &Bucket) -> Self {
        Self {
            dims: b.dims,
            inputs: b.inputs.iter().map(|t| Input::new(t, &b.dims)).collect(),
            at: Vec::with_capacity(b.dims.frames),
        }
    }

    /// The column of the output's row for a frame's `rank`th scored candidate.
    pub(super) fn column(&self, e: &Encoded, rank: usize) -> usize {
        if compact(e, self.dims.cands) {
            rank
        } else {
            e.slot[rank] as usize
        }
    }

    /// Write `frames`, which fit, into the buffers.
    pub fn pack(&mut self, frames: &[&Encoded]) {
        self.at.clear();
        let mut at = At::default();
        for e in frames {
            self.at.push(at);
            at.tok += e.tok_ints.len();
            at.mem += e.mem.len();
        }
        for t in &mut self.inputs {
            for (step, (e, at)) in frames.iter().zip(&self.at).enumerate() {
                write(t, &self.dims, step, e, *at);
            }
            t.end();
        }
    }
}

/// One frame's part of one input.
fn write(t: &mut Input, d: &Dims, step: usize, e: &Encoded, at: At) {
    use Field as F;
    let tok = |i: u32| (at.tok + i as usize) as i64;
    let step = step as i64;
    let cands = 0..e.slot.len() as i64;
    // Records outside the attention are the second half of the model's table
    // of references, after the bucket's records and the dummy one.
    let reference = |r: &Ref| match *r {
        Ref::None => -1,
        Ref::Core(i) => tok(i),
        Ref::Plain(i) => (d.tokens + 1) as i64 + tok(i),
    };
    // One row for each global record: one, in a frame of the encoder's.
    let globs = e.glob_tok.iter();
    match t.field {
        F::TokInts => t.int_rows(e.tok_ints.iter()),
        F::TokFeats => t.float_rows(e.tok_feats.iter()),
        F::PowerSrc => t.ints(e.power.iter().map(|p| tok(p.0))),
        F::PowerDst => t.ints(e.power.iter().map(|p| tok(p.1))),
        F::MoveSrc => t.ints(e.moves.iter().map(|p| tok(p.0))),
        F::MoveDst => t.ints(e.moves.iter().map(|p| tok(p.1))),
        F::PoolTok => t.ints(e.pool.iter().map(|p| tok(p.0))),
        F::PoolDst => t.ints(e.pool.iter().map(|p| step * POOLS as i64 + i64::from(p.1))),
        F::PoolCount => t.floats(e.pool_count.iter().copied()),
        F::CoreIdx => {
            t.ints(e.core.iter().map(|&i| tok(i)));
            t.pad(d.core - e.core.len());
        }
        F::CoreMask => {
            t.ints(e.core.iter().map(|_| 1));
            t.pad(d.core - e.core.len());
        }
        F::CandInts => t.int_rows(e.cand_ints.iter()),
        F::CandFeats => t.float_rows(e.cand_feats.iter()),
        F::CandStep => t.ints(cands.map(|_| step)),
        F::CandSlot if compact(e, d.cands) => t.ints(cands),
        F::CandSlot => t.ints(e.slot.iter().map(|&i| i64::from(i))),
        F::CandA => t.ints(e.a.iter().map(reference)),
        F::CandB => t.ints(e.b.iter().map(reference)),
        F::HasCand => t.ints(std::iter::once(i64::from(e.cands > 0))),
        F::CandMult => t.floats(e.mult.iter().copied()),
        F::DenseFlat => t.ints(cands.map(|i| step * d.cands as i64 + i)),
        F::DenseWidth => {}
        F::Decision => t.ints(std::iter::once(e.decision)),
        // Every frame is a run's.
        F::Mode => t.ints(std::iter::once(1)),
        F::Macro => t.ints(std::iter::once(i64::from(e.is_macro))),
        F::GlobTok => t.ints(globs.map(|&i| tok(i))),
        F::GlobBoss => globs.for_each(|_| t.ints(e.glob.boss.into_iter())),
        F::GlobHist => globs.for_each(|_| t.floats(e.glob.hist.into_iter())),
        F::GlobLast => globs.for_each(|_| t.ints(e.glob.last.into_iter())),
        F::GlobStage => globs.for_each(|_| t.floats(e.glob.stage.into_iter())),
        F::GlobDraw => globs.for_each(|_| t.floats(e.glob.draw.into_iter())),
        F::GlobShop => globs.for_each(|_| t.floats(e.glob.shop.into_iter())),
        F::GlobV18 => globs.for_each(|_| t.floats(e.glob.v18.into_iter())),
        F::GlobV19 => globs.for_each(|_| t.floats(e.glob.v19.into_iter())),
        F::GlobDc => globs.for_each(|_| t.floats(e.glob_dc.into_iter())),
        F::GlobTc => globs.for_each(|_| t.floats(e.glob_tc.into_iter())),
        F::GainTok => t.ints(e.gain.iter().map(|g| tok(g.0))),
        F::GainId => t.ints(e.gain.iter().map(|g| g.1)),
        F::EncounterSrc => t.ints(e.encounter.iter().map(|p| tok(p.0))),
        F::EncounterDst => t.ints(e.encounter.iter().map(|p| tok(p.1))),
        F::MemTok => t.ints(e.mem.iter().map(|m| tok(m.tok))),
        F::MemRole => t.ints(e.mem.iter().map(|m| i64::from(m.role))),
        F::MemOwner => t.ints(e.mem.iter().map(|m| i64::from(m.owner))),
        F::MemSub => t.ints(e.mem.iter().map(|m| i64::from(m.sub))),
        F::MemFlat => {
            let row = step * d.mem as i64;
            t.ints((row..).take(e.mem.len()));
        }
        // The packed memory, a null key first in every frame: where each
        // frame starts (and the last one ends), where each record is.
        F::MemOff => {
            let start = at.mem as i64 + step;
            if step == 0 {
                t.ints(std::iter::once(0));
            }
            t.ints(std::iter::once(start + e.mem.len() as i64 + 1));
        }
        F::MemDest => {
            let start = at.mem as i64 + step + 1;
            t.ints((start..).take(e.mem.len()));
        }
        F::CandDc => t.float_rows(e.cand_dc.iter()),
        F::CandTc => t.float_rows(e.cand_tc.iter()),
    }
}

/// What differs between a packed input and the same tensor from elsewhere.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Diff {
    /// Integers and booleans that are not equal (floats: one of them not
    /// finite, the other not the same).
    pub wrong: usize,
    /// The largest difference between floats.
    pub max_abs: f64,
}

impl Data {
    /// Compare with `want`.
    ///
    /// # Panics
    ///
    /// Other element types or lengths.
    #[must_use]
    pub fn diff(&self, want: &Self) -> Diff {
        assert_eq!(self.len(), want.len());
        let wrong = |n: usize| Diff {
            wrong: n,
            max_abs: 0.0,
        };
        fn count<T: PartialEq>(a: &[T], b: &[T]) -> usize {
            a.iter().zip(b).filter(|(a, b)| a != b).count()
        }
        match (self, want) {
            (Self::F32(a), Self::F32(b)) => {
                let mut d = Diff::default();
                for (a, b) in a.iter().zip(b).filter(|(a, b)| a != b) {
                    let x = (f64::from(*a) - f64::from(*b)).abs();
                    if x.is_finite() {
                        d.max_abs = d.max_abs.max(x);
                    } else {
                        d.wrong += 1;
                    }
                }
                d
            }
            (Self::I64(a), Self::I64(b)) => wrong(count(a, b)),
            (Self::I32(a), Self::I32(b)) => wrong(count(a, b)),
            (Self::Bool(a), Self::Bool(b)) => wrong(count(a, b)),
            (Self::Bf16(a), Self::Bf16(b)) => wrong(count(a, b)),
            _ => panic!("tensors of different types"),
        }
    }
}
