//! Protocol v6's frame lane on the wire (design §4.3, appendix A): the
//! request's `frame` object, the model manifest, and the handshake's
//! `capabilities.frame`.
//!
//! Everything here is additive: a request without `frame` is the protocol
//! as it was, and this module returns `None` for it. Rust treats the
//! handles as opaque but for their kind and the combat UIDs (`card`, `tgt`,
//! `slot`), which only track B's action keys and the contract read. The
//! labels are the mod's display strings and are never interpreted.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

/// The frame lane's version (`frame.v`, `capabilities.frame`).
pub const LANE_VERSION: i64 = 1;
/// The advice dialect a frame request is answered in (`advice.v`).
pub const ADVICE_VERSION: i64 = 6;

/// `capabilities.frame` as the advisor advertises it: the lane version it
/// reads. Both sides advertise it before the mod sends a frame.
#[must_use]
pub fn capability() -> Value {
    json!(LANE_VERSION)
}

/// A candidate's handle: the mod's reference to the game objects the
/// candidate acts on, as UIDs (`card`: the card's `NetCombatCardDb` id,
/// `tgt`: the target's `Creature.CombatId`, `slot`: the potion's belt slot).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Handle {
    /// The candidate's `ActionKind` (C# `Decision.cs`).
    pub k: i32,
    pub card: Option<u32>,
    pub tgt: Option<u32>,
    pub slot: Option<u32>,
}

/// The live kit's description of how it encodes (`frame.kit`, the kit's
/// `KitInfo`). Every field is optional on the wire; a field the kit does
/// not state is reported, a field it states differently from the manifest
/// rejects the frame ([`crate::live::contract`] `C-IN-1`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KitInfo {
    pub game: Option<String>,
    pub encoder_rev: Option<String>,
    pub obs_format: Option<i64>,
    pub tok_feats: Option<i64>,
    pub cand_feats: Option<i64>,
    pub header_ints: Option<i64>,
    pub vocab_n: Option<i64>,
    pub vocab_sha: Option<String>,
    pub route_summary: Option<bool>,
    pub privileged: Option<bool>,
    pub drawtop: Option<String>,
}

/// The per-record widths (`tok_feats`, `cand_feats`) observation format
/// `fmt` writes, as the C# encoder's `Format.cs` fixes them (format 27 and
/// 28: 22 and 14; 29 on: 30 and 20). `None` for a format the lane does not
/// know the widths of.
///
/// The live kit fixes no format at its `Init` (the character's default
/// applies per frame), so its `KitInfo` has `TokFeats = CandFeats = 0` and
/// the mod leaves both out of `frame.kit`; the frame's stated `obs_format`
/// then gives them.
#[must_use]
pub fn feats_of_format(fmt: i64) -> Option<(i64, i64)> {
    match fmt {
        27 | 28 => Some((22, 14)),
        29.. => Some((30, 20)),
        _ => None,
    }
}

/// `frame.combat`: the fight the frame stands in.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CombatTag {
    pub combat_uid: Option<i64>,
    pub round: Option<i64>,
    pub turn: Option<i64>,
}

/// A request's `frame` object, parsed (appendix A).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FrameReq {
    /// `frame.v`, the lane version.
    pub v: i64,
    pub kit: Option<KitInfo>,
    /// The decision kind (`DecisionKind`).
    pub kind: i64,
    /// `frame.obs_format` when the mod states it beside the header.
    pub obs_format: Option<i64>,
    pub n_tok: i64,
    pub n_cand: i64,
    /// `Observation.Serialize()` bytes, base64.
    pub b64: String,
    pub crc32: Option<u32>,
    /// The mod's own count of a reachable map node (independent of the encoder).
    pub expect_route: bool,
    /// One per candidate, in candidate order.
    pub handles: Vec<Handle>,
    pub labels: Vec<String>,
    pub combat: Option<CombatTag>,
    /// The request's `exclude`: candidates the mod could not execute (re-ask).
    pub exclude: Vec<usize>,
}

/// Why a `frame` object could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireError {
    /// A required field is absent or null.
    Missing(&'static str),
    /// A field has the wrong type or an impossible value.
    Bad(&'static str, String),
}

impl std::fmt::Display for WireError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing(k) => write!(f, "frame.{k} is missing"),
            Self::Bad(k, why) => write!(f, "frame.{k}: {why}"),
        }
    }
}

/// The first of `keys` present (and not null) in `v`.
fn field<'a>(v: &'a Value, keys: &[&str]) -> Option<&'a Value> {
    keys.iter().find_map(|k| v.get(*k).filter(|x| !x.is_null()))
}

fn opt_i64(v: &Value, keys: &[&str], name: &'static str) -> Result<Option<i64>, WireError> {
    match field(v, keys) {
        None => Ok(None),
        Some(x) => x
            .as_i64()
            .map(Some)
            .ok_or_else(|| WireError::Bad(name, format!("not an integer: {x}"))),
    }
}

fn req_i64(v: &Value, keys: &[&str], name: &'static str) -> Result<i64, WireError> {
    opt_i64(v, keys, name)?.ok_or(WireError::Missing(name))
}

fn opt_u32(v: &Value, key: &str, name: &'static str) -> Result<Option<u32>, WireError> {
    match v.get(key).filter(|x| !x.is_null()) {
        None => Ok(None),
        Some(x) => x
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| WireError::Bad(name, format!("not a UID: {x}"))),
    }
}

fn opt_str(v: &Value, keys: &[&str]) -> Option<String> {
    field(v, keys).and_then(Value::as_str).map(str::to_string)
}

fn opt_bool(v: &Value, keys: &[&str]) -> Option<bool> {
    field(v, keys).and_then(Value::as_bool)
}

impl Handle {
    /// A `frame.handles[i]` object.
    ///
    /// # Errors
    ///
    /// No integer `k`, or a UID that is not a non-negative 32-bit integer.
    pub fn of(v: &Value) -> Result<Self, WireError> {
        if !v.is_object() {
            return Err(WireError::Bad("handles", format!("not an object: {v}")));
        }
        let k = req_i64(v, &["k"], "handles.k")?;
        let k = i32::try_from(k).map_err(|_| WireError::Bad("handles.k", k.to_string()))?;
        Ok(Self {
            k,
            card: opt_u32(v, "card", "handles.card")?,
            tgt: opt_u32(v, "tgt", "handles.tgt")?,
            slot: opt_u32(v, "slot", "handles.slot")?,
        })
    }

    /// The wire form (as the mod sends it).
    #[must_use]
    pub fn to_value(&self) -> Value {
        let mut m = serde_json::Map::new();
        m.insert("k".into(), json!(self.k));
        for (key, x) in [("card", self.card), ("tgt", self.tgt), ("slot", self.slot)] {
            if let Some(x) = x {
                m.insert(key.into(), json!(x));
            }
        }
        Value::Object(m)
    }
}

impl KitInfo {
    /// `frame.kit` (snake case, as appendix A spells it; the kit's own
    /// `KitInfo` record's Pascal case is read too).
    #[must_use]
    pub fn of(v: &Value) -> Self {
        let int = |keys: &[&str]| field(v, keys).and_then(Value::as_i64);
        Self {
            game: opt_str(v, &["game", "Game"]),
            encoder_rev: opt_str(v, &["encoder_rev", "EncoderRev"]),
            obs_format: int(&["obs_format", "ObsFormat"]),
            tok_feats: int(&["tok_feats", "TokFeats"]),
            cand_feats: int(&["cand_feats", "CandFeats"]),
            header_ints: int(&["header_ints", "HeaderInts"]),
            vocab_n: int(&["vocab_n", "VocabN"]),
            vocab_sha: opt_str(v, &["vocab_sha", "VocabSha"]),
            route_summary: opt_bool(v, &["route_summary", "RouteSummary"]),
            privileged: opt_bool(v, &["privileged", "Privileged"]),
            drawtop: opt_str(v, &["drawtop", "Drawtop"]),
        }
    }
}

impl FrameReq {
    /// A `frame` object; `exclude` is the request's own (top-level) field.
    ///
    /// # Errors
    ///
    /// A required field is missing or malformed ([`WireError`]).
    pub fn of(frame: &Value, exclude: Option<&Value>) -> Result<Self, WireError> {
        if !frame.is_object() {
            return Err(WireError::Bad("frame", "not an object".into()));
        }
        let b64 = frame
            .get("b64")
            .and_then(Value::as_str)
            .ok_or(WireError::Missing("b64"))?
            .to_string();
        let crc32 = match frame.get("crc32").filter(|x| !x.is_null()) {
            None => None,
            Some(x) => Some(
                x.as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| WireError::Bad("crc32", x.to_string()))?,
            ),
        };
        let handles = frame
            .get("handles")
            .and_then(Value::as_array)
            .ok_or(WireError::Missing("handles"))?
            .iter()
            .map(Handle::of)
            .collect::<Result<Vec<_>, _>>()?;
        let labels = frame
            .get("labels")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .map(|x| x.as_str().map_or_else(|| x.to_string(), str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let combat = frame.get("combat").filter(|c| c.is_object()).map(|c| CombatTag {
            combat_uid: c.get("combat_uid").and_then(Value::as_i64),
            round: c.get("round").and_then(Value::as_i64),
            turn: c.get("turn").and_then(Value::as_i64),
        });
        let exclude = match exclude.filter(|x| !x.is_null()) {
            None => Vec::new(),
            Some(x) => x
                .as_array()
                .ok_or_else(|| WireError::Bad("exclude", "not an array".into()))?
                .iter()
                .map(|c| {
                    c.as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| WireError::Bad("exclude", c.to_string()))
                })
                .collect::<Result<Vec<_>, _>>()?,
        };
        Ok(Self {
            v: req_i64(frame, &["v"], "v")?,
            kit: frame.get("kit").filter(|k| k.is_object()).map(KitInfo::of),
            kind: req_i64(frame, &["kind"], "kind")?,
            obs_format: opt_i64(frame, &["obs_format"], "obs_format")?,
            n_tok: req_i64(frame, &["n_tok"], "n_tok")?,
            n_cand: req_i64(frame, &["n_cand"], "n_cand")?,
            b64,
            crc32,
            expect_route: frame.get("expect_route").and_then(Value::as_bool).unwrap_or(false),
            handles,
            labels,
            combat,
            exclude,
        })
    }
}

/// The request's frame lane, if it sent one: `None` for a request without
/// `frame` (the protocol before v6, answered as it always was).
#[must_use]
pub fn frame_of(state: &Value) -> Option<Result<FrameReq, WireError>> {
    let frame = state.get("frame").filter(|f| !f.is_null())?;
    Some(FrameReq::of(frame, state.get("exclude")))
}

/// The model manifest (`fool_<version>.manifest.json` beside the ONNX,
/// design §4.3.3): how the model reads its frames, derived from the
/// checkpoint by the export script.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    pub model: String,
    pub game: String,
    pub character: String,
    pub obs_format: i64,
    pub tok_feats: i64,
    pub cand_feats: i64,
    pub header_ints: i64,
    pub vocab_n: i64,
    pub vocab_sha: String,
    pub route_summary: bool,
    pub privileged: bool,
    /// `heads.survival`: the model has the v4 survival head.
    pub survival: bool,
    /// `heads.fh`: the per-candidate forecast head's width.
    pub fh: i64,
    /// The ONNX's input count.
    pub inputs: i64,
}

impl Manifest {
    /// A manifest's JSON.
    ///
    /// # Errors
    ///
    /// A required field is missing or has the wrong type: every field is
    /// required, none has a default (design P-6).
    pub fn of(v: &Value) -> Result<Self, String> {
        let s = |k: &str| {
            v.get(k)
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| format!("manifest.{k} is missing or not a string"))
        };
        let i = |k: &str| {
            v.get(k)
                .and_then(Value::as_i64)
                .ok_or_else(|| format!("manifest.{k} is missing or not an integer"))
        };
        let b = |k: &str| {
            v.get(k)
                .and_then(Value::as_bool)
                .ok_or_else(|| format!("manifest.{k} is missing or not a boolean"))
        };
        let heads = v.get("heads").ok_or("manifest.heads is missing")?;
        Ok(Self {
            model: s("model")?,
            game: s("game")?,
            character: s("character")?,
            obs_format: i("obs_format")?,
            tok_feats: i("tok_feats")?,
            cand_feats: i("cand_feats")?,
            header_ints: i("header_ints")?,
            vocab_n: i("vocab_n")?,
            vocab_sha: s("vocab_sha")?,
            route_summary: b("route_summary")?,
            privileged: b("privileged")?,
            survival: heads
                .get("survival")
                .and_then(Value::as_bool)
                .ok_or("manifest.heads.survival is missing")?,
            fh: heads
                .get("fh")
                .and_then(Value::as_i64)
                .ok_or("manifest.heads.fh is missing")?,
            inputs: i("inputs")?,
        })
    }

    /// The manifest files an ONNX at `onnx` may have beside it, in the
    /// order they are looked for: `<stem>.manifest.json` (the export
    /// script's name), then `<file>.json` (design §4.3.3's).
    #[must_use]
    pub fn candidates(onnx: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        if let (Some(dir), Some(stem)) = (onnx.parent(), onnx.file_stem()) {
            out.push(dir.join(format!("{}.manifest.json", stem.to_string_lossy())));
        }
        let mut s = onnx.as_os_str().to_owned();
        s.push(".json");
        out.push(PathBuf::from(s));
        out
    }

    /// The manifest beside the ONNX at `onnx`.
    ///
    /// # Errors
    ///
    /// No manifest file, or one that does not read ([`Self::of`]).
    pub fn beside(onnx: &Path) -> Result<(Self, PathBuf), String> {
        for p in Self::candidates(onnx) {
            if !p.is_file() {
                continue;
            }
            let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            let v: Value =
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", p.display()))?;
            return Self::of(&v).map(|m| (m, p.clone())).map_err(|e| format!("{}: {e}", p.display()));
        }
        Err(format!("no model manifest beside {}", onnx.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_without_a_frame_is_the_old_protocol() {
        assert!(frame_of(&json!({"type": "advice_request"})).is_none());
        assert!(frame_of(&json!({"frame": null})).is_none());
    }

    #[test]
    fn a_frame_object_reads_as_appendix_a_writes_it() {
        let req = json!({"exclude": [2], "frame": {
            "v": 1, "kind": 1, "obs_format": 27, "n_tok": 3, "n_cand": 2, "b64": "AAAA",
            "crc32": 4_000_000_000_u32, "expect_route": false,
            "kit": {"obs_format": 27, "vocab_n": 2559, "route_summary": true},
            "handles": [{"k": 2, "card": 17, "tgt": 3}, {"k": 1}],
            "labels": ["Strike -> Wurm", "End turn"],
            "combat": {"combat_uid": 12, "round": 3, "turn": 3}}});
        let f = frame_of(&req).unwrap().unwrap();
        assert_eq!(f.handles, vec![
            Handle { k: 2, card: Some(17), tgt: Some(3), slot: None },
            Handle { k: 1, ..Handle::default() },
        ]);
        assert_eq!(f.crc32, Some(4_000_000_000));
        assert_eq!(f.exclude, vec![2]);
        assert_eq!(f.kit.as_ref().unwrap().route_summary, Some(true));
        assert_eq!(f.kit.as_ref().unwrap().privileged, None);
        assert_eq!(f.combat.unwrap().combat_uid, Some(12));
        assert_eq!(f.handles[0].to_value(), json!({"k": 2, "card": 17, "tgt": 3}));
    }

    #[test]
    fn a_malformed_frame_says_which_field() {
        let e = FrameReq::of(&json!({"v": 1, "kind": 1, "n_tok": 1, "n_cand": 1, "handles": []}), None);
        assert_eq!(e, Err(WireError::Missing("b64")));
        let e = FrameReq::of(
            &json!({"v": 1, "kind": 1, "n_tok": 1, "n_cand": 1, "b64": "", "handles": [{"k": 2, "card": -4}]}),
            None,
        );
        assert!(matches!(e, Err(WireError::Bad("handles.card", _))));
    }

    #[test]
    fn the_widths_follow_the_format_as_the_encoder_fixes_them() {
        assert_eq!(feats_of_format(27), Some((22, 14)));
        assert_eq!(feats_of_format(28), Some((22, 14)));
        assert_eq!(feats_of_format(29), Some((30, 20)));
        assert_eq!(feats_of_format(26), None);
    }

    #[test]
    fn a_manifest_has_no_defaults() {
        let full = json!({"model": "m", "game": "v0.114.0", "character": "FOOL", "obs_format": 27,
            "tok_feats": 22, "cand_feats": 14, "header_ints": 34, "vocab_n": 2559, "vocab_sha": "ab",
            "route_summary": true, "privileged": false, "heads": {"value": "v", "survival": true, "fh": 5},
            "inputs": 7});
        let m = Manifest::of(&full).unwrap();
        assert!(m.route_summary && m.survival && m.fh == 5);
        let mut partial = full.clone();
        partial.as_object_mut().unwrap().remove("route_summary");
        assert!(Manifest::of(&partial).unwrap_err().contains("route_summary"));
    }
}
