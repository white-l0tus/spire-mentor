//! `META` blocks (engine, interface, observation and producer tables plus the
//! string dictionary) and the fingerprints derived from them.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::error::{Error, Result};
use crate::hash::{hash64, hex64, hex_bytes};
use crate::proto::{Kind, Origin, OriginKind};

pub const META_SCHEMA: &str = "sts2trace.meta/1";

/// Fields this version does not know, kept across a rewrite.
type Extra = BTreeMap<String, Value>;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EngineEntry {
    pub id: u32,
    /// `rust`, `csharp`, ...
    #[serde(rename = "impl", default, skip_serializing_if = "Option::is_none")]
    pub implementation: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_commit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_source_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub game_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocab_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tables_sha256: Option<String>,
    /// Target triple of the engine build.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub headless_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sts2_sha256: Option<String>,
    /// Not part of `replay_fp`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binary_sha256: Option<String>,
    /// Where the binary is archived. Not part of `replay_fp`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_ref: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// Decision interface: everything that decides which decisions come up and how
/// the candidates are listed. Record every option explicitly: a missing option
/// and its default value give different fingerprints.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct IfaceEntry {
    pub id: u32,
    pub engine: u32,
    /// `ad_host/2`, `cs_headless/1`, `live_dfb/6`, `sm_runaction/1`.
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ascension: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub game_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_cut: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stall_turns: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_gold: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_relics: Option<bool>,
    /// `true`, or the maximum number of forced steps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_single: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bonus_hp: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_profile: Option<String>,
    /// [`compute_replay_fp`] of this entry and its engine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay_fp: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// Options that change only what is observed.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ObsEntry {
    pub id: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub obs_format: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route_summary: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub privileged: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub future_content: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oracle: Option<Value>,
    /// [`compute_obs_fp`] of this entry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub obs_fp: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// Benchmark identity of a producer.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelCard {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub param_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_param_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search_budget: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_url: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// A producer (policy + arm). `policy`, `contract_fp`, `arm_args`, `hooks`,
/// `limits` and `code` are carried in `extra`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProducerEntry {
    pub id: u32,
    pub arm: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_card: Option<ModelCard>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SeedPolicy {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pools: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evalpool_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guard: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_set_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_list_sha256: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

fn meta_schema() -> String {
    META_SCHEMA.to_owned()
}

/// Content of one `META` block, or the merge of all blocks of a segment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MetaBlock {
    #[serde(default = "meta_schema")]
    pub schema: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engines: Option<Vec<EngineEntry>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ifaces: Option<Vec<IfaceEntry>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub obs: Option<Vec<ObsEntry>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub producers: Option<Vec<ProducerEntry>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_policy: Option<SeedPolicy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub purpose: Option<String>,
    /// Segment dictionary, ids from 1 (0 = none). Left out when empty.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub strings: BTreeMap<u32, String>,
    /// For example `ext_registry` and `lineage`.
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for MetaBlock {
    fn default() -> Self {
        Self {
            schema: meta_schema(),
            engines: None,
            ifaces: None,
            obs: None,
            producers: None,
            seed_policy: None,
            purpose: None,
            strings: BTreeMap::new(),
            extra: BTreeMap::new(),
        }
    }
}

impl MetaBlock {
    /// Canonical JSON bytes of the record.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        Ok(canonical_json(&to_value(self)?).into_bytes())
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let meta: Self =
            serde_json::from_slice(bytes).map_err(|e| Error::invalid(format!("META: {e}")))?;
        if meta.schema != META_SCHEMA {
            return Err(Error::invalid(format!(
                "unknown META schema {:?}",
                meta.schema
            )));
        }
        Ok(meta)
    }

    /// Applies a later block: the string dictionary is a union (an id never
    /// changes its meaning), every other field present in `later` replaces.
    pub fn merge(&mut self, later: &Self) -> Result<()> {
        for (&id, s) in &later.strings {
            if id == 0 {
                return Err(Error::invalid("string id 0 is reserved"));
            }
            if self.strings.get(&id).is_some_and(|old| old != s) {
                return Err(Error::invalid(format!("string id {id} redefined")));
            }
        }
        self.strings
            .extend(later.strings.iter().map(|(&k, v)| (k, v.clone())));
        macro_rules! replace {
            ($($field:ident),*) => {
                $(if later.$field.is_some() {
                    self.$field.clone_from(&later.$field);
                })*
            };
        }
        replace!(engines, ifaces, obs, producers, seed_policy, purpose);
        self.extra
            .extend(later.extra.iter().map(|(k, v)| (k.clone(), v.clone())));
        Ok(())
    }

    pub fn engine(&self, id: u32) -> Option<&EngineEntry> {
        self.engines.iter().flatten().find(|e| e.id == id)
    }

    pub fn iface(&self, id: u32) -> Option<&IfaceEntry> {
        self.ifaces.iter().flatten().find(|e| e.id == id)
    }

    pub fn obs_entry(&self, id: u32) -> Option<&ObsEntry> {
        self.obs.iter().flatten().find(|e| e.id == id)
    }

    pub fn producer(&self, id: u32) -> Option<&ProducerEntry> {
        self.producers.iter().flatten().find(|e| e.id == id)
    }
}

fn to_value(v: &impl Serialize) -> Result<Value> {
    serde_json::to_value(v).map_err(|e| Error::invalid(format!("JSON: {e}")))
}

/// The text of Python's
/// `json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))`.
pub fn canonical_json(value: &Value) -> String {
    let mut out = String::new();
    write_canonical(value, &mut out);
    out
}

fn write_canonical(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => match n.as_f64() {
            Some(f) if n.is_f64() => out.push_str(&python_float(f)),
            _ => out.push_str(&n.to_string()),
        },
        // serde_json escapes the same characters as Python without ensure_ascii.
        Value::String(s) => out.push_str(&Value::from(s.as_str()).to_string()),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => write_object(map, out),
    }
}

fn write_object(map: &Map<String, Value>, out: &mut String) {
    // Sort here: serde_json's map keeps insertion order if any crate in the
    // build enables `preserve_order`.
    let mut keys: Vec<&String> = map.keys().collect();
    keys.sort_unstable();
    out.push('{');
    for (i, key) in keys.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_canonical(&Value::from(key.as_str()), out);
        out.push(':');
        write_canonical(&map[key.as_str()], out);
    }
    out.push('}');
}

/// Python's `repr(float)`: shortest round-trip digits, exponent form below
/// 1e-4 and from 1e16.
fn python_float(f: f64) -> String {
    let sci = format!("{f:e}");
    let Some((mantissa, exp)) = sci.split_once('e') else {
        return sci;
    };
    let exp: i32 = exp.parse().unwrap_or(0);
    let (sign, mantissa) = match mantissa.strip_prefix('-') {
        Some(m) => ("-", m),
        None => ("", mantissa),
    };
    let digits: String = mantissa.chars().filter(|&c| c != '.').collect();
    if !(-4..16).contains(&exp) {
        let exp_sign = if exp < 0 { '-' } else { '+' };
        return format!("{sign}{mantissa}e{exp_sign}{:02}", exp.abs());
    }
    if exp < 0 {
        return format!("{sign}0.{}{digits}", "0".repeat((-exp - 1) as usize));
    }
    let int_len = exp as usize + 1;
    if digits.len() <= int_len {
        format!("{sign}{digits}{}.0", "0".repeat(int_len - digits.len()))
    } else {
        format!("{sign}{}.{}", &digits[..int_len], &digits[int_len..])
    }
}

/// blake2b-8 of the canonical JSON, as 16 hex characters
/// (`sts2eval.sink.fingerprint`).
pub fn fingerprint(value: &Value) -> String {
    hex64(hash64(canonical_json(value).as_bytes()))
}

const REPLAY_ENGINE_KEYS: [&str; 8] = [
    "engine_commit",
    "adapter_source_sha256",
    "vocab_sha256",
    "tables_sha256",
    "game_version",
    "target",
    "headless_sha256",
    "sts2_sha256",
];
const REPLAY_IFACE_KEYS: [&str; 11] = [
    "kind",
    "character",
    "ascension",
    "game_mode",
    "loop_cut",
    "stall_turns",
    "auto_gold",
    "auto_relics",
    "auto_single",
    "bonus_hp",
    "host_profile",
];
const OBS_KEYS: [&str; 5] = [
    "obs_format",
    "route_summary",
    "privileged",
    "future_content",
    "oracle",
];

fn pick(into: &mut Map<String, Value>, from: &Value, keys: &[&str]) {
    for &key in keys {
        into.insert(
            key.to_owned(),
            from.get(key).cloned().unwrap_or(Value::Null),
        );
    }
}

/// Fingerprint of what an index tape is bound to: the engine identity and the
/// interface options, one flat object with every key present (null if unset).
pub fn compute_replay_fp(engine: &EngineEntry, iface: &IfaceEntry) -> Result<String> {
    let mut map = Map::new();
    pick(&mut map, &to_value(engine)?, &REPLAY_ENGINE_KEYS);
    pick(&mut map, &to_value(iface)?, &REPLAY_IFACE_KEYS);
    Ok(fingerprint(&Value::Object(map)))
}

/// Fingerprint of the observation-only options.
pub fn compute_obs_fp(obs: &ObsEntry) -> Result<String> {
    let mut map = Map::new();
    pick(&mut map, &to_value(obs)?, &OBS_KEYS);
    Ok(fingerprint(&Value::Object(map)))
}

/// The fields that identify one run for duplicate detection.
#[derive(Clone, Copy, Debug)]
pub struct KeyParts<'a> {
    pub arm: &'a str,
    pub origin: &'a Origin,
    pub seed: &'a str,
    pub ascension: u32,
    pub character: &'a str,
    pub parent: Option<&'a str>,
    /// Parsed `RunCore::tag`.
    pub tag: Option<&'a Value>,
    pub kind: Kind,
}

/// `RunCore::key_hash`: blake2b-8 of the canonical JSON of the key.
pub fn compute_key_hash(key: &KeyParts<'_>) -> u64 {
    let origin = key.origin;
    let mut o = json!({"kind": origin.kind, "seed": key.seed});
    if origin.kind != OriginKind::Seed as i32 {
        o["blob"] = if origin.blob.is_empty() {
            Value::Null
        } else {
            hex_bytes(&origin.blob).into()
        };
        o["prefix_len"] = origin.prefix_len.into();
        o["prefix_hash"] = origin.prefix_hash.into();
    }
    let v = json!({
        "arm": key.arm,
        "origin": o,
        "asc": key.ascension,
        "character": key.character,
        "parent": key.parent,
        "tag": key.tag,
        "kind": key.kind as i32,
    });
    hash64(canonical_json(&v).as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_json_matches_python() {
        // Expected text produced by the Python call named on `canonical_json`.
        let v: Value = serde_json::from_str(PY_INPUT).unwrap();
        assert_eq!(canonical_json(&v), PY_DUMPS);
        for (f, text) in PY_FLOATS {
            assert_eq!(python_float(f), text);
        }
    }

    const PY_INPUT: &str = r#"{"b": [1, -2, true, null], "a": {"10": "ꭙ 풀 \" \\ \n \t \u0001 \u007f  ", "2": 2.5}, "Z": 18446744073709551615}"#;
    const PY_DUMPS: &str = "{\"Z\":18446744073709551615,\"a\":{\"10\":\"ꭙ 풀 \\\" \\\\ \\n \\t \\u0001 \u{7f} \u{2028}\",\"2\":2.5},\"b\":[1,-2,true,null]}";
    #[allow(clippy::excessive_precision)]
    const PY_FLOATS: [(f64, &str); 11] = [
        (0.0, "0.0"),
        (-0.0, "-0.0"),
        (1.0, "1.0"),
        (2.5, "2.5"),
        (-123.456, "-123.456"),
        (0.0001, "0.0001"),
        (1e-5, "1e-05"),
        (1.5e-7, "1.5e-07"),
        (1e15, "1000000000000000.0"),
        (1e16, "1e+16"),
        (1.7976931348623157e308, "1.7976931348623157e+308"),
    ];

    #[test]
    fn merge_unions_strings_and_replaces_tables() {
        let mut a = MetaBlock {
            purpose: Some("eval".into()),
            strings: [(1, "FOOL".to_owned())].into(),
            ..MetaBlock::default()
        };
        let b = MetaBlock {
            strings: [(2, "ENCOUNTER.X".to_owned())].into(),
            ..MetaBlock::default()
        };
        a.merge(&b).unwrap();
        assert_eq!(a.purpose.as_deref(), Some("eval"));
        assert_eq!(a.strings.len(), 2);
        let clash = MetaBlock {
            strings: [(1, "OTHER".to_owned())].into(),
            ..MetaBlock::default()
        };
        assert!(a.merge(&clash).is_err());
        assert_eq!(a.strings[&1], "FOOL");
    }
}
