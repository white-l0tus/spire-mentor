//! Cross-language vectors in `tests/vectors/`: fixed segments and the JSON a
//! conforming reader must get from them.
//!
//! Regenerate with `S2T_REGEN_VECTORS=1` after a deliberate format change.

mod common;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use common::{manual, rewrite, TempDir};
use prost::Message as _;
use serde_json::{json, Map, Value};
use sts2_trace::{
    compute_key_hash, compute_obs_fp, compute_replay_fp, flags, hex64, ns, ActionTape, BlockKind,
    Cause, Codec, Control, ControlEvent, EncOutcome, EncRoom, EngineEntry, ExtRecord, IfaceEntry,
    KeyParts, Kind, MapRoom, MetaBlock, ModelCard, ObsEntry, Origin, OriginKind, ProducerEntry,
    RunCore, RunRecord, RunResult, Sections, SeedClass, SeedPolicy, SegmentHeader, SegmentReader,
    SegmentWriter, SideRecord,
};

const CASES: [&str; 3] = ["full_run", "ctl_ext", "torn_tail"];
const CREATED_MS: u64 = 1_796_688_000_000;
const SEALED_MS: u64 = 1_796_688_012_500;
const ARM: &str = "ad32_r2";

fn vector_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors")
}

fn header(seq: u32) -> SegmentHeader {
    SegmentHeader {
        dataset_fp: sts2_trace::hash64(b"sts2trace.vectors"),
        writer_id: 0,
        seq,
        created_ms: CREATED_MS,
    }
}

/// splitmix64, so the data is the same on every host.
struct Rng(u64);

impl Rng {
    fn next(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % u64::from(n)) as u32
    }

    /// Candidate indices, mostly small, some above one LEB128 byte.
    fn actions(&mut self, n: usize) -> Vec<u32> {
        (0..n)
            .map(|i| match i % 211 {
                100 => 128 + self.next(70),
                _ => self.next(6).saturating_sub(1) + u32::from(self.next(16) == 0) * 9,
            })
            .collect()
    }
}

fn tables() -> MetaBlock {
    let engine = EngineEntry {
        id: 0,
        implementation: Some("rust".into()),
        engine_commit: Some("0123456789abcdef0123456789abcdef01234567".into()),
        adapter_source_sha256: Some("ab".repeat(32)),
        game_version: Some("v0.114.0".into()),
        vocab_sha256: Some("cd".repeat(32)),
        tables_sha256: Some("ef".repeat(32)),
        target: Some("x86_64-unknown-linux-gnu".into()),
        engine_ref: Some("gdrive-sts2:engines/vector".into()),
        ..EngineEntry::default()
    };
    let mut iface = IfaceEntry {
        id: 0,
        engine: 0,
        kind: "ad_host/2".into(),
        character: Some("FOOL".into()),
        ascension: Some(10),
        game_mode: Some("standard".into()),
        loop_cut: Some(true),
        stall_turns: Some(20),
        auto_gold: Some(true),
        auto_relics: Some(true),
        bonus_hp: Some(0),
        ..IfaceEntry::default()
    };
    iface.replay_fp = Some(compute_replay_fp(&engine, &iface).unwrap());
    let mut obs = ObsEntry {
        id: 0,
        obs_format: Some(27),
        route_summary: Some(true),
        privileged: Some(false),
        ..ObsEntry::default()
    };
    obs.obs_fp = Some(compute_obs_fp(&obs).unwrap());
    let producer = ProducerEntry {
        id: 0,
        arm: ARM.into(),
        model_card: Some(ModelCard {
            model_id: Some("fool-v4800-ad32".into()),
            display_name: Some("풀 v4800 + AD 32".into()),
            project: Some("sts2-research".into()),
            param_count: Some(19_500_000),
            search_budget: Some(json!({"sims": 32})),
            ..ModelCard::default()
        }),
        extra: [
            ("arm_args".to_owned(), json!(["--mode", "greedy", "--ad"])),
            (
                "limits".to_owned(),
                json!({"run_steps": 20000, "time_s": 2.5}),
            ),
        ]
        .into(),
    };
    MetaBlock {
        engines: Some(vec![engine]),
        ifaces: Some(vec![iface]),
        obs: Some(vec![obs]),
        producers: Some(vec![producer]),
        seed_policy: Some(SeedPolicy {
            class: Some("eval".into()),
            pools: Some(vec!["W1".into()]),
            seed_set_id: Some("W1".into()),
            ..SeedPolicy::default()
        }),
        purpose: Some("eval".into()),
        ..MetaBlock::default()
    }
}

fn finish_key(core: &mut RunCore, character: &str, parent: Option<&str>) {
    let origin = core.origin.clone().unwrap_or_default();
    let tag: Option<Value> =
        (!core.tag.is_empty()).then(|| serde_json::from_slice(&core.tag).unwrap());
    core.key_hash = compute_key_hash(&KeyParts {
        arm: ARM,
        origin: &origin,
        seed: &core.seed,
        ascension: core.ascension,
        character,
        parent,
        tag: tag.as_ref(),
        kind: Kind::try_from(core.kind).unwrap(),
    });
}

/// A whole run as finalization would record it: `encounters` fights and
/// `maps` map decisions over `steps` decisions.
fn whole_run(w: &mut SegmentWriter, seed: &str, steps: usize, encounters: usize) -> RunRecord {
    const FIGHTS: [(&str, EncRoom); 10] = [
        ("ENCOUNTER.TOADPOLES_WEAK", EncRoom::Monster),
        ("ENCOUNTER.SEAPUNK_WEAK", EncRoom::Monster),
        ("ENCOUNTER.SLUDGE_SPINNER_WEAK", EncRoom::Monster),
        ("ENCOUNTER.FOSSIL_STALKER_NORMAL", EncRoom::Monster),
        ("ENCOUNTER.TERROR_EEL_ELITE", EncRoom::Elite),
        ("ENCOUNTER.WATERFALL_GIANT_BOSS", EncRoom::Boss),
        ("ENCOUNTER.GREMLIN_MERC_NORMAL", EncRoom::Monster),
        ("ENCOUNTER.AEONGLASS_BOSS", EncRoom::Boss),
        ("ENCOUNTER.QUEEN_BOSS", EncRoom::Boss),
        ("ENCOUNTER.TEST_SUBJECT_BOSS", EncRoom::Boss),
    ];
    let mut rng = Rng(sts2_trace::hash64(seed.as_bytes()));
    let win = encounters >= 20;
    let maps = encounters * 2 + 3;
    let character = w.intern("FOOL").unwrap();
    let mut core = RunCore {
        kind: Kind::Run as i32,
        seed: seed.into(),
        ascension: 10,
        character,
        seed_class: SeedClass::Eval.into(),
        result: if win { RunResult::Win } else { RunResult::Loss } as i32,
        cause: if win {
            Cause::Victory
        } else {
            Cause::DeathCombat
        } as i32,
        act: Some(if win { 2 } else { 0 }),
        floor: Some(if win { 49 } else { maps as u32 }),
        floor_in_act: Some(if win { 17 } else { maps as u32 }),
        boss_ord: Some(0),
        steps: steps as u32,
        hp_start: Some(60),
        max_hp_start: Some(70),
        hp_end: Some(if win { 18 } else { 0 }),
        max_hp_end: Some(82),
        gold_end: Some(137),
        deck_end: Some(31),
        relics_end: Some(14),
        potions_end: Some(u32::from(!win)),
        potion_slots: Some(3),
        death_enc: Some(if win { 0 } else { encounters as i32 }),
        flags: flags::EVAL_SEED,
        loop_cuts: Some(0),
        chk_final: Some(sts2_trace::hash64(seed.as_bytes())),
        chk_kind: 1,
        worker: Some(3),
        t_start_ms: Some(CREATED_MS - 61_000),
        secs: Some(12.5),
        policy_version: Some(4800),
        ..RunCore::default()
    };
    let mut hp = 60i32;
    let mut step0 = Vec::new();
    for i in 0..encounters {
        let (name, room) = FIGHTS[if i + 1 == encounters && win { 9 } else { i % 9 }];
        let id = w.intern(name).unwrap();
        let last = i + 1 == encounters;
        let hp1 = if last && !win {
            0
        } else {
            (hp - rng.next(14) as i32 + 3).max(1)
        };
        step0.push((i * steps / encounters) as u32 + 2);
        core.enc_steps.push(6 + rng.next(30));
        core.enc_turns.push(1 + rng.next(9));
        core.enc_floor.push(2 + 2 * i as u32);
        core.enc_act.push(i as u32 * 3 / encounters.max(3) as u32);
        core.enc_room.push(room.into());
        core.enc_id.push(id);
        core.enc_outcome.push(
            if last && !win {
                EncOutcome::Death
            } else {
                EncOutcome::Win
            }
            .into(),
        );
        core.enc_hp0.push(hp);
        core.enc_hp1.push(hp1);
        core.enc_max_hp.push(70 + i as i32 / 2);
        core.enc_pots0.push(rng.next(4));
        core.enc_pots_used.push(u32::from(rng.next(5) == 0));
        core.enc_deck.push(11 + i as u32);
        core.enc_relics.push(1 + i as u32 / 2);
        core.enc_upgrades.push(i as u32 / 3);
        hp = (hp1 + rng.next(10) as i32).min(70);
    }
    core.set_enc_step0_abs(&step0);
    let map_steps: Vec<u32> = (0..maps).map(|j| (j * steps / maps) as u32).collect();
    core.set_map_step_abs(&map_steps);
    core.set_map_floor_abs(&(1..=maps as u32).collect::<Vec<_>>());
    core.map_room = (0..maps).map(|_| 1 + rng.next(8)).collect();
    core.map_hp = (0..maps).map(|_| 20 + rng.next(50) as i32).collect();
    core.set_map_fork_ok(&(0..maps).map(|j| j % 5 != 3).collect::<Vec<_>>());
    core.chk_map = (0..maps).map(|_| rng.next(256) as u8).collect();
    assert_eq!(
        core.map_room
            .first()
            .map(|&r| MapRoom::from_code(r).is_some()),
        Some(true)
    );
    finish_key(&mut core, "FOOL", None);
    RunRecord::new(core, ActionTape::from_actions(rng.actions(steps)), vec![]).unwrap()
}

/// A plain evaluation segment: a won and a lost full run, no extensions.
fn full_run(path: &Path) {
    let mut w = SegmentWriter::create(path, header(0), manual()).unwrap();
    // Tables first, strings as they come: the second META block holds them.
    w.write_meta(&tables()).unwrap();
    let won = whole_run(&mut w, "JL5YZ9VYSL", 644, 22);
    let lost = whole_run(&mut w, "VECTORLOSS", 231, 7);
    w.push(won).unwrap();
    w.push(lost).unwrap();
    w.seal(SEALED_MS).unwrap();
}

fn ext(w: &mut SegmentWriter, name: &str, value: &Value) -> ExtRecord {
    ExtRecord {
        ns: w.intern(name).unwrap(),
        codec: Codec::JSON,
        bytes: sts2_trace::canonical_json(value).into_bytes(),
    }
}

/// Hard-case restart: `Prefix` origin, `RESEED_OOC` at the fork.
fn hard_case_run(w: &mut SegmentWriter) -> RunRecord {
    let mut rng = Rng(11);
    let tape = ActionTape {
        actions: rng.actions(90),
        controls: vec![ControlEvent::new(
            40,
            &Control::ReseedOoc { seed: 0xC5EE_D001 },
        )],
    };
    let prefix_hash = ActionTape::from_actions(tape.actions[..40].to_vec())
        .tape_hash(&w.meta().strings)
        .unwrap();
    let mut core = RunCore {
        kind: Kind::Run as i32,
        seed: "HARDCASE01".into(),
        ascension: 10,
        character: w.intern("FOOL").unwrap(),
        origin: Some(Origin {
            kind: OriginKind::Prefix as i32,
            prefix_len: 40,
            prefix_hash,
            own_from: 40,
            ..Origin::default()
        }),
        parent_key: 0x1122_3344_5566_7788,
        seed_class: SeedClass::Train.into(),
        result: RunResult::Truncated as i32,
        cause: Cause::StepCap as i32,
        steps: 90,
        flags: flags::HARD_CASE,
        ..RunCore::default()
    };
    let parent = hex64(core.parent_key);
    finish_key(&mut core, "FOOL", Some(&parent));
    let restart = ext(
        w,
        ns::HC_RESTART,
        &json!({"bank": "bank.jsonl", "reseed": 3_320_762_369u32}),
    );
    RunRecord::new(core, tape, vec![restart]).unwrap()
}

/// Practice combat from a spec blob, with every other control operation.
fn combat_run(w: &mut SegmentWriter, spec: sts2_trace::BlobHash) -> RunRecord {
    let potions = vec![
        w.intern("POTION.FIRE_POTION").unwrap(),
        w.intern("POTION.BLOCK_POTION").unwrap(),
    ];
    let tape = ActionTape {
        actions: vec![0, 3, 1, 1, 0, 130, 2],
        controls: vec![
            ControlEvent::new(
                0,
                &Control::Reseed {
                    seed: 7,
                    keep_top: true,
                    rewards: false,
                },
            ),
            ControlEvent::new(5, &Control::Branch { salt: u32::MAX }),
            ControlEvent::new(5, &Control::Resolve { hp: 40, potions }),
        ],
    };
    let ooc = json!({"card_offers": [{"offered": ["CARD.STRIKE", "CARD.DEFEND"], "picked": null}],
                     "rests": [], "note": "풀: \"휴식\"\n"});
    let deck =
        json!({"cards": [["CARD.STRIKE", 0], ["CARD.DEFEND", 1]], "relics": ["RELIC.ANCHOR"]});
    let hook = json!({"winrate": 0.5, "n": 4});
    // Pushed out of order: the writer sorts by namespace.
    let extensions = vec![
        ext(w, ns::OOC_CHOICES, &ooc),
        ext(w, "hook.card_stats/1", &hook),
        ext(w, ns::DECK_FINAL, &deck),
        ExtRecord {
            ns: w.intern("x.vector.raw/1").unwrap(),
            codec: Codec::RAW,
            bytes: (0..=255).collect(),
        },
    ];
    let mut core = RunCore {
        kind: Kind::Combat as i32,
        seed: "COMBAT".into(),
        ascension: 10,
        character: w.intern("FOOL").unwrap(),
        tag: br#"{"label":"boss2","rep":1}"#.to_vec(),
        origin: Some(Origin {
            kind: OriginKind::CombatSpec as i32,
            blob: spec.to_vec(),
            ..Origin::default()
        }),
        seed_class: SeedClass::Label.into(),
        result: RunResult::Win as i32,
        cause: Cause::Victory as i32,
        steps: 7,
        enc_id: vec![w.intern("ENCOUNTER.AEONGLASS_BOSS").unwrap()],
        enc_room: vec![EncRoom::Boss.into()],
        enc_hp0: vec![60],
        enc_hp1: vec![40],
        ..RunCore::default()
    };
    finish_key(&mut core, "FOOL", None);
    core.tape_hash = Some(tape.tape_hash(&w.meta().strings).unwrap());
    RunRecord::new(core, tape, extensions).unwrap()
}

/// A summary imported from an old record: no tape, unknown values absent.
fn imported_run(w: &mut SegmentWriter) -> RunRecord {
    let mut core = RunCore {
        kind: Kind::Run as i32,
        seed: "W1_OLD".into(),
        ascension: 10,
        character: w.intern("FOOL").unwrap(),
        seed_class: SeedClass::Eval.into(),
        result: RunResult::Loss as i32,
        cause: Cause::DeathOther as i32,
        floor: Some(0),
        steps: 508,
        // present but zero: distinct from unknown
        hp_end: Some(0),
        gold_end: Some(0),
        death_enc: Some(-1),
        flags: flags::NO_TAPE | flags::EVAL_SEED,
        tape_hash: Some(0x0807_0605_0403_0201),
        ..RunCore::default()
    };
    finish_key(&mut core, "FOOL", None);
    RunRecord {
        core,
        ..RunRecord::default()
    }
}

fn dread_run(w: &mut SegmentWriter) -> RunRecord {
    let mut core = RunCore {
        kind: Kind::Run as i32,
        seed: "DREAD00001".into(),
        ascension: 10,
        character: w.intern("FOOL").unwrap(),
        seed_class: SeedClass::Scout.into(),
        result: RunResult::Stuck as i32,
        cause: Cause::EngineStuck as i32,
        steps: 3,
        game_mode: 1,
        dominion: vec![w.intern("POWER.VECTOR_DOMINION").unwrap(), 0, 0],
        err: "engine stuck: 결정 없음".into(),
        ..RunCore::default()
    };
    finish_key(&mut core, "FOOL", None);
    RunRecord::new(core, ActionTape::from_actions(vec![1, 0, 1]), vec![]).unwrap()
}

/// Control events, extensions, blobs, a late dictionary and a sidecar.
fn ctl_ext(path: &Path) {
    let mut w = SegmentWriter::create(path, header(1), manual()).unwrap();
    w.write_meta(&tables()).unwrap();
    let spec = w
        .add_blob(br#"{"character":"FOOL","encounter":"ENCOUNTER.AEONGLASS_BOSS","seed":"COMBAT"}"#)
        .unwrap();
    let runs = [
        hard_case_run(&mut w),
        combat_run(&mut w, spec),
        imported_run(&mut w),
    ];
    for run in runs {
        w.push(run).unwrap();
    }
    w.flush().unwrap();
    let last = dread_run(&mut w);
    let key_hash = last.core.key_hash;
    w.push(last).unwrap();
    w.flush().unwrap();
    let chk = w.intern(ns::CHK_PUB).unwrap();
    for step in 0..3u32 {
        w.push_side(&SideRecord {
            key_hash,
            step,
            ns: chk,
            codec: Codec::RAW,
            bytes: sts2_trace::hash64(&step.to_le_bytes())
                .to_le_bytes()
                .to_vec(),
        })
        .unwrap();
    }
    w.seal(SEALED_MS).unwrap();
}

/// `ctl_ext` as a crash would leave it: cut inside the second `RUNS` block.
fn torn_tail(path: &Path) {
    ctl_ext(path);
    let cut = {
        let reader = SegmentReader::open(path).unwrap();
        let block = reader.blocks()[reader.run_blocks().nth(1).unwrap()];
        (block.offset + block.len / 2) as usize
    };
    let bytes = std::fs::read(path).unwrap();
    std::fs::write(path, &bytes[..cut]).unwrap();
}

fn build(case: &str, path: &Path) {
    match case {
        "full_run" => full_run(path),
        "ctl_ext" => ctl_ext(path),
        "torn_tail" => torn_tail(path),
        _ => unreachable!(),
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// The fields present on the wire: proto3 defaults and absent optionals are
/// left out, 64-bit hashes are hex of their little-endian bytes.
fn core_json(c: &RunCore) -> Value {
    let mut m = Map::new();
    macro_rules! plain {
        ($($f:ident),*) => {$(
            let v = json!(c.$f);
            if v != json!(0) && v != json!("") && v != json!([]) && !v.is_null() {
                m.insert(stringify!($f).into(), v);
            }
        )*};
    }
    macro_rules! optional {
        ($($f:ident),*) => {$(
            if let Some(v) = c.$f {
                m.insert(stringify!($f).into(), json!(v));
            }
        )*};
    }
    plain!(
        producer,
        iface,
        obs,
        kind,
        seed,
        ascension,
        character,
        seed_class,
        result,
        cause,
        steps,
        game_mode,
        dominion,
        flags,
        err,
        enc_step0,
        enc_steps,
        enc_turns,
        enc_floor,
        enc_act,
        enc_room,
        enc_id,
        enc_outcome,
        enc_hp0,
        enc_hp1,
        enc_max_hp,
        enc_pots0,
        enc_pots_used,
        enc_deck,
        enc_relics,
        enc_upgrades,
        map_step,
        map_floor,
        map_room,
        map_hp,
        chk_kind
    );
    optional!(
        act,
        floor,
        floor_in_act,
        boss_ord,
        hp_start,
        max_hp_start,
        hp_end,
        max_hp_end,
        gold_end,
        deck_end,
        relics_end,
        potions_end,
        potion_slots,
        death_enc,
        loop_cuts,
        worker,
        t_start_ms,
        secs,
        policy_version
    );
    for (name, v) in [("key_hash", c.key_hash), ("parent_key", c.parent_key)] {
        if v != 0 {
            m.insert(name.into(), hex64(v).into());
        }
    }
    for (name, v) in [("tape_hash", c.tape_hash), ("chk_final", c.chk_final)] {
        if let Some(v) = v {
            m.insert(name.into(), hex64(v).into());
        }
    }
    for (name, v) in [
        ("tag", &c.tag),
        ("map_fork_ok", &c.map_fork_ok),
        ("chk_map", &c.chk_map),
    ] {
        if !v.is_empty() {
            m.insert(name.into(), hex(v).into());
        }
    }
    let o = c.origin.clone().unwrap_or_default();
    let mut origin = Map::new();
    origin.insert("kind".into(), o.kind.into());
    if !o.blob.is_empty() {
        origin.insert("blob".into(), hex(&o.blob).into());
    }
    for (name, v) in [
        ("parent_dataset", o.parent_dataset),
        ("parent_key", o.parent_key),
        ("prefix_hash", o.prefix_hash),
    ] {
        if v != 0 {
            origin.insert(name.into(), hex64(v).into());
        }
    }
    for (name, v) in [("prefix_len", o.prefix_len), ("own_from", o.own_from)] {
        if v != 0 {
            origin.insert(name.into(), v.into());
        }
    }
    m.insert("origin".into(), Value::Object(origin));
    Value::Object(m)
}

fn run_json(r: &RunRecord, reader: &SegmentReader) -> Value {
    let controls: Vec<Value> = r
        .tape
        .controls
        .iter()
        .map(|c| json!({"pos": c.pos, "op": c.op, "arg": c.arg, "blob": hex(&c.blob)}))
        .collect();
    let ext: Vec<Value> = r
        .ext
        .iter()
        .map(|e| {
            json!({"ns_id": e.ns, "ns": reader.string(e.ns), "codec": e.codec.0, "bytes": hex(&e.bytes)})
        })
        .collect();
    let core = &r.core;
    let character = reader.string(core.character).unwrap();
    let parent = (core.parent_key != 0).then(|| hex64(core.parent_key));
    json!({
        "core": core_json(core),
        "core_record": hex(&core.encode_to_vec()),
        "actions": r.tape.actions,
        "controls": controls,
        "ext": ext,
        // inputs of compute_key_hash besides `core.origin`
        "key": {"arm": ARM, "seed": core.seed, "asc": core.ascension, "character": character,
                "parent": parent, "kind": core.kind,
                "tag": (!core.tag.is_empty()).then(|| serde_json::from_slice::<Value>(&core.tag).unwrap())},
    })
}

/// Reads the frames straight from the documented offsets, independently of the
/// library's block decoder.
fn raw_frames(bytes: &[u8], offset: u64) -> Value {
    let head = &bytes[offset as usize + 8..offset as usize + 60];
    let u32_at = |i: usize| u32::from_le_bytes(head[i..i + 4].try_into().unwrap()) as usize;
    let mut at = offset as usize + 60;
    let mut frames = Map::new();
    for (i, name) in ["core", "acts", "ext"].into_iter().enumerate() {
        let (compressed, raw) = (u32_at(20 + 8 * i), u32_at(24 + 8 * i));
        if compressed == 0 {
            continue;
        }
        let data = zstd::bulk::decompress(&bytes[at..at + compressed], raw).unwrap();
        assert_eq!(data.len(), raw);
        frames.insert(name.into(), hex(&data).into());
        at += compressed;
    }
    Value::Object(frames)
}

fn describe(case: &str, path: &Path) -> Value {
    let bytes = std::fs::read(path).unwrap();
    let reader = SegmentReader::open_tolerant(path).unwrap();
    let blocks: Vec<Value> = reader
        .blocks()
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let mut v = json!({
                "offset": b.offset, "len": b.len, "kind": format!("{:?}", b.kind).to_uppercase(),
                "n_records": b.n_records, "first_ordinal": b.first_ordinal,
                "frames": raw_frames(&bytes, b.offset),
            });
            match b.kind {
                BlockKind::Meta => {
                    let meta = reader.meta_block(i).unwrap();
                    v["meta"] = serde_json::from_slice(&meta.to_bytes().unwrap()).unwrap();
                }
                BlockKind::Runs => {
                    v["runs"] = reader
                        .run_block(i, Sections::ALL)
                        .unwrap()
                        .iter()
                        .map(|r| run_json(r, &reader))
                        .collect();
                }
                BlockKind::Blob => {
                    v["blobs"] = reader
                        .blob_block(i)
                        .unwrap()
                        .iter()
                        .map(|(h, c)| json!({"hash": hex(h), "content": hex(c)}))
                        .collect();
                }
                BlockKind::Side => {
                    v["side"] = reader
                        .side_block(i)
                        .unwrap()
                        .iter()
                        .map(|s| {
                            json!({"key_hash": hex64(s.key_hash), "step": s.step, "ns_id": s.ns,
                                   "ns": reader.string(s.ns), "codec": s.codec.0, "bytes": hex(&s.bytes)})
                        })
                        .collect();
                }
            }
            v
        })
        .collect();
    let h = reader.header();
    json!({
        "schema": "sts2trace.vector/1",
        "file": format!("{case}.s2t"),
        "libzstd": zstd::zstd_safe::version_string(),
        "level": 3,
        "file_len": bytes.len(),
        "header": {"dataset_fp": hex64(h.dataset_fp), "writer_id": h.writer_id, "seq": h.seq,
                   "created_ms": h.created_ms},
        "sealed": reader.is_sealed(),
        "footer": reader.footer().map(|f| json!({"total_runs": f.total_runs, "sealed_ms": f.sealed_ms})),
        "valid_len": reader.valid_len(),
        "tail_damage_offset": reader.tail_damage().map(|t| t.offset),
        "runs": reader.run_count(),
        "blocks": blocks,
    })
}

/// Indented JSON with arrays of scalars kept on one line.
fn pretty(v: &Value, indent: usize, out: &mut String) {
    let pad = |n: usize| "  ".repeat(n);
    match v {
        Value::Object(m) if !m.is_empty() => {
            out.push_str("{\n");
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            for (i, k) in keys.iter().enumerate() {
                out.push_str(&pad(indent + 1));
                out.push_str(&Value::from(k.as_str()).to_string());
                out.push_str(": ");
                pretty(&m[k.as_str()], indent + 1, out);
                out.push_str(if i + 1 < keys.len() { ",\n" } else { "\n" });
            }
            out.push_str(&pad(indent));
            out.push('}');
        }
        Value::Array(a) if a.iter().any(|x| x.is_object() || x.is_array()) => {
            out.push_str("[\n");
            for (i, x) in a.iter().enumerate() {
                out.push_str(&pad(indent + 1));
                pretty(x, indent + 1, out);
                out.push_str(if i + 1 < a.len() { ",\n" } else { "\n" });
            }
            out.push_str(&pad(indent));
            out.push(']');
        }
        other => out.push_str(&other.to_string()),
    }
}

fn expected(case: &str) -> Value {
    let text = std::fs::read_to_string(vector_dir().join(format!("{case}.json"))).unwrap();
    serde_json::from_str(&text).unwrap()
}

#[test]
fn committed_vectors_decode_as_expected() {
    if std::env::var_os("S2T_REGEN_VECTORS").is_some() {
        return;
    }
    for case in CASES {
        let path = vector_dir().join(format!("{case}.s2t"));
        let mut got = describe(case, &path);
        let want = expected(case);
        // the file records the library that wrote it, not the one reading it
        got["libzstd"] = want["libzstd"].clone();
        assert_eq!(got, want, "{case}");
    }
}

#[test]
fn writer_reproduces_the_vectors_byte_for_byte() {
    let regen = std::env::var_os("S2T_REGEN_VECTORS").is_some();
    let dir = TempDir::new();
    for case in CASES {
        let built = dir.path(&format!("{case}.s2t"));
        build(case, &built);
        if regen {
            let mut text = String::new();
            pretty(&describe(case, &built), 0, &mut text);
            text.push('\n');
            std::fs::create_dir_all(vector_dir()).unwrap();
            std::fs::copy(&built, vector_dir().join(format!("{case}.s2t"))).unwrap();
            std::fs::write(vector_dir().join(format!("{case}.json")), text).unwrap();
            continue;
        }
        let committed = std::fs::read(vector_dir().join(format!("{case}.s2t"))).unwrap();
        assert!(
            std::fs::read(&built).unwrap() == committed,
            "{case} bytes differ"
        );
    }
}

/// Reading a vector and writing it again, block by block, is the identity.
#[test]
fn reencoding_a_vector_is_the_identity() {
    if std::env::var_os("S2T_REGEN_VECTORS").is_some() {
        return;
    }
    let dir = TempDir::new();
    for case in ["full_run", "ctl_ext"] {
        let source = vector_dir().join(format!("{case}.s2t"));
        let copy = dir.path(&format!("{case}.s2t"));
        rewrite(&SegmentReader::open(&source).unwrap(), &copy);
        assert!(
            std::fs::read(&copy).unwrap() == std::fs::read(&source).unwrap(),
            "{case}"
        );
    }
}

/// Every stored hash and fingerprint follows its documented definition.
#[test]
fn vector_hashes_and_fingerprints_are_consistent() {
    if std::env::var_os("S2T_REGEN_VECTORS").is_some() {
        return;
    }
    for case in ["full_run", "ctl_ext"] {
        let reader = SegmentReader::open(vector_dir().join(format!("{case}.s2t"))).unwrap();
        let meta = reader.meta();
        for iface in meta.ifaces.iter().flatten() {
            let engine = meta.engine(iface.engine).unwrap();
            assert_eq!(
                iface.replay_fp.as_deref(),
                Some(compute_replay_fp(engine, iface).unwrap().as_str())
            );
        }
        for obs in meta.obs.iter().flatten() {
            assert_eq!(
                obs.obs_fp.as_deref(),
                Some(compute_obs_fp(obs).unwrap().as_str())
            );
        }
        for run in reader.runs() {
            let run = run.unwrap();
            if run.core.flags & flags::NO_TAPE == 0 {
                assert_eq!(
                    run.core.tape_hash,
                    Some(run.tape.tape_hash(&meta.strings).unwrap())
                );
            }
            run.core.check_shape().unwrap();
            let mut again = run.core.clone();
            let parent = (again.parent_key != 0).then(|| hex64(again.parent_key));
            finish_key(&mut again, "FOOL", parent.as_deref());
            assert_eq!(again.key_hash, run.core.key_hash);
        }
    }
}
