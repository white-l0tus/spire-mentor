//! Write → read round trips, writer validation and resume.

mod common;

use std::collections::BTreeMap;

use common::{manual, rewrite, small_run, write_segment, TempDir, HEADER};
use proptest::prelude::*;
use sts2_trace::{
    flags, ns, read_run_block_at, ActionTape, BlockKind, Codec, Control, ControlEvent, ExtRecord,
    MetaBlock, Origin, RunCore, RunRecord, Sections, SegmentReader, SegmentWriter, SideRecord,
    WriterOptions,
};

/// String ids interned by `dictionary_writer`: 1..=6.
const NAMES: [&str; 6] = [
    "FOOL",
    "ENCOUNTER.A",
    "POTION.B",
    "ooc.choices/1",
    "deck.final/1",
    "x.test.blob/1",
];

fn dictionary_writer(path: &std::path::Path, options: WriterOptions) -> SegmentWriter {
    let mut w = SegmentWriter::create(path, HEADER, options).unwrap();
    for (i, name) in NAMES.iter().enumerate() {
        assert_eq!(w.intern(name).unwrap(), i as u32 + 1);
    }
    assert_eq!(w.intern("FOOL").unwrap(), 1);
    w
}

fn arb_control() -> impl Strategy<Value = Control> {
    prop_oneof![
        (any::<u32>(), any::<bool>(), any::<bool>()).prop_map(|(seed, keep_top, rewards)| {
            Control::Reseed {
                seed,
                keep_top,
                rewards,
            }
        }),
        any::<u32>().prop_map(|salt| Control::Branch { salt }),
        any::<u32>().prop_map(|seed| Control::ReseedOoc { seed }),
        (any::<u32>(), prop::collection::vec(Just(3u32), 0..4))
            .prop_map(|(hp, potions)| Control::Resolve { hp, potions }),
    ]
}

fn arb_tape() -> impl Strategy<Value = ActionTape> {
    (
        prop::collection::vec(0u32..=i32::MAX as u32, 0..60),
        prop::collection::vec((any::<u16>(), arb_control()), 0..4),
        // an unknown operation must survive a rewrite
        prop::option::of((any::<u64>(), prop::collection::vec(any::<u8>(), 0..5))),
    )
        .prop_map(|(actions, mut controls, unknown)| {
            controls.sort_by_key(|c| c.0);
            let mut controls: Vec<ControlEvent> = controls
                .iter()
                .map(|(pos, c)| ControlEvent::new(u32::from(*pos), c))
                .collect();
            if let Some((arg, blob)) = unknown {
                controls.push(ControlEvent {
                    pos: 70_000,
                    op: 99,
                    arg,
                    blob,
                });
            }
            ActionTape { actions, controls }
        })
}

prop_compose! {
    fn arb_ext()(
        picks in prop::sample::subsequence(vec![4u32, 5, 6], 0..=3),
        bytes in prop::collection::vec(prop::collection::vec(any::<u8>(), 0..40), 3),
        codec in 0u8..6,
    ) -> Vec<ExtRecord> {
        picks
            .into_iter()
            .zip(bytes)
            .map(|(ns, bytes)| ExtRecord { ns, codec: Codec(codec), bytes })
            .collect()
    }
}

prop_compose! {
    fn arb_core()(
        key_hash in any::<u64>(),
        seed in "[A-Z0-9]{0,12}",
        steps in any::<u32>(),
        hp in prop::option::of(any::<i32>()),
        gold in prop::option::of(any::<u32>()),
        death in prop::option::of(-1i32..40),
        n_enc in 0usize..24,
        n_map in 0usize..40,
        seeds in any::<u64>(),
        secs in prop::option::of(0.0f32..1e6),
        err in "\\PC{0,12}",
    ) -> RunCore {
        let col = |k: u64, n: usize| -> Vec<u32> {
            (0..n as u64).map(|i| (seeds.wrapping_mul(k + 3).wrapping_add(i * 7919) >> 3) as u32).collect()
        };
        let signed = |k: u64, n: usize| -> Vec<i32> { col(k, n).into_iter().map(|v| v as i32).collect() };
        let mut core = RunCore {
            key_hash,
            seed,
            steps,
            character: 1,
            hp_end: hp,
            gold_end: gold,
            death_enc: death,
            secs,
            err,
            enc_id: vec![2; n_enc],
            enc_turns: col(1, n_enc),
            enc_hp0: signed(2, n_enc),
            map_room: col(3, n_map),
            map_hp: signed(4, n_map),
            chk_map: col(5, n_map).into_iter().map(|v| v as u8).collect(),
            ..RunCore::default()
        };
        core.set_enc_step0_abs(&col(6, n_enc));
        core.set_map_step_abs(&col(7, n_map));
        core.set_map_floor_abs(&col(8, n_map));
        core.set_map_fork_ok(&col(9, n_map).iter().map(|v| v & 1 == 1).collect::<Vec<_>>());
        core
    }
}

/// What a reader returns for a pushed record.
fn normalized(mut run: RunRecord, strings: &BTreeMap<u32, String>) -> RunRecord {
    run.core.origin.get_or_insert_with(Origin::default);
    run.ext.sort_by_key(|e| strings[&e.ns].clone());
    run
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn segment_round_trip(
        runs in prop::collection::vec((arb_core(), arb_tape(), arb_ext()), 1..12),
        per_block in 1usize..5,
        seal in any::<bool>(),
    ) {
        let dir = TempDir::new();
        let path = dir.path("a.s2t");
        let mut w = dictionary_writer(&path, WriterOptions { max_records: per_block, ..manual() });
        let strings = w.meta().strings.clone();
        let mut expected = Vec::new();
        for (mut core, tape, ext) in runs {
            if !tape.actions.is_empty() {
                core.steps = tape.actions.len() as u32;
            }
            let mut run = RunRecord::new(core, tape, ext).unwrap();
            run.core.tape_hash = Some(run.tape.tape_hash(&strings).unwrap());
            w.push(run.clone()).unwrap();
            expected.push(normalized(run, &strings));
        }
        prop_assert_eq!(w.run_count(), expected.len() as u64);
        if seal {
            prop_assert_eq!(w.seal(5).unwrap(), expected.len() as u64);
        } else {
            drop(w);
        }

        let reader = SegmentReader::open(&path).unwrap();
        prop_assert_eq!(reader.is_sealed(), seal);
        prop_assert_eq!(reader.header(), &HEADER);
        prop_assert_eq!(&reader.meta().strings, &strings);
        let got: Vec<RunRecord> = reader.runs().collect::<Result<_, _>>().unwrap();
        prop_assert_eq!(&got, &expected);
        prop_assert_eq!(reader.run_count(), expected.len() as u64);

        let mut at = 0;
        for i in reader.run_blocks() {
            let info = reader.blocks()[i];
            prop_assert_eq!(info.first_ordinal, at as u64);
            let block = read_run_block_at(&path, info.offset, Sections::ALL).unwrap();
            prop_assert_eq!(&block[..], &expected[at..at + block.len()]);
            let core_only = reader.run_block(i, Sections::CORE_ONLY).unwrap();
            prop_assert!(core_only.iter().all(|r| r.tape == ActionTape::default() && r.ext.is_empty()));
            prop_assert_eq!(&core_only[0].core, &block[0].core);
            at += block.len();
        }
        prop_assert_eq!(at, expected.len());

        // Re-encoding what was read gives the same bytes.
        let copy = dir.path("b.s2t");
        rewrite(&reader, &copy);
        prop_assert!(std::fs::read(&copy).unwrap() == std::fs::read(&path).unwrap());
    }

    #[test]
    fn decoding_arbitrary_records_never_panics(bytes in prop::collection::vec(any::<u8>(), 0..200)) {
        if let Ok(tape) = ActionTape::decode(&bytes) {
            let mut again = Vec::new();
            tape.encode(&mut again).unwrap();
            prop_assert_eq!(&again, &bytes);
            for c in &tape.controls {
                let _ = c.decode();
            }
            let _ = tape.tape_hash(&BTreeMap::new());
        }
        let _ = SegmentReader::from_bytes_tolerant(bytes);
    }
}

#[test]
fn blobs_are_deduplicated_and_sidecars_round_trip() {
    let dir = TempDir::new();
    let path = dir.path("a.s2x");
    let mut w = dictionary_writer(&path, manual());
    let big = vec![7u8; 100_000];
    let a = w.add_blob(b"spec-a").unwrap();
    let hashes = w.add_blobs(&[b"spec-a", &big, &big]).unwrap();
    assert_eq!(hashes, [a, hashes[1], hashes[1]]);
    assert_eq!(w.add_blob(&big).unwrap(), hashes[1]);
    let side: Vec<SideRecord> = (0..5)
        .map(|step| SideRecord {
            key_hash: 9,
            step,
            ns: 6,
            codec: Codec::RAW,
            bytes: vec![step as u8; step as usize],
        })
        .collect();
    for record in &side {
        w.push_side(record).unwrap();
    }
    w.seal(0).unwrap();

    let reader = SegmentReader::open(&path).unwrap();
    let kinds: Vec<BlockKind> = reader.blocks().iter().map(|b| b.kind).collect();
    assert_eq!(
        kinds,
        [
            BlockKind::Blob,
            BlockKind::Blob,
            BlockKind::Meta,
            BlockKind::Side
        ]
    );
    assert_eq!(reader.blob(&a).unwrap().as_deref(), Some(&b"spec-a"[..]));
    assert_eq!(reader.blob(&hashes[1]).unwrap(), Some(big));
    assert_eq!(reader.blob(&[0; 16]).unwrap(), None);
    let got: Vec<SideRecord> = reader.side_records().collect::<Result<_, _>>().unwrap();
    assert_eq!(got, side);
    assert_eq!(reader.run_count(), 0);
}

#[test]
fn writer_rejects_invalid_records() {
    let dir = TempDir::new();
    let mut w = dictionary_writer(&dir.path("a.s2t"), manual());
    let ok = small_run(0);
    let mut reject = |edit: &dyn Fn(&mut RunRecord), what: &str| {
        let mut run = ok.clone();
        edit(&mut run);
        let err = w.push(run).unwrap_err().to_string();
        assert!(err.contains(what), "{what}: {err}");
    };
    reject(&|r| r.core.character = 40, "character");
    reject(&|r| r.core.enc_id = vec![41], "enc_id");
    reject(&|r| r.core.dominion = vec![42], "dominion");
    reject(&|r| r.core.tape_hash = Some(1), "tape_hash");
    reject(&|r| r.tape.actions[0] += 1, "tape_hash");
    reject(&|r| r.tape.actions.push(0), "steps");
    reject(&|r| r.core.flags = flags::NO_TAPE, "NO_TAPE");
    reject(
        &|r| {
            r.core.enc_id = vec![2, 2];
            r.core.enc_hp0 = vec![1];
        },
        "enc_hp0",
    );
    reject(
        &|r| {
            r.core.map_step = vec![1; 9];
            r.core.map_fork_ok = vec![0];
        },
        "map_fork_ok",
    );
    let ext = |ns| ExtRecord {
        ns,
        codec: Codec::JSON,
        bytes: b"{}".to_vec(),
    };
    reject(&|r| r.ext = vec![ext(0)], "namespace");
    reject(&|r| r.ext = vec![ext(4), ext(4)], "duplicate");
    reject(
        &|r| {
            r.core.tape_hash = None;
            r.tape.controls = vec![ControlEvent::new(
                0,
                &Control::Resolve {
                    hp: 1,
                    potions: vec![50],
                },
            )];
        },
        "potion",
    );
    reject(
        &|r| {
            r.core.tape_hash = None;
            r.tape.controls = vec![
                ControlEvent::new(3, &Control::Branch { salt: 1 }),
                ControlEvent::new(2, &Control::Branch { salt: 2 }),
            ];
        },
        "sorted",
    );
    reject(
        &|r| {
            r.core.steps = 1;
            r.tape.actions = vec![u32::MAX];
        },
        "i32",
    );
    assert_eq!(w.run_count(), 0);

    // An imported summary keeps the original hash of a tape it does not have.
    let imported = RunRecord {
        core: RunCore {
            flags: flags::NO_TAPE,
            tape_hash: Some(123),
            ..RunCore::default()
        },
        ..RunRecord::default()
    };
    w.push(imported).unwrap();

    let redefine = MetaBlock {
        strings: [(1, "OTHER".to_owned())].into(),
        ..MetaBlock::default()
    };
    assert!(w.write_meta(&redefine).is_err());
}

#[test]
fn tape_hash_does_not_depend_on_the_dictionary() {
    let tape = |id| ActionTape {
        actions: vec![1, 2, 3],
        controls: vec![ControlEvent::new(
            2,
            &Control::Resolve {
                hp: 40,
                potions: vec![id],
            },
        )],
    };
    let dict = |id: u32| BTreeMap::from([(id, "POTION.B".to_owned())]);
    let hash = tape(1).tape_hash(&dict(1)).unwrap();
    assert_eq!(tape(900).tape_hash(&dict(900)).unwrap(), hash);
    assert!(tape(1).tape_hash(&BTreeMap::new()).is_err());
    // Without control events it is `sts2eval.sink.trace_hash`:
    // blake2b-8 of 1, 2, 3 as i32 little-endian.
    let plain = ActionTape::from_actions(vec![1, 2, 3]);
    assert_eq!(
        plain.tape_hash(&BTreeMap::new()).unwrap(),
        sts2_trace::hash64(&[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0])
    );
    assert_ne!(plain.tape_hash(&BTreeMap::new()).unwrap(), hash);
}

#[test]
fn meta_records_are_copied_verbatim() {
    // Another writer's spelling: explicit nulls and unsorted keys.
    let record = br#"{"strings":{"7":"FOOL"},"schema":"sts2trace.meta/1","obs":[{"id":0,"obs_format":null}]}"#;
    let dir = TempDir::new();
    let path = dir.path("a.s2t");
    let mut w = SegmentWriter::create(&path, HEADER, manual()).unwrap();
    w.write_meta_bytes(record).unwrap();
    assert_eq!(w.intern("FOOL").unwrap(), 7);
    assert_eq!(w.intern("NEW").unwrap(), 8);
    w.seal(0).unwrap();
    let reader = SegmentReader::open(&path).unwrap();
    assert_eq!(reader.meta_block_bytes(0).unwrap(), record);
    assert_eq!(reader.meta().obs_entry(0).unwrap().obs_format, None);
    assert_eq!(reader.string(8), Some("NEW"));
}

#[test]
fn flush_limits() {
    let dir = TempDir::new();
    let path = dir.path("a.s2t");
    let options = WriterOptions {
        max_records: 3,
        ..manual()
    };
    let mut w = SegmentWriter::create(&path, HEADER, options).unwrap();
    for i in 0..7 {
        w.push(small_run(i)).unwrap();
    }
    let on_disk = || SegmentReader::open(&path).unwrap().run_count();
    assert_eq!(on_disk(), 6);
    drop(w);
    assert_eq!(on_disk(), 7);

    for (i, options) in [
        WriterOptions {
            max_delay: Some(std::time::Duration::ZERO),
            ..manual()
        },
        WriterOptions {
            max_raw_bytes: 1,
            ..manual()
        },
    ]
    .into_iter()
    .enumerate()
    {
        let path = dir.path(&format!("b{i}.s2t"));
        let mut w = SegmentWriter::create(&path, HEADER, options).unwrap();
        w.push(small_run(0)).unwrap();
        assert_eq!(SegmentReader::open(&path).unwrap().run_count(), 1);
    }
    assert!(
        SegmentWriter::create(&path, HEADER, manual()).is_err(),
        "create must not overwrite"
    );
}

#[test]
fn resume_continues_after_a_torn_tail() {
    let dir = TempDir::new();
    let path = dir.path("a.s2t");
    write_segment(&path, 3, false);
    let full = std::fs::read(&path).unwrap();
    std::fs::write(&path, &full[..full.len() - 3]).unwrap();

    let mut w = SegmentWriter::resume(&path, manual()).unwrap();
    assert_eq!(w.run_count(), 4);
    assert_eq!(w.intern("FOOL").unwrap(), 1);
    assert_eq!(w.intern("ENCOUNTER.NEW").unwrap(), 2);
    w.push(small_run(4)).unwrap();
    w.push(small_run(5)).unwrap();
    w.flush().unwrap();
    w.seal(1_796_688_000_500).unwrap();

    let reader = SegmentReader::open(&path).unwrap();
    assert!(reader.is_sealed());
    assert_eq!(reader.run_count(), 6);
    let keys: Vec<u64> = reader.cores().map(|c| c.unwrap().key_hash).collect();
    assert_eq!(keys, [1, 2, 3, 4, 5, 6]);
    assert_eq!(reader.string(2), Some("ENCOUNTER.NEW"));
    assert!(SegmentWriter::resume(&path, manual()).is_err(), "sealed");
}

#[test]
fn compaction_options_give_equal_records() {
    let dir = TempDir::new();
    let write = |name: &str, options| {
        let path = dir.path(name);
        let mut w = dictionary_writer(&path, options);
        let ext = ExtRecord {
            ns: 4,
            codec: Codec::JSON,
            bytes: br#"{"rests":[]}"#.to_vec(),
        };
        assert_eq!(NAMES[3], ns::OOC_CHOICES);
        for i in 0..600 {
            let mut run = small_run(i);
            run.ext = vec![ext.clone()];
            w.push(run).unwrap();
        }
        w.seal(0).unwrap();
        SegmentReader::open(path).unwrap()
    };
    let hot = write("hot.s2t", WriterOptions::default());
    let packed = write("packed.s2t", WriterOptions::compaction());
    assert_eq!(packed.run_blocks().count(), 3);
    let all = |r: &SegmentReader| r.runs().collect::<Result<Vec<_>, _>>().unwrap();
    assert_eq!(all(&hot), all(&packed));
    assert!(packed.valid_len() < hot.valid_len());
}
