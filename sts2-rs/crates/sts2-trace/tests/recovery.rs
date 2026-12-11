//! Gate G1-2: cut and corrupt a segment at every byte position. Intact blocks
//! must all come back and no modification may pass unnoticed.

mod common;

use common::{write_segment, TempDir};
use sts2_trace::{recover, Error, RunRecord, SegmentReader};

struct Segment {
    bytes: Vec<u8>,
    /// (start, end) of every block.
    blocks: Vec<(usize, usize)>,
    runs: Vec<RunRecord>,
}

fn segment(seal: bool) -> Segment {
    let dir = TempDir::new();
    let path = dir.path("a.s2t");
    write_segment(&path, 3, seal);
    let reader = SegmentReader::open(&path).unwrap();
    Segment {
        bytes: std::fs::read(&path).unwrap(),
        blocks: reader
            .blocks()
            .iter()
            .map(|b| (b.offset as usize, (b.offset + b.len) as usize))
            .collect(),
        runs: reader.runs().collect::<Result<_, _>>().unwrap(),
    }
}

/// Runs held by the blocks before the first one that ends beyond `pos`
/// (block 0 is `META`, the others hold two runs).
fn runs_before(s: &Segment, pos: usize) -> usize {
    let intact = s.blocks.iter().take_while(|b| b.1 <= pos).count();
    intact.saturating_sub(1) * 2
}

fn runs_of(r: &SegmentReader) -> Vec<RunRecord> {
    r.runs().collect::<Result<_, _>>().unwrap()
}

#[test]
fn truncation_at_every_byte() {
    for seal in [false, true] {
        let s = segment(seal);
        let head = s.blocks[0].0;
        for cut in 0..s.bytes.len() {
            let data = s.bytes[..cut].to_vec();
            if cut < head {
                assert!(
                    matches!(
                        SegmentReader::from_bytes_tolerant(data),
                        Err(Error::NotSegment(_))
                    ),
                    "cut {cut}"
                );
                continue;
            }
            let clean = cut == head || s.blocks.iter().any(|b| b.1 == cut);
            assert_eq!(
                SegmentReader::from_bytes(data.clone()).is_ok(),
                clean,
                "strict, cut {cut}"
            );
            let r = SegmentReader::from_bytes_tolerant(data).unwrap();
            assert!(!r.is_sealed());
            assert_eq!(r.tail_damage().is_none(), clean, "cut {cut}");
            assert_eq!(runs_of(&r), s.runs[..runs_before(&s, cut)], "cut {cut}");
            let boundary = s
                .blocks
                .iter()
                .map(|b| b.1)
                .take_while(|&end| end <= cut)
                .last()
                .unwrap_or(head);
            assert_eq!(r.valid_len() as usize, boundary, "cut {cut}");
        }
    }
}

/// XOR masks: the low bit, the high bit (skippable magic, varint style), all.
const MASKS: [u8; 4] = [0x01, 0x10, 0x80, 0xff];

#[test]
fn every_corrupted_byte_is_detected() {
    for seal in [false, true] {
        let s = segment(seal);
        // Everything before this offset has an intact header or footer behind it.
        let last = *s.blocks.last().unwrap();
        let tail_from = if seal { last.1 } else { last.0 };
        for pos in 0..s.bytes.len() {
            for mask in MASKS {
                let mut data = s.bytes.clone();
                data[pos] ^= mask;
                let at = format!("seal {seal} byte {pos} mask {mask:#x}");
                assert!(
                    SegmentReader::from_bytes(data.clone()).is_err(),
                    "undetected: {at}"
                );
                match SegmentReader::from_bytes_tolerant(data) {
                    Err(Error::NotSegment(_)) => assert!(pos < s.blocks[0].0, "{at}"),
                    // Damage in front of intact data is never skipped over, so a
                    // sealed segment loses nothing but a damaged footer.
                    Err(Error::Corrupt { .. }) => assert!(pos < tail_from, "{at}"),
                    Err(e) => panic!("{at}: {e}"),
                    Ok(r) => {
                        assert!(pos >= tail_from, "{at}");
                        assert!(r.tail_damage().is_some(), "{at}");
                        assert_eq!(runs_of(&r), s.runs[..runs_before(&s, pos)], "{at}");
                    }
                }
            }
        }
    }
}

#[test]
fn random_damage_never_yields_wrong_records() {
    let s = segment(true);
    // splitmix64, fixed seed
    let mut x = 0x5EED_u64;
    let mut next = move |n: usize| {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % n as u64) as usize
    };
    for round in 0..4000 {
        let mut data = s.bytes.clone();
        match round % 4 {
            0 => {
                for _ in 0..=next(8) {
                    let i = next(data.len());
                    data[i] ^= 1 + next(255) as u8;
                }
            }
            1 => {
                let i = next(data.len());
                let n = 1 + next((data.len() - i).min(64));
                data.drain(i..i + n);
            }
            2 => {
                let i = next(data.len() + 1);
                let junk: Vec<u8> = (0..=next(32)).map(|_| next(256) as u8).collect();
                data.splice(i..i, junk);
            }
            _ => {
                // a zero-filled tail, as after a power loss
                let i = s.blocks[0].0 + next(data.len() - s.blocks[0].0);
                data[i..].fill(0);
            }
        }
        if data == s.bytes {
            continue;
        }
        assert!(
            SegmentReader::from_bytes(data.clone()).is_err(),
            "undetected in round {round}"
        );
        if let Ok(r) = SegmentReader::from_bytes_tolerant(data) {
            let got = runs_of(&r);
            assert_eq!(got, s.runs[..got.len()], "round {round}");
        }
    }
}

#[test]
fn recover_truncates_only_a_torn_tail() {
    let s = segment(false);
    let dir = TempDir::new();
    let path = dir.path("a.s2t");
    let last = *s.blocks.last().unwrap();

    std::fs::write(&path, &s.bytes[..last.1 - 1]).unwrap();
    let rec = recover(&path).unwrap();
    assert_eq!(
        (rec.runs, rec.valid_len, rec.removed_bytes, rec.sealed),
        (4, last.0 as u64, (last.1 - 1 - last.0) as u64, false)
    );
    assert!(rec.damage.is_some());
    assert_eq!(std::fs::read(&path).unwrap(), s.bytes[..last.0]);
    let again = recover(&path).unwrap();
    assert_eq!((again.removed_bytes, again.damage), (0, None));

    // Damage in the middle: refuse and leave the file alone.
    let mut mid = s.bytes.clone();
    mid[s.blocks[1].0 + 70] ^= 1;
    std::fs::write(&path, &mid).unwrap();
    assert!(matches!(recover(&path), Err(Error::Corrupt { .. })));
    assert_eq!(std::fs::read(&path).unwrap(), mid);
}
