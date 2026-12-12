//! Parity with the Python reference, on the fixture `scripts/aoti_fixture.py
//! tensors` made of 240 random-run decisions (`STS2_AOTI_FIXTURE`: another).

use std::io::Read;
use std::ops::Range;

use fool_alphadefect_adapter::obs::Frame;
use serde_json::Value;

use super::bucket::{select, split, Data, Dims, Dtype, Manifest, Packer};
use super::collate::{Contract, Encoded};
use super::domain_calc::{Calc, Obs, CAND_DC, GLOB_DC};
use super::frames;

/// The contract of every fixture.
const ALL: Contract = Contract {
    dedup: true,
    xmem: true,
    domain_calc: true,
    tactical_calc: true,
};
const TOLERANCE: f64 = 1e-5;

struct Fixture {
    head: Value,
    frames: Vec<Frame>,
    blob: Vec<u8>,
}

impl Fixture {
    fn load() -> Self {
        let file = std::env::var_os("STS2_AOTI_FIXTURE").map_or_else(
            || concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/aoti/parity.gz").into(),
            std::path::PathBuf::from,
        );
        let gz = std::fs::File::open(&file).expect("the fixture");
        let mut b = Vec::new();
        flate2::read::GzDecoder::new(gz)
            .read_to_end(&mut b)
            .expect("gzip");
        let n = 4 + u32::from_le_bytes(b[..4].try_into().unwrap()) as usize;
        let head: Value = serde_json::from_slice(&b[4..n]).expect("the header");
        let end = n + head["frames"].as_u64().unwrap() as usize;
        Self {
            frames: frames::read(&b[n..end]).expect("the frames"),
            blob: b.split_off(end),
            head,
        }
    }

    fn array(&self, name: &str, dtype: Dtype) -> Data {
        let at = &self.head["arrays"][name];
        let (start, n) = (
            at[0].as_u64().unwrap() as usize,
            at[1].as_u64().unwrap() as usize,
        );
        let b = &self.blob[start..];
        match dtype {
            Dtype::F32 => Data::F32(
                b.as_chunks().0[..n]
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect(),
            ),
            Dtype::I64 => Data::I64(
                b.as_chunks().0[..n]
                    .iter()
                    .map(|b| i64::from_le_bytes(*b))
                    .collect(),
            ),
            Dtype::Bool => Data::Bool(b[..n].to_vec()),
            _ => panic!("{name}: {dtype:?}"),
        }
    }

    fn encoded(&self, r: Range<usize>) -> Vec<Encoded> {
        self.frames[r]
            .iter()
            .map(|f| {
                let mut e = Encoded::default();
                e.encode(f, &ALL).expect("a frame of the encoder's");
                e
            })
            .collect()
    }
}

#[test]
fn domain_calc_is_the_reference() {
    let x = Fixture::load();
    assert!(x.frames.len() >= 200);
    let (mut glob, mut cand) = (Vec::new(), Vec::new());
    // One calculator for every frame, as a worker has.
    let mut calc = Calc::default();
    for f in &x.frames {
        calc.compute(&Obs::of(f).unwrap());
        glob.extend(calc.glob);
        cand.extend(calc.cand.iter().flatten().copied());
    }
    // What the frames are worth as a test: every value varies.
    for c in 0..GLOB_DC {
        assert!(
            glob.iter().skip(c).step_by(GLOB_DC).any(|&v| v != 0.0),
            "glob_dc {c} is 0 throughout"
        );
    }
    for c in 0..CAND_DC {
        assert!(
            cand.iter().skip(c).step_by(CAND_DC).any(|&v| v != 0.0),
            "cand_dc {c} is 0 throughout"
        );
    }
    for (name, got) in [("glob_dc", glob), ("cand_dc", cand)] {
        let d = Data::F32(got).diff(&x.array(name, Dtype::F32));
        eprintln!(
            "{name}: {} frames, max_abs_diff {:.3e}, {} not finite",
            x.frames.len(),
            d.max_abs,
            d.wrong
        );
        assert!(d.wrong == 0 && d.max_abs <= TOLERANCE, "{name}: {d:?}");
    }
}

#[test]
fn packed_batches_are_the_reference() {
    let x = Fixture::load();
    let m = Manifest::parse(&x.head["manifest"]).expect("a manifest");
    assert_eq!(m.contract, ALL);
    let mut packers: Vec<_> = m.buckets.iter().map(Packer::new).collect();
    let (mut seen, mut worst, mut values) = (0, 0.0f64, 0);
    let mut varies = vec![false; m.buckets[0].inputs.len()];
    for (k, b) in x.head["batches"].as_array().unwrap().iter().enumerate() {
        let at = b["start"].as_u64().unwrap() as usize;
        let n = b["count"].as_u64().unwrap() as usize;
        let encoded = x.encoded(at..at + n);
        let batch: Vec<&Encoded> = encoded.iter().collect();
        // The whole batch in one part, in the bucket the reference chose.
        let parts: Vec<_> = split(&m.buckets, &batch).map(Result::unwrap).collect();
        assert_eq!(parts.len(), 1, "batch {k}");
        let (range, bucket) = parts[0].clone();
        assert_eq!(
            (range, m.buckets[bucket].id.as_str()),
            (0..n, b["bucket"].as_str().unwrap())
        );
        packers[bucket].pack(&batch);
        for (i, t) in packers[bucket].inputs.iter().enumerate() {
            let want = x.array(&format!("{k}.{}", t.spec.name), t.spec.dtype);
            let d = t.data.diff(&want);
            assert!(
                d.wrong == 0 && d.max_abs <= TOLERANCE,
                "batch {k} {}: {d:?}",
                t.spec.name
            );
            worst = worst.max(d.max_abs);
            values += t.spec.shape.iter().product::<usize>();
            let empty = Packer::new(&m.buckets[bucket]).inputs.swap_remove(i);
            varies[i] |= t.data != empty.data;
        }
        seen += n;
    }
    assert_eq!(seen, x.frames.len());
    for (t, varies) in m.buckets[0].inputs.iter().zip(varies) {
        assert!(
            varies || t.name == "dense_width_ref",
            "{} is padding throughout",
            t.name
        );
    }
    eprintln!(
        "{seen} frames, {} tensors, {values} values: integers and booleans equal, max_abs_diff {worst:.3e}",
        m.buckets[0].inputs.len()
    );
}

fn manifest(dims: &[[usize; 5]]) -> Manifest {
    let buckets: Vec<Value> = dims
        .iter()
        .enumerate()
        .map(|(i, d)| {
            serde_json::json!({"id": format!("b{i}"), "file": "-", "dims": d,
                "input_shapes": {"tok_ints": [d[3] + 1, 5]},
                "output_shapes": {"logits": [d[0] + 1, d[4]], "v_pub": [d[0] + 1]}})
        })
        .collect();
    Manifest::parse(&serde_json::json!({
        "schema_version": 1, "device": "cpu", "precision": "fp32_strict",
        "contract": {"attend": false, "dedup": "all", "xmem": true, "domain_calc": true, "tactical_calc": 1},
        "input_specs": [{"name": "tok_ints", "dtype": "i64", "rank": 2}],
        "output_specs": [{"name": "logits", "dtype": "f32", "rank": 2}, {"name": "v_pub", "dtype": "f32", "rank": 1}],
        "buckets": buckets}))
    .expect("a manifest")
}

#[test]
fn the_smallest_bucket_is_chosen() {
    // Listed in any order.
    let m = manifest(&[
        [8, 96, 160, 1024, 32],
        [1, 48, 96, 160, 32],
        [8, 48, 96, 512, 32],
        [1, 128, 192, 320, 64],
    ]);
    assert_eq!(m.max_frames(), 8);
    let pick = |frames, core, mem, tokens, cands| {
        let need = Dims {
            frames,
            core,
            mem,
            tokens,
            cands,
        };
        select(&m.buckets, &need).map(|i| m.buckets[i].id.clone())
    };
    let is = |id: &str| Some(id.to_string());
    assert_eq!(pick(1, 48, 96, 160, 32), is("b1"));
    assert_eq!(pick(1, 49, 96, 160, 32), is("b3"));
    assert_eq!(pick(1, 1, 1, 321, 32), is("b2"));
    assert_eq!(pick(2, 48, 96, 512, 32), is("b2"));
    assert_eq!(pick(2, 48, 97, 512, 32), is("b0"));
    assert_eq!(pick(1, 1, 1, 1, 64), is("b3"));
    assert_eq!(pick(2, 1, 1, 2, 33), None);
    assert_eq!(pick(9, 1, 1, 9, 1), None);
}

#[test]
fn an_overflowing_batch_is_split() {
    let x = Fixture::load();
    let encoded = x.encoded(0..x.frames.len());
    let frames: Vec<&Encoded> = encoded.iter().collect();
    let m = manifest(&[[1, 128, 192, 320, 256], [16, 64, 192, 900, 48]]);
    let parts: Vec<_> = split(&m.buckets, &frames).map(Result::unwrap).collect();
    assert!(parts.len() > frames.len() / 16 && parts.len() < frames.len());
    let mut at = 0;
    for (r, b) in &parts {
        assert!(r.start == at && !r.is_empty());
        at = r.end;
        let d = &m.buckets[*b].dims;
        assert!(r.len() <= d.frames);
        assert!(frames[r.clone()].iter().map(|e| e.tokens()).sum::<usize>() <= d.tokens);
    }
    assert_eq!(at, frames.len());

    // A frame no bucket takes is an error, and the end.
    let m = manifest(&[[4, 2, 2, 16, 2]]);
    let mut parts = split(&m.buckets, &frames);
    assert!(parts
        .next()
        .unwrap()
        .unwrap_err()
        .contains("fits no bucket"));
    assert!(parts.next().is_none());
    // So is none of the frames, at once.
    assert_eq!(split(&m.buckets, &[]).count(), 0);
}

#[test]
fn refusals() {
    let x = Fixture::load();
    let mut e = Encoded::default();
    let mut f = frames::read(&{
        let mut b = Vec::new();
        frames::write(&mut b, &x.frames[0]);
        b
    })
    .unwrap()
    .remove(0);
    e.encode(&f, &ALL).unwrap();
    let block = std::mem::take(&mut f.xg);
    assert!(e.encode(&f, &ALL).unwrap_err().contains("tactical block"));
    e.encode(
        &f,
        &Contract {
            tactical_calc: false,
            ..ALL
        },
    )
    .unwrap();
    f.xg = block;
    f.header[0] = 29;
    assert!(e.encode(&f, &ALL).unwrap_err().contains("format 29"));
    f.header[0] = 27;
    f.ci[1] = f.num_tokens() as i32;
    assert!(e.encode(&f, &ALL).unwrap_err().contains("points at record"));

    let good = &x.head["manifest"];
    let bad = |edit: &dyn Fn(&mut Value), why: &str| {
        let mut m = good.clone();
        edit(&mut m);
        let e = Manifest::parse(&m).expect_err(why);
        assert!(e.contains(why), "{e:?}, want {why:?}");
    };
    bad(&|m| m["schema_version"] = 2.into(), "schema_version");
    bad(&|m| m["contract"]["attend"] = true.into(), "attend");
    bad(&|m| m["contract"]["dedup"] = "ooc".into(), "dedup");
    bad(&|m| m["contract"]["domain_calc"] = false.into(), "glob_dc");
    bad(
        &|m| m["input_specs"][0]["name"] = "tok_priv".into(),
        "tok_priv",
    );
    bad(
        &|m| m["buckets"][0]["input_shapes"]["core_idx"][1] = 7.into(),
        "core_idx",
    );
    bad(
        &|m| m["buckets"][0]["output_shapes"]["logits"][1] = 7.into(),
        "logits",
    );
}
