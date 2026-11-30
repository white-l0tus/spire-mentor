//! Parity and speed of the CPU fight-outcome net ([`sts2_alphadefect::fight_nnue`]).
//!
//! ```text
//! cargo +1.99.1 run --release --example fight_nnue_check -- NET.bin CHECK.bin
//! ```
//!
//! `CHECK.bin` (`fight_nnue/export.py`) holds raw AD frames with the PyTorch
//! float32 outputs. The check compares every output, then times:
//! - full: tokens and every token vector from scratch;
//! - cached: token vectors through a warm [`Cache`];
//! - inc: [`Inc`] moved along each trajectory (the stored states are a sample
//!   of the trajectory's decisions, so a step changes more than one move does);
//! - head: the MLP alone.

use std::time::Instant;

use sts2_alphadefect::fight_nnue::{Cache, Inc, Net, Tok};

struct Rec {
    key: u64,
    ti: Vec<i32>,
    tf: Vec<f32>,
    want: Vec<f32>,
}

fn le_u32(b: &[u8], o: &mut usize) -> u32 {
    let v = u32::from_le_bytes(b[*o..*o + 4].try_into().unwrap());
    *o += 4;
    v
}

fn read_check(path: &str) -> Vec<Rec> {
    let b = std::fs::read(path).expect("check file");
    assert_eq!(&b[..4], b"FNC1");
    let mut o = 4;
    let n = le_u32(&b, &mut o) as usize;
    let n_out = le_u32(&b, &mut o) as usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let key = u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        o += 8;
        let len = le_u32(&b, &mut o) as usize;
        let fr = &b[o..o + len];
        o += len;
        let ints: Vec<i32> = fr.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        let nt = ints[2] as usize;
        let h = 34;
        let ti = ints[h..h + nt * 5].to_vec();
        let tf = ints[h + nt * 5..h + nt * 27].iter().map(|&x| f32::from_bits(x as u32)).collect();
        let want = b[o..o + 4 * n_out]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        o += 4 * n_out;
        out.push(Rec { key, ti, tf, want });
    }
    out
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut net = Net::load(std::path::Path::new(&a[1])).expect("net");
    let recs = read_check(&a[2]);
    let toks: Vec<Vec<Tok>> = recs
        .iter()
        .map(|r| {
            let mut t = Vec::new();
            net.tokens_of(&r.ti, &r.tf, &mut t);
            t
        })
        .collect();
    let ntok: usize = toks.iter().map(Vec::len).sum();
    println!("{} frames, {:.1} tokens per frame", recs.len(), ntok as f64 / recs.len() as f64);

    for simd in [true, false] {
        net.set_simd(simd);
        let (mut max_err, mut max_win, mut sum_err) = (0f32, 0f32, 0f64);
        for (r, t) in recs.iter().zip(&toks) {
            let o = net.eval_tokens(t);
            for (g, w) in o.raw.iter().zip(&r.want) {
                let e = (g - w).abs();
                max_err = max_err.max(e);
                sum_err += f64::from(e);
            }
            let pw = 1.0 / (1.0 + (-r.want[0]).exp());
            max_win = max_win.max((o.win() - pw).abs());
        }
        // The incremental path along trajectories must agree with the full one.
        let mut cache = Cache::new(1 << 20);
        let mut inc: Option<(u64, Inc)> = None;
        let mut max_inc = 0f32;
        for (r, t) in recs.iter().zip(&toks) {
            match &mut inc {
                Some((k, s)) if *k == r.key => {
                    s.update(&net, t, &mut cache);
                }
                _ => inc = Some((r.key, Inc::new(&net, t, &mut cache))),
            }
            let o = inc.as_ref().unwrap().1.out(&net);
            for (g, w) in o.raw.iter().zip(&r.want) {
                max_inc = max_inc.max((g - w).abs());
            }
        }
        println!(
            "simd {simd}: max |logit diff| {max_err:.2e} (mean {:.2e}), max |win p diff| {max_win:.2e}, incremental max {max_inc:.2e}",
            sum_err / (recs.len() * recs[0].want.len()) as f64
        );
    }

    net.set_simd(true);
    let reps = 5;
    let time = |name: &str, f: &mut dyn FnMut() -> f32| {
        let mut s = 0f32;
        s += f(); // warm
        let t = Instant::now();
        for _ in 0..reps {
            s += f();
        }
        let us = t.elapsed().as_secs_f64() * 1e6 / (reps * recs.len()) as f64;
        println!("{name:>8}: {us:8.2} us per state  (checksum {s:.3})");
    };
    time("full", &mut || {
        let mut s = 0.0;
        let mut tv = Vec::new();
        for r in &recs {
            net.tokens_of(&r.ti, &r.tf, &mut tv);
            s += net.eval_tokens(&tv).raw[0];
        }
        s
    });
    let mut cache = Cache::new(1 << 20);
    time("cached", &mut || {
        let mut s = 0.0;
        let mut tv = Vec::new();
        let mut acc = vec![0f32; net.acc_len()];
        for r in &recs {
            net.tokens_of(&r.ti, &r.tf, &mut tv);
            acc.iter_mut().for_each(|x| *x = 0.0);
            net.accumulate(&tv, 1.0, &mut acc, &mut cache);
            s += net.head(&acc).raw[0];
        }
        s
    });
    let (mut changed, mut steps) = (0usize, 0usize);
    let mut cache2 = Cache::new(1 << 20);
    time("inc", &mut || {
        let mut s = 0.0;
        let mut tv = Vec::new();
        let mut inc: Option<(u64, Inc)> = None;
        for r in &recs {
            net.tokens_of(&r.ti, &r.tf, &mut tv);
            match &mut inc {
                Some((k, st)) if *k == r.key => {
                    changed += st.update(&net, &tv, &mut cache2);
                    steps += 1;
                }
                _ => inc = Some((r.key, Inc::new(&net, &tv, &mut cache2))),
            }
            s += inc.as_ref().unwrap().1.out(&net).raw[0];
        }
        s
    });
    println!("    inc: {:.1} tokens changed per step ({steps} steps)", changed as f64 / steps.max(1) as f64);
    let acc = {
        let mut acc = vec![0f32; net.acc_len()];
        net.accumulate(&toks[0], 1.0, &mut acc, &mut cache);
        acc
    };
    time("head", &mut || {
        let mut s = 0.0;
        for _ in &recs {
            s += net.head(&acc).raw[0];
        }
        s
    });
    let accs: Vec<Vec<f32>> = toks
        .iter()
        .map(|tv| {
            let mut acc = vec![0f32; net.acc_len()];
            net.accumulate(tv, 1.0, &mut acc, &mut cache);
            acc
        })
        .collect();
    let mut max_b = 0f32;
    for (i, o) in net.head_batch(&accs.iter().map(Vec::as_slice).collect::<Vec<_>>()).iter().enumerate() {
        for (g, w) in o.raw.iter().zip(&recs[i].want) {
            max_b = max_b.max((g - w).abs());
        }
    }
    println!("   batch: max |logit diff| {max_b:.2e}");
    time("head x8", &mut || {
        let refs: Vec<&[f32]> = accs.iter().map(Vec::as_slice).collect();
        net.head_batch(&refs).iter().map(|o| o.raw[0]).sum()
    });
    let mut u = vec![0f32; net.d];
    let t = Instant::now();
    for tv in &toks {
        for tk in tv {
            net.embed(tk, &mut u);
        }
    }
    println!(
    "   embed: {:8.3} us per token; cache misses {} of {}",
        t.elapsed().as_secs_f64() * 1e6 / ntok as f64,
        cache.misses + cache2.misses,
        cache.hits + cache.misses + cache2.hits + cache2.misses
    );
}
