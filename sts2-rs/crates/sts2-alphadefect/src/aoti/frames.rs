//! Observation frames in a file, one after another, each as an `ADINFER2`
//! request ([`crate::remote`]): little-endian `u32` tokens and candidates,
//! the header, the token and candidate arrays, the tactical block (whose
//! version the file does not say).

use fool_alphadefect_adapter::obs::{
    tac, Frame, CAND_FEATS, CAND_INTS, HEADER_INTS, TOK_FEATS, TOK_INTS,
};

/// Append `f`, which carries its tactical block.
///
/// # Panics
///
/// A frame without the block.
pub fn write(out: &mut Vec<u8>, f: &Frame) {
    let (s, c) = (f.num_tokens(), f.num_cands());
    assert!(
        f.xg.len() == tac::GLOB
            && [tac::CAND, tac::CAND_TURN].iter().any(|w| f.xc.len() == c * w),
        "no tactical block"
    );
    let ints = |out: &mut Vec<u8>, v: &[i32]| v.iter().for_each(|x| out.extend(x.to_le_bytes()));
    let floats = |out: &mut Vec<u8>, v: &[f32]| v.iter().for_each(|x| out.extend(x.to_le_bytes()));
    ints(out, &[s as i32, c as i32]);
    ints(out, &f.header);
    ints(out, &f.ti[f.tok_base * TOK_INTS..]);
    floats(out, &f.tf[f.tok_base * TOK_FEATS..]);
    ints(out, &f.ci[f.cand_base * CAND_INTS..]);
    floats(out, &f.cf[f.cand_base * CAND_FEATS..]);
    floats(out, &f.xg);
    floats(out, &f.xc);
}

/// Every frame in `bytes`, their blocks of version `ver`.
///
/// # Errors
///
/// The file ends inside a frame.
pub fn read(bytes: &[u8], ver: u32) -> Result<Vec<Frame>, String> {
    let mut words = bytes.as_chunks::<4>().0;
    let mut take = |n: usize| -> Result<&[[u8; 4]], String> {
        let (a, b) = words.split_at_checked(n).ok_or("a frame is cut off")?;
        words = b;
        Ok(a)
    };
    let ints = |w: &[[u8; 4]]| w.iter().map(|b| i32::from_le_bytes(*b)).collect::<Vec<_>>();
    let floats = |w: &[[u8; 4]]| w.iter().map(|b| f32::from_le_bytes(*b)).collect::<Vec<_>>();
    let mut out = Vec::new();
    while let Ok(n) = take(2) {
        let (s, c) = (ints(n)[0] as usize, ints(n)[1] as usize);
        let mut f = Frame::default();
        f.header.copy_from_slice(&ints(take(HEADER_INTS)?));
        f.ti = ints(take(s * TOK_INTS)?);
        f.tf = floats(take(s * TOK_FEATS)?);
        f.ci = ints(take(c * CAND_INTS)?);
        f.cf = floats(take(c * CAND_FEATS)?);
        f.xg = floats(take(tac::GLOB)?);
        f.xc = floats(take(c * tac::cand_width(ver))?);
        out.push(f);
    }
    Ok(out)
}
