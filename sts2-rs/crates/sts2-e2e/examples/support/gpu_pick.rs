use std::{
    io::{Read, Write},
    os::unix::net::UnixStream,
};
use sts2_e2e::tokens::TokRow;
pub fn gpu_pick(s: &mut UnixStream, r: &TokRow) -> usize {
    let mut data = Vec::with_capacity(r.cont.len() * 2 + r.cat.len() * 2 + 2048);
    for n in [
        usize::from(r.is_combat),
        r.dtype as usize,
        r.n_tok(),
        r.sctx_lo,
        r.n_sctx,
        r.mem_tok.len(),
        r.cls_tok.len(),
        r.pool_tok.len(),
    ] {
        data.extend((n as u32).to_le_bytes());
    }
    for &v in &r.cat {
        data.extend(v.to_le_bytes());
    }
    for &v in &r.cont {
        data.extend(v.to_le_bytes());
    }
    data.extend(&r.sec);
    data.extend(&r.tok_flags);
    for a in [&r.mem_tok, &r.mem_class, &r.cls_tok] {
        for &v in a {
            data.extend(v.to_le_bytes());
        }
    }
    data.extend(&r.cls_kind);
    for a in [&r.pool_tok, &r.pool_vid, &r.pool_w] {
        for &v in a {
            data.extend(v.to_le_bytes());
        }
    }
    s.write_all(&(data.len() as u32).to_le_bytes()).unwrap();
    s.write_all(&data).unwrap();
    let mut resp = [0; 4];
    s.read_exact(&mut resp).unwrap();
    let a = u32::from_le_bytes(resp) as usize;
    assert!(a < r.cls_tok.len());
    a
}
