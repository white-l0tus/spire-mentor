//! blake2b digests used by the format.
//!
//! A 64-bit hash is the `u64` whose little-endian bytes are the 8-byte blake2b
//! digest, so its `fixed64` wire bytes equal the digest and [`hex64`] prints
//! what Python's `hashlib.blake2b(digest_size=8).hexdigest()` prints.

use std::fmt::Write as _;

use blake2::digest::consts::{U16, U8};
use blake2::{Blake2b, Digest};

/// Content address of a `BLOB` record: 16-byte blake2b of the content.
pub type BlobHash = [u8; 16];

pub fn hash64(data: &[u8]) -> u64 {
    u64::from_le_bytes(Blake2b::<U8>::digest(data).into())
}

pub fn blob_hash(data: &[u8]) -> BlobHash {
    Blake2b::<U16>::digest(data).into()
}

/// Lowercase hex of `bytes`.
pub(crate) fn hex_bytes(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

pub fn hex64(v: u64) -> String {
    format!("{:016x}", v.swap_bytes())
}

pub fn parse_hex64(s: &str) -> Option<u64> {
    if s.len() != 16 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u64::from_str_radix(s, 16).ok().map(u64::swap_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_python_hashlib() {
        // hashlib.blake2b(b"sts2", digest_size=8 / 16).hexdigest()
        assert_eq!(hex64(hash64(b"sts2")), PY_8);
        assert_eq!(hex_bytes(&blob_hash(b"sts2")), PY_16);
        assert_eq!(parse_hex64(PY_8), Some(hash64(b"sts2")));
        assert_eq!(parse_hex64("xyz"), None);
    }

    const PY_8: &str = "38c614e43b1c4cb2";
    const PY_16: &str = "a451e8b8190f7cc71a5a8e1a0466e11a";
}
