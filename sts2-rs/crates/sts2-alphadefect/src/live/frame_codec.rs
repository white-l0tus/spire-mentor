//! The frame lane's bytes: `Observation.Serialize()` (the C# kit's, the same
//! layout as [`Frame::serialize`]) to and from a [`Frame`], and base64.
//!
//! Layout (all little endian, 4-byte words): header (`HEADER_INTS` ints),
//! token ints (`TOK_INTS` per token), token features (`TOK_FEATS`), token
//! privileged features (`TOK_PRIV`), candidate ints (`CAND_INTS`), candidate
//! features (`CAND_FEATS`), and the label byte count, which is 0 on the
//! lane. Header 2 and 3 are the token and candidate counts, so the length
//! is `4 × (34 + 29 × tokens + 19 × candidates + 1)`. Decoding checks the
//! length against the counts and is lossless: [`encode`] of a decoded frame
//! gives the same bytes back.

use fool_alphadefect_adapter::obs::{
    Frame, CAND_FEATS, CAND_INTS, HEADER_INTS, TOK_FEATS, TOK_INTS, TOK_PRIV,
};

/// Words per token record.
pub const TOK_WORDS: usize = TOK_INTS + TOK_FEATS + TOK_PRIV;
/// Words per candidate.
pub const CAND_WORDS: usize = CAND_INTS + CAND_FEATS;
/// Header index of the observation format.
pub const H_FORMAT: usize = 0;
/// Header index of the decision kind.
pub const H_KIND: usize = 1;
/// Header index of the token count.
pub const H_TOKENS: usize = 2;
/// Header index of the candidate count.
pub const H_CANDS: usize = 3;
/// The run's floor.
pub const H_FLOOR: usize = 7;
/// Header index of the in-fight flag (`CombatManager.IsInProgress` with the
/// player in it: 1 in a fight, 0 out of one).
pub const H_IN_FIGHT: usize = 11;
/// Header index of the encoder's running count of keys missing from the vocabulary.
pub const H_VOCAB_MISSING: usize = 14;

/// A copy of `f` (the adapter's `Frame` is not `Clone`): its records and
/// header; the encoder's scratch rows start empty.
#[must_use]
pub fn copy(f: &Frame) -> Frame {
    let mut c = Frame::default();
    c.header = f.header;
    c.ti.clone_from(&f.ti);
    c.tf.clone_from(&f.tf);
    c.tp.clone_from(&f.tp);
    c.ci.clone_from(&f.ci);
    c.cf.clone_from(&f.cf);
    c.xg.clone_from(&f.xg);
    c.xc.clone_from(&f.xc);
    c.tok_base = f.tok_base;
    c.cand_base = f.cand_base;
    c
}

/// The byte length of a frame of `tokens` records and `cands` candidates.
#[must_use]
pub const fn frame_len(tokens: usize, cands: usize) -> usize {
    4 * (HEADER_INTS + TOK_WORDS * tokens + CAND_WORDS * cands + 1)
}

/// Why bytes are not a frame (contract `C-IN-2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodecError {
    /// Not valid base64.
    Base64(String),
    /// Shorter than a header.
    Short(usize),
    /// Negative counts in the header.
    Counts { tokens: i32, cands: i32 },
    /// The byte length does not match the header's counts.
    Length { got: usize, want: usize },
    /// A label section on the lane (it carries none).
    Labels(i32),
}

impl std::fmt::Display for CodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Base64(why) => write!(f, "frame.b64 is not base64 ({why})"),
            Self::Short(n) => write!(f, "{n} bytes is shorter than a frame header"),
            Self::Counts { tokens, cands } => {
                write!(f, "header counts {tokens} tokens, {cands} candidates")
            }
            Self::Length { got, want } => {
                write!(f, "{got} bytes where the header's counts make {want}")
            }
            Self::Labels(n) => write!(f, "a {n}-byte label section (the lane sends 0)"),
        }
    }
}

fn word(b: &[u8], i: usize) -> [u8; 4] {
    [b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]
}

/// The frame `bytes` encode.
///
/// # Errors
///
/// The length does not match the header's counts, or a label section
/// follows ([`CodecError`]).
pub fn decode(bytes: &[u8]) -> Result<Frame, CodecError> {
    if bytes.len() < 4 * HEADER_INTS {
        return Err(CodecError::Short(bytes.len()));
    }
    let int = |i: usize| i32::from_le_bytes(word(bytes, i));
    let (tokens, cands) = (int(H_TOKENS), int(H_CANDS));
    let (Ok(t), Ok(c)) = (usize::try_from(tokens), usize::try_from(cands)) else {
        return Err(CodecError::Counts { tokens, cands });
    };
    let want = frame_len(t, c);
    if bytes.len() != want {
        return Err(CodecError::Length { got: bytes.len(), want });
    }
    let mut f = Frame::default();
    for (i, h) in f.header.iter_mut().enumerate() {
        *h = int(i);
    }
    let mut at = HEADER_INTS;
    let ints = |n: usize, out: &mut Vec<i32>, at: &mut usize| {
        out.clear();
        out.extend((*at..*at + n).map(|i| i32::from_le_bytes(word(bytes, i))));
        *at += n;
    };
    ints(t * TOK_INTS, &mut f.ti, &mut at);
    let floats = |n: usize, out: &mut Vec<f32>, at: &mut usize| {
        out.clear();
        out.extend((*at..*at + n).map(|i| f32::from_le_bytes(word(bytes, i))));
        *at += n;
    };
    floats(t * TOK_FEATS, &mut f.tf, &mut at);
    floats(t * TOK_PRIV, &mut f.tp, &mut at);
    ints(c * CAND_INTS, &mut f.ci, &mut at);
    floats(c * CAND_FEATS, &mut f.cf, &mut at);
    let labels = int(at);
    if labels != 0 {
        return Err(CodecError::Labels(labels));
    }
    Ok(f)
}

/// The bytes of `f` (the inverse of [`decode`]).
#[must_use]
pub fn encode(f: &Frame) -> Vec<u8> {
    f.serialize()
}

/// Standard base64 of `bytes` (padded).
#[must_use]
pub fn b64_encode(bytes: &[u8]) -> String {
    fool_alphadefect_adapter::obs::base64(bytes)
}

/// The bytes of standard base64 `s` (padding optional, no whitespace).
///
/// # Errors
///
/// A character outside the alphabet, or a length no base64 string has.
pub fn b64_decode(s: &str) -> Result<Vec<u8>, CodecError> {
    fn val(c: u8) -> Option<u32> {
        Some(u32::from(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        }))
    }
    let s = s.trim_end_matches('=').as_bytes();
    if s.len() % 4 == 1 {
        return Err(CodecError::Base64(format!("length {}", s.len())));
    }
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    for chunk in s.chunks(4) {
        let mut v = 0u32;
        for (i, &c) in chunk.iter().enumerate() {
            let x = val(c).ok_or_else(|| CodecError::Base64(format!("byte {c:#04x}")))?;
            v |= x << (18 - 6 * i);
        }
        let bytes = [(v >> 16) as u8, (v >> 8) as u8, v as u8];
        out.extend_from_slice(&bytes[..chunk.len() - 1]);
    }
    Ok(out)
}

/// CRC-32 (IEEE 802.3, the zlib and `System.IO.Hashing.Crc32` one).
#[must_use]
pub fn crc32(bytes: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (n, e) in t.iter_mut().enumerate() {
            let mut c = n as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            }
            *e = c;
        }
        t
    });
    !bytes.iter().fold(!0u32, |c, &b| table[((c ^ u32::from(b)) & 0xFF) as usize] ^ (c >> 8))
}

#[cfg(test)]
pub(crate) mod tests_support {
    use super::*;
    use fool_alphadefect_adapter::obs::{Tok, Zone};

    /// A two-record, two-candidate fight frame.
    pub(crate) fn sample() -> Frame {
        let mut f = Frame::default();
        f.header[H_FORMAT] = 27;
        f.header[H_KIND] = 1;
        f.begin();
        f.f[0] = 1.5;
        f.emit(Tok::Global, 7, Zone::None, -1, 2);
        f.begin();
        f.f[3] = -0.25;
        f.p[1] = 0.0;
        f.emit(Tok::Card, 9, Zone::Hand, -1, 0);
        f.cand(2, 1, -1, 0, [0.5; CAND_FEATS]);
        f.cand(1, -1, -1, 0, [0.0; CAND_FEATS]);
        f.header[H_TOKENS] = f.num_tokens() as i32;
        f.header[H_CANDS] = f.num_cands() as i32;
        f
    }
}

#[cfg(test)]
mod tests {
    use super::tests_support::sample;
    use super::*;

    #[test]
    fn a_frame_round_trips_byte_for_byte() {
        let f = sample();
        let bytes = encode(&f);
        assert_eq!(bytes.len(), frame_len(2, 2));
        let g = decode(&bytes).unwrap();
        assert_eq!(g.header, f.header);
        assert_eq!((g.ti.clone(), g.ci.clone()), (f.ti.clone(), f.ci.clone()));
        assert_eq!(encode(&g), bytes);
        let s = b64_encode(&bytes);
        assert_eq!(b64_decode(&s).unwrap(), bytes);
    }

    #[test]
    fn a_length_that_disagrees_with_the_header_is_refused() {
        let mut bytes = encode(&sample());
        bytes.truncate(bytes.len() - 4);
        assert!(matches!(decode(&bytes), Err(CodecError::Length { .. })));
        let mut bytes = encode(&sample());
        let n = bytes.len();
        bytes[n - 4] = 3;
        assert!(matches!(decode(&bytes), Err(CodecError::Labels(3))));
        assert!(matches!(decode(&[0; 8]), Err(CodecError::Short(8))));
    }

    #[test]
    fn base64_and_crc_agree_with_the_standard_vectors() {
        assert_eq!(b64_decode("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(b64_decode("aGVsbG8").unwrap(), b"hello");
        assert_eq!(b64_encode(b"hello"), "aGVsbG8=");
        assert!(b64_decode("a$==").is_err());
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b"hello"), crate::ad_search::crc32(b"hello"));
    }
}
