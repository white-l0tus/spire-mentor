//! Little-endian integers and minimal unsigned LEB128.

use crate::error::{Error, Result};

pub(crate) fn put_uvarint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

pub(crate) fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    put_uvarint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

/// Bounds-checked reader over one record.
pub(crate) struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub(crate) fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.remaining() {
            return Err(Error::invalid(format!(
                "record ends early: need {n} bytes, {} left",
                self.remaining()
            )));
        }
        let out = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }

    pub(crate) fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut out = [0; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }

    pub(crate) fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }

    pub(crate) fn u16le(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    pub(crate) fn u32le(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    pub(crate) fn u64le(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    /// Minimal (canonical) LEB128 only, so that decode → encode is the identity.
    pub(crate) fn uvarint(&mut self) -> Result<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = self.u8()?;
            let bits = u64::from(b & 0x7f);
            if shift == 63 && bits > 1 {
                break;
            }
            v |= bits << shift;
            if b & 0x80 == 0 {
                if b == 0 && shift != 0 {
                    return Err(Error::invalid("overlong LEB128"));
                }
                return Ok(v);
            }
        }
        Err(Error::invalid("LEB128 does not fit in 64 bits"))
    }

    pub(crate) fn uvarint32(&mut self) -> Result<u32> {
        u32::try_from(self.uvarint()?).map_err(|_| Error::invalid("LEB128 does not fit in 32 bits"))
    }

    /// A `varint len` + bytes field.
    pub(crate) fn bytes(&mut self) -> Result<&'a [u8]> {
        let n = self.uvarint()?;
        let n = usize::try_from(n).map_err(|_| Error::invalid("length overflow"))?;
        self.take(n)
    }

    /// A count of items that take at least `min_size` bytes each; bounds the
    /// allocation a damaged count could ask for.
    pub(crate) fn count(&mut self, min_size: usize) -> Result<usize> {
        let n = self.uvarint()?;
        match usize::try_from(n) {
            Ok(n) if n <= self.remaining() / min_size => Ok(n),
            _ => Err(Error::invalid(format!("count {n} exceeds the record size"))),
        }
    }

    pub(crate) fn finish(&self) -> Result<()> {
        if self.remaining() != 0 {
            return Err(Error::invalid(format!(
                "{} trailing bytes in record",
                self.remaining()
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leb128_known_values_and_rejects_overlong() {
        for (v, bytes) in [
            (0u64, vec![0u8]),
            (127, vec![127]),
            (128, vec![0x80, 1]),
            (
                u64::MAX,
                vec![255, 255, 255, 255, 255, 255, 255, 255, 255, 1],
            ),
        ] {
            let mut out = Vec::new();
            put_uvarint(&mut out, v);
            assert_eq!(out, bytes);
            assert_eq!(Cursor::new(&bytes).uvarint().unwrap(), v);
        }
        assert!(Cursor::new(&[0x80, 0]).uvarint().is_err());
        assert!(Cursor::new(&[0x80]).uvarint().is_err());
        assert!(
            Cursor::new(&[255, 255, 255, 255, 255, 255, 255, 255, 255, 2])
                .uvarint()
                .is_err()
        );
        assert!(
            Cursor::new(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 1])
                .uvarint()
                .is_err()
        );
    }
}
