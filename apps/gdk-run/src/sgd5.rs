//! Shader files that keep each container deflate-packed in a record.
//!
//! A record is, back to back: a length byte, the name, a NUL, one kind byte,
//! `u32 n`, the marker `0x000DDCE7`, `u32 n` again, `u32` unpacked size and
//! then `n - 12` bytes of raw deflate. The header tables are not decoded:
//! records are found by the marker and cross-checked by the two equal
//! sizes, and a record whose stream does not inflate to exactly the size it
//! claims is skipped. Nothing here is encrypted.

const MAGIC: &[u8; 4] = b"SGD5";
const MARKER: [u8; 4] = 0x000D_DCE7_u32.to_le_bytes();
/// A container is at most a few MiB; refuse to allocate for more.
const MAX_UNPACKED: usize = 64 << 20;

/// One packed container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Record<'a> {
    /// Offset of the marker in the file.
    pub offset: usize,
    packed: &'a [u8],
    unpacked_size: usize,
}

impl Record<'_> {
    /// The container, or `None` if the stream is corrupt or the wrong size.
    pub(crate) fn unpack(&self) -> Option<Vec<u8>> {
        let out = miniz_oxide::inflate::decompress_to_vec_with_limit(self.packed, MAX_UNPACKED)
            .ok()?;
        (out.len() == self.unpacked_size).then_some(out)
    }
}

/// Whether `file` is, or holds, shader data of this kind.
pub(crate) fn holds_records(file: &[u8]) -> bool {
    memchr::memmem::find(file, MAGIC).is_some()
}

/// Every record in `file`, in file order.
pub(crate) fn records(file: &[u8]) -> impl Iterator<Item = Record<'_>> {
    memchr::memmem::find_iter(file, &MARKER).filter_map(|at| record(file, at))
}

fn record(file: &[u8], at: usize) -> Option<Record<'_>> {
    let word = |o: usize| {
        file.get(o..o + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")) as usize)
    };
    let n = word(at.checked_sub(4)?)?;
    let unpacked_size = word(at + 8)?;
    if word(at + 4)? != n || n < 12 || unpacked_size > MAX_UNPACKED {
        return None;
    }
    Some(Record {
        offset: at,
        packed: file.get(at + 12..at + n)?,
        unpacked_size,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record_bytes(payload: &[u8], claimed: Option<u32>) -> Vec<u8> {
        let packed = miniz_oxide::deflate::compress_to_vec(payload, 6);
        let n = (packed.len() + 12) as u32;
        let mut r = b"\x05name\0\x32".to_vec();
        r.extend_from_slice(&n.to_le_bytes());
        r.extend_from_slice(&MARKER);
        r.extend_from_slice(&n.to_le_bytes());
        r.extend_from_slice(&claimed.unwrap_or(payload.len() as u32).to_le_bytes());
        r.extend_from_slice(&packed);
        r
    }

    #[test]
    fn finds_and_unpacks_records_in_order() {
        let (a, b): (Vec<u8>, Vec<u8>) = (
            (0..5000u32).map(|i| (i % 251) as u8).collect(),
            b"DXBC second".to_vec(),
        );
        let mut file = b"SGD5".to_vec();
        file.extend_from_slice(&[7; 33]);
        file.extend(record_bytes(&a, None));
        file.extend_from_slice(&[9; 5]);
        file.extend(record_bytes(&b, None));
        assert!(holds_records(&file));
        let got: Vec<Vec<u8>> = records(&file).filter_map(|r| r.unpack()).collect();
        assert_eq!(got, [a, b]);
    }

    #[test]
    fn skips_a_record_with_a_wrong_size_or_a_cut_stream() {
        let payload = vec![1u8; 4000];
        let wrong = record_bytes(&payload, Some(3999));
        assert!(records(&wrong).all(|r| r.unpack().is_none()));
        let mut cut = record_bytes(&payload, None);
        cut.truncate(cut.len() - 4);
        assert_eq!(records(&cut).count(), 0);
        assert!(!holds_records(b"not shader data"));
    }
}
