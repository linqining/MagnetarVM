//! Drop-in `[patch.crates-io]` `blake3` crate backed by MagnetarVM's `SYS_BLAKE3_COMPRESS` precompile.

#![no_std]

use magnetar_guest::precompile::Blake3Hasher;

pub const OUT_LEN: usize = 32;
pub const KEY_LEN: usize = 32;
pub const BLOCK_LEN: usize = 64;
pub const CHUNK_LEN: usize = 1024;

/// 32-byte BLAKE3 digest wrapper matching `blake3::Hash`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Hash([u8; OUT_LEN]);

impl Hash {
    #[inline]
    pub const fn from_bytes(bytes: [u8; OUT_LEN]) -> Self {
        Self(bytes)
    }

    #[inline]
    pub const fn as_bytes(&self) -> &[u8; OUT_LEN] {
        &self.0
    }
}

impl From<[u8; OUT_LEN]> for Hash {
    #[inline]
    fn from(bytes: [u8; OUT_LEN]) -> Self {
        Self(bytes)
    }
}

impl From<Hash> for [u8; OUT_LEN] {
    #[inline]
    fn from(hash: Hash) -> Self {
        hash.0
    }
}

impl AsRef<[u8]> for Hash {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl PartialEq<[u8; OUT_LEN]> for Hash {
    #[inline]
    fn eq(&self, other: &[u8; OUT_LEN]) -> bool {
        &self.0 == other
    }
}

/// Drop-in `blake3::OutputReader` for XOF output.
#[derive(Clone)]
pub struct OutputReader {
    hasher: Blake3Hasher,
    pos: usize,
}

impl OutputReader {
    pub fn fill(&mut self, dest: &mut [u8]) {
        if self.pos == 0 {
            self.hasher.finalize_xof(dest);
            self.pos += dest.len();
            return;
        }
        // Simple seekless fallback for small guest XOF reads beyond first fill
        extern crate alloc;
        let total = self.pos + dest.len();
        let mut tmp = alloc::vec![0u8; total];
        self.hasher.finalize_xof(&mut tmp);
        dest.copy_from_slice(&tmp[self.pos..total]);
        self.pos = total;
    }
}

/// Drop-in `blake3::Hasher` backed by `SYS_BLAKE3_COMPRESS`.
#[derive(Clone, Default)]
pub struct Hasher {
    inner: Blake3Hasher,
}

impl Hasher {
    #[inline]
    pub const fn new() -> Self {
        Self {
            inner: Blake3Hasher::new(),
        }
    }

    #[inline]
    pub fn new_keyed(key: &[u8; KEY_LEN]) -> Self {
        Self {
            inner: Blake3Hasher::new_keyed(key),
        }
    }

    #[inline]
    pub fn new_derive_key(context: &str) -> Self {
        Self {
            inner: Blake3Hasher::new_derive_key(context),
        }
    }

    #[inline]
    pub fn update(&mut self, input: &[u8]) -> &mut Self {
        self.inner.update(input);
        self
    }

    #[inline]
    pub fn finalize(&self) -> Hash {
        Hash(self.inner.finalize())
    }

    #[inline]
    pub fn finalize_xof(&self) -> OutputReader {
        OutputReader {
            hasher: self.inner.clone(),
            pos: 0,
        }
    }

    #[inline]
    pub fn reset(&mut self) -> &mut Self {
        self.inner = Blake3Hasher::new();
        self
    }
}

/// One-shot BLAKE3 hash backed by `SYS_BLAKE3_COMPRESS`.
#[inline]
pub fn hash(input: &[u8]) -> Hash {
    Hash(magnetar_guest::precompile::blake3(input))
}

/// One-shot keyed BLAKE3 hash backed by `SYS_BLAKE3_COMPRESS`.
#[inline]
pub fn keyed_hash(key: &[u8; KEY_LEN], input: &[u8]) -> Hash {
    let mut h = Hasher::new_keyed(key);
    h.update(input);
    h.finalize()
}

/// One-shot BLAKE3 key derivation backed by `SYS_BLAKE3_COMPRESS`.
#[inline]
pub fn derive_key(context: &str, key_material: &[u8]) -> [u8; OUT_LEN] {
    let mut h = Hasher::new_derive_key(context);
    h.update(key_material);
    *h.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blake3_patch_matches_official_vectors() {
        assert_eq!(
            hash(b"abc"),
            [
                0x64, 0x37, 0xb3, 0xac, 0x38, 0x46, 0x51, 0x33, 0xff, 0xb6, 0x3b, 0x75, 0x27,
                0x3a, 0x8d, 0xb5, 0x48, 0xc5, 0x58, 0x46, 0x5d, 0x79, 0xdb, 0x03, 0xfd, 0x35,
                0x9c, 0x6c, 0xd5, 0xbd, 0x9d, 0x85,
            ]
        );
        let mut xof = [0u8; 64];
        let mut r = Hasher::new();
        r.update(b"abc");
        r.finalize_xof().fill(&mut xof);
        assert_eq!(&xof[..32], hash(b"abc").as_bytes());
    }
}
