//! Drop-in `[patch.crates-io]` `sha2` crate backed by MagnetarVM's `SYS_SHA256_COMPRESS` precompile.

#![no_std]

use core::ops::Deref;
use magnetar_guest::precompile::Sha256Hasher;
use magnetar_guest::syscall::sys_sha256_compress;

/// Fixed 32-byte digest output compatible with `GenericArray<u8, U32>` ergonomics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Output([u8; 32]);

impl Output {
    #[inline]
    pub const fn as_slice(&self) -> &[u8] {
        &self.0
    }
}

impl Deref for Output {
    type Target = [u8; 32];
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<[u8]> for Output {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl From<Output> for [u8; 32] {
    #[inline]
    fn from(o: Output) -> Self {
        o.0
    }
}

impl From<[u8; 32]> for Output {
    #[inline]
    fn from(b: [u8; 32]) -> Self {
        Self(b)
    }
}

impl PartialEq<[u8; 32]> for Output {
    #[inline]
    fn eq(&self, other: &[u8; 32]) -> bool {
        &self.0 == other
    }
}

impl PartialEq<[u8]> for Output {
    #[inline]
    fn eq(&self, other: &[u8]) -> bool {
        self.0.as_slice() == other
    }
}

/// Minimal drop-in `Digest` trait matching `sha2::Digest`.
pub trait Digest: Sized + Default {
    fn new() -> Self {
        Self::default()
    }
    fn update(&mut self, data: impl AsRef<[u8]>);
    fn chain_update(mut self, data: impl AsRef<[u8]>) -> Self {
        self.update(data);
        self
    }
    fn finalize(self) -> Output;
    fn finalize_reset(&mut self) -> Output;
    fn reset(&mut self);
    fn digest(data: impl AsRef<[u8]>) -> Output {
        let mut h = Self::new();
        h.update(data);
        h.finalize()
    }
}

/// Hardware-accelerated SHA-256 hasher delegating every 64-byte compression to `SYS_SHA256_COMPRESS`.
#[derive(Clone, Default)]
pub struct Sha256 {
    inner: Sha256Hasher,
}

impl Sha256 {
    #[inline]
    pub const fn new() -> Self {
        Self {
            inner: Sha256Hasher::new(),
        }
    }
}

impl Digest for Sha256 {
    #[inline]
    fn update(&mut self, data: impl AsRef<[u8]>) {
        self.inner.update(data.as_ref());
    }

    #[inline]
    fn finalize(self) -> Output {
        Output(self.inner.finalize())
    }

    #[inline]
    fn finalize_reset(&mut self) -> Output {
        let h = core::mem::take(&mut self.inner);
        Output(h.finalize())
    }

    #[inline]
    fn reset(&mut self) {
        self.inner = Sha256Hasher::new();
    }
}

/// Low-level `sha2::compress256` function backed by `SYS_SHA256_COMPRESS`.
#[inline]
pub fn compress256(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    for block in blocks {
        sys_sha256_compress(state, block);
    }
}

pub mod digest {
    pub use super::{Digest, Output};
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_patch_matches_nist_vectors() {
        let d = Sha256::digest(b"abc");
        assert_eq!(
            d,
            [
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d,
                0xae, 0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10,
                0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
            ]
        );
        let mut h = Sha256::new();
        h.update(b"a");
        h.update(b"bc");
        let out = h.finalize_reset();
        assert_eq!(out, d);
        let empty = h.finalize();
        assert_eq!(
            empty,
            [
                0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99,
                0x6f, 0xb9, 0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95,
                0x99, 0x1b, 0x78, 0x52, 0xb8, 0x55,
            ]
        );
    }
}
