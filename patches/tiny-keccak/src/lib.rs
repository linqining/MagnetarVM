//! Drop-in `[patch.crates-io]` `tiny-keccak` crate backed by MagnetarVM's `SYS_KECCAK_PERMUTE` precompile.

#![no_std]

use magnetar_guest::precompile::keccak_f1600;

/// Direct Keccak-f[1600] permutation backed by `SYS_KECCAK_PERMUTE`.
#[inline]
pub fn keccakf(state: &mut [u64; 25]) {
    keccak_f1600(state);
}

/// Drop-in `tiny_keccak::Hasher` trait.
pub trait Hasher {
    fn update(&mut self, input: &[u8]);
    fn finalize(self, output: &mut [u8]);
}

#[derive(Clone)]
struct Sponge {
    state: [u64; 25],
    rate: usize,
    offset: usize,
    delim: u8,
}

impl Sponge {
    #[inline]
    const fn new(rate: usize, delim: u8) -> Self {
        Self {
            state: [0u64; 25],
            rate,
            offset: 0,
            delim,
        }
    }

    #[inline]
    fn xor_byte(&mut self, idx: usize, val: u8) {
        let word = idx >> 3;
        let shift = (idx & 7) * 8;
        self.state[word] ^= (val as u64) << shift;
    }

    #[inline]
    fn get_byte(&self, idx: usize) -> u8 {
        let word = idx >> 3;
        let shift = (idx & 7) * 8;
        ((self.state[word] >> shift) & 0xff) as u8
    }

    fn absorb(&mut self, input: &[u8]) {
        for &b in input {
            self.xor_byte(self.offset, b);
            self.offset += 1;
            if self.offset == self.rate {
                keccak_f1600(&mut self.state);
                self.offset = 0;
            }
        }
    }

    fn pad_and_squeeze(mut self, mut output: &mut [u8]) {
        self.xor_byte(self.offset, self.delim);
        self.xor_byte(self.rate - 1, 0x80);
        keccak_f1600(&mut self.state);
        while !output.is_empty() {
            let take = output.len().min(self.rate);
            for i in 0..take {
                output[i] = self.get_byte(i);
            }
            output = &mut output[take..];
            if !output.is_empty() {
                keccak_f1600(&mut self.state);
            }
        }
    }
}

/// Ethereum / original Keccak family (`delim = 0x01`).
#[derive(Clone)]
pub struct Keccak(Sponge);

impl Keccak {
    #[inline]
    pub const fn v224() -> Self {
        Self(Sponge::new(144, 0x01))
    }
    #[inline]
    pub const fn v256() -> Self {
        Self(Sponge::new(136, 0x01))
    }
    #[inline]
    pub const fn v384() -> Self {
        Self(Sponge::new(104, 0x01))
    }
    #[inline]
    pub const fn v512() -> Self {
        Self(Sponge::new(72, 0x01))
    }
}

impl Hasher for Keccak {
    #[inline]
    fn update(&mut self, input: &[u8]) {
        self.0.absorb(input);
    }
    #[inline]
    fn finalize(self, output: &mut [u8]) {
        self.0.pad_and_squeeze(output);
    }
}

/// NIST FIPS 202 SHA-3 family (`delim = 0x06`).
#[derive(Clone)]
pub struct Sha3(Sponge);

impl Sha3 {
    #[inline]
    pub const fn v224() -> Self {
        Self(Sponge::new(144, 0x06))
    }
    #[inline]
    pub const fn v256() -> Self {
        Self(Sponge::new(136, 0x06))
    }
    #[inline]
    pub const fn v384() -> Self {
        Self(Sponge::new(104, 0x06))
    }
    #[inline]
    pub const fn v512() -> Self {
        Self(Sponge::new(72, 0x06))
    }
}

impl Hasher for Sha3 {
    #[inline]
    fn update(&mut self, input: &[u8]) {
        self.0.absorb(input);
    }
    #[inline]
    fn finalize(self, output: &mut [u8]) {
        self.0.pad_and_squeeze(output);
    }
}

/// NIST FIPS 202 SHAKE XOF family (`delim = 0x1f`).
#[derive(Clone)]
pub struct Shake(Sponge);

impl Shake {
    #[inline]
    pub const fn v128() -> Self {
        Self(Sponge::new(168, 0x1f))
    }
    #[inline]
    pub const fn v256() -> Self {
        Self(Sponge::new(136, 0x1f))
    }
}

impl Hasher for Shake {
    #[inline]
    fn update(&mut self, input: &[u8]) {
        self.0.absorb(input);
    }
    #[inline]
    fn finalize(self, output: &mut [u8]) {
        self.0.pad_and_squeeze(output);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keccak256_and_sha3_256_match_official_vectors() {
        // Ethereum Keccak256("") = c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470
        let mut out = [0u8; 32];
        Keccak::v256().finalize(&mut out);
        assert_eq!(
            out,
            [
                0xc5, 0xd2, 0x46, 0x01, 0x86, 0xf7, 0x23, 0x3c, 0x92, 0x7e, 0x7d, 0xb2, 0xdc,
                0xc7, 0x03, 0xc0, 0xe5, 0x00, 0xb6, 0x53, 0xca, 0x82, 0x27, 0x3b, 0x7b, 0xfa,
                0xd8, 0x04, 0x5d, 0x85, 0xa4, 0x70,
            ]
        );
        // NIST SHA3-256("abc") = 3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532
        let mut h = Sha3::v256();
        h.update(b"abc");
        h.finalize(&mut out);
        assert_eq!(
            out,
            [
                0x3a, 0x98, 0x5d, 0xa7, 0x4f, 0xe2, 0x25, 0xb2, 0x04, 0x5c, 0x17, 0x2d, 0x6b,
                0xd3, 0x90, 0xbd, 0x85, 0x5f, 0x08, 0x6e, 0x3e, 0x9d, 0x52, 0x5b, 0x46, 0xbf,
                0xe2, 0x45, 0x11, 0x43, 0x15, 0x32,
            ]
        );
    }
}
