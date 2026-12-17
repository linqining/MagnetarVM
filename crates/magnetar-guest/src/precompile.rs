//! Safe wrappers around MagnetarVM hardware-accelerated cryptographic precompiles.

use crate::syscall::{
    sys_gf128_dot16, sys_gf128_mul, sys_keccak_permute, sys_mul32_8, sys_ntt_bfly8,
    sys_sha256_compress,
};

const SHA256_IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
    0x5be0cd19,
];

/// Streaming SHA-256 hasher backed by MagnetarVM's `SYS_SHA256_COMPRESS` precompile.
#[derive(Clone)]
pub struct Sha256Hasher {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256Hasher {
    #[inline]
    pub const fn new() -> Self {
        Self {
            state: SHA256_IV,
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                sys_sha256_compress(&mut self.state, &self.buf);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().unwrap();
            sys_sha256_compress(&mut self.state, block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            sys_sha256_compress(&mut self.state, &self.buf);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        sys_sha256_compress(&mut self.state, &self.buf);

        let mut out = [0u8; 32];
        for (i, &w) in self.state.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }
}

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute SHA-256 over `data` using `SYS_SHA256_COMPRESS`.
#[inline]
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256Hasher::new();
    h.update(data);
    h.finalize()
}

/// Apply Keccak-f[1600] in place using `SYS_KECCAK_PERMUTE`.
#[inline]
pub fn keccak_f1600(state: &mut [u64; 25]) {
    sys_keccak_permute(state);
}

/// Multiply two `GF(2^128)` elements (`[lo, hi]`) using `SYS_GF128_MUL`.
#[inline]
pub fn gf128_mul(mut a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
    sys_gf128_mul(&mut a, &b);
    a
}

/// Accumulate a 16-element `GF(2^128)` inner product into `acc` using `SYS_GF128_DOT16`.
#[inline]
pub fn gf128_dot16(acc: &mut [u64; 2], a: &[[u64; 2]; 16], b: &[[u64; 2]; 16]) {
    sys_gf128_dot16(acc, a, b);
}

/// Compute 8 unsigned `32 x 32 -> 64`-bit products (`out[i] = (a[i] as u64) * (b[i] as u64)`)
/// using `SYS_MUL32_8`.
#[inline]
pub fn mul32_8(out: &mut [u64; 8], a: &[u32; 8], b: &[u32; 8]) {
    sys_mul32_8(out, a, b);
}

/// Compute 8 fused 28-bit Solinas NTT butterflies via `SYS_NTT_BFLY8`.
#[inline]
pub fn ntt_bfly8(out: &mut [u64; 8], u: &[u32; 8], b: &[u32; 8], z_and_limb: &[u64; 5]) {
    sys_ntt_bfly8(out, u, b, z_and_limb);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_abc() {
        assert_eq!(
            sha256(b"abc"),
            [
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d,
                0xae, 0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10,
                0xff, 0x61, 0xf2, 0x00, 0x15, 0xad
            ]
        );
    }

    #[test]
    fn keccak_matches_nist_zero_state() {
        let mut st = [0u64; 25];
        keccak_f1600(&mut st);
        assert_eq!(st[0], 0xf1258f7940e1dde7);
        assert_eq!(st[1], 0x84d5ccf933c0478a);
        assert_eq!(st[24], 0xeaf1ff7b5ceca249);
    }

    #[test]
    fn gf128_mul_and_dot16_work() {
        let x = [0, 1u64 << 63]; // X^127
        let prod = gf128_mul(x, [2, 0]); // X^128 = X^7 + X^2 + X + 1 = 0x87
        assert_eq!(prod, [0x87, 0]);

        let mut acc = [0u64; 2];
        let mut a = [[0u64; 2]; 16];
        let mut b = [[0u64; 2]; 16];
        a[0] = x;
        b[0] = [2, 0];
        gf128_dot16(&mut acc, &a, &b);
        assert_eq!(acc, [0x87, 0]);
    }
}
