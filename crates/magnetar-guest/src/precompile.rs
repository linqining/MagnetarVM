//! Safe wrappers around MagnetarVM hardware-accelerated cryptographic precompiles.

use crate::syscall::{
    sys_blake3_compress, sys_gf128_dot16, sys_gf128_mul, sys_gfb254_mul, sys_keccak_permute,
    sys_m31_mul8, sys_m31_mul8_words, sys_mul32_8, sys_ntt_bfly8, sys_sha256_compress,
    sys_uint256_modmul, sys_uint256_modsqr,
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

/// Compute 8 Mersenne-31 (`P = 2^31 - 1`) modular products via `SYS_M31_MUL8`.
#[inline]
pub fn m31_mul8(out: &mut [u32; 8], a: &[u32; 8], b: &[u32; 8]) {
    sys_m31_mul8(out, a, b);
}

/// Zero-copy word-packed 8-lane Mersenne-31 modular multiply via `SYS_M31_MUL8`.
#[inline]
pub fn m31_mul8_words(out: &mut [u64; 4], a: &[u64; 4], b: &[u64; 4]) {
    sys_m31_mul8_words(out, a, b);
}

/// Multiply two `GF(2^254) = GF(2^127)[u] / (1 + u + u^2)` elements (`[a0_lo, a0_hi, a1_lo, a1_hi]`)
/// via MagnetarVM's native zero-`s1` `SYS_GFB254_MUL` precompile.
#[inline]
pub fn gfb254_mul(mut a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    sys_gfb254_mul(&mut a, &b);
    a
}

/// Compute 256-bit unsigned modular multiplication `(a * b) mod m` (4 x `u64` LE limbs)
/// using MagnetarVM's `SYS_UINT256_MODMUL` precompile.
#[inline]
pub fn uint256_modmul(mut a: [u64; 4], b: [u64; 4], m: [u64; 4]) -> [u64; 4] {
    sys_uint256_modmul(&mut a, &b, &m);
    a
}

/// Zero-copy by-reference 256-bit modular multiplication `(a * *b) mod *m` (avoids copying
/// `.rodata` constants `b` and `m` onto the stack on every precompile call).
#[inline]
pub fn uint256_modmul_ref(mut a: [u64; 4], b: &[u64; 4], m: &[u64; 4]) -> [u64; 4] {
    sys_uint256_modmul(&mut a, b, m);
    a
}

/// Zero-copy in-place 256-bit modular squaring `(a * a) mod *m` (`a0 == a1`).
#[inline]
pub fn uint256_modsqr_ref(mut a: [u64; 4], m: &[u64; 4]) -> [u64; 4] {
    sys_uint256_modsqr(&mut a, m);
    a
}

const BLAKE3_IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];
const BLAKE3_CHUNK_LEN: usize = 1024;
const BLAKE3_BLOCK_LEN: usize = 64;
const BLAKE3_FLAG_CHUNK_START: u32 = 1 << 0;
const BLAKE3_FLAG_CHUNK_END: u32 = 1 << 1;
const BLAKE3_FLAG_PARENT: u32 = 1 << 2;
const BLAKE3_FLAG_ROOT: u32 = 1 << 3;
const BLAKE3_FLAG_KEYED_HASH: u32 = 1 << 4;
const BLAKE3_FLAG_DERIVE_KEY_CONTEXT: u32 = 1 << 5;
const BLAKE3_FLAG_DERIVE_KEY_MATERIAL: u32 = 1 << 6;

#[inline]
fn blake3_words_from_le_bytes(block: &[u8; 64]) -> [u32; 16] {
    let mut out = [0u32; 16];
    for i in 0..16 {
        out[i] = u32::from_le_bytes([
            block[4 * i],
            block[4 * i + 1],
            block[4 * i + 2],
            block[4 * i + 3],
        ]);
    }
    out
}

#[inline]
fn blake3_compress_cv(
    cv: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut state = [0u32; 16];
    state[0..8].copy_from_slice(cv);
    state[8..12].copy_from_slice(&BLAKE3_IV[0..4]);
    state[12] = counter as u32;
    state[13] = (counter >> 32) as u32;
    state[14] = block_len;
    state[15] = flags;
    sys_blake3_compress(&mut state, block_words);
    state
}

#[derive(Clone)]
struct Blake3Output {
    input_cv: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl Blake3Output {
    #[inline]
    fn chaining_value(&self) -> [u32; 8] {
        let full = blake3_compress_cv(
            &self.input_cv,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        );
        let mut out = [0u32; 8];
        out.copy_from_slice(&full[0..8]);
        out
    }

    fn root_output_bytes(&self, out_slice: &mut [u8]) {
        let mut output_block_counter = 0u64;
        for chunk in out_slice.chunks_mut(64) {
            let words = blake3_compress_cv(
                &self.input_cv,
                &self.block_words,
                output_block_counter,
                self.block_len,
                self.flags | BLAKE3_FLAG_ROOT,
            );
            let mut offset = 0usize;
            for &w in &words {
                if offset >= chunk.len() {
                    break;
                }
                let bytes = w.to_le_bytes();
                let take = (chunk.len() - offset).min(4);
                chunk[offset..offset + take].copy_from_slice(&bytes[..take]);
                offset += take;
            }
            output_block_counter += 1;
        }
    }
}

#[derive(Clone)]
struct Blake3ChunkState {
    cv: [u32; 8],
    chunk_counter: u64,
    buf: [u8; BLAKE3_BLOCK_LEN],
    buf_len: u8,
    blocks_compressed: u8,
    flags: u32,
}

impl Blake3ChunkState {
    #[inline]
    const fn new(key_words: [u32; 8], chunk_counter: u64, flags: u32) -> Self {
        Self {
            cv: key_words,
            chunk_counter,
            buf: [0u8; BLAKE3_BLOCK_LEN],
            buf_len: 0,
            blocks_compressed: 0,
            flags,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        BLAKE3_BLOCK_LEN * (self.blocks_compressed as usize) + (self.buf_len as usize)
    }

    #[inline]
    fn start_flag(&self) -> u32 {
        if self.blocks_compressed == 0 {
            BLAKE3_FLAG_CHUNK_START
        } else {
            0
        }
    }

    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if (self.buf_len as usize) == BLAKE3_BLOCK_LEN {
                let block_words = blake3_words_from_le_bytes(&self.buf);
                let out = blake3_compress_cv(
                    &self.cv,
                    &block_words,
                    self.chunk_counter,
                    BLAKE3_BLOCK_LEN as u32,
                    self.flags | self.start_flag(),
                );
                self.cv.copy_from_slice(&out[0..8]);
                self.blocks_compressed += 1;
                self.buf = [0u8; BLAKE3_BLOCK_LEN];
                self.buf_len = 0;
            }
            let want = BLAKE3_BLOCK_LEN - (self.buf_len as usize);
            let take = want.min(input.len());
            self.buf[self.buf_len as usize..self.buf_len as usize + take]
                .copy_from_slice(&input[..take]);
            self.buf_len += take as u8;
            input = &input[take..];
        }
    }

    fn output(&self) -> Blake3Output {
        Blake3Output {
            input_cv: self.cv,
            block_words: blake3_words_from_le_bytes(&self.buf),
            counter: self.chunk_counter,
            block_len: self.buf_len as u32,
            flags: self.flags | self.start_flag() | BLAKE3_FLAG_CHUNK_END,
        }
    }
}

#[inline]
fn blake3_parent_output(
    left_cv: [u32; 8],
    right_cv: [u32; 8],
    key_words: [u32; 8],
    flags: u32,
) -> Blake3Output {
    let mut block_words = [0u32; 16];
    block_words[0..8].copy_from_slice(&left_cv);
    block_words[8..16].copy_from_slice(&right_cv);
    Blake3Output {
        input_cv: key_words,
        block_words,
        counter: 0,
        block_len: BLAKE3_BLOCK_LEN as u32,
        flags: BLAKE3_FLAG_PARENT | flags,
    }
}

/// Full streaming BLAKE3 hasher (supporting arbitrary multi-chunk inputs, keyed hashing,
/// key derivation, and arbitrary-length XOF output) backed by `SYS_BLAKE3_COMPRESS`.
#[derive(Clone)]
pub struct Blake3Hasher {
    chunk_state: Blake3ChunkState,
    key_words: [u32; 8],
    cv_stack: [[u32; 8]; 54],
    cv_stack_len: u8,
    flags: u32,
}

impl Blake3Hasher {
    #[inline]
    pub const fn new() -> Self {
        Self::new_internal(BLAKE3_IV, 0)
    }

    #[inline]
    pub fn new_keyed(key: &[u8; 32]) -> Self {
        let mut kw = [0u32; 8];
        for i in 0..8 {
            kw[i] = u32::from_le_bytes([
                key[4 * i],
                key[4 * i + 1],
                key[4 * i + 2],
                key[4 * i + 3],
            ]);
        }
        Self::new_internal(kw, BLAKE3_FLAG_KEYED_HASH)
    }

    pub fn new_derive_key(context: &str) -> Self {
        let mut ctx_hasher = Self::new_internal(BLAKE3_IV, BLAKE3_FLAG_DERIVE_KEY_CONTEXT);
        ctx_hasher.update(context.as_bytes());
        let ctx_key = ctx_hasher.finalize();
        let mut kw = [0u32; 8];
        for i in 0..8 {
            kw[i] = u32::from_le_bytes([
                ctx_key[4 * i],
                ctx_key[4 * i + 1],
                ctx_key[4 * i + 2],
                ctx_key[4 * i + 3],
            ]);
        }
        Self::new_internal(kw, BLAKE3_FLAG_DERIVE_KEY_MATERIAL)
    }

    #[inline]
    const fn new_internal(key_words: [u32; 8], flags: u32) -> Self {
        Self {
            chunk_state: Blake3ChunkState::new(key_words, 0, flags),
            key_words,
            cv_stack: [[0u32; 8]; 54],
            cv_stack_len: 0,
            flags,
        }
    }

    fn push_stack(&mut self, cv: [u32; 8]) {
        self.cv_stack[self.cv_stack_len as usize] = cv;
        self.cv_stack_len += 1;
    }

    fn pop_stack(&mut self) -> [u32; 8] {
        self.cv_stack_len -= 1;
        self.cv_stack[self.cv_stack_len as usize]
    }

    fn add_chunk_chaining_value(&mut self, mut new_cv: [u32; 8], mut total_chunks: u64) {
        while (total_chunks & 1) == 0 {
            let left = self.pop_stack();
            new_cv = blake3_parent_output(left, new_cv, self.key_words, self.flags).chaining_value();
            total_chunks >>= 1;
        }
        self.push_stack(new_cv);
    }

    pub fn update(&mut self, mut input: &[u8]) -> &mut Self {
        while !input.is_empty() {
            if self.chunk_state.len() == BLAKE3_CHUNK_LEN {
                let chunk_cv = self.chunk_state.output().chaining_value();
                let total_chunks = self.chunk_state.chunk_counter + 1;
                self.add_chunk_chaining_value(chunk_cv, total_chunks);
                self.chunk_state = Blake3ChunkState::new(self.key_words, total_chunks, self.flags);
            }
            let want = BLAKE3_CHUNK_LEN - self.chunk_state.len();
            let take = want.min(input.len());
            self.chunk_state.update(&input[..take]);
            input = &input[take..];
        }
        self
    }

    pub fn finalize(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        self.finalize_xof(&mut out);
        out
    }

    pub fn finalize_xof(&self, out_slice: &mut [u8]) {
        let mut output = self.chunk_state.output();
        let mut parent_nodes_remaining = self.cv_stack_len as usize;
        while parent_nodes_remaining > 0 {
            parent_nodes_remaining -= 1;
            output = blake3_parent_output(
                self.cv_stack[parent_nodes_remaining],
                output.chaining_value(),
                self.key_words,
                self.flags,
            );
        }
        output.root_output_bytes(out_slice);
    }
}

impl Default for Blake3Hasher {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute a 32-byte BLAKE3 digest over `data` using `SYS_BLAKE3_COMPRESS`.
#[inline]
pub fn blake3(data: &[u8]) -> [u8; 32] {
    let mut h = Blake3Hasher::new();
    h.update(data);
    h.finalize()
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

    #[test]
    fn blake3_matches_official_vectors_single_and_multichunk() {
        // Official BLAKE3("") test vector
        assert_eq!(
            blake3(b""),
            [
                0xaf, 0x13, 0x49, 0xb9, 0xf5, 0xf9, 0xa1, 0xa6, 0xa0, 0x40, 0x4d, 0xea, 0x36,
                0xdc, 0xc9, 0x49, 0x9b, 0xcb, 0x25, 0xc9, 0xad, 0xc1, 0x12, 0xb7, 0xcc, 0x9a,
                0x93, 0xca, 0xe4, 0x1f, 0x32, 0x62,
            ]
        );
        // Official BLAKE3("abc")
        assert_eq!(
            blake3(b"abc"),
            [
                0x64, 0x37, 0xb3, 0xac, 0x38, 0x46, 0x51, 0x33, 0xff, 0xb6, 0x3b, 0x75, 0x27,
                0x3a, 0x8d, 0xb5, 0x48, 0xc5, 0x58, 0x46, 0x5d, 0x79, 0xdb, 0x03, 0xfd, 0x35,
                0x9c, 0x6c, 0xd5, 0xbd, 0x9d, 0x85,
            ]
        );
        // Official BLAKE3 test vector for input_len = 65 (2 blocks), 1025 (2 chunks), 2049 (3 chunks)
        let mut buf = [0u8; 2049];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        assert_eq!(
            blake3(&buf[..65]),
            [
                0xde, 0x1e, 0x5f, 0xa0, 0xbe, 0x70, 0xdf, 0x6d, 0x2b, 0xe8, 0xff, 0xfd, 0x0e,
                0x99, 0xce, 0xaa, 0x8e, 0xb6, 0xe8, 0xc9, 0x3a, 0x63, 0xf2, 0xd8, 0xd1, 0xc3,
                0x0e, 0xcb, 0x6b, 0x26, 0x3d, 0xee,
            ]
        );
        assert_eq!(
            blake3(&buf[..1025]),
            [
                0xd0, 0x02, 0x78, 0xae, 0x47, 0xeb, 0x27, 0xb3, 0x4f, 0xae, 0xcf, 0x67, 0xb4,
                0xfe, 0x26, 0x3f, 0x82, 0xd5, 0x41, 0x29, 0x16, 0xc1, 0xff, 0xd9, 0x7c, 0x8c,
                0xb7, 0xfb, 0x81, 0x4b, 0x84, 0x44,
            ]
        );
        assert_eq!(
            blake3(&buf),
            [
                0x5f, 0x4d, 0x72, 0xf4, 0x0d, 0x7a, 0x5f, 0x82, 0xb1, 0x5c, 0xa2, 0xb2, 0xe4,
                0x4b, 0x1d, 0xe3, 0xc2, 0xef, 0x86, 0xc4, 0x26, 0xc9, 0x5c, 0x1a, 0xf0, 0xb6,
                0x87, 0x95, 0x22, 0x56, 0x30, 0x30,
            ]
        );
        // Streaming update matches one-shot
        let mut h = Blake3Hasher::new();
        h.update(&buf[..37]);
        h.update(&buf[37..1100]);
        h.update(&buf[1100..]);
        assert_eq!(h.finalize(), blake3(&buf));
    }

    #[test]
    fn uint256_modmul_matches_curve_primes() {
        let secp_p: [u64; 4] = [
            0xFFFF_FFFE_FFFF_FC2F,
            0xFFFF_FFFF_FFFF_FFFF,
            0xFFFF_FFFF_FFFF_FFFF,
            0xFFFF_FFFF_FFFF_FFFF,
        ];
        let a = [secp_p[0] - 2, secp_p[1], secp_p[2], secp_p[3]];
        let b = [secp_p[0] - 3, secp_p[1], secp_p[2], secp_p[3]];
        assert_eq!(uint256_modmul(a, b, secp_p), [6, 0, 0, 0]);
    }
}
