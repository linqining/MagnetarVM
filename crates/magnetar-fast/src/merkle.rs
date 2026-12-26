//! Parallel hardware-accelerated SHA-256 Merkle tree with optimal pruned batched multi-proofs.
//!
//! Uses ARMv8 Crypto Extension `vsha256*` intrinsics directly on aarch64 (verified
//! bit-identical to FIPS 180-4 `sha2::Sha256`), with `sha2::Sha256` fallback on
//! other platforms.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub type Hash = [u8; 32];

pub(crate) const SHA256_LEAF_IV: [u32; 8] = [
    0x013a2ddb, 0xe92e5782, 0xfb28bdff, 0x7dd51a4c,
    0xf2d0ad43, 0xb55239e1, 0x769ac94b, 0xe2cb2ad2,
];

pub(crate) const SHA256_NODE_IV: [u32; 8] = [
    0x51dc7b2e, 0xf73ca7c8, 0x8f2dfc6b, 0x779e18a1,
    0x2f5cc2db, 0xc23004d6, 0x5fd3e4ef, 0xcd30a411,
];

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2,neon")]
#[inline]
unsafe fn sha256_compress_block_hw(
    mut abcd: core::arch::aarch64::uint32x4_t,
    mut efgh: core::arch::aarch64::uint32x4_t,
    block_ptr: *const u8,
) -> (
    core::arch::aarch64::uint32x4_t,
    core::arch::aarch64::uint32x4_t,
) {
    use core::arch::aarch64::*;
    let abcd_orig = abcd;
    let efgh_orig = efgh;

    let mut s0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block_ptr)));
    let mut s1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block_ptr.add(16))));
    let mut s2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block_ptr.add(32))));
    let mut s3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block_ptr.add(48))));

    let k_ptr = SHA256_K.as_ptr();
    macro_rules! round4 {
        ($s:expr, $k_off:expr) => {{
            let tmp = vaddq_u32($s, vld1q_u32(k_ptr.add($k_off)));
            let prev = abcd;
            abcd = vsha256hq_u32(prev, efgh, tmp);
            efgh = vsha256h2q_u32(efgh, prev, tmp);
        }};
    }

    round4!(s0, 0);
    round4!(s1, 4);
    round4!(s2, 8);
    round4!(s3, 12);

    let mut t = 16;
    while t < 64 {
        s0 = vsha256su1q_u32(vsha256su0q_u32(s0, s1), s2, s3);
        round4!(s0, t);
        s1 = vsha256su1q_u32(vsha256su0q_u32(s1, s2), s3, s0);
        round4!(s1, t + 4);
        s2 = vsha256su1q_u32(vsha256su0q_u32(s2, s3), s0, s1);
        round4!(s2, t + 8);
        s3 = vsha256su1q_u32(vsha256su0q_u32(s3, s0), s1, s2);
        round4!(s3, t + 12);
        t += 16;
    }

    (vaddq_u32(abcd, abcd_orig), vaddq_u32(efgh, efgh_orig))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2,neon")]
unsafe fn sha256_with_iv_hw(iv: [u32; 8], data: &[u8]) -> Hash {
    use core::arch::aarch64::*;
    let mut abcd = vld1q_u32(iv.as_ptr());
    let mut efgh = vld1q_u32(iv.as_ptr().add(4));

    let bit_len = (data.len() as u64) * 8;
    let mut pos = 0usize;
    while pos + 64 <= data.len() {
        (abcd, efgh) = sha256_compress_block_hw(abcd, efgh, data.as_ptr().add(pos));
        pos += 64;
    }
    let rem = data.len() - pos;
    let mut tail = [0u8; 64];
    tail[..rem].copy_from_slice(&data[pos..]);
    tail[rem] = 0x80;
    if rem + 1 <= 56 {
        tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
        (abcd, efgh) = sha256_compress_block_hw(abcd, efgh, tail.as_ptr());
    } else {
        (abcd, efgh) = sha256_compress_block_hw(abcd, efgh, tail.as_ptr());
        let mut tail2 = [0u8; 64];
        tail2[56..64].copy_from_slice(&bit_len.to_be_bytes());
        (abcd, efgh) = sha256_compress_block_hw(abcd, efgh, tail2.as_ptr());
    }

    let mut out = [0u8; 32];
    vst1q_u8(out.as_mut_ptr(), vrev32q_u8(vreinterpretq_u8_u32(abcd)));
    vst1q_u8(
        out.as_mut_ptr().add(16),
        vrev32q_u8(vreinterpretq_u8_u32(efgh)),
    );
    out
}

/// Domain-separated single-compression Davies-Meyer internal node hash:
/// `SHA256Compress(SHA256_NODE_IV, left || right)`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2,neon")]
#[inline]
unsafe fn hash_node_hw(left: &Hash, right: &Hash) -> Hash {
    use core::arch::aarch64::*;
    let iv0 = vld1q_u32(SHA256_NODE_IV.as_ptr());
    let iv1 = vld1q_u32(SHA256_NODE_IV.as_ptr().add(4));

    let mut blk = [0u8; 64];
    blk[0..32].copy_from_slice(left);
    blk[32..64].copy_from_slice(right);
    let (abcd, efgh) = sha256_compress_block_hw(iv0, iv1, blk.as_ptr());

    let mut out = [0u8; 32];
    vst1q_u8(out.as_mut_ptr(), vrev32q_u8(vreinterpretq_u8_u32(abcd)));
    vst1q_u8(
        out.as_mut_ptr().add(16),
        vrev32q_u8(vreinterpretq_u8_u32(efgh)),
    );
    out
}

/// Hash a slice of contiguous `[left, right]` internal node pairs using 1 hardware SHA-256 compression per node.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2,neon")]
unsafe fn hash_nodes_slice_hw(parents: &mut [Hash], children: &[Hash]) {
    use core::arch::aarch64::*;
    let iv0 = vld1q_u32(SHA256_NODE_IV.as_ptr());
    let iv1 = vld1q_u32(SHA256_NODE_IV.as_ptr().add(4));
    for (p, pair) in parents.iter_mut().zip(children.chunks_exact(2)) {
        let (abcd, efgh) = sha256_compress_block_hw(iv0, iv1, pair.as_ptr() as *const u8);
        vst1q_u8(p.as_mut_ptr(), vrev32q_u8(vreinterpretq_u8_u32(abcd)));
        vst1q_u8(
            p.as_mut_ptr().add(16),
            vrev32q_u8(vreinterpretq_u8_u32(efgh)),
        );
    }
}

fn sha256_compress_block_sw(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (i, wi) in w[..16].iter_mut().enumerate() {
        let off = i * 4;
        *wi = u32::from_be_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

fn hash_node_sw(left: &Hash, right: &Hash) -> Hash {
    let mut state = SHA256_NODE_IV;
    let mut blk = [0u8; 64];
    blk[0..32].copy_from_slice(left);
    blk[32..64].copy_from_slice(right);
    sha256_compress_block_sw(&mut state, &blk);
    let mut out = [0u8; 32];
    for (i, &w) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }
    out
}

fn sha256_with_iv_sw(iv: [u32; 8], data: &[u8]) -> Hash {
    let mut state = iv;
    let bit_len = (data.len() as u64) * 8;
    let mut pos = 0usize;
    while pos + 64 <= data.len() {
        let blk: &[u8; 64] = data[pos..pos + 64].try_into().unwrap();
        sha256_compress_block_sw(&mut state, blk);
        pos += 64;
    }
    let rem = data.len() - pos;
    let mut tail = [0u8; 64];
    tail[..rem].copy_from_slice(&data[pos..]);
    tail[rem] = 0x80;
    if rem + 1 <= 56 {
        tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
        sha256_compress_block_sw(&mut state, &tail);
    } else {
        sha256_compress_block_sw(&mut state, &tail);
        let mut tail2 = [0u8; 64];
        tail2[56..64].copy_from_slice(&bit_len.to_be_bytes());
        sha256_compress_block_sw(&mut state, &tail2);
    }
    let mut out = [0u8; 32];
    for (i, &w) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }
    out
}

/// Hash a batch of equal-length leaf rows using hardware SHA-256.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2,neon")]
unsafe fn hash_leaves_batch_hw(rows: &[u8], row_bytes: usize, out: &mut [Hash]) {
    for (h, row) in out.iter_mut().zip(rows.chunks_exact(row_bytes)) {
        *h = sha256_with_iv_hw(SHA256_LEAF_IV, row);
    }
}

/// Update a batch of incremental SHA-256 states (stored in native-endian `[u8; 32]` slots)
/// with `blocks_per_row` 64-byte blocks per leaf using ARMv8 hardware SHA-256.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2,neon")]
unsafe fn sha256_stream_update_hw(states: &mut [Hash], rows_bytes: &[u8], chunk_bytes: usize) {
    use core::arch::aarch64::*;
    debug_assert_eq!(chunk_bytes % 64, 0);
    debug_assert_eq!(rows_bytes.len(), states.len() * chunk_bytes);
    for (st_bytes, row) in states.iter_mut().zip(rows_bytes.chunks_exact(chunk_bytes)) {
        let mut st_u32 = [0u32; 8];
        for i in 0..8 {
            st_u32[i] = u32::from_ne_bytes([
                st_bytes[4 * i],
                st_bytes[4 * i + 1],
                st_bytes[4 * i + 2],
                st_bytes[4 * i + 3],
            ]);
        }
        let mut abcd = vld1q_u32(st_u32.as_ptr());
        let mut efgh = vld1q_u32(st_u32.as_ptr().add(4));
        let mut off = 0usize;
        while off < chunk_bytes {
            (abcd, efgh) = sha256_compress_block_hw(abcd, efgh, row.as_ptr().add(off));
            off += 64;
        }
        vst1q_u32(st_u32.as_mut_ptr(), abcd);
        vst1q_u32(st_u32.as_mut_ptr().add(4), efgh);
        for i in 0..8 {
            st_bytes[4 * i..4 * i + 4].copy_from_slice(&st_u32[i].to_ne_bytes());
        }
    }
}

/// Finalize a batch of incremental SHA-256 states (where `total_row_bytes % 64 == 0`) in-place
/// into big-endian SHA-256 leaf digests using ARMv8 hardware SHA-256.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2,neon")]
unsafe fn sha256_stream_finalize_hw(states: &mut [Hash], pad_block: &[u8; 64]) {
    use core::arch::aarch64::*;
    for st_bytes in states.iter_mut() {
        let mut st_u32 = [0u32; 8];
        for i in 0..8 {
            st_u32[i] = u32::from_ne_bytes([
                st_bytes[4 * i],
                st_bytes[4 * i + 1],
                st_bytes[4 * i + 2],
                st_bytes[4 * i + 3],
            ]);
        }
        let abcd = vld1q_u32(st_u32.as_ptr());
        let efgh = vld1q_u32(st_u32.as_ptr().add(4));
        let (abcd, efgh) = sha256_compress_block_hw(abcd, efgh, pad_block.as_ptr());
        vst1q_u8(st_bytes.as_mut_ptr(), vrev32q_u8(vreinterpretq_u8_u32(abcd)));
        vst1q_u8(
            st_bytes.as_mut_ptr().add(16),
            vrev32q_u8(vreinterpretq_u8_u32(efgh)),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse2,ssse3,sse4.1")]
#[inline]
unsafe fn sha256_compress_block_x86(
    abef: &mut core::arch::x86_64::__m128i,
    cdgh: &mut core::arch::x86_64::__m128i,
    block_ptr: *const u8,
) {
    use core::arch::x86_64::*;
    let bswap_mask = _mm_set_epi64x(
        0x0C0D_0E0F_0809_0A0Bu64 as i64,
        0x0405_0607_0001_0203u64 as i64,
    );

    let abef_save = *abef;
    let cdgh_save = *cdgh;

    let data_ptr = block_ptr as *const __m128i;
    let mut w0 = _mm_shuffle_epi8(_mm_loadu_si128(data_ptr.add(0)), bswap_mask);
    let mut w1 = _mm_shuffle_epi8(_mm_loadu_si128(data_ptr.add(1)), bswap_mask);
    let mut w2 = _mm_shuffle_epi8(_mm_loadu_si128(data_ptr.add(2)), bswap_mask);
    let mut w3 = _mm_shuffle_epi8(_mm_loadu_si128(data_ptr.add(3)), bswap_mask);

    macro_rules! rounds4 {
        ($msg:expr, $t:expr) => {{
            let kv = _mm_set_epi32(
                SHA256_K[$t + 3] as i32,
                SHA256_K[$t + 2] as i32,
                SHA256_K[$t + 1] as i32,
                SHA256_K[$t] as i32,
            );
            let t1 = _mm_add_epi32($msg, kv);
            *cdgh = _mm_sha256rnds2_epu32(*cdgh, *abef, t1);
            let t2 = _mm_shuffle_epi32(t1, 0x0E);
            *abef = _mm_sha256rnds2_epu32(*abef, *cdgh, t2);
        }};
    }

    macro_rules! schedule {
        ($v0:expr, $v1:expr, $v2:expr, $v3:expr) => {{
            let t1 = _mm_sha256msg1_epu32($v0, $v1);
            let t2 = _mm_alignr_epi8($v3, $v2, 4);
            let t3 = _mm_add_epi32(t1, t2);
            _mm_sha256msg2_epu32(t3, $v3)
        }};
    }

    rounds4!(w0, 0);
    rounds4!(w1, 4);
    rounds4!(w2, 8);
    rounds4!(w3, 12);

    let mut w4 = schedule!(w0, w1, w2, w3);
    rounds4!(w4, 16);
    w0 = schedule!(w1, w2, w3, w4);
    rounds4!(w0, 20);
    w1 = schedule!(w2, w3, w4, w0);
    rounds4!(w1, 24);
    w2 = schedule!(w3, w4, w0, w1);
    rounds4!(w2, 28);
    w3 = schedule!(w4, w0, w1, w2);
    rounds4!(w3, 32);
    w4 = schedule!(w0, w1, w2, w3);
    rounds4!(w4, 36);
    w0 = schedule!(w1, w2, w3, w4);
    rounds4!(w0, 40);
    w1 = schedule!(w2, w3, w4, w0);
    rounds4!(w1, 44);
    w2 = schedule!(w3, w4, w0, w1);
    rounds4!(w2, 48);
    w3 = schedule!(w4, w0, w1, w2);
    rounds4!(w3, 52);
    w4 = schedule!(w0, w1, w2, w3);
    rounds4!(w4, 56);
    w0 = schedule!(w1, w2, w3, w4);
    rounds4!(w0, 60);

    *abef = _mm_add_epi32(*abef, abef_save);
    *cdgh = _mm_add_epi32(*cdgh, cdgh_save);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse2,ssse3,sse4.1")]
#[inline]
unsafe fn sha256_init_state_x86(
    iv: &[u32; 8],
) -> (
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
) {
    use core::arch::x86_64::*;
    let iv_ptr = iv.as_ptr() as *const __m128i;
    let abcd = _mm_loadu_si128(iv_ptr.add(0));
    let efgh = _mm_loadu_si128(iv_ptr.add(1));
    let cdab = _mm_shuffle_epi32(abcd, 0xB1);
    let hgfe = _mm_shuffle_epi32(efgh, 0x1B);
    let abef = _mm_alignr_epi8(cdab, hgfe, 8);
    let cdgh = _mm_blend_epi16(hgfe, cdab, 0xF0);
    (abef, cdgh)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse2,ssse3,sse4.1")]
#[inline]
unsafe fn sha256_store_hash_x86(
    abef: core::arch::x86_64::__m128i,
    cdgh: core::arch::x86_64::__m128i,
    out_ptr: *mut u8,
) {
    use core::arch::x86_64::*;
    let bswap_mask = _mm_set_epi64x(
        0x0C0D_0E0F_0809_0A0Bu64 as i64,
        0x0405_0607_0001_0203u64 as i64,
    );
    let feba = _mm_shuffle_epi32(abef, 0x1B);
    let dchg = _mm_shuffle_epi32(cdgh, 0xB1);
    let dcba = _mm_blend_epi16(feba, dchg, 0xF0);
    let hgef = _mm_alignr_epi8(dchg, feba, 8);
    let out_p = out_ptr as *mut __m128i;
    _mm_storeu_si128(out_p.add(0), _mm_shuffle_epi8(dcba, bswap_mask));
    _mm_storeu_si128(out_p.add(1), _mm_shuffle_epi8(hgef, bswap_mask));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse2,ssse3,sse4.1")]
unsafe fn sha256_with_iv_x86(iv: [u32; 8], data: &[u8]) -> Hash {
    let (mut abef, mut cdgh) = sha256_init_state_x86(&iv);
    let bit_len = (data.len() as u64) * 8;
    let mut pos = 0usize;
    while pos + 64 <= data.len() {
        sha256_compress_block_x86(&mut abef, &mut cdgh, data.as_ptr().add(pos));
        pos += 64;
    }
    let rem = data.len() - pos;
    let mut tail = [0u8; 64];
    tail[..rem].copy_from_slice(&data[pos..]);
    tail[rem] = 0x80;
    if rem + 1 <= 56 {
        tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
        sha256_compress_block_x86(&mut abef, &mut cdgh, tail.as_ptr());
    } else {
        sha256_compress_block_x86(&mut abef, &mut cdgh, tail.as_ptr());
        let mut tail2 = [0u8; 64];
        tail2[56..64].copy_from_slice(&bit_len.to_be_bytes());
        sha256_compress_block_x86(&mut abef, &mut cdgh, tail2.as_ptr());
    }
    let mut out = [0u8; 32];
    sha256_store_hash_x86(abef, cdgh, out.as_mut_ptr());
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse2,ssse3,sse4.1")]
#[inline]
unsafe fn hash_node_x86(left: &Hash, right: &Hash) -> Hash {
    let (mut abef, mut cdgh) = sha256_init_state_x86(&SHA256_NODE_IV);
    let mut blk = [0u8; 64];
    blk[0..32].copy_from_slice(left);
    blk[32..64].copy_from_slice(right);
    sha256_compress_block_x86(&mut abef, &mut cdgh, blk.as_ptr());
    let mut out = [0u8; 32];
    sha256_store_hash_x86(abef, cdgh, out.as_mut_ptr());
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse2,ssse3,sse4.1")]
unsafe fn hash_nodes_slice_x86(parents: &mut [Hash], children: &[Hash]) {
    let (iv_abef, iv_cdgh) = sha256_init_state_x86(&SHA256_NODE_IV);
    for (p, pair) in parents.iter_mut().zip(children.chunks_exact(2)) {
        let mut abef = iv_abef;
        let mut cdgh = iv_cdgh;
        sha256_compress_block_x86(&mut abef, &mut cdgh, pair.as_ptr() as *const u8);
        sha256_store_hash_x86(abef, cdgh, p.as_mut_ptr());
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse2,ssse3,sse4.1")]
unsafe fn hash_leaves_batch_x86(rows: &[u8], row_bytes: usize, out: &mut [Hash]) {
    for (h, row) in out.iter_mut().zip(rows.chunks_exact(row_bytes)) {
        *h = sha256_with_iv_x86(SHA256_LEAF_IV, row);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse2,ssse3,sse4.1")]
unsafe fn sha256_stream_update_x86(states: &mut [Hash], rows_bytes: &[u8], chunk_bytes: usize) {
    debug_assert_eq!(chunk_bytes % 64, 0);
    debug_assert_eq!(rows_bytes.len(), states.len() * chunk_bytes);
    for (st_bytes, row) in states.iter_mut().zip(rows_bytes.chunks_exact(chunk_bytes)) {
        let mut st_u32 = [0u32; 8];
        for i in 0..8 {
            st_u32[i] = u32::from_ne_bytes([
                st_bytes[4 * i],
                st_bytes[4 * i + 1],
                st_bytes[4 * i + 2],
                st_bytes[4 * i + 3],
            ]);
        }
        let (mut abef, mut cdgh) = sha256_init_state_x86(&st_u32);
        let mut off = 0usize;
        while off < chunk_bytes {
            sha256_compress_block_x86(&mut abef, &mut cdgh, row.as_ptr().add(off));
            off += 64;
        }
        // Extract back to standard `[a,b,c,d,e,f,g,h]` native-endian u32s
        let mut tmp = [0u8; 32];
        sha256_store_hash_x86(abef, cdgh, tmp.as_mut_ptr());
        for i in 0..8 {
            let w = u32::from_be_bytes([tmp[4 * i], tmp[4 * i + 1], tmp[4 * i + 2], tmp[4 * i + 3]]);
            st_bytes[4 * i..4 * i + 4].copy_from_slice(&w.to_ne_bytes());
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse2,ssse3,sse4.1")]
unsafe fn sha256_stream_finalize_x86(states: &mut [Hash], pad_block: &[u8; 64]) {
    for st_bytes in states.iter_mut() {
        let mut st_u32 = [0u32; 8];
        for i in 0..8 {
            st_u32[i] = u32::from_ne_bytes([
                st_bytes[4 * i],
                st_bytes[4 * i + 1],
                st_bytes[4 * i + 2],
                st_bytes[4 * i + 3],
            ]);
        }
        let (mut abef, mut cdgh) = sha256_init_state_x86(&st_u32);
        sha256_compress_block_x86(&mut abef, &mut cdgh, pad_block.as_ptr());
        sha256_store_hash_x86(abef, cdgh, st_bytes.as_mut_ptr());
    }
}

/// Initialize a slice of leaf hash slots to `SHA256_LEAF_IV` (native-endian) for streaming hashing.
pub fn sha256_stream_init(states: &mut [Hash]) {
    let mut iv_bytes = [0u8; 32];
    for i in 0..8 {
        iv_bytes[4 * i..4 * i + 4].copy_from_slice(&SHA256_LEAF_IV[i].to_ne_bytes());
    }
    states.fill(iv_bytes);
}

/// Feed `chunk_bytes` (must be a non-zero multiple of 64) per row into each leaf's SHA-256 state.
pub fn sha256_stream_update_batch(states: &mut [Hash], rows_bytes: &[u8], chunk_bytes: usize) {
    debug_assert!(chunk_bytes > 0 && chunk_bytes % 64 == 0);
    debug_assert_eq!(rows_bytes.len(), states.len() * chunk_bytes);
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha2") {
            unsafe { sha256_stream_update_hw(states, rows_bytes, chunk_bytes) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("sha")
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            unsafe { sha256_stream_update_x86(states, rows_bytes, chunk_bytes) };
            return;
        }
    }
    for (st_bytes, row) in states.iter_mut().zip(rows_bytes.chunks_exact(chunk_bytes)) {
        let mut st = [0u32; 8];
        for i in 0..8 {
            st[i] = u32::from_ne_bytes([
                st_bytes[4 * i],
                st_bytes[4 * i + 1],
                st_bytes[4 * i + 2],
                st_bytes[4 * i + 3],
            ]);
        }
        for blk in row.chunks_exact(64) {
            sha256_compress_block_sw(&mut st, blk.try_into().unwrap());
        }
        for i in 0..8 {
            st_bytes[4 * i..4 * i + 4].copy_from_slice(&st[i].to_ne_bytes());
        }
    }
}

/// Finalize streaming SHA-256 leaf states (for `total_row_bytes % 64 == 0`) in-place into final digests.
pub fn sha256_stream_finalize_batch(states: &mut [Hash], total_row_bytes: usize) {
    debug_assert_eq!(total_row_bytes % 64, 0);
    let mut pad_block = [0u8; 64];
    pad_block[0] = 0x80;
    let bit_len = (total_row_bytes as u64) * 8;
    pad_block[56..64].copy_from_slice(&bit_len.to_be_bytes());
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha2") {
            unsafe { sha256_stream_finalize_hw(states, &pad_block) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("sha")
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            unsafe { sha256_stream_finalize_x86(states, &pad_block) };
            return;
        }
    }
    for st_bytes in states.iter_mut() {
        let mut st = [0u32; 8];
        for i in 0..8 {
            st[i] = u32::from_ne_bytes([
                st_bytes[4 * i],
                st_bytes[4 * i + 1],
                st_bytes[4 * i + 2],
                st_bytes[4 * i + 3],
            ]);
        }
        sha256_compress_block_sw(&mut st, &pad_block);
        for i in 0..8 {
            st_bytes[4 * i..4 * i + 4].copy_from_slice(&st[i].to_be_bytes());
        }
    }
}

#[inline]
pub fn hash_leaf_bytes(data: &[u8]) -> Hash {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha2") {
            return unsafe { sha256_with_iv_hw(SHA256_LEAF_IV, data) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("sha")
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            return unsafe { sha256_with_iv_x86(SHA256_LEAF_IV, data) };
        }
    }
    sha256_with_iv_sw(SHA256_LEAF_IV, data)
}

/// Hash `out.len()` consecutive rows of `row_bytes` bytes each using `SHA256_LEAF_IV`.
#[inline]
pub fn hash_leaf_batch(rows_bytes: &[u8], row_bytes: usize, out: &mut [Hash]) {
    debug_assert_eq!(rows_bytes.len(), row_bytes * out.len());
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha2") {
            unsafe { hash_leaves_batch_hw(rows_bytes, row_bytes, out) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("sha")
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            unsafe { hash_leaves_batch_x86(rows_bytes, row_bytes, out) };
            return;
        }
    }
    for (h, row) in out.iter_mut().zip(rows_bytes.chunks_exact(row_bytes)) {
        *h = sha256_with_iv_sw(SHA256_LEAF_IV, row);
    }
}

/// Standard FIPS 180-4 SHA-256 IV (used for Fiat-Shamir PoW grinding matching `sha2::Sha256`).
const SHA256_STD_IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

#[inline(always)]
fn build_pow_block(state: &[u8; 32], pow_bits: u32, nonce: u64) -> [u8; 64] {
    let mut blk = [0u8; 64];
    blk[0..32].copy_from_slice(state);
    blk[32] = 0x03;
    blk[33..37].copy_from_slice(&pow_bits.to_le_bytes());
    blk[37..45].copy_from_slice(&nonce.to_le_bytes());
    blk[45] = 0x80;
    blk[56..64].copy_from_slice(&(45u64 * 8).to_be_bytes());
    blk
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2,neon")]
unsafe fn pow_find_hw(
    state: &[u8; 32],
    pow_bits: u32,
    start: u64,
    count: u64,
    my_wave: usize,
    best_wave: Option<&std::sync::atomic::AtomicUsize>,
) -> Option<u64> {
    use core::arch::aarch64::*;
    use std::sync::atomic::Ordering;

    let iv0 = vld1q_u32(SHA256_STD_IV.as_ptr());
    let iv1 = vld1q_u32(SHA256_STD_IV.as_ptr().add(4));
    let k_ptr = SHA256_K.as_ptr();

    // Bytes 0..32 (`s0`, `s1`) and 48..64 (`s3`) are invariant across all candidate nonces,
    // so we precompute rounds 0..7 once per chunk (~12.5% fewer rounds) and interleave
    // 4 independent candidates across rounds 8..63 to hide `vsha256h*` pipeline latency.
    let s0_init = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(state.as_ptr())));
    let s1_init = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(state.as_ptr().add(16))));
    let s3_init = vsetq_lane_u32(360u32, vdupq_n_u32(0), 3);

    let mut abcd8 = iv0;
    let mut efgh8 = iv1;
    {
        let tmp0 = vaddq_u32(s0_init, vld1q_u32(k_ptr));
        let prev0 = abcd8;
        abcd8 = vsha256hq_u32(prev0, efgh8, tmp0);
        efgh8 = vsha256h2q_u32(efgh8, prev0, tmp0);

        let tmp1 = vaddq_u32(s1_init, vld1q_u32(k_ptr.add(4)));
        let prev1 = abcd8;
        abcd8 = vsha256hq_u32(prev1, efgh8, tmp1);
        efgh8 = vsha256h2q_u32(efgh8, prev1, tmp1);
    }

    let pb = pow_bits.to_le_bytes();
    let w8_const = u32::from_be_bytes([0x03, pb[0], pb[1], pb[2]]);
    let pb3_hi = (pb[3] as u32) << 24;

    #[inline(always)]
    unsafe fn make_s2(w8: u32, pb3_hi: u32, cand: u64) -> uint32x4_t {
        let b = cand.to_le_bytes();
        let arr = [
            w8,
            pb3_hi | ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | (b[2] as u32),
            u32::from_be_bytes([b[3], b[4], b[5], b[6]]),
            ((b[7] as u32) << 24) | 0x0080_0000,
        ];
        vld1q_u32(arr.as_ptr())
    }

    let mut off = 0u64;
    while off + 4 <= count {
        if (off & 255) == 0 {
            if let Some(bw) = best_wave {
                if my_wave >= bw.load(Ordering::Relaxed) {
                    return None;
                }
            }
        }
        let c0 = start.wrapping_add(off);
        let (mut a0, mut e0) = (abcd8, efgh8);
        let (mut a1, mut e1) = (abcd8, efgh8);
        let (mut a2, mut e2) = (abcd8, efgh8);
        let (mut a3, mut e3) = (abcd8, efgh8);

        let (mut m0_0, mut m1_0, mut m2_0, mut m3_0) =
            (s0_init, s1_init, make_s2(w8_const, pb3_hi, c0), s3_init);
        let (mut m0_1, mut m1_1, mut m2_1, mut m3_1) = (
            s0_init,
            s1_init,
            make_s2(w8_const, pb3_hi, c0.wrapping_add(1)),
            s3_init,
        );
        let (mut m0_2, mut m1_2, mut m2_2, mut m3_2) = (
            s0_init,
            s1_init,
            make_s2(w8_const, pb3_hi, c0.wrapping_add(2)),
            s3_init,
        );
        let (mut m0_3, mut m1_3, mut m2_3, mut m3_3) = (
            s0_init,
            s1_init,
            make_s2(w8_const, pb3_hi, c0.wrapping_add(3)),
            s3_init,
        );

        macro_rules! round4_x4 {
            ($x0:expr, $x1:expr, $x2:expr, $x3:expr, $k_off:expr) => {{
                let kv = vld1q_u32(k_ptr.add($k_off));
                let t0 = vaddq_u32($x0, kv);
                let t1 = vaddq_u32($x1, kv);
                let t2 = vaddq_u32($x2, kv);
                let t3 = vaddq_u32($x3, kv);
                let (p0, p1, p2, p3) = (a0, a1, a2, a3);
                a0 = vsha256hq_u32(p0, e0, t0);
                e0 = vsha256h2q_u32(e0, p0, t0);
                a1 = vsha256hq_u32(p1, e1, t1);
                e1 = vsha256h2q_u32(e1, p1, t1);
                a2 = vsha256hq_u32(p2, e2, t2);
                e2 = vsha256h2q_u32(e2, p2, t2);
                a3 = vsha256hq_u32(p3, e3, t3);
                e3 = vsha256h2q_u32(e3, p3, t3);
            }};
        }

        round4_x4!(m2_0, m2_1, m2_2, m2_3, 8);
        round4_x4!(m3_0, m3_1, m3_2, m3_3, 12);

        let mut t = 16;
        while t < 64 {
            m0_0 = vsha256su1q_u32(vsha256su0q_u32(m0_0, m1_0), m2_0, m3_0);
            m0_1 = vsha256su1q_u32(vsha256su0q_u32(m0_1, m1_1), m2_1, m3_1);
            m0_2 = vsha256su1q_u32(vsha256su0q_u32(m0_2, m1_2), m2_2, m3_2);
            m0_3 = vsha256su1q_u32(vsha256su0q_u32(m0_3, m1_3), m2_3, m3_3);
            round4_x4!(m0_0, m0_1, m0_2, m0_3, t);

            m1_0 = vsha256su1q_u32(vsha256su0q_u32(m1_0, m2_0), m3_0, m0_0);
            m1_1 = vsha256su1q_u32(vsha256su0q_u32(m1_1, m2_1), m3_1, m0_1);
            m1_2 = vsha256su1q_u32(vsha256su0q_u32(m1_2, m2_2), m3_2, m0_2);
            m1_3 = vsha256su1q_u32(vsha256su0q_u32(m1_3, m2_3), m3_3, m0_3);
            round4_x4!(m1_0, m1_1, m1_2, m1_3, t + 4);

            m2_0 = vsha256su1q_u32(vsha256su0q_u32(m2_0, m3_0), m0_0, m1_0);
            m2_1 = vsha256su1q_u32(vsha256su0q_u32(m2_1, m3_1), m0_1, m1_1);
            m2_2 = vsha256su1q_u32(vsha256su0q_u32(m2_2, m3_2), m0_2, m1_2);
            m2_3 = vsha256su1q_u32(vsha256su0q_u32(m2_3, m3_3), m0_3, m1_3);
            round4_x4!(m2_0, m2_1, m2_2, m2_3, t + 8);

            m3_0 = vsha256su1q_u32(vsha256su0q_u32(m3_0, m0_0), m1_0, m2_0);
            m3_1 = vsha256su1q_u32(vsha256su0q_u32(m3_1, m0_1), m1_1, m2_1);
            m3_2 = vsha256su1q_u32(vsha256su0q_u32(m3_2, m0_2), m1_2, m2_2);
            m3_3 = vsha256su1q_u32(vsha256su0q_u32(m3_3, m0_3), m1_3, m2_3);
            round4_x4!(m3_0, m3_1, m3_2, m3_3, t + 12);

            t += 16;
        }

        if vgetq_lane_u32(vaddq_u32(a0, iv0), 0).leading_zeros() >= pow_bits {
            if let Some(bw) = best_wave {
                bw.fetch_min(my_wave, Ordering::Relaxed);
            }
            return Some(c0);
        }
        if vgetq_lane_u32(vaddq_u32(a1, iv0), 0).leading_zeros() >= pow_bits {
            if let Some(bw) = best_wave {
                bw.fetch_min(my_wave, Ordering::Relaxed);
            }
            return Some(c0.wrapping_add(1));
        }
        if vgetq_lane_u32(vaddq_u32(a2, iv0), 0).leading_zeros() >= pow_bits {
            if let Some(bw) = best_wave {
                bw.fetch_min(my_wave, Ordering::Relaxed);
            }
            return Some(c0.wrapping_add(2));
        }
        if vgetq_lane_u32(vaddq_u32(a3, iv0), 0).leading_zeros() >= pow_bits {
            if let Some(bw) = best_wave {
                bw.fetch_min(my_wave, Ordering::Relaxed);
            }
            return Some(c0.wrapping_add(3));
        }
        off += 4;
    }

    let mut blk = build_pow_block(state, pow_bits, start.wrapping_add(off));
    while off < count {
        let cand = start.wrapping_add(off);
        blk[37..45].copy_from_slice(&cand.to_le_bytes());
        let (abcd, _) = sha256_compress_block_hw(iv0, iv1, blk.as_ptr());
        if vgetq_lane_u32(abcd, 0).leading_zeros() >= pow_bits {
            if let Some(bw) = best_wave {
                bw.fetch_min(my_wave, Ordering::Relaxed);
            }
            return Some(cand);
        }
        off += 1;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse2,ssse3,sse4.1")]
unsafe fn pow_find_x86(
    state: &[u8; 32],
    pow_bits: u32,
    start: u64,
    count: u64,
    my_wave: usize,
    best_wave: Option<&std::sync::atomic::AtomicUsize>,
) -> Option<u64> {
    use std::sync::atomic::Ordering;
    let (iv_abef, iv_cdgh) = sha256_init_state_x86(&SHA256_STD_IV);
    let mut blk = build_pow_block(state, pow_bits, start);
    let mut out = [0u8; 32];
    for off in 0..count {
        if (off & 255) == 0 {
            if let Some(bw) = best_wave {
                if my_wave >= bw.load(Ordering::Relaxed) {
                    return None;
                }
            }
        }
        let cand = start.wrapping_add(off);
        blk[37..45].copy_from_slice(&cand.to_le_bytes());
        let mut abef = iv_abef;
        let mut cdgh = iv_cdgh;
        sha256_compress_block_x86(&mut abef, &mut cdgh, blk.as_ptr());
        sha256_store_hash_x86(abef, cdgh, out.as_mut_ptr());
        if u32::from_be_bytes([out[0], out[1], out[2], out[3]]).leading_zeros() >= pow_bits {
            if let Some(bw) = best_wave {
                bw.fetch_min(my_wave, Ordering::Relaxed);
            }
            return Some(cand);
        }
    }
    None
}

fn pow_find_sw(
    state: &[u8; 32],
    pow_bits: u32,
    start: u64,
    count: u64,
    my_wave: usize,
    best_wave: Option<&std::sync::atomic::AtomicUsize>,
) -> Option<u64> {
    use std::sync::atomic::Ordering;
    let mut blk = build_pow_block(state, pow_bits, start);
    for off in 0..count {
        if (off & 255) == 0 {
            if let Some(bw) = best_wave {
                if my_wave >= bw.load(Ordering::Relaxed) {
                    return None;
                }
            }
        }
        let cand = start.wrapping_add(off);
        blk[37..45].copy_from_slice(&cand.to_le_bytes());
        let mut st = SHA256_STD_IV;
        sha256_compress_block_sw(&mut st, &blk);
        if st[0].leading_zeros() >= pow_bits {
            if let Some(bw) = best_wave {
                bw.fetch_min(my_wave, Ordering::Relaxed);
            }
            return Some(cand);
        }
    }
    None
}

/// Hardware-accelerated single-block SHA-256 search for the smallest `cand` in
/// `[start, start + count)` with `SHA-256(state || 0x03 || pow_bits_le || cand_le)`
/// having at least `pow_bits` leading zero bits, with optional cross-wave atomic upper-bound cutoff.
#[inline]
pub(crate) fn sha256_pow_find_in_range_cutoff(
    state: &[u8; 32],
    pow_bits: u32,
    start: u64,
    count: u64,
    my_wave: usize,
    best_wave: Option<&std::sync::atomic::AtomicUsize>,
) -> Option<u64> {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha2") {
            return unsafe { pow_find_hw(state, pow_bits, start, count, my_wave, best_wave) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("sha")
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            return unsafe { pow_find_x86(state, pow_bits, start, count, my_wave, best_wave) };
        }
    }
    pow_find_sw(state, pow_bits, start, count, my_wave, best_wave)
}

/// Hardware-accelerated single-block SHA-256 search for the smallest `cand` in
/// `[start, start + count)` with `SHA-256(state || 0x03 || pow_bits_le || cand_le)`
/// having at least `pow_bits` leading zero bits.
#[inline]
pub(crate) fn sha256_pow_find_in_range(
    state: &[u8; 32],
    pow_bits: u32,
    start: u64,
    count: u64,
) -> Option<u64> {
    sha256_pow_find_in_range_cutoff(state, pow_bits, start, count, 0, None)
}

/// Hardware-accelerated single-block leading-zero count for
/// `SHA-256(state || 0x03 || pow_bits_le || nonce_le)`.
#[inline]
pub(crate) fn sha256_pow_leading_zeros(state: &[u8; 32], pow_bits: u32, nonce: u64) -> u32 {
    let blk = build_pow_block(state, pow_bits, nonce);
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha2") {
            unsafe {
                use core::arch::aarch64::*;
                let iv0 = vld1q_u32(SHA256_STD_IV.as_ptr());
                let iv1 = vld1q_u32(SHA256_STD_IV.as_ptr().add(4));
                let (abcd, _) = sha256_compress_block_hw(iv0, iv1, blk.as_ptr());
                return vgetq_lane_u32(abcd, 0).leading_zeros();
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("sha")
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            unsafe {
                let (mut abef, mut cdgh) = sha256_init_state_x86(&SHA256_STD_IV);
                sha256_compress_block_x86(&mut abef, &mut cdgh, blk.as_ptr());
                let mut out = [0u8; 32];
                sha256_store_hash_x86(abef, cdgh, out.as_mut_ptr());
                return u32::from_be_bytes([out[0], out[1], out[2], out[3]]).leading_zeros();
            }
        }
    }
    let mut st = SHA256_STD_IV;
    sha256_compress_block_sw(&mut st, &blk);
    st[0].leading_zeros()
}

#[inline]
pub fn hash_node(left: &Hash, right: &Hash) -> Hash {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha2") {
            return unsafe { hash_node_hw(left, right) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("sha")
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            return unsafe { hash_node_x86(left, right) };
        }
    }
    hash_node_sw(left, right)
}

fn hash_nodes_slice(parents: &mut [Hash], children: &[Hash]) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha2") {
            unsafe { hash_nodes_slice_hw(parents, children) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("sha")
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            unsafe { hash_nodes_slice_x86(parents, children) };
            return;
        }
    }
    for (p, pair) in parents.iter_mut().zip(children.chunks_exact(2)) {
        *p = hash_node(&pair[0], &pair[1]);
    }
}

/// Complete binary Merkle tree over `num_leaves` (power of two) digests.
#[derive(Clone)]
pub struct MerkleTree {
    pub num_leaves: usize,
    pub log_leaves: usize,
    nodes: Vec<Hash>,
}

/// Optimal pruned batched Merkle proof: minimal sibling hashes in bottom-up, left-to-right order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrunedMerkleProof {
    pub siblings: Vec<Hash>,
}

impl MerkleTree {
    #[cfg(feature = "cuda")]
    pub(crate) fn from_raw_nodes(num_leaves: usize, nodes: Vec<Hash>) -> Self {
        assert!(num_leaves.is_power_of_two());
        assert_eq!(nodes.len(), 2 * num_leaves);
        Self {
            num_leaves,
            log_leaves: num_leaves.trailing_zeros() as usize,
            nodes,
        }
    }

    pub fn from_leaves(leaves: Vec<Hash>) -> Self {
        let num_leaves = leaves.len();
        assert!(num_leaves.is_power_of_two());
        let log_leaves = num_leaves.trailing_zeros() as usize;
        let mut nodes = vec![[0u8; 32]; 2 * num_leaves];
        nodes[num_leaves..2 * num_leaves].copy_from_slice(&leaves);
        drop(leaves);
        Self::build_internal_nodes(&mut nodes, num_leaves);
        Self {
            num_leaves,
            log_leaves,
            nodes,
        }
    }

    pub fn build_with<F>(num_leaves: usize, fill_leaf_chunk: F) -> Self
    where
        F: Fn(usize, &mut [Hash]) + Sync + Send,
    {
        assert!(num_leaves.is_power_of_two());
        let log_leaves = num_leaves.trailing_zeros() as usize;
        let mut nodes = vec![[0u8; 32]; 2 * num_leaves];
        let chunk_size = 256.min(num_leaves);
        nodes[num_leaves..2 * num_leaves]
            .par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(chunk_idx, out)| {
                fill_leaf_chunk(chunk_idx * chunk_size, out);
            });
        Self::build_internal_nodes(&mut nodes, num_leaves);
        Self {
            num_leaves,
            log_leaves,
            nodes,
        }
    }

    /// Build a Merkle tree by passing direct mutable access to the `num_leaves` leaf buffer
    /// (zero extra leaf allocation!) before computing internal nodes.
    pub fn build_with_leaf_buf<F>(num_leaves: usize, fill_leaves: F) -> Self
    where
        F: FnOnce(&mut [Hash]),
    {
        assert!(num_leaves.is_power_of_two());
        let log_leaves = num_leaves.trailing_zeros() as usize;
        let mut nodes = vec![[0u8; 32]; 2 * num_leaves];
        fill_leaves(&mut nodes[num_leaves..2 * num_leaves]);
        Self::build_internal_nodes(&mut nodes, num_leaves);
        Self {
            num_leaves,
            log_leaves,
            nodes,
        }
    }

    fn build_internal_nodes(nodes: &mut [Hash], num_leaves: usize) {
        let mut level_size = num_leaves >> 1;
        while level_size >= 1 {
            let (parents_prefix, children_part) = nodes.split_at_mut(level_size * 2);
            let parents = &mut parents_prefix[level_size..level_size * 2];
            let children = &children_part[..level_size * 2];
            if level_size >= 2048 {
                parents
                    .par_chunks_mut(1024)
                    .zip(children.par_chunks(2048))
                    .for_each(|(p_chunk, c_chunk)| {
                        hash_nodes_slice(p_chunk, c_chunk);
                    });
            } else {
                hash_nodes_slice(parents, children);
            }
            level_size >>= 1;
        }
    }

    #[inline]
    pub fn root(&self) -> Hash {
        self.nodes[1]
    }

    pub fn prove(&self, queries: &[usize]) -> PrunedMerkleProof {
        if queries.is_empty() || self.num_leaves == 1 {
            return PrunedMerkleProof {
                siblings: Vec::new(),
            };
        }
        debug_assert!(queries.windows(2).all(|w| w[0] < w[1]));
        debug_assert!(*queries.last().unwrap() < self.num_leaves);

        let mut siblings = Vec::new();
        let mut current: Vec<usize> = queries.iter().map(|&q| q + self.num_leaves).collect();
        let mut next = Vec::with_capacity(current.len());

        for _level in 0..self.log_leaves {
            next.clear();
            let mut i = 0;
            while i < current.len() {
                let idx = current[i];
                let sibling = idx ^ 1;
                if i + 1 < current.len() && current[i + 1] == sibling {
                    i += 2;
                } else {
                    siblings.push(self.nodes[sibling]);
                    i += 1;
                }
                next.push(idx >> 1);
            }
            std::mem::swap(&mut current, &mut next);
        }

        PrunedMerkleProof { siblings }
    }
}

pub fn verify_pruned(
    root: &Hash,
    log_leaves: usize,
    queries: &[usize],
    leaf_hashes: &[Hash],
    proof: &PrunedMerkleProof,
) -> bool {
    if log_leaves >= usize::BITS as usize {
        return false;
    }
    if queries.len() != leaf_hashes.len() || queries.is_empty() {
        return false;
    }
    let num_leaves = 1usize << log_leaves;
    if queries.windows(2).any(|w| w[0] >= w[1]) || *queries.last().unwrap() >= num_leaves {
        return false;
    }
    if log_leaves == 0 {
        return proof.siblings.is_empty() && &leaf_hashes[0] == root;
    }

    let mut current: Vec<(usize, Hash)> = queries
        .iter()
        .zip(leaf_hashes.iter())
        .map(|(&q, &h)| (q + num_leaves, h))
        .collect();
    let mut next = Vec::with_capacity(current.len());
    let mut sib_cursor = 0usize;

    for _level in 0..log_leaves {
        next.clear();
        let mut i = 0;
        while i < current.len() {
            let (idx, h) = current[i];
            let sibling = idx ^ 1;
            let parent_hash = if i + 1 < current.len() && current[i + 1].0 == sibling {
                let h_right = current[i + 1].1;
                i += 2;
                hash_node(&h, &h_right)
            } else {
                if sib_cursor >= proof.siblings.len() {
                    return false;
                }
                let sib_h = proof.siblings[sib_cursor];
                sib_cursor += 1;
                i += 1;
                if idx & 1 == 0 {
                    hash_node(&h, &sib_h)
                } else {
                    hash_node(&sib_h, &h)
                }
            };
            next.push((idx >> 1, parent_hash));
        }
        std::mem::swap(&mut current, &mut next);
    }

    sib_cursor == proof.siblings.len() && current.len() == 1 && &current[0].1 == root
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn hw_sha256_matches_reference_sha2_for_all_lengths() {
        for len in [0usize, 1, 54, 55, 56, 62, 63, 64, 65, 118, 119, 120, 127, 128, 256, 512, 1024] {
            let data: Vec<u8> = (0..len).map(|i| (i * 37 + 13) as u8).collect();
            let got = hash_leaf_bytes(&data);
            assert_eq!(got, sha256_with_iv_sw(SHA256_LEAF_IV, &data), "leaf len={len}");
            let std_digest: Hash = Sha256::digest(&data).into();
            assert_ne!(got, std_digest, "leaf domain separation len={len}");
        }
        let left = hash_leaf_bytes(b"left-node");
        let right = hash_leaf_bytes(b"right-node");
        let mut lr = Vec::with_capacity(64);
        lr.extend_from_slice(&left);
        lr.extend_from_slice(&right);
        assert_eq!(hash_node(&left, &right), hash_node_sw(&left, &right));
        assert_ne!(hash_node(&left, &right), hash_leaf_bytes(&lr));
    }

    #[test]
    fn pruned_merkle_proof_round_trip_and_tamper() {
        let n = 1024usize;
        let tree = MerkleTree::build_with(n, |start, out| {
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = hash_leaf_bytes(&(start + i).to_le_bytes());
            }
        });
        let queries: Vec<usize> = vec![0, 1, 2, 7, 15, 511, 512, 1023];
        let leaf_hashes: Vec<Hash> = queries
            .iter()
            .map(|&q| hash_leaf_bytes(&q.to_le_bytes()))
            .collect();
        let proof = tree.prove(&queries);
        assert!(verify_pruned(
            &tree.root(),
            10,
            &queries,
            &leaf_hashes,
            &proof
        ));

        let mut bad_leaves = leaf_hashes.clone();
        bad_leaves[3][0] ^= 1;
        assert!(!verify_pruned(
            &tree.root(),
            10,
            &queries,
            &bad_leaves,
            &proof
        ));

        let mut bad_proof = proof.clone();
        bad_proof.siblings[0][0] ^= 1;
        assert!(!verify_pruned(
            &tree.root(),
            10,
            &queries,
            &leaf_hashes,
            &bad_proof
        ));
    }

    #[test]
    fn hw_sha256_pow_matches_reference_sha2() {
        use sha2::{Digest, Sha256};
        let state = [0x42u8; 32];
        for pow_bits in [0u32, 8, 12, 20, 22] {
            for nonce in [0u64, 1, 17, 1024, 0x0123_4567_89ab_cdef] {
                let mut buf = [0u8; 45];
                buf[..32].copy_from_slice(&state);
                buf[32] = 0x03;
                buf[33..37].copy_from_slice(&pow_bits.to_le_bytes());
                buf[37..45].copy_from_slice(&nonce.to_le_bytes());
                let out = Sha256::digest(&buf);
                let ref_lz = u32::from_be_bytes([out[0], out[1], out[2], out[3]]).leading_zeros();
                assert_eq!(sha256_pow_leading_zeros(&state, pow_bits, nonce), ref_lz);
                let sw_hit = pow_find_sw(&state, pow_bits, nonce, 1, 0, None);
                let hw_hit = sha256_pow_find_in_range(&state, pow_bits, nonce, 1);
                assert_eq!(hw_hit, sw_hit);
                assert_eq!(hw_hit.is_some(), ref_lz >= pow_bits);
            }
        }
        // Verify 4-way unrolled + tail path matches software reference bit-for-bit across offsets/lengths.
        for start in [0u64, 1, 2, 3, 7, 255] {
            for len in [4u64, 5, 6, 7, 64, 5000] {
                let sw = pow_find_sw(&state, 10, start, len, 0, None);
                let hw = sha256_pow_find_in_range(&state, 10, start, len);
                assert_eq!(hw, sw, "4-way hw mismatch at start={start} len={len}");
            }
        }
        let found = sha256_pow_find_in_range(&state, 10, 0, 100_000).expect("should find 10-bit nonce");
        assert_eq!(found, pow_find_sw(&state, 10, 0, 100_000, 0, None).unwrap());
        assert!(sha256_pow_leading_zeros(&state, 10, found) >= 10);
    }
}
