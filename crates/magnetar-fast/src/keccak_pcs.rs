//! EVM-Native `Keccak-256` Transcript, Pruned Multi-Proof Merkle Tree, and Correlated-Coset
//! Lin–Chung–Han Additive Reed–Solomon BaseFold PCS over `GF(2^128) -> GF(2^256)`.
//!
//! Designed for zero-elliptic-curve, post-quantum on-chain verification in `MagnetarVerifier.sol`
//! (**Profile A**: `Rate 1/128` (`LOG_INV_RATE = 7`), `POW_BITS = 24`, `NUM_QUERIES = 35` =>
//! `35 * log2(128/12) + 24/2 = 131.53 > 128` bits Grover post-quantum soundness under the
//! unconditional BCIKS20 Johnson bound `1 - 1/sqrt(128) = 0.9116 > 116/128` over `GF(2^256)`,
//! and `143.53` bits classical soundness).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::field::Gf128;
use crate::gf256::{
    eval_multilinear_monomial_gf256, fold_lsb_gf128_to_gf256, fold_lsb_gf256_in_place,
    mobius_gf128_in_place, Gf256,
};
use crate::ntt::BinaryRsCode;
use crate::precompile::keccak::keccak_f1600;

/// Profile A: Rate `1/128` (`2^7` blowup, Johnson threshold `116/128 < 1 - 1/sqrt(128)` => `log2(32/3) = 3.4150` bits/query).
pub const BASEFOLD_LOG_INV_RATE: usize = 7;
/// Profile A: 24-bit `keccak256` Fiat–Shamir PoW (`12` Grover PQ bits, `24` classical bits).
pub const BASEFOLD_DEFAULT_POW_BITS: u32 = 24;
/// Profile A: `35` correlated coset queries (`35 * 3.4150 + 12 = 131.53 > 128` bits Grover PQ, `143.53` bits classical).
pub const BASEFOLD_PROFILE_A_QUERIES: usize = 35;
/// Log2 of coset bundling size (`2^3 = 8` elements per Merkle leaf across all levels).
pub const BASEFOLD_LOG_COSET: usize = 3;
pub const BASEFOLD_COSET_SIZE: usize = 1usize << BASEFOLD_LOG_COSET;
/// Log2 of terminal low-degree message length (`2^5 = 32` `Gf256` coefficients = `1.0 KiB`).
pub const BASEFOLD_FINAL_LOG_MSG: usize = 5;

#[derive(Debug, Error)]
pub enum BaseFoldError {
    #[error("invalid BaseFold configuration or proof framing: {0}")]
    InvalidFormat(&'static str),
    #[error("BaseFold verification failed: {0}")]
    Verify(&'static str),
}

// ============================================================================
// 1. Zero-Dependency Ethereum `keccak256` (Domain Byte `0x01`, Rate 136 B)
// ============================================================================

/// Compute standard Ethereum `keccak256(data)` matching EVM opcode `0x20` (`KECCAK256`).
pub fn keccak256(data: &[u8]) -> [u8; 32] {
    let mut state = [0u64; 25];
    let mut pos = 0usize;
    while pos + 136 <= data.len() {
        for lane in 0..17 {
            let off = pos + lane * 8;
            state[lane] ^= u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
        }
        keccak_f1600(&mut state);
        pos += 136;
    }
    let mut tail = [0u8; 136];
    let rem = data.len() - pos;
    tail[..rem].copy_from_slice(&data[pos..]);
    tail[rem] ^= 0x01; // Original Keccak-256 padding (NOT FIPS 202 SHA3-256 0x06)
    tail[135] ^= 0x80;
    for lane in 0..17 {
        let off = lane * 8;
        state[lane] ^= u64::from_le_bytes(tail[off..off + 8].try_into().unwrap());
    }
    keccak_f1600(&mut state);

    let mut out = [0u8; 32];
    for lane in 0..4 {
        out[lane * 8..(lane + 1) * 8].copy_from_slice(&state[lane].to_le_bytes());
    }
    out
}

/// Fast single-permutation `keccak256(left || right)` (`64` bytes) matching Yul `keccak256(0x00, 0x40)`.
#[inline]
pub fn keccak256_pair(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut state = [0u64; 25];
    for lane in 0..4 {
        let off = lane * 8;
        state[lane] = u64::from_le_bytes(left[off..off + 8].try_into().unwrap());
        state[4 + lane] = u64::from_le_bytes(right[off..off + 8].try_into().unwrap());
    }
    state[8] = 0x01;
    state[16] = 0x8000_0000_0000_0000;
    keccak_f1600(&mut state);

    let mut out = [0u8; 32];
    for lane in 0..4 {
        out[lane * 8..(lane + 1) * 8].copy_from_slice(&state[lane].to_le_bytes());
    }
    out
}

/// Hash a Level-0 base-field coset (`8` `Gf128` elements = `128` bytes, big-endian `u128`s).
/// Fits in a single `136`-byte Keccak sponge block (`84 gas` in Yul via `calldatacopy` + `keccak256`)!
#[inline]
pub fn hash_coset_gf128(coset: &[Gf128; BASEFOLD_COSET_SIZE]) -> [u8; 32] {
    let mut buf = [0u8; 128];
    for (i, &v) in coset.iter().enumerate() {
        buf[i * 16..(i + 1) * 16].copy_from_slice(&v.0.to_be_bytes());
    }
    keccak256(&buf)
}

/// Hash a folded extension-field coset (`8` `Gf256` elements = `256` bytes, EVM `bytes32` words).
#[inline]
pub fn hash_coset_gf256(coset: &[Gf256; BASEFOLD_COSET_SIZE]) -> [u8; 32] {
    let mut buf = [0u8; 256];
    for (i, &v) in coset.iter().enumerate() {
        buf[i * 32..(i + 1) * 32].copy_from_slice(&v.to_evm_bytes32());
    }
    keccak256(&buf)
}

#[inline]
pub fn u64_to_evm_word(v: u64) -> [u8; 32] {
    let mut w = [0u8; 32];
    w[24..32].copy_from_slice(&v.to_be_bytes());
    w
}

// ============================================================================
// 2. EVM Word-Aligned `KeccakTranscript` & 24-Bit PoW Grinder
// ============================================================================

/// EVM-native Fiat–Shamir transcript using 32-byte word-aligned `keccak256` sponge transitions.
///
/// Every transition maps directly to 3–4 `mstore`s + 1 `keccak256` opcode in Solidity Yul:
/// - `absorb_word(w)`: `state = keccak256(state || bytes32(1) || w)`, `counter = 0`
/// - `squeeze_bytes32()`: `out = keccak256(state || bytes32(2) || bytes32(counter++))`
/// - `verify_pow(bits, nonce)`: `uint256(keccak256(state || bytes32(3) || bytes32(bits) || bytes32(nonce))) >> (256 - bits) == 0`, then `absorb_word(bytes32(nonce))`.
#[derive(Clone, Debug)]
pub struct KeccakTranscript {
    state: [u8; 32],
    counter: u64,
}

impl KeccakTranscript {
    pub fn new(domain: &[u8]) -> Self {
        let mut init = Vec::with_capacity(24 + domain.len());
        init.extend_from_slice(b"magnetar-evm-keccak-v2:");
        init.extend_from_slice(domain);
        Self {
            state: keccak256(&init),
            counter: 0,
        }
    }

    #[inline]
    pub fn state(&self) -> [u8; 32] {
        self.state
    }

    #[inline]
    pub fn absorb_word(&mut self, word: &[u8; 32]) {
        let mut blk = [0u8; 96];
        blk[0..32].copy_from_slice(&self.state);
        blk[63] = 0x01; // bytes32(uint256(1))
        blk[64..96].copy_from_slice(word);
        self.state = keccak256(&blk);
        self.counter = 0;
    }

    #[inline]
    pub fn absorb_u64(&mut self, v: u64) {
        self.absorb_word(&u64_to_evm_word(v));
    }

    #[inline]
    pub fn absorb_gf256(&mut self, elem: Gf256) {
        self.absorb_word(&elem.to_evm_bytes32());
    }

    pub fn absorb_words(&mut self, words: &[[u8; 32]]) {
        let mut buf = Vec::with_capacity(32 * (1 + words.len()));
        buf.extend_from_slice(&u64_to_evm_word(words.len() as u64));
        for w in words {
            buf.extend_from_slice(w);
        }
        let digest = keccak256(&buf);
        self.absorb_word(&digest);
    }

    pub fn absorb_gf256_slice(&mut self, elems: &[Gf256]) {
        let mut buf = Vec::with_capacity(32 * (1 + elems.len()));
        buf.extend_from_slice(&u64_to_evm_word(elems.len() as u64));
        for &e in elems {
            buf.extend_from_slice(&e.to_evm_bytes32());
        }
        let digest = keccak256(&buf);
        self.absorb_word(&digest);
    }

    #[inline]
    pub fn squeeze_bytes32(&mut self) -> [u8; 32] {
        let mut blk = [0u8; 96];
        blk[0..32].copy_from_slice(&self.state);
        blk[63] = 0x02; // bytes32(uint256(2))
        blk[88..96].copy_from_slice(&self.counter.to_be_bytes());
        self.counter += 1;
        keccak256(&blk)
    }

    #[inline]
    pub fn challenge_gf256(&mut self) -> Gf256 {
        Gf256::from_evm_bytes32(&self.squeeze_bytes32())
    }

    pub fn challenge_gf256_vec(&mut self, count: usize) -> Vec<Gf256> {
        (0..count).map(|_| self.challenge_gf256()).collect()
    }

    #[inline]
    fn pow_check_state(state: &[u8; 32], bits: u32, nonce: u64) -> bool {
        if bits == 0 {
            return true;
        }
        // Single 128-byte (< 136-byte rate!) Keccak block:
        // `state (32B) || bytes32(3) (32B) || bytes32(bits) (32B) || bytes32(nonce) (32B)`!
        let mut st = [0u64; 25];
        for lane in 0..4 {
            let off = lane * 8;
            st[lane] = u64::from_le_bytes(state[off..off + 8].try_into().unwrap());
        }
        st[7] = 3u64.to_be();
        st[11] = (bits as u64).to_be();
        st[15] = nonce.to_be();
        st[16] = 0x8000_0000_0000_0001u64; // byte 128 = 0x01, byte 135 = 0x80 (LE u64!)
        keccak_f1600(&mut st);

        // First 8 bytes of digest in big-endian are `u64::from_be(st[0].to_le()) == st[0].swap_bytes()`.
        let top64 = st[0].swap_bytes();
        (top64 >> (64 - bits)) == 0
    }

    /// Deterministically grind the minimum `u64` nonce whose `keccak256` digest has `bits` leading zero bits.
    pub fn grind_pow(&mut self, bits: u32) -> u64 {
        assert!(bits <= 32, "PoW bits must be <= 32");
        if bits == 0 {
            self.absorb_u64(0);
            return 0;
        }
        if let Some(gpu_nonce) = crate::gpu::grind_keccak_pow_cuda(&self.state, bits) {
            self.absorb_u64(gpu_nonce);
            return gpu_nonce;
        }
        let snap = self.state;
        const CHUNK: u64 = 65_536;
        let mut base = 0u64;
        let nonce = loop {
            let num_chunks = 64u64;
            let found = (0..num_chunks).into_par_iter().find_map_first(|ci| {
                let start = base + ci * CHUNK;
                let end = start + CHUNK;
                (start..end).find(|&n| Self::pow_check_state(&snap, bits, n))
            });
            if let Some(n) = found {
                break n;
            }
            base += num_chunks * CHUNK;
        };
        self.absorb_u64(nonce);
        nonce
    }

    #[inline]
    pub fn verify_pow(&mut self, bits: u32, nonce: u64) -> bool {
        if bits > 32 || !Self::pow_check_state(&self.state, bits, nonce) {
            return false;
        }
        self.absorb_u64(nonce);
        true
    }

    /// Squeeze `count` distinct sorted query indices in `0..(1 << log_bound)`,
    /// unpacking 4 big-endian `u64`s per squeezed `bytes32` word (matching Yul `shr(192/128/64/0, w)`).
    pub fn challenge_distinct_sorted_queries(
        &mut self,
        log_bound: usize,
        count: usize,
    ) -> Vec<usize> {
        let bound = 1usize << log_bound;
        let target = count.min(bound);
        if target == bound {
            return (0..bound).collect();
        }
        let mask = (bound - 1) as u64;
        let mut sorted: Vec<usize> = Vec::with_capacity(target);
        while sorted.len() < target {
            let blk = self.squeeze_bytes32();
            for word_idx in 0..4 {
                let off = word_idx * 8;
                let raw = u64::from_be_bytes(blk[off..off + 8].try_into().unwrap());
                let q = (raw & mask) as usize;
                if let Err(pos) = sorted.binary_search(&q) {
                    sorted.insert(pos, q);
                    if sorted.len() == target {
                        break;
                    }
                }
            }
        }
        sorted
    }
}

// ============================================================================
// 3. `KeccakMerkleTree` & Linear-Pass Pruned Multi-Proof
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeccakPrunedProof {
    pub siblings: Vec<[u8; 32]>,
}

#[derive(Clone, Debug)]
pub struct KeccakMerkleTree {
    pub log_leaves: usize,
    /// `nodes[1]` is the root; leaves live at `nodes[(1 << log_leaves)..(2 << log_leaves)]`.
    nodes: Vec<[u8; 32]>,
}

impl KeccakMerkleTree {
    #[cfg(feature = "cuda")]
    pub(crate) fn root_only(log_leaves: usize, root: [u8; 32]) -> Self {
        Self {
            log_leaves,
            nodes: vec![[0u8; 32], root],
        }
    }

    pub fn from_leaf_hashes(leaves: Vec<[u8; 32]>) -> Self {
        assert!(leaves.len().is_power_of_two() && !leaves.is_empty());
        let n = leaves.len();
        let log_leaves = n.trailing_zeros() as usize;
        let mut nodes = vec![[0u8; 32]; 2 * n];
        nodes[n..2 * n].copy_from_slice(&leaves);

        for level in (0..log_leaves).rev() {
            let start = 1usize << level;
            let count = 1usize << level;
            let (upper, lower) = nodes.split_at_mut(start * 2);
            let parents = &mut upper[start..start + count];
            let children = &lower[..count * 2];
            if count >= 512 {
                parents
                    .par_iter_mut()
                    .zip(children.par_chunks_exact(2))
                    .for_each(|(p, ch)| {
                        *p = keccak256_pair(&ch[0], &ch[1]);
                    });
            } else {
                for (p, ch) in parents.iter_mut().zip(children.chunks_exact(2)) {
                    *p = keccak256_pair(&ch[0], &ch[1]);
                }
            }
        }
        Self { log_leaves, nodes }
    }

    #[inline]
    pub fn root(&self) -> [u8; 32] {
        self.nodes[1]
    }

    /// Build a deduplicated bottom-up pruned multi-proof for strictly sorted `queries`.
    pub fn open_pruned(&self, sorted_queries: &[usize]) -> KeccakPrunedProof {
        let num_leaves = 1usize << self.log_leaves;
        assert!(!sorted_queries.is_empty());
        for w in sorted_queries.windows(2) {
            assert!(w[0] < w[1], "queries must be strictly sorted");
        }
        assert!(sorted_queries[sorted_queries.len() - 1] < num_leaves);

        let mut siblings = Vec::new();
        let mut cur_idx: Vec<usize> = sorted_queries.iter().map(|&q| num_leaves + q).collect();
        let mut next_idx = Vec::with_capacity(cur_idx.len());

        for _ in 0..self.log_leaves {
            next_idx.clear();
            let mut i = 0usize;
            while i < cur_idx.len() {
                let idx = cur_idx[i];
                let sib = idx ^ 1;
                if i + 1 < cur_idx.len() && cur_idx[i + 1] == sib {
                    i += 2;
                } else {
                    siblings.push(self.nodes[sib]);
                    i += 1;
                }
                next_idx.push(idx >> 1);
            }
            std::mem::swap(&mut cur_idx, &mut next_idx);
        }
        KeccakPrunedProof { siblings }
    }
}

/// Verify a `KeccakPrunedProof` against `root` for strictly sorted `queries` and `leaf_hashes`.
/// Matches `KeccakTranscriptMerkleLib.verifyPrunedMultiProof` in Solidity bit-for-bit.
pub fn verify_keccak_pruned(
    root: &[u8; 32],
    log_leaves: usize,
    sorted_queries: &[usize],
    leaf_hashes: &[[u8; 32]],
    proof: &KeccakPrunedProof,
) -> bool {
    if log_leaves >= 31 || sorted_queries.is_empty() || sorted_queries.len() != leaf_hashes.len() {
        return false;
    }
    let num_leaves = 1usize << log_leaves;
    if sorted_queries[sorted_queries.len() - 1] >= num_leaves {
        return false;
    }
    for w in sorted_queries.windows(2) {
        if w[0] >= w[1] {
            return false;
        }
    }
    if log_leaves == 0 {
        return proof.siblings.is_empty() && &leaf_hashes[0] == root;
    }

    let mut cur_idx: Vec<usize> = sorted_queries.iter().map(|&q| num_leaves + q).collect();
    let mut cur_hash: Vec<[u8; 32]> = leaf_hashes.to_vec();
    let mut next_idx = Vec::with_capacity(cur_idx.len());
    let mut next_hash = Vec::with_capacity(cur_hash.len());
    let mut sib_cursor = 0usize;

    for _ in 0..log_leaves {
        next_idx.clear();
        next_hash.clear();
        let mut i = 0usize;
        while i < cur_idx.len() {
            let idx = cur_idx[i];
            let sib = idx ^ 1;
            let parent_h = if i + 1 < cur_idx.len() && cur_idx[i + 1] == sib {
                let h = keccak256_pair(&cur_hash[i], &cur_hash[i + 1]);
                i += 2;
                h
            } else {
                if sib_cursor >= proof.siblings.len() {
                    return false;
                }
                let sh = &proof.siblings[sib_cursor];
                sib_cursor += 1;
                let h = if (idx & 1) == 0 {
                    keccak256_pair(&cur_hash[i], sh)
                } else {
                    keccak256_pair(sh, &cur_hash[i])
                };
                i += 1;
                h
            };
            next_idx.push(idx >> 1);
            next_hash.push(parent_h);
        }
        std::mem::swap(&mut cur_idx, &mut next_idx);
        std::mem::swap(&mut cur_hash, &mut next_hash);
    }

    sib_cursor == proof.siblings.len() && cur_hash.len() == 1 && &cur_hash[0] == root
}

// ============================================================================
// 4. Lin–Chung–Han Additive Reed–Solomon Subspace Twiddles & BaseFold PCS
// ============================================================================

/// Universal subspace pivots `SK_VK[0..28]` and inverses `INV_SK_VK[0..28]` over `Gf128`.
pub struct SubspaceTwiddles {
    pub sk_vk: [Gf128; 28],
    pub inv_sk_vk: [Gf128; 28],
}

pub fn universal_subspace_twiddles() -> &'static SubspaceTwiddles {
    static CACHE: std::sync::OnceLock<SubspaceTwiddles> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        let rs = BinaryRsCode::new(28, 28);
        let mut sk_vk = [Gf128::ZERO; 28];
        let mut inv_sk_vk = [Gf128::ZERO; 28];
        sk_vk.copy_from_slice(&rs.sk_vk[..28]);
        inv_sk_vk.copy_from_slice(&rs.inv_sk_vk[..28]);
        SubspaceTwiddles { sk_vk, inv_sk_vk }
    })
}

/// Evaluate the normalized `F_2`-linear subspace polynomial `s_hat_{layer_k}(Gf128(domain_idx))`
/// in `layer_k + 1` multiplications (`O(k)` Yul loop in `AdditiveBaseFoldLib.sol`).
#[inline]
pub fn s_hat_eval(layer_k: usize, domain_idx: usize) -> Gf128 {
    let tw = universal_subspace_twiddles();
    let mut t = Gf128(domain_idx as u128);
    for j in 0..layer_k {
        t = t * (t + tw.sk_vk[j]);
    }
    t * tw.inv_sk_vk[layer_k]
}

/// Fold one `8`-element `Gf256` coset at `coset_idx` across 3 consecutive BaseFold layers
/// `(base_layer, base_layer + 1, base_layer + 2)` with challenges `alphas = [a0, a1, a2]`.
#[inline]
pub fn fold_coset_3layers(
    coset: &[Gf256; BASEFOLD_COSET_SIZE],
    base_layer: usize,
    coset_idx: usize,
    alphas: &[Gf256; 3],
) -> Gf256 {
    // Stage 0: layer `k = base_layer`, 4 pairs `(2*t, 2*t + 1)` at `p = (coset_idx << 2) + t`
    let mut s1 = [Gf256::ZERO; 4];
    for t in 0..4 {
        let p = (coset_idx << 2) + t;
        let lam = s_hat_eval(base_layer, (2 * p) << base_layer);
        let y0 = coset[2 * t];
        let y1 = coset[2 * t + 1];
        s1[t] = y0 + alphas[0].add_gf128(lam) * (y0 + y1);
    }
    // Stage 1: layer `k = base_layer + 1`, 2 pairs at `p = (coset_idx << 1) + t`
    let mut s2 = [Gf256::ZERO; 2];
    for t in 0..2 {
        let p = (coset_idx << 1) + t;
        let k1 = base_layer + 1;
        let lam = s_hat_eval(k1, (2 * p) << k1);
        let y0 = s1[2 * t];
        let y1 = s1[2 * t + 1];
        s2[t] = y0 + alphas[1].add_gf128(lam) * (y0 + y1);
    }
    // Stage 2: layer `k = base_layer + 2`, 1 pair at `p = coset_idx`
    let k2 = base_layer + 2;
    let lam = s_hat_eval(k2, (2 * coset_idx) << k2);
    s2[0] + alphas[2].add_gf128(lam) * (s2[0] + s2[1])
}

/// Evaluate `Enc_{shift}(c_final)[q]` directly at domain index `q in 0..(1 << (final_log_msg + LOG_INV_RATE))`
/// by evaluating the multilinear monomial polynomial `c_final` at
/// `(s_hat_{shift}(omega), ..., s_hat_{shift + final_log_msg - 1}(omega))` where `omega = Gf128(q << shift)`.
pub fn eval_shifted_rs_at_query(
    c_final: &[Gf256],
    shift: usize,
    final_log_msg: usize,
    query_idx: usize,
) -> Gf256 {
    debug_assert_eq!(c_final.len(), 1usize << final_log_msg);
    let tw = universal_subspace_twiddles();
    let mut t = Gf128((query_idx as u128) << shift);
    for j in 0..shift {
        t = t * (t + tw.sk_vk[j]);
    }
    let mut basis_pt = Vec::with_capacity(final_log_msg);
    for j in 0..final_log_msg {
        let a_j = t * tw.inv_sk_vk[shift + j];
        basis_pt.push(Gf256::from_gf128(a_j));
        t = t * (t + tw.sk_vk[shift + j]);
    }
    eval_multilinear_monomial_gf256(c_final, &basis_pt)
}

/// Compact quadratic sumcheck round polynomial `p(t) = c_0 + c_1 * t + c_2 * t^2` over `GF(2^256)`
/// with `c_1` omitted (`c_1 = claim + c_2`, since `p(0) + p(1) = c_0 + (c_0 + c_1 + c_2) = c_1 + c_2 = claim`!).
/// Wait: check `p(0) + p(1)` in characteristic 2!
/// `p(0) = c_0`, `p(1) = c_0 + c_1 + c_2` => `p(0) + p(1) = c_1 + c_2 == claim` => `c_1 = claim + c_2`!
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuadraticRoundGf256 {
    pub c0: Gf256,
    pub c2: Gf256,
}

impl QuadraticRoundGf256 {
    #[inline]
    pub fn from_evals_0_1_x(p0: Gf256, p1: Gf256, px: Gf256, x: Gf256, inv_x_x2: Gf256) -> Self {
        // `p(x) + p(0) + x * (p(0) + p(1)) = x * c_1 + x^2 * c_2 + x * (c_1 + c_2) = (x + x^2) * c_2`!
        let num = px + p0 + x * (p0 + p1);
        let c2 = num * inv_x_x2;
        Self { c0: p0, c2 }
    }

    #[inline]
    pub fn eval_at(self, claim: Gf256, r: Gf256) -> Gf256 {
        let c1 = claim + self.c2;
        self.c0 + r * (c1 + r * self.c2)
    }
}

/// Compact cubic sumcheck round polynomial `p(t) = c_0 + c_1*t + c_2*t^2 + c_3*t^3` over `GF(2^256)`
/// with `c_1` omitted (`c_1 = claim + c_2 + c_3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CubicRoundGf256 {
    pub c0: Gf256,
    pub c2: Gf256,
    pub c3: Gf256,
}

impl CubicRoundGf256 {
    #[inline]
    pub fn eval_at(self, claim: Gf256, r: Gf256) -> Gf256 {
        let c1 = claim + self.c2 + self.c3;
        self.c0 + r * (c1 + r * (self.c2 + r * self.c3))
    }
}

/// Pre-committed base-field `Gf128` polynomial oracle (`KeccakMerkleTree` over `8`-element Rate-`1/128` cosets).
#[derive(Clone)]
pub struct BaseFoldCommittedPoly {
    pub log_vars: usize,
    pub evals_lagrange: Vec<Gf128>,
    pub codeword: Vec<Gf128>,
    pub tree: KeccakMerkleTree,
    #[cfg(feature = "cuda")]
    pub(crate) gpu: Option<std::sync::Arc<crate::gpu::GpuBaseFoldPoly>>,
}

impl std::fmt::Debug for BaseFoldCommittedPoly {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BaseFoldCommittedPoly")
            .field("log_vars", &self.log_vars)
            .field("root", &self.root())
            .finish()
    }
}

impl BaseFoldCommittedPoly {
    pub fn commit(evals_lagrange: Vec<Gf128>) -> Self {
        assert!(evals_lagrange.len().is_power_of_two());
        let log_vars = evals_lagrange.len().trailing_zeros() as usize;
        assert!(
            log_vars >= BASEFOLD_FINAL_LOG_MSG + BASEFOLD_LOG_COSET,
            "log_vars must be >= {}",
            BASEFOLD_FINAL_LOG_MSG + BASEFOLD_LOG_COSET
        );

        let mut mono = evals_lagrange.clone();
        mobius_gf128_in_place(&mut mono);

        let log_block = log_vars + BASEFOLD_LOG_INV_RATE;
        let rs = BinaryRsCode::new(log_vars, log_block);
        let n = 1usize << log_block;
        let m = 1usize << log_vars;
        let num_leaves = n >> BASEFOLD_LOG_COSET;

        #[cfg(feature = "cuda")]
        if let Some(gpu_poly) = crate::gpu::commit_basefold_gf128_cuda(&mono, log_vars, &rs) {
            let root = gpu_poly.root();
            let log_leaves = num_leaves.trailing_zeros() as usize;
            return Self {
                log_vars,
                evals_lagrange,
                codeword: Vec::new(),
                tree: KeccakMerkleTree::root_only(log_leaves, root),
                gpu: Some(std::sync::Arc::new(gpu_poly)),
            };
        }

        let num_cosets_rs = n / m;
        let mut codeword = vec![Gf128::ZERO; n];
        codeword
            .par_chunks_exact_mut(m)
            .enumerate()
            .for_each(|(c_idx, slice)| {
                slice.copy_from_slice(&mono);
                rs.ntt_coset_slice(slice, c_idx);
            });
        let _ = num_cosets_rs;

        let mut leaf_hashes = vec![[0u8; 32]; num_leaves];
        leaf_hashes
            .par_iter_mut()
            .zip(codeword.par_chunks_exact(BASEFOLD_COSET_SIZE))
            .for_each(|(h, chunk)| {
                let arr: &[Gf128; BASEFOLD_COSET_SIZE] = chunk.try_into().unwrap();
                *h = hash_coset_gf128(arr);
            });

        let tree = KeccakMerkleTree::from_leaf_hashes(leaf_hashes);
        Self {
            log_vars,
            evals_lagrange,
            codeword,
            tree,
            #[cfg(feature = "cuda")]
            gpu: None,
        }
    }

    #[inline]
    pub fn root(&self) -> [u8; 32] {
        #[cfg(feature = "cuda")]
        if let Some(ref g) = self.gpu {
            return g.root();
        }
        self.tree.root()
    }
}

/// Intermediate folded layer opening (`7` sibling `Gf256` elements per deduplicated coset + pruned Merkle proof).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoldedLayerOpening {
    pub root: [u8; 32],
    /// One `7`-element sibling array for each deduplicated coset query at this layer
    /// (the 8th element at `prev_coset_idx & 7` is reconstructed deterministically from the previous layer's fold!).
    pub coset_siblings: Vec<[Gf256; BASEFOLD_COSET_SIZE - 1]>,
    pub merkle: KeccakPrunedProof,
}

/// Succinct correlated-coset `AdditiveBaseFoldProof` opening `(vk_poly, wit_poly)` at a shared point `r in GF(2^256)^m`
/// (where `vk_poly` has `log_vk <= log_wit`, embedded in the low `2^log_vk` subcube or equal length `log_wit`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DualBaseFoldProof {
    pub rounds: Vec<QuadraticRoundGf256>,
    pub vk_opened_cosets: Vec<[Gf128; BASEFOLD_COSET_SIZE]>,
    pub vk_merkle: KeccakPrunedProof,
    pub wit_opened_cosets: Vec<[Gf128; BASEFOLD_COSET_SIZE]>,
    pub wit_merkle: KeccakPrunedProof,
    pub folded_layers: Vec<FoldedLayerOpening>,
    pub c_final: Vec<Gf256>,
    pub pow_nonce: u64,
}

/// Fold a full `Gf256` RS codeword of length `2 * half` at layer `layer_k` with challenge `alpha`.
fn fold_codeword_layer_gf256(cw: &[Gf256], layer_k: usize, alpha: Gf256) -> Vec<Gf256> {
    let half = cw.len() / 2;
    let mut out = vec![Gf256::ZERO; half];
    if half >= 4096 {
        out.par_iter_mut().enumerate().for_each(|(p, slot)| {
            let lam = s_hat_eval(layer_k, (2 * p) << layer_k);
            let y0 = cw[2 * p];
            let y1 = cw[2 * p + 1];
            *slot = y0 + alpha.add_gf128(lam) * (y0 + y1);
        });
    } else {
        for p in 0..half {
            let lam = s_hat_eval(layer_k, (2 * p) << layer_k);
            let y0 = cw[2 * p];
            let y1 = cw[2 * p + 1];
            out[p] = y0 + alpha.add_gf128(lam) * (y0 + y1);
        }
    }
    out
}

/// Fold a linear combination `vk_cw + gamma * wit_cw` of two base-field `Gf128` codewords at layer `0` with `alpha_0`.
fn fold_dual_base_codeword_layer0(
    vk_cw: &[Gf128],
    wit_cw: &[Gf128],
    gamma: Gf256,
    alpha0: Gf256,
) -> Vec<Gf256> {
    debug_assert_eq!(vk_cw.len(), wit_cw.len());
    let half = wit_cw.len() / 2;
    let mut out = vec![Gf256::ZERO; half];
    out.par_iter_mut().enumerate().for_each(|(p, slot)| {
        let lam = s_hat_eval(0, 2 * p);
        let y0 = gamma.mul_gf128(wit_cw[2 * p]).add_gf128(vk_cw[2 * p]);
        let y1 = gamma
            .mul_gf128(wit_cw[2 * p + 1])
            .add_gf128(vk_cw[2 * p + 1]);
        *slot = y0 + alpha0.add_gf128(lam) * (y0 + y1);
    });
    out
}

/// Deduplicate sorted parent coset indices `q >> 3` while preserving strict ascending order.
#[inline]
pub fn dedup_parent_queries(sorted_child_cosets: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(sorted_child_cosets.len());
    for &q in sorted_child_cosets {
        let p = q >> BASEFOLD_LOG_COSET;
        if out.last().copied() != Some(p) {
            out.push(p);
        }
    }
    out
}

/// Prove joint multilinear evaluations `vk_poly(r) = v_vk` and `wit_poly(r) = v_wit` at `r in GF(2^256)^m`
/// (`m = wit_poly.log_vars == vk_poly.log_vars`, with `(m - BASEFOLD_FINAL_LOG_MSG) % 3 == 0`).
pub fn prove_dual_basefold(
    vk_poly: &BaseFoldCommittedPoly,
    wit_poly: &BaseFoldCommittedPoly,
    r: &[Gf256],
    v_vk: Gf256,
    v_wit: Gf256,
    num_queries: usize,
    pow_bits: u32,
    transcript: &mut KeccakTranscript,
) -> DualBaseFoldProof {
    let m = wit_poly.log_vars;
    assert_eq!(vk_poly.log_vars, m);
    assert_eq!(r.len(), m);
    let fold_rounds = m - BASEFOLD_FINAL_LOG_MSG;
    assert!(
        fold_rounds >= BASEFOLD_LOG_COSET && fold_rounds % BASEFOLD_LOG_COSET == 0,
        "fold_rounds ({fold_rounds}) must be a positive multiple of 3"
    );

    let gamma = transcript.challenge_gf256();
    let mut claim = v_vk + gamma * v_wit;

    // Build combined Lagrange table `f[x] = vk[x] + gamma * wit[x]` and `eq_rem` table for `r`.
    let len = 1usize << m;
    let mut f_evals = vec![Gf256::ZERO; len];
    f_evals.par_iter_mut().enumerate().for_each(|(i, slot)| {
        *slot = gamma
            .mul_gf128(wit_poly.evals_lagrange[i])
            .add_gf128(vk_poly.evals_lagrange[i]);
    });

    // `x_pt = Gf256::Y` satisfies `x_pt != 0, 1` and `x_pt + x_pt^2 = X^127 != 0`!
    let x_pt = Gf256::Y;
    let inv_x_x2 = (x_pt + x_pt.square()).inv().unwrap();

    let mut eq_prefix = Gf256::ONE;
    let mut rounds = Vec::with_capacity(fold_rounds);
    let mut alphas = Vec::with_capacity(fold_rounds);

    let mut cur_cw: Option<Vec<Gf256>> = None;
    let mut committed_trees: Vec<(Vec<Gf256>, KeccakMerkleTree)> = Vec::new();
    #[cfg(feature = "cuda")]
    let mut gpu_session = match (&vk_poly.gpu, &wit_poly.gpu) {
        (Some(vk_g), Some(wit_g)) => {
            crate::gpu::GpuBaseFoldSession::new(vk_g, wit_g, BASEFOLD_LOG_INV_RATE, gamma)
        }
        _ => None,
    };

    for round in 0..fold_rounds {
        let half = f_evals.len() / 2;
        let r_i = r[round];
        let one_plus_ri = Gf256::ONE + r_i;
        let eq_hi = crate::gf256::eq_table_gf256(&r[round + 1..]);

        // Evaluate `p(t) = eq_prefix * sum_{j < half} eq_hi[j] * F(t, j) * ((1 + r_i) + t)` at `t in {0, 1, Y}`:
        // - `t = 0`: `F(0, j) * (1 + r_i)`
        // - `t = 1`: `F(1, j) * r_i`
        // - `t = Y`: `(F(0, j) + Y*(F(0, j) + F(1, j))) * ((1 + r_i) + Y)`
        let eq_y = one_plus_ri + x_pt;
        let (s0, s1, sy) = if half >= 2048 {
            (0..half)
                .into_par_iter()
                .fold(
                    || (Gf256::ZERO, Gf256::ZERO, Gf256::ZERO),
                    |(a0, a1, ay), j| {
                        let w = eq_hi[j];
                        let f0 = f_evals[2 * j];
                        let f1 = f_evals[2 * j + 1];
                        let fy = f0 + x_pt * (f0 + f1);
                        (a0 + w * f0, a1 + w * f1, ay + w * fy)
                    },
                )
                .reduce(
                    || (Gf256::ZERO, Gf256::ZERO, Gf256::ZERO),
                    |(a0, a1, ay), (b0, b1, by)| (a0 + b0, a1 + b1, ay + by),
                )
        } else {
            let mut a0 = Gf256::ZERO;
            let mut a1 = Gf256::ZERO;
            let mut ay = Gf256::ZERO;
            for j in 0..half {
                let w = eq_hi[j];
                let f0 = f_evals[2 * j];
                let f1 = f_evals[2 * j + 1];
                let fy = f0 + x_pt * (f0 + f1);
                a0 += w * f0;
                a1 += w * f1;
                ay += w * fy;
            }
            (a0, a1, ay)
        };

        let p0 = eq_prefix * one_plus_ri * s0;
        let p1 = eq_prefix * r_i * s1;
        let py = eq_prefix * eq_y * sy;
        debug_assert_eq!(
            p0 + p1,
            claim,
            "BaseFold sumcheck round {round} claim mismatch"
        );

        let rp = QuadraticRoundGf256::from_evals_0_1_x(p0, p1, py, x_pt, inv_x_x2);
        transcript.absorb_gf256(rp.c0);
        transcript.absorb_gf256(rp.c2);
        let alpha = transcript.challenge_gf256();

        claim = rp.eval_at(claim, alpha);
        eq_prefix *= Gf256::ONE + r_i + alpha;
        rounds.push(rp);
        alphas.push(alpha);

        fold_lsb_gf256_in_place(&mut f_evals, alpha);

        #[cfg(feature = "cuda")]
        if let Some(ref mut sess) = gpu_session {
            if (round + 1) % BASEFOLD_LOG_COSET == 0 {
                let base_r = round + 1 - BASEFOLD_LOG_COSET;
                let a3 = [alphas[base_r], alphas[base_r + 1], alphas[base_r + 2]];
                let commit_inter = (round + 1) < fold_rounds;
                let res = sess
                    .fold_3_layers(base_r, a3, commit_inter)
                    .expect("GpuBaseFoldSession::fold_3_layers failed");
                if let Some(inter_root) = res {
                    transcript.absorb_word(&inter_root);
                }
            }
            continue;
        }

        // CPU fallback: skip dead codeword folding in the final 3-round block (`c_final` comes from `f_evals`).
        if round + BASEFOLD_LOG_COSET >= fold_rounds
            && (round / BASEFOLD_LOG_COSET) * BASEFOLD_LOG_COSET + BASEFOLD_LOG_COSET == fold_rounds
        {
            continue;
        }
        let next_cw = if round == 0 {
            fold_dual_base_codeword_layer0(&vk_poly.codeword, &wit_poly.codeword, gamma, alpha)
        } else {
            fold_codeword_layer_gf256(cur_cw.as_ref().unwrap(), round, alpha)
        };

        // Commit intermediate coset oracle after every 3 rounds EXCEPT the final step
        if (round + 1) % BASEFOLD_LOG_COSET == 0 && (round + 1) < fold_rounds {
            let num_leaves = next_cw.len() >> BASEFOLD_LOG_COSET;
            let mut leaves = vec![[0u8; 32]; num_leaves];
            leaves
                .par_iter_mut()
                .zip(next_cw.par_chunks_exact(BASEFOLD_COSET_SIZE))
                .for_each(|(h, ch)| {
                    let arr: &[Gf256; BASEFOLD_COSET_SIZE] = ch.try_into().unwrap();
                    *h = hash_coset_gf256(arr);
                });
            let tree = KeccakMerkleTree::from_leaf_hashes(leaves);
            transcript.absorb_word(&tree.root());
            committed_trees.push((next_cw.clone(), tree));
        }
        cur_cw = Some(next_cw);
    }

    // Convert remaining `2^BASEFOLD_FINAL_LOG_MSG` Lagrange evaluations `f_evals` to monomial `c_final`.
    let mut c_final = f_evals;
    crate::gf256::mobius_gf256_in_place(&mut c_final);
    transcript.absorb_gf256_slice(&c_final);

    // Grind 24-bit PoW and squeeze `num_queries` distinct sorted Level-0 coset indices!
    let pow_nonce = transcript.grind_pow(pow_bits);
    let log_l0_cosets = m + BASEFOLD_LOG_INV_RATE - BASEFOLD_LOG_COSET;
    let l0_queries = transcript.challenge_distinct_sorted_queries(log_l0_cosets, num_queries);

    #[cfg(feature = "cuda")]
    if let (Some(sess), Some(vk_g), Some(wit_g)) = (gpu_session, &vk_poly.gpu, &wit_poly.gpu) {
        let vk_opened_cosets = vk_g.extract_cosets(&l0_queries);
        let vk_merkle = vk_g.open_pruned(&l0_queries);
        let wit_opened_cosets = wit_g.extract_cosets(&l0_queries);
        let wit_merkle = wit_g.open_pruned(&l0_queries);
        let folded_layers = sess.open_intermediate_layers(&l0_queries);
        return DualBaseFoldProof {
            rounds,
            vk_opened_cosets,
            vk_merkle,
            wit_opened_cosets,
            wit_merkle,
            folded_layers,
            c_final,
            pow_nonce,
        };
    }

    let mut vk_opened_cosets = Vec::with_capacity(l0_queries.len());
    let mut wit_opened_cosets = Vec::with_capacity(l0_queries.len());
    for &q in &l0_queries {
        let base = q * BASEFOLD_COSET_SIZE;
        vk_opened_cosets.push(
            vk_poly.codeword[base..base + BASEFOLD_COSET_SIZE]
                .try_into()
                .unwrap(),
        );
        wit_opened_cosets.push(
            wit_poly.codeword[base..base + BASEFOLD_COSET_SIZE]
                .try_into()
                .unwrap(),
        );
    }
    let vk_merkle = vk_poly.tree.open_pruned(&l0_queries);
    let wit_merkle = wit_poly.tree.open_pruned(&l0_queries);

    let mut cur_queries = l0_queries;
    let mut folded_layers = Vec::with_capacity(committed_trees.len());
    for (cw, tree) in &committed_trees {
        // Notice: `cur_queries` are the child coset indices `q_prev` from the previous layer!
        // Each `q_prev` folds into position `q_prev` of `cw`, which sits inside coset `p = q_prev >> 3`
        // at local slot `q_prev & 7`. Multiple `q_prev` may share the same parent coset `p`;
        // for canonical deterministic wire layout, for each deduplicated parent coset `p` we omit
        // the slot `first_child & 7` (the first queried child in `cur_queries` belonging to `p`),
        // and verify any second child hitting `p` directly against the reconstructed 8-element coset!
        let parent_queries = dedup_parent_queries(&cur_queries);
        let mut coset_siblings = Vec::with_capacity(parent_queries.len());
        let mut cq_cursor = 0usize;
        for &p in &parent_queries {
            while (cur_queries[cq_cursor] >> BASEFOLD_LOG_COSET) < p {
                cq_cursor += 1;
            }
            let omit_slot = cur_queries[cq_cursor] & (BASEFOLD_COSET_SIZE - 1);
            let base = p * BASEFOLD_COSET_SIZE;
            let mut sibs = [Gf256::ZERO; BASEFOLD_COSET_SIZE - 1];
            let mut dst = 0usize;
            for s in 0..BASEFOLD_COSET_SIZE {
                if s != omit_slot {
                    sibs[dst] = cw[base + s];
                    dst += 1;
                }
            }
            coset_siblings.push(sibs);
        }
        let merkle = tree.open_pruned(&parent_queries);
        folded_layers.push(FoldedLayerOpening {
            root: tree.root(),
            coset_siblings,
            merkle,
        });
        cur_queries = parent_queries;
    }

    let _ = fold_lsb_gf128_to_gf256;
    DualBaseFoldProof {
        rounds,
        vk_opened_cosets,
        vk_merkle,
        wit_opened_cosets,
        wit_merkle,
        folded_layers,
        c_final,
        pow_nonce,
    }
}

/// Verify a `DualBaseFoldProof` against `(vk_root, wit_root)` for point `r in GF(2^256)^m`
/// and claimed evaluations `(v_vk, v_wit)`.
#[allow(clippy::too_many_arguments)]
pub fn verify_dual_basefold(
    vk_root: &[u8; 32],
    wit_root: &[u8; 32],
    log_vars: usize,
    r: &[Gf256],
    v_vk: Gf256,
    v_wit: Gf256,
    num_queries: usize,
    pow_bits: u32,
    proof: &DualBaseFoldProof,
    transcript: &mut KeccakTranscript,
) -> Result<(), BaseFoldError> {
    if r.len() != log_vars || log_vars < BASEFOLD_FINAL_LOG_MSG + BASEFOLD_LOG_COSET {
        return Err(BaseFoldError::InvalidFormat("invalid log_vars"));
    }
    let fold_rounds = log_vars - BASEFOLD_FINAL_LOG_MSG;
    if fold_rounds % BASEFOLD_LOG_COSET != 0 {
        return Err(BaseFoldError::InvalidFormat(
            "fold_rounds not divisible by 3",
        ));
    }
    let expected_inter_layers = (fold_rounds / BASEFOLD_LOG_COSET) - 1;
    if proof.rounds.len() != fold_rounds
        || proof.folded_layers.len() != expected_inter_layers
        || proof.c_final.len() != (1usize << BASEFOLD_FINAL_LOG_MSG)
    {
        return Err(BaseFoldError::InvalidFormat(
            "BaseFold proof length mismatch",
        ));
    }

    let gamma = transcript.challenge_gf256();
    let mut claim = v_vk + gamma * v_wit;
    let mut eq_prefix = Gf256::ONE;
    let mut alphas = Vec::with_capacity(fold_rounds);

    for (round, rp) in proof.rounds.iter().enumerate() {
        transcript.absorb_gf256(rp.c0);
        transcript.absorb_gf256(rp.c2);
        let alpha = transcript.challenge_gf256();
        claim = rp.eval_at(claim, alpha);
        eq_prefix *= Gf256::ONE + r[round] + alpha;
        alphas.push(alpha);

        if (round + 1) % BASEFOLD_LOG_COSET == 0 && (round + 1) < fold_rounds {
            let layer_idx = (round + 1) / BASEFOLD_LOG_COSET - 1;
            transcript.absorb_word(&proof.folded_layers[layer_idx].root);
        }
    }

    transcript.absorb_gf256_slice(&proof.c_final);

    // 1. Terminal sumcheck identity: `claim == eq_prefix * F_final(r[fold_rounds..])`
    let f_final_eval = eval_multilinear_monomial_gf256(&proof.c_final, &r[fold_rounds..]);
    if claim != eq_prefix * f_final_eval {
        return Err(BaseFoldError::Verify(
            "terminal sumcheck evaluation mismatch",
        ));
    }

    // 2. PoW + query derivation
    if !transcript.verify_pow(pow_bits, proof.pow_nonce) {
        return Err(BaseFoldError::Verify("invalid BaseFold PoW nonce"));
    }
    let log_l0_cosets = log_vars + BASEFOLD_LOG_INV_RATE - BASEFOLD_LOG_COSET;
    let l0_queries = transcript.challenge_distinct_sorted_queries(log_l0_cosets, num_queries);
    if proof.vk_opened_cosets.len() != l0_queries.len()
        || proof.wit_opened_cosets.len() != l0_queries.len()
    {
        return Err(BaseFoldError::InvalidFormat(
            "Level-0 opened coset count mismatch",
        ));
    }

    // 3. Authenticate Level-0 `vk_root` and `wit_root` Merkle multi-proofs
    let vk_leaf_hashes: Vec<[u8; 32]> = proof
        .vk_opened_cosets
        .iter()
        .map(hash_coset_gf128)
        .collect();
    if !verify_keccak_pruned(
        vk_root,
        log_l0_cosets,
        &l0_queries,
        &vk_leaf_hashes,
        &proof.vk_merkle,
    ) {
        return Err(BaseFoldError::Verify(
            "VK Level-0 Merkle multi-proof failed",
        ));
    }

    let wit_leaf_hashes: Vec<[u8; 32]> = proof
        .wit_opened_cosets
        .iter()
        .map(hash_coset_gf128)
        .collect();
    if !verify_keccak_pruned(
        wit_root,
        log_l0_cosets,
        &l0_queries,
        &wit_leaf_hashes,
        &proof.wit_merkle,
    ) {
        return Err(BaseFoldError::Verify(
            "Witness Level-0 Merkle multi-proof failed",
        ));
    }

    // 4. Fold Level-0 cosets (`alphas[0..3]`)
    let a0_3: [Gf256; 3] = [alphas[0], alphas[1], alphas[2]];
    let mut cur_queries = l0_queries;
    let mut cur_folded_vals: Vec<Gf256> = Vec::with_capacity(cur_queries.len());
    for (qi, &coset_idx) in cur_queries.iter().enumerate() {
        let vk_c = &proof.vk_opened_cosets[qi];
        let wit_c = &proof.wit_opened_cosets[qi];
        let mut combined = [Gf256::ZERO; BASEFOLD_COSET_SIZE];
        for s in 0..BASEFOLD_COSET_SIZE {
            combined[s] = gamma.mul_gf128(wit_c[s]).add_gf128(vk_c[s]);
        }
        cur_folded_vals.push(fold_coset_3layers(&combined, 0, coset_idx, &a0_3));
    }

    // 5. Authenticate & fold intermediate coset trees
    for (step_idx, layer_open) in proof.folded_layers.iter().enumerate() {
        let base_layer = (step_idx + 1) * BASEFOLD_LOG_COSET;
        let log_layer_cosets = log_l0_cosets - base_layer;
        let parent_queries = dedup_parent_queries(&cur_queries);
        if layer_open.coset_siblings.len() != parent_queries.len() {
            return Err(BaseFoldError::InvalidFormat(
                "folded layer coset count mismatch",
            ));
        }

        let a_step: [Gf256; 3] = [
            alphas[base_layer],
            alphas[base_layer + 1],
            alphas[base_layer + 2],
        ];
        let mut leaf_hashes = Vec::with_capacity(parent_queries.len());
        let mut next_folded_vals = Vec::with_capacity(parent_queries.len());
        let mut cq_cursor = 0usize;

        for (pi, &p_coset) in parent_queries.iter().enumerate() {
            let first_slot = cur_queries[cq_cursor] & (BASEFOLD_COSET_SIZE - 1);
            let first_val = cur_folded_vals[cq_cursor];
            let sibs = &layer_open.coset_siblings[pi];

            let mut full_coset = [Gf256::ZERO; BASEFOLD_COSET_SIZE];
            let mut src = 0usize;
            for s in 0..BASEFOLD_COSET_SIZE {
                if s == first_slot {
                    full_coset[s] = first_val;
                } else {
                    full_coset[s] = sibs[src];
                    src += 1;
                }
            }

            // Every child query falling into `p_coset` MUST match its slot in `full_coset`!
            while cq_cursor < cur_queries.len()
                && (cur_queries[cq_cursor] >> BASEFOLD_LOG_COSET) == p_coset
            {
                let slot = cur_queries[cq_cursor] & (BASEFOLD_COSET_SIZE - 1);
                if full_coset[slot] != cur_folded_vals[cq_cursor] {
                    return Err(BaseFoldError::Verify(
                        "correlated sibling child mismatch in folded coset",
                    ));
                }
                cq_cursor += 1;
            }

            leaf_hashes.push(hash_coset_gf256(&full_coset));
            next_folded_vals.push(fold_coset_3layers(
                &full_coset,
                base_layer,
                p_coset,
                &a_step,
            ));
        }

        if !verify_keccak_pruned(
            &layer_open.root,
            log_layer_cosets,
            &parent_queries,
            &leaf_hashes,
            &layer_open.merkle,
        ) {
            return Err(BaseFoldError::Verify(
                "intermediate layer Merkle multi-proof failed",
            ));
        }

        cur_queries = parent_queries;
        cur_folded_vals = next_folded_vals;
    }

    // 6. Final low-degree RS codeword consistency check against `c_final`
    for (&q_final, &val) in cur_queries.iter().zip(cur_folded_vals.iter()) {
        let expected =
            eval_shifted_rs_at_query(&proof.c_final, fold_rounds, BASEFOLD_FINAL_LOG_MSG, q_final);
        if val != expected {
            return Err(BaseFoldError::Verify(
                "final RS codeword evaluation mismatch",
            ));
        }
    }

    Ok(())
}

impl DualBaseFoldProof {
    /// Encode into flat 32-byte-aligned EVM big-endian wire format for zero-copy Yul `calldataload`.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        // 1. `rounds`: `fold_rounds` x `(c0, c2)` (`64 B` each)
        for rp in &self.rounds {
            out.extend_from_slice(&rp.c0.to_evm_bytes32());
            out.extend_from_slice(&rp.c2.to_evm_bytes32());
        }
        // 2. `folded_layers` roots (`32 B` each, absorbed during folding)
        for fl in &self.folded_layers {
            out.extend_from_slice(&fl.root);
        }
        // 3. `c_final` (`32 * 32 B = 1,024 B`)
        for &c in &self.c_final {
            out.extend_from_slice(&c.to_evm_bytes32());
        }
        // 4. `pow_nonce` (`32 B` EVM uint256 word)
        out.extend_from_slice(&u64_to_evm_word(self.pow_nonce));
        // 5. Level-0 `vk_opened_cosets` (`Q * 128 B`) + `vk_merkle` (`u32 count` in 32B word + siblings)
        for coset in &self.vk_opened_cosets {
            for &v in coset {
                out.extend_from_slice(&v.0.to_be_bytes());
            }
        }
        out.extend_from_slice(&u64_to_evm_word(self.vk_merkle.siblings.len() as u64));
        for s in &self.vk_merkle.siblings {
            out.extend_from_slice(s);
        }
        // 6. Level-0 `wit_opened_cosets` (`Q * 128 B`) + `wit_merkle`
        for coset in &self.wit_opened_cosets {
            for &v in coset {
                out.extend_from_slice(&v.0.to_be_bytes());
            }
        }
        out.extend_from_slice(&u64_to_evm_word(self.wit_merkle.siblings.len() as u64));
        for s in &self.wit_merkle.siblings {
            out.extend_from_slice(s);
        }
        // 7. Intermediate `folded_layers` (`parent_count` 32B word + `parent_count * 7 * 32 B` + `sib_count` 32B + siblings)
        for fl in &self.folded_layers {
            out.extend_from_slice(&u64_to_evm_word(fl.coset_siblings.len() as u64));
            for sibs in &fl.coset_siblings {
                for &v in sibs {
                    out.extend_from_slice(&v.to_evm_bytes32());
                }
            }
            out.extend_from_slice(&u64_to_evm_word(fl.merkle.siblings.len() as u64));
            for s in &fl.merkle.siblings {
                out.extend_from_slice(s);
            }
        }
    }

    pub fn decode_from(
        bytes: &[u8],
        cursor: &mut usize,
        log_vars: usize,
        num_queries: usize,
    ) -> Result<Self, BaseFoldError> {
        let take32 = |c: &mut usize| -> Result<[u8; 32], BaseFoldError> {
            if *c + 32 > bytes.len() {
                return Err(BaseFoldError::InvalidFormat(
                    "unexpected EOF in BaseFold calldata",
                ));
            }
            let w: [u8; 32] = bytes[*c..*c + 32].try_into().unwrap();
            *c += 32;
            Ok(w)
        };
        let take_u64_word = |c: &mut usize| -> Result<u64, BaseFoldError> {
            let w = take32(c)?;
            if w[0..24] != [0u8; 24] {
                return Err(BaseFoldError::InvalidFormat(
                    "non-canonical u64 word in calldata",
                ));
            }
            Ok(u64::from_be_bytes(w[24..32].try_into().unwrap()))
        };
        let take_coset128 = |c: &mut usize| -> Result<[Gf128; BASEFOLD_COSET_SIZE], BaseFoldError> {
            if *c + 128 > bytes.len() {
                return Err(BaseFoldError::InvalidFormat(
                    "unexpected EOF reading Gf128 coset",
                ));
            }
            let mut arr = [Gf128::ZERO; BASEFOLD_COSET_SIZE];
            for s in 0..BASEFOLD_COSET_SIZE {
                let off = *c + s * 16;
                arr[s] = Gf128(u128::from_be_bytes(
                    bytes[off..off + 16].try_into().unwrap(),
                ));
            }
            *c += 128;
            Ok(arr)
        };

        if log_vars < BASEFOLD_FINAL_LOG_MSG + BASEFOLD_LOG_COSET {
            return Err(BaseFoldError::InvalidFormat("log_vars too small"));
        }
        let fold_rounds = log_vars - BASEFOLD_FINAL_LOG_MSG;
        if fold_rounds % BASEFOLD_LOG_COSET != 0 {
            return Err(BaseFoldError::InvalidFormat(
                "fold_rounds not divisible by 3",
            ));
        }
        let inter_layers = (fold_rounds / BASEFOLD_LOG_COSET) - 1;

        let mut rounds = Vec::with_capacity(fold_rounds);
        for _ in 0..fold_rounds {
            let c0 = Gf256::from_evm_bytes32(&take32(cursor)?);
            let c2 = Gf256::from_evm_bytes32(&take32(cursor)?);
            rounds.push(QuadraticRoundGf256 { c0, c2 });
        }
        let mut inter_roots = Vec::with_capacity(inter_layers);
        for _ in 0..inter_layers {
            inter_roots.push(take32(cursor)?);
        }
        let final_len = 1usize << BASEFOLD_FINAL_LOG_MSG;
        let mut c_final = Vec::with_capacity(final_len);
        for _ in 0..final_len {
            c_final.push(Gf256::from_evm_bytes32(&take32(cursor)?));
        }
        let pow_nonce = take_u64_word(cursor)?;

        let log_l0_cosets = log_vars + BASEFOLD_LOG_INV_RATE - BASEFOLD_LOG_COSET;
        let q_cnt = num_queries.min(1usize << log_l0_cosets);

        let mut vk_opened_cosets = Vec::with_capacity(q_cnt);
        for _ in 0..q_cnt {
            vk_opened_cosets.push(take_coset128(cursor)?);
        }
        let vk_sib_len = take_u64_word(cursor)? as usize;
        if vk_sib_len > q_cnt * log_l0_cosets {
            return Err(BaseFoldError::InvalidFormat("excessive vk Merkle siblings"));
        }
        let mut vk_sibs = Vec::with_capacity(vk_sib_len);
        for _ in 0..vk_sib_len {
            vk_sibs.push(take32(cursor)?);
        }

        let mut wit_opened_cosets = Vec::with_capacity(q_cnt);
        for _ in 0..q_cnt {
            wit_opened_cosets.push(take_coset128(cursor)?);
        }
        let wit_sib_len = take_u64_word(cursor)? as usize;
        if wit_sib_len > q_cnt * log_l0_cosets {
            return Err(BaseFoldError::InvalidFormat(
                "excessive wit Merkle siblings",
            ));
        }
        let mut wit_sibs = Vec::with_capacity(wit_sib_len);
        for _ in 0..wit_sib_len {
            wit_sibs.push(take32(cursor)?);
        }

        let mut folded_layers = Vec::with_capacity(inter_layers);
        for root in inter_roots {
            let p_cnt = take_u64_word(cursor)? as usize;
            if p_cnt == 0 || p_cnt > q_cnt {
                return Err(BaseFoldError::InvalidFormat("invalid parent coset count"));
            }
            let mut coset_siblings = Vec::with_capacity(p_cnt);
            for _ in 0..p_cnt {
                let mut sib7 = [Gf256::ZERO; BASEFOLD_COSET_SIZE - 1];
                for slot in &mut sib7 {
                    *slot = Gf256::from_evm_bytes32(&take32(cursor)?);
                }
                coset_siblings.push(sib7);
            }
            let msib_len = take_u64_word(cursor)? as usize;
            if msib_len > p_cnt * log_l0_cosets {
                return Err(BaseFoldError::InvalidFormat(
                    "excessive folded Merkle siblings",
                ));
            }
            let mut msibs = Vec::with_capacity(msib_len);
            for _ in 0..msib_len {
                msibs.push(take32(cursor)?);
            }
            folded_layers.push(FoldedLayerOpening {
                root,
                coset_siblings,
                merkle: KeccakPrunedProof { siblings: msibs },
            });
        }

        Ok(Self {
            rounds,
            vk_opened_cosets,
            vk_merkle: KeccakPrunedProof { siblings: vk_sibs },
            wit_opened_cosets,
            wit_merkle: KeccakPrunedProof { siblings: wit_sibs },
            folded_layers,
            c_final,
            pow_nonce,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gf256::mle_eval_gf128_at_gf256;

    #[test]
    fn ethereum_keccak256_matches_official_vectors() {
        // keccak256("") == c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470
        let empty = keccak256(b"");
        assert_eq!(
            empty,
            [
                0xc5, 0xd2, 0x46, 0x01, 0x86, 0xf7, 0x23, 0x3c, 0x92, 0x7e, 0x7d, 0xb2, 0xdc, 0xc7,
                0x03, 0xc0, 0xe5, 0x00, 0xb6, 0x53, 0xca, 0x82, 0x27, 0x3b, 0x7b, 0xfa, 0xd8, 0x04,
                0x5d, 0x85, 0xa4, 0x70
            ]
        );
        // keccak256("abc") == 4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45
        let abc = keccak256(b"abc");
        assert_eq!(
            abc,
            [
                0x4e, 0x03, 0x65, 0x7a, 0xea, 0x45, 0xa9, 0x4f, 0xc7, 0xd4, 0x7b, 0xa8, 0x26, 0xc8,
                0xd6, 0x67, 0xc0, 0xd1, 0xe6, 0xe3, 0x3a, 0x64, 0xa0, 0x36, 0xec, 0x44, 0xf5, 0x8f,
                0xa1, 0x2d, 0x6c, 0x45
            ]
        );
        // Check `keccak256_pair` equals `keccak256(left || right)`
        let mut concat = [0u8; 64];
        concat[0..32].copy_from_slice(&empty);
        concat[32..64].copy_from_slice(&abc);
        assert_eq!(keccak256_pair(&empty, &abc), keccak256(&concat));
    }

    #[test]
    fn dual_basefold_roundtrip_wire_encoding_and_tamper_rejection() {
        // Test `log_vars = 11` (`fold_rounds = 11 - 5 = 6` -> 2 folding stages, 1 intermediate tree)
        // AND `log_vars = 14` (`fold_rounds = 14 - 5 = 9` -> 3 folding stages, 2 intermediate trees)
        for log_vars in [11usize, 14usize] {
            let n = 1usize << log_vars;
            let vk_vals: Vec<Gf128> = (0..n)
                .map(|i| Gf128(((i as u128).wrapping_mul(0x517c_c1b7_2722_0a95)) ^ 0xdead_beef))
                .collect();
            let wit_vals: Vec<Gf128> = (0..n)
                .map(|i| {
                    Gf128(((i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ ((i as u128) << 71))
                })
                .collect();

            let vk_poly = BaseFoldCommittedPoly::commit(vk_vals);
            let wit_poly = BaseFoldCommittedPoly::commit(wit_vals);

            let mut pt_tr = KeccakTranscript::new(b"test-pt");
            let r = pt_tr.challenge_gf256_vec(log_vars);
            let v_vk = mle_eval_gf128_at_gf256(&vk_poly.evals_lagrange, &r);
            let v_wit = mle_eval_gf128_at_gf256(&wit_poly.evals_lagrange, &r);

            // Use `pow_bits = 12` in fast unit test, `Q = BASEFOLD_PROFILE_A_QUERIES (54)`
            let pow_bits = 12;
            let mut p_tr = KeccakTranscript::new(b"basefold-test");
            p_tr.absorb_word(&vk_poly.root());
            p_tr.absorb_word(&wit_poly.root());
            let proof = prove_dual_basefold(
                &vk_poly,
                &wit_poly,
                &r,
                v_vk,
                v_wit,
                BASEFOLD_PROFILE_A_QUERIES,
                pow_bits,
                &mut p_tr,
            );

            let mut wire = Vec::new();
            proof.encode_into(&mut wire);
            let mut cursor = 0usize;
            let decoded = DualBaseFoldProof::decode_from(
                &wire,
                &mut cursor,
                log_vars,
                BASEFOLD_PROFILE_A_QUERIES,
            )
            .unwrap();
            assert_eq!(cursor, wire.len());
            assert_eq!(decoded, proof);

            let mut v_tr = KeccakTranscript::new(b"basefold-test");
            v_tr.absorb_word(&vk_poly.root());
            v_tr.absorb_word(&wit_poly.root());
            verify_dual_basefold(
                &vk_poly.root(),
                &wit_poly.root(),
                log_vars,
                &r,
                v_vk,
                v_wit,
                BASEFOLD_PROFILE_A_QUERIES,
                pow_bits,
                &decoded,
                &mut v_tr,
            )
            .expect("valid DualBaseFoldProof must verify");

            // Tamper claimed `v_wit` -> must fail
            let mut v_tr_bad = KeccakTranscript::new(b"basefold-test");
            v_tr_bad.absorb_word(&vk_poly.root());
            v_tr_bad.absorb_word(&wit_poly.root());
            assert!(verify_dual_basefold(
                &vk_poly.root(),
                &wit_poly.root(),
                log_vars,
                &r,
                v_vk,
                v_wit + Gf256::ONE,
                BASEFOLD_PROFILE_A_QUERIES,
                pow_bits,
                &decoded,
                &mut v_tr_bad,
            )
            .is_err());

            // Flip a byte in `wire` -> must fail decode or verify
            let mut bad_wire = wire.clone();
            let mid = bad_wire.len() / 2;
            bad_wire[mid] ^= 0x01;
            let mut cur2 = 0usize;
            if let Ok(bad_dec) = DualBaseFoldProof::decode_from(
                &bad_wire,
                &mut cur2,
                log_vars,
                BASEFOLD_PROFILE_A_QUERIES,
            ) {
                let mut v_tr2 = KeccakTranscript::new(b"basefold-test");
                v_tr2.absorb_word(&vk_poly.root());
                v_tr2.absorb_word(&wit_poly.root());
                assert!(verify_dual_basefold(
                    &vk_poly.root(),
                    &wit_poly.root(),
                    log_vars,
                    &r,
                    v_vk,
                    v_wit,
                    BASEFOLD_PROFILE_A_QUERIES,
                    pow_bits,
                    &bad_dec,
                    &mut v_tr2,
                )
                .is_err());
            }
        }
    }
}
