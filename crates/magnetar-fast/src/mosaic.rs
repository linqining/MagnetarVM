//! MosaicPCS (Section 5.2) + Diamond–Posen Ring Switching [13] over `Ligerito`.
//!
//! Packs arbitrarily many bit-valued polynomials `p_0, ..., p_{N-1}` (each of
//! power-of-two bit length `2^ell_i`, with `ell_i >= 7`) onto disjoint aligned
//! subcubes of ONE bit polynomial `G: {0,1}^ell -> B`.
//!
//! Because our `F_2`-basis of `K = GF(2^128)` is `beta_j = X^j = Gf128(1 << j)`,
//! the packed polynomial `P_G: {0,1}^(ell - 7) -> K` is literally the raw
//! `&[Gf128]` slice holding `G`'s bits (zero-copy!).
//!
//! Opening flow:
//! 1. **Lift**: each local claim `p_i(r_i) = v_i` lifts for free to `G(r_i || s_i) = v_i`.
//! 2. **Batch**: ONE sum-check reduces all lifted claims to ONE claim `G(r_G) = v_G`
//!    (first 7 bit rounds run on 128-entry byte-bucketed sums in <0.1ms; word
//!    rounds fold round 7 on the fly to halve memory!).
//! 3. **Ring Switch**: reduces `G(r_G) = v_G` to ONE claim `P_G(r*) = v*` on the
//!    packed polynomial using the precomputed 128x128 inverse Moore matrix for
//!    `O(ell)` Frobenius verifier evaluation.
//! 4. **Ligerito Open**: ONE single multilinear Ligerito evaluation argument
//!    proves `P_G(r*) = v*` against the protocol's sole commitment `cm_G`.

use crate::field::{
    eq_eval, eq_eval_bool, eq_table, eq_table_into, eval_u128_tbl16, eval_u128_tbl16_dense,
    fold_lsb_in_place, fold_lsb_many_in_place, ByteBitLut, FixedGf128, Gf128,
};
use crate::ligerito::{
    commit, commit_zk, open_multilinear, open_multilinear_ref, open_multilinear_zk,
    open_multilinear_zk_with_ctx, verify_multilinear, verify_multilinear_zk,
    verify_multilinear_zk_with_ctx, LigeritoCommitment, LigeritoConfig, LigeritoError,
    LigeritoProof, LigeritoProverState, LigeritoZkProof, LIGERITO_MAX_LOG_SIZE,
    LIGERITO_ZK_BLIND_ROWS, LIGERITO_ZK_MIN_LOG_SIZE,
};
use crate::merkle::Hash;
use crate::rng::ZkRng;
use crate::sumcheck::{prove_product2_rounds, verify_sumcheck, RoundPoly, SumcheckProof};
use crate::transcript::Transcript;
use crate::zk_sumcheck::{
    prove_masked_product2_with_state, push_masked_product2_round, verify_masked_sumcheck,
    verify_small_linear_claims, Char2MaskPoly, ZkLinear, ZkProverCtx, ZkRoundMasker,
    ZkSmallLinearClaim, ZkSmallVectorPcs, ZkSmallVectorProof, ZkSumcheckProof, ZkVal,
    ZkVerifierCtx,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MosaicError {
    #[error("component {0} log_bits {1} must be >= 7 (128-bit aligned)")]
    TooSmallComponent(usize, usize),
    #[error("packed Mosaic layout requires log_len {packed_log_len} > maximum {max_log_len}")]
    LayoutTooLarge {
        packed_log_len: usize,
        max_log_len: usize,
    },
    #[error("claim component id {0} out of range")]
    InvalidComponent(usize),
    #[error("claim point length {actual} does not match component log_bits {expected}")]
    ClaimPointMismatch { actual: usize, expected: usize },
    #[error("MosaicPCS verification failed: {0}")]
    Verify(&'static str),
    #[error(transparent)]
    Ligerito(#[from] LigeritoError),
}

/// Aligned subcube descriptor for one bit-valued component inside `G`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MosaicComponentSpec {
    pub id: usize,
    /// `log2` of the number of bits in this component (`>= 7`).
    pub log_bits: usize,
    /// Word offset inside `P_G` (each word = 128 bits = 1 `Gf128`).
    /// Always a multiple of `1 << (log_bits - 7)`.
    pub word_offset: usize,
    /// Fixed Boolean suffix `s_i = (word_offset << 7) >> log_bits` of width `total_log_bits - log_bits`.
    pub suffix: usize,
}

impl MosaicComponentSpec {
    #[inline]
    pub fn word_len(&self) -> usize {
        1usize << (self.log_bits - 7)
    }

    #[inline]
    pub fn bit_len(&self) -> usize {
        1usize << self.log_bits
    }
}

/// Public layout placing all committed bit polynomials onto disjoint aligned subcubes of `G`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MosaicLayout {
    pub components: Vec<MosaicComponentSpec>,
    /// `ell`: total bit polynomial has `2^total_log_bits` bits.
    pub total_log_bits: usize,
    /// `ell - 7`: packed `P_G` has `2^packed_log_len` `Gf128` elements.
    pub packed_log_len: usize,
}

impl MosaicLayout {
    /// Deterministic greedy aligned subcube layout from component bit arities (`each >= 7`).
    ///
    /// Places larger components first so there is zero alignment fragmentation!
    pub fn from_log_bits(log_bits_list: &[usize]) -> Result<Self, MosaicError> {
        let mut order: Vec<(usize, usize)> = log_bits_list
            .iter()
            .enumerate()
            .map(|(id, &lb)| (id, lb))
            .collect();
        let max_packed_log = LIGERITO_MAX_LOG_SIZE.min((usize::BITS as usize) - 2);
        let max_words = 1usize << max_packed_log;
        for &(id, lb) in &order {
            if lb < 7 {
                return Err(MosaicError::TooSmallComponent(id, lb));
            }
            if lb - 7 > max_packed_log {
                return Err(MosaicError::LayoutTooLarge {
                    packed_log_len: lb - 7,
                    max_log_len: max_packed_log,
                });
            }
        }
        // Largest first guarantees every placement is already naturally aligned!
        order.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut cursor_words = 0usize;
        let mut specs = vec![
            MosaicComponentSpec {
                id: 0,
                log_bits: 7,
                word_offset: 0,
                suffix: 0,
            };
            log_bits_list.len()
        ];

        for (id, lb) in order {
            let wlen = 1usize << (lb - 7);
            // Round cursor up to a multiple of `wlen` (already exact when sorted descending!).
            let aligned = (cursor_words + wlen - 1) & !(wlen - 1);
            let next_cursor = aligned
                .checked_add(wlen)
                .ok_or(MosaicError::LayoutTooLarge {
                    packed_log_len: max_packed_log + 1,
                    max_log_len: max_packed_log,
                })?;
            if next_cursor > max_words {
                return Err(MosaicError::LayoutTooLarge {
                    packed_log_len: max_packed_log + 1,
                    max_log_len: max_packed_log,
                });
            }
            specs[id] = MosaicComponentSpec {
                id,
                log_bits: lb,
                word_offset: aligned,
                suffix: aligned >> (lb - 7),
            };
            cursor_words = next_cursor;
        }

        // Ligerito requires `packed_log_len >= 6` (at least 64 `Gf128` words).
        let packed_words = cursor_words.max(64).next_power_of_two();
        let packed_log_len = packed_words.trailing_zeros() as usize;
        if packed_log_len > max_packed_log
            || !LigeritoConfig::for_log_size(packed_log_len).is_valid()
        {
            return Err(MosaicError::LayoutTooLarge {
                packed_log_len,
                max_log_len: max_packed_log,
            });
        }
        let total_log_bits = packed_log_len + 7;

        Ok(Self {
            components: specs,
            total_log_bits,
            packed_log_len,
        })
    }

    /// Zero-knowledge layout reserving `LIGERITO_ZK_BLIND_ROWS * 2^initial_k` unused tail words
    /// for 120-bit ZK query blinding (`packed_log_len >= 11`).
    pub fn from_log_bits_zk(log_bits_list: &[usize]) -> Result<Self, MosaicError> {
        let max_packed_log = LIGERITO_MAX_LOG_SIZE.min((usize::BITS as usize) - 2);
        let base = Self::from_log_bits(log_bits_list)?;
        let cursor_words: usize = base
            .components
            .iter()
            .map(|c| c.word_offset + c.word_len())
            .max()
            .unwrap_or(0);
        let mut packed_log = base.packed_log_len.max(LIGERITO_ZK_MIN_LOG_SIZE);
        loop {
            if packed_log > max_packed_log {
                return Err(MosaicError::LayoutTooLarge {
                    packed_log_len: packed_log,
                    max_log_len: max_packed_log,
                });
            }
            let cfg = LigeritoConfig::for_log_size_zk(packed_log);
            if cfg.is_valid() {
                let packed_words = 1usize << packed_log;
                let blind_words = LIGERITO_ZK_BLIND_ROWS * (1usize << cfg.initial_k);
                if cursor_words.saturating_add(blind_words) <= packed_words {
                    return Ok(Self {
                        components: base.components,
                        total_log_bits: packed_log + 7,
                        packed_log_len: packed_log,
                    });
                }
            }
            packed_log += 1;
        }
    }

    #[inline]
    pub fn packed_len(&self) -> usize {
        1usize << self.packed_log_len
    }

    /// Validate structural invariants on a potentially deserialized `MosaicLayout`:
    /// dimensions, subcube alignment, suffix consistency, and pairwise disjointness.
    pub fn validate(&self) -> Result<(), MosaicError> {
        let max_packed_log = LIGERITO_MAX_LOG_SIZE.min((usize::BITS as usize) - 2);
        if self.packed_log_len < 6
            || self.packed_log_len > max_packed_log
            || self.total_log_bits != self.packed_log_len + 7
        {
            return Err(MosaicError::Verify("invalid Mosaic layout dimensions"));
        }
        let max_words = 1usize << self.packed_log_len;
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(self.components.len());
        for (idx, spec) in self.components.iter().enumerate() {
            if spec.id != idx {
                return Err(MosaicError::Verify("Mosaic component id mismatch"));
            }
            if spec.log_bits < 7 || spec.log_bits > self.total_log_bits {
                return Err(MosaicError::Verify(
                    "Mosaic component log_bits out of range",
                ));
            }
            let wlen = 1usize << (spec.log_bits - 7);
            if (spec.word_offset & (wlen - 1)) != 0
                || spec.suffix != (spec.word_offset >> (spec.log_bits - 7))
            {
                return Err(MosaicError::Verify(
                    "Mosaic component subcube misaligned or suffix mismatch",
                ));
            }
            let end = spec
                .word_offset
                .checked_add(wlen)
                .ok_or(MosaicError::Verify("Mosaic component word range overflow"))?;
            if end > max_words {
                return Err(MosaicError::Verify("Mosaic component exceeds packed_len"));
            }
            ranges.push((spec.word_offset, end));
        }
        ranges.sort_unstable_by_key(|r| r.0);
        for w in ranges.windows(2) {
            if w[0].1 > w[1].0 {
                return Err(MosaicError::Verify("Mosaic components overlap"));
            }
        }
        Ok(())
    }
}

/// An evaluation claim `p_{comp_id}(point) = value` on a bit-valued component.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BitClaim {
    pub comp_id: usize,
    pub point: Vec<Gf128>,
    pub value: Gf128,
}

/// Committed MosaicPCS polynomial owned by the prover.
#[derive(Clone)]
pub struct MosaicCommitted {
    pub layout: MosaicLayout,
    /// Packed representation `P_G` (length `2^(ell - 7)`). Zero outside subcubes.
    pub packed: Vec<Gf128>,
    pub ligerito: LigeritoProverState,
}

impl MosaicCommitted {
    #[inline]
    pub fn commitment(&self) -> LigeritoCommitment {
        self.ligerito.commitment()
    }
}

/// Complete MosaicPCS batching + ring-switching + Ligerito opening proof.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MosaicProof {
    /// Batching sum-check over all `ell` bit variables of `G`.
    pub batch_sumcheck: SumcheckProof,
    /// Claimed evaluation `v_G = G_tilde(r_G)`.
    pub v_g: Gf128,
    /// Ring-switching partial evaluations `s_0 .. s_127` (2 KiB).
    pub rs_partials: Vec<Gf128>,
    /// Ring-switching sum-check over `ell - 7` packed word variables.
    pub rs_sumcheck: SumcheckProof,
    /// Claimed evaluation `v* = P_G_tilde(r*)`.
    pub v_star: Gf128,
    /// Single Ligerito multilinear opening for `P_G(r*) = v*`.
    pub ligerito_proof: LigeritoProof,
}

/// Pre-initialize the cached 128x128 inverse Moore matrix used by Ring Switching.
pub fn warm_up_ring_switch() {
    let _ = inv_moore_matrix();
}

/// Commit once to the pre-packed `P_G` buffer matching `layout`.
pub fn commit_mosaic(
    layout: MosaicLayout,
    packed: Vec<Gf128>,
) -> Result<MosaicCommitted, MosaicError> {
    assert_eq!(packed.len(), layout.packed_len());
    let ligerito = commit(&packed)?;
    Ok(MosaicCommitted {
        layout,
        packed,
        ligerito,
    })
}

/// Evaluate a bit-packed component (`&[Gf128]` where each `Gf128` holds 128 bits,
/// bit `b` of word `w` is global bit `(w << 7) | b`) at `point` (`len = log_bits >= 7`).
pub fn eval_bit_component(words: &[Gf128], point: &[Gf128]) -> Gf128 {
    let lb = point.len();
    debug_assert!(lb >= 7);
    debug_assert_eq!(words.len(), 1usize << (lb - 7));
    let eq_lo = eq_table(&point[..7]);
    let lut = ByteBitLut::from_weights(&eq_lo);
    let tbl16 = lut.as_tbl16();
    let eq_hi = eq_table(&point[7..]);
    if words.len() >= 4096 {
        words
            .par_chunks(2048)
            .zip(eq_hi.par_chunks(2048))
            .map(|(w_chunk, e_chunk)| {
                let mut acc = Gf128::ZERO;
                for (&w, &e) in w_chunk.iter().zip(e_chunk.iter()) {
                    if w.0 != 0 {
                        acc += eval_u128_tbl16_dense(tbl16, w.0) * e;
                    }
                }
                acc
            })
            .reduce(|| Gf128::ZERO, |a, b| a + b)
    } else {
        let mut acc = Gf128::ZERO;
        for (&w, &e) in words.iter().zip(eq_hi.iter()) {
            if w.0 != 0 {
                acc += eval_u128_tbl16_dense(tbl16, w.0) * e;
            }
        }
        acc
    }
}

/// Accumulate `S[u] = sum_v bit(words[v], u) * weights[v]` for all `u in 0..128`
/// using 100% branchless 32-nibble L1-resident bucket accumulation (only 8 KiB, ZERO field multiplications!).
fn accumulate_128_bit_sums(words: &[Gf128], weights: &[Gf128], parallel: bool) -> [Gf128; 128] {
    debug_assert_eq!(words.len(), weights.len());
    let accum_into = |buckets: &mut [[Gf128; 16]; 32], w_slice: &[Gf128], e_slice: &[Gf128]| {
        for (&w, &e) in w_slice.iter().zip(e_slice.iter()) {
            let raw = w.0;
            if raw == 0 {
                continue;
            }
            let ev = e.0;
            let lo = raw as u64;
            if lo != 0 {
                for n in 0..16 {
                    buckets[n][((lo >> (n * 4)) & 0xf) as usize].0 ^= ev;
                }
            }
            let hi = (raw >> 64) as u64;
            if hi != 0 {
                for n in 0..16 {
                    buckets[16 + n][((hi >> (n * 4)) & 0xf) as usize].0 ^= ev;
                }
            }
        }
    };

    let merged = if parallel && words.len() >= 8_192 {
        let chunk_sz = if words.len() >= 131_072 { 8192 } else { 4096 };
        words
            .par_chunks(chunk_sz)
            .zip(weights.par_chunks(chunk_sz))
            .fold(
                || Box::new([[Gf128::ZERO; 16]; 32]),
                |mut buckets, (ws, es)| {
                    accum_into(&mut buckets, ws, es);
                    buckets
                },
            )
            .reduce(
                || Box::new([[Gf128::ZERO; 16]; 32]),
                |mut a, b| {
                    for n in 0..32 {
                        for v in 1..16 {
                            a[n][v] += b[n][v];
                        }
                    }
                    a
                },
            )
    } else {
        let mut buckets = Box::new([[Gf128::ZERO; 16]; 32]);
        accum_into(&mut buckets, words, weights);
        buckets
    };

    // Extract the 128 individual bit sums from the 32 x 16 nibble buckets (`v == 0` is unused!).
    let mut out = [Gf128::ZERO; 128];
    for n in 0..32 {
        let tbl = &merged[n];
        for bit in 0..4usize {
            let mask = 1usize << bit;
            let mut acc = Gf128::ZERO;
            for v in 1..16usize {
                if (v & mask) != 0 {
                    acc += tbl[v];
                }
            }
            out[n * 4 + bit] = acc;
        }
    }
    out
}

/// Threshold (`packed_len > 2^24` = 256 MiB) above which MosaicPCS Phase 1b and Phase 2
/// fuse 2 sumcheck rounds on the fly:
/// - `<= 2^24` (`2^16..2^22` Non-ZK & ZK): uses cached `eq_hi` + single-pass `g_full` (~4x faster!).
/// - `> 2^24` (`2^25..2^26` recursion): fuses 2 rounds so peak extra RAM stays `0.5 * packed`
///   (saves 4 GiB at `2^25` and 8 GiB at `2^26`!).
const MOSAIC_QUARTER_FUSION_LEN: usize = 1usize << 24;

/// Compute `S[u] = sum_{v=0}^{4*Q-1} bit(packed[v], u) * f[v & 3] * eq_q[v >> 2]`
/// using 4 L1-resident 8 KiB branchless nibble-bucket tables (ZERO field multiplications in the inner loop!).
fn accumulate_128_bit_sums_quad(packed: &[Gf128], eq_q: &[Gf128], f: [Gf128; 4]) -> [Gf128; 128] {
    debug_assert_eq!(packed.len(), eq_q.len() * 4);
    let accum_quad =
        |buckets: &mut [[[Gf128; 16]; 32]; 4], p_slice: &[Gf128], e_slice: &[Gf128]| {
            for (i, &e) in e_slice.iter().enumerate() {
                let ev = e.0;
                let base = i * 4;
                for lane in 0..4 {
                    let raw = p_slice[base + lane].0;
                    if raw == 0 {
                        continue;
                    }
                    let b = &mut buckets[lane];
                    let lo = raw as u64;
                    if lo != 0 {
                        for n in 0..16 {
                            b[n][((lo >> (n * 4)) & 0xf) as usize].0 ^= ev;
                        }
                    }
                    let hi = (raw >> 64) as u64;
                    if hi != 0 {
                        for n in 0..16 {
                            b[16 + n][((hi >> (n * 4)) & 0xf) as usize].0 ^= ev;
                        }
                    }
                }
            }
        };

    let merged = if eq_q.len() >= 4096 {
        let chunk_q = if eq_q.len() >= 65_536 { 4096 } else { 2048 };
        packed
            .par_chunks(chunk_q * 4)
            .zip(eq_q.par_chunks(chunk_q))
            .fold(
                || Box::new([[[Gf128::ZERO; 16]; 32]; 4]),
                |mut buckets, (ps, es)| {
                    accum_quad(&mut buckets, ps, es);
                    buckets
                },
            )
            .reduce(
                || Box::new([[[Gf128::ZERO; 16]; 32]; 4]),
                |mut a, b| {
                    for lane in 0..4 {
                        for n in 0..32 {
                            for v in 1..16 {
                                a[lane][n][v] += b[lane][n][v];
                            }
                        }
                    }
                    a
                },
            )
    } else {
        let mut buckets = Box::new([[[Gf128::ZERO; 16]; 32]; 4]);
        accum_quad(&mut buckets, packed, eq_q);
        buckets
    };

    let mut out = [Gf128::ZERO; 128];
    for lane in 0..4 {
        let fl = f[lane];
        for n in 0..32 {
            let tbl = &merged[lane][n];
            for bit in 0..4usize {
                let mask = 1usize << bit;
                let mut acc = Gf128::ZERO;
                for v in 1..16usize {
                    if (v & mask) != 0 {
                        acc += tbl[v];
                    }
                }
                out[n * 4 + bit] += fl * acc;
            }
        }
    }
    out
}

/// Group per-component combined scales for a single `hi_pt` group.
fn group_comp_scales(
    group_claims: &[usize],
    claim_cids: &[usize],
    claim_lo_scales: &[Gf128],
) -> Vec<(usize, Gf128)> {
    let mut comp_scales: Vec<(usize, Gf128)> = Vec::new();
    for &ci in group_claims {
        let cid = claim_cids[ci];
        let sc = claim_lo_scales[ci];
        if let Some(entry) = comp_scales.iter_mut().find(|(c, _)| *c == cid) {
            entry.1 += sc;
        } else {
            comp_scales.push((cid, sc));
        }
    }
    comp_scales
}

/// Fused Round 7 `(c0, c2)` directly from `packed` + per-group `eq_hi` (ZERO `w_full` allocation!),
/// grouped component-major so each active component's `packed` words are evaluated ONCE instead of 4–5x!
fn mosaic_p1b_round7_c0_c2(
    layout: &MosaicLayout,
    packed: &[Gf128],
    lut_g_lo: &ByteBitLut,
    unique_hi_pts: &[&[Gf128]],
    hi_groups: &[Vec<usize>],
    cached_eq_hi: &[Option<Vec<Gf128>>],
    claim_cids: &[usize],
    claim_lo_scales: &[Gf128],
) -> (Gf128, Gf128) {
    let tbl_g = lut_g_lo.as_tbl16();
    let mut total_c0 = Gf128::ZERO;
    let mut total_c2 = Gf128::ZERO;

    // Group cached `eq_hi` slices by `cid` so cached groups evaluate `packed` once per component!
    let mut per_comp_cached: Vec<Vec<(&[Gf128], FixedGf128)>> =
        vec![Vec::new(); layout.components.len()];
    for (g_idx, (hi_pt, group_claims)) in unique_hi_pts.iter().zip(hi_groups.iter()).enumerate() {
        let comp_scales = group_comp_scales(group_claims, claim_cids, claim_lo_scales);
        if comp_scales.iter().all(|(_, s)| s.is_zero()) {
            continue;
        }
        if let Some(tbl) = &cached_eq_hi[g_idx] {
            let sl = tbl.as_slice();
            for (cid, scale) in comp_scales {
                if !scale.is_zero() {
                    per_comp_cached[cid].push((sl, FixedGf128::new(scale)));
                }
            }
        } else {
            // Uncached huge `hi_pt` (> 256 MiB budget): stream one `eq_hi` at a time to bound RAM.
            let eq_hi = eq_table(hi_pt);
            for (cid, scale) in comp_scales {
                if scale.is_zero() {
                    continue;
                }
                let spec = &layout.components[cid];
                let off = spec.word_offset;
                let wlen = spec.word_len();
                if wlen >= 2 {
                    let pairs = wlen / 2;
                    let (s0, s2) = (0..pairs.div_ceil(2048))
                        .into_par_iter()
                        .map(|ci| {
                            let start = ci * 2048;
                            let end = (start + 2048).min(pairs);
                            let mut a0 = Gf128::ZERO;
                            let mut a2 = Gf128::ZERO;
                            for i in start..end {
                                let g0 = eval_u128_tbl16(tbl_g, packed[off + 2 * i].0);
                                let g1 = eval_u128_tbl16(tbl_g, packed[off + 2 * i + 1].0);
                                let e0 = eq_hi[2 * i];
                                let e1 = eq_hi[2 * i + 1];
                                a0 += g0 * e0;
                                a2 += (g0 + g1) * (e0 + e1);
                            }
                            (a0, a2)
                        })
                        .reduce(
                            || (Gf128::ZERO, Gf128::ZERO),
                            |(x0, x2), (y0, y2)| (x0 + y0, x2 + y2),
                        );
                    total_c0 += scale * s0;
                    total_c2 += scale * s2;
                } else {
                    let pair_base = off & !1;
                    let g0 = eval_u128_tbl16(tbl_g, packed[pair_base].0);
                    let g1 = eval_u128_tbl16(tbl_g, packed[pair_base + 1].0);
                    if (off & 1) == 0 {
                        total_c0 += g0 * scale;
                    }
                    total_c2 += (g0 + g1) * scale;
                }
            }
        }
    }

    for (cid, active) in per_comp_cached.iter().enumerate() {
        if active.is_empty() {
            continue;
        }
        let spec = &layout.components[cid];
        let off = spec.word_offset;
        let wlen = spec.word_len();
        if wlen >= 2 {
            let pairs = wlen / 2;
            let eval_pairs = |start: usize, end: usize| {
                let mut a0 = Gf128::ZERO;
                let mut a2 = Gf128::ZERO;
                if active.len() == 1 {
                    let (eq0, fx0) = active[0];
                    for i in start..end {
                        let g0 = eval_u128_tbl16(tbl_g, packed[off + 2 * i].0);
                        let g1 = eval_u128_tbl16(tbl_g, packed[off + 2 * i + 1].0);
                        let w0 = fx0.mul(eq0[2 * i]);
                        let w1 = fx0.mul(eq0[2 * i + 1]);
                        a0 += g0 * w0;
                        a2 += (g0 + g1) * (w0 + w1);
                    }
                } else {
                    for i in start..end {
                        let g0 = eval_u128_tbl16(tbl_g, packed[off + 2 * i].0);
                        let g1 = eval_u128_tbl16(tbl_g, packed[off + 2 * i + 1].0);
                        let mut w0 = Gf128::ZERO;
                        let mut w1 = Gf128::ZERO;
                        for &(eq_s, fx) in active {
                            w0 += fx.mul(eq_s[2 * i]);
                            w1 += fx.mul(eq_s[2 * i + 1]);
                        }
                        a0 += g0 * w0;
                        a2 += (g0 + g1) * (w0 + w1);
                    }
                }
                (a0, a2)
            };
            let (s0, s2) = if pairs >= 2048 {
                let nc = pairs.div_ceil(2048);
                (0..nc)
                    .into_par_iter()
                    .map(|ci| eval_pairs(ci * 2048, ((ci + 1) * 2048).min(pairs)))
                    .reduce(
                        || (Gf128::ZERO, Gf128::ZERO),
                        |(x0, x2), (y0, y2)| (x0 + y0, x2 + y2),
                    )
            } else {
                eval_pairs(0, pairs)
            };
            total_c0 += s0;
            total_c2 += s2;
        } else {
            let mut sum_s = Gf128::ZERO;
            for &(eq_s, fx) in active {
                sum_s += fx.mul(eq_s[0]);
            }
            let pair_base = off & !1;
            let g0 = eval_u128_tbl16(tbl_g, packed[pair_base].0);
            let g1 = eval_u128_tbl16(tbl_g, packed[pair_base + 1].0);
            if (off & 1) == 0 {
                total_c0 += g0 * sum_s;
            }
            total_c2 += (g0 + g1) * sum_s;
        }
    }
    (total_c0, total_c2)
}

/// Fused Round 8 `(c0, c2)` directly from `packed` + half-size `eq_table(&hi_pt[1..])`
/// grouped component-major within a 128 MiB cache budget so each component is scanned ONCE!
fn mosaic_p1b_round8_c0_c2(
    layout: &MosaicLayout,
    packed: &[Gf128],
    lut_g_lo: &ByteBitLut,
    r7: Gf128,
    unique_hi_pts: &[&[Gf128]],
    hi_groups: &[Vec<usize>],
    claim_cids: &[usize],
    claim_lo_scales: &[Gf128],
) -> (Gf128, Gf128) {
    let tbl_g = lut_g_lo.as_tbl16();
    let fx_r7 = FixedGf128::new(r7);
    let mut total_c0 = Gf128::ZERO;
    let mut total_c2 = Gf128::ZERO;

    // Precompute `eq_table(&hi_pt[1..])` in parallel within a 128 MiB budget.
    let mut cached1: Vec<Option<Vec<Gf128>>> = vec![None; unique_hi_pts.len()];
    {
        let mut order: Vec<usize> = (0..unique_hi_pts.len())
            .filter(|&i| unique_hi_pts[i].len() >= 2)
            .collect();
        order.sort_by_key(|&i| unique_hi_pts[i].len());
        let mut budget: usize = 1usize << 24; // 128 MiB
        let mut to_build = Vec::new();
        for i in order {
            let sz = 1usize << (unique_hi_pts[i].len() - 1);
            if sz <= budget {
                budget -= sz;
                to_build.push(i);
            }
        }
        let built: Vec<(usize, Vec<Gf128>)> = to_build
            .into_par_iter()
            .map(|i| (i, eq_table(&unique_hi_pts[i][1..])))
            .collect();
        for (i, t) in built {
            cached1[i] = Some(t);
        }
    }

    let mut per_comp_cached: Vec<Vec<(&[Gf128], FixedGf128)>> =
        vec![Vec::new(); layout.components.len()];
    for (g_idx, (hi_pt, group_claims)) in unique_hi_pts.iter().zip(hi_groups.iter()).enumerate() {
        let comp_scales = group_comp_scales(group_claims, claim_cids, claim_lo_scales);
        if comp_scales.iter().all(|(_, s)| s.is_zero()) {
            continue;
        }
        if hi_pt.len() >= 2 {
            let fold7 = Gf128::ONE + hi_pt[0] + r7;
            if let Some(tbl) = &cached1[g_idx] {
                let sl = tbl.as_slice();
                for (cid, scale) in comp_scales {
                    let eff = scale * fold7;
                    if !eff.is_zero() {
                        per_comp_cached[cid].push((sl, FixedGf128::new(eff)));
                    }
                }
            } else {
                let eq_hi1 = eq_table(&hi_pt[1..]);
                for (cid, scale) in comp_scales {
                    let eff = scale * fold7;
                    if eff.is_zero() {
                        continue;
                    }
                    let spec = &layout.components[cid];
                    let off = spec.word_offset;
                    let quads = spec.word_len() / 4;
                    let (s0, s2) = (0..quads.div_ceil(1024))
                        .into_par_iter()
                        .map(|ci| {
                            let start = ci * 1024;
                            let end = (start + 1024).min(quads);
                            let mut a0 = Gf128::ZERO;
                            let mut a2 = Gf128::ZERO;
                            for q in start..end {
                                let base = off + 4 * q;
                                let g0 = eval_u128_tbl16(tbl_g, packed[base].0);
                                let g1 = eval_u128_tbl16(tbl_g, packed[base + 1].0);
                                let g2 = eval_u128_tbl16(tbl_g, packed[base + 2].0);
                                let g3 = eval_u128_tbl16(tbl_g, packed[base + 3].0);
                                let gh0 = g0 + fx_r7.mul(g1 + g0);
                                let gh1 = g2 + fx_r7.mul(g3 + g2);
                                let e0 = eq_hi1[2 * q];
                                let e1 = eq_hi1[2 * q + 1];
                                a0 += gh0 * e0;
                                a2 += (gh0 + gh1) * (e0 + e1);
                            }
                            (a0, a2)
                        })
                        .reduce(
                            || (Gf128::ZERO, Gf128::ZERO),
                            |(x0, x2), (y0, y2)| (x0 + y0, x2 + y2),
                        );
                    total_c0 += eff * s0;
                    total_c2 += eff * s2;
                }
            }
        } else {
            for (cid, scale) in comp_scales {
                if scale.is_zero() {
                    continue;
                }
                let spec = &layout.components[cid];
                let off = spec.word_offset;
                let qb = off & !3;
                let g0 = eval_u128_tbl16(tbl_g, packed[qb].0);
                let g1 = eval_u128_tbl16(tbl_g, packed[qb + 1].0);
                let g2 = eval_u128_tbl16(tbl_g, packed[qb + 2].0);
                let g3 = eval_u128_tbl16(tbl_g, packed[qb + 3].0);
                let gh0 = g0 + fx_r7.mul(g1 + g0);
                let gh1 = g2 + fx_r7.mul(g3 + g2);
                let w_val = if hi_pt.len() == 1 {
                    scale * (Gf128::ONE + hi_pt[0] + r7)
                } else if (off & 1) == 0 {
                    scale * (Gf128::ONE + r7)
                } else {
                    scale * r7
                };
                if (off & 2) == 0 {
                    total_c0 += gh0 * w_val;
                }
                total_c2 += (gh0 + gh1) * w_val;
            }
        }
    }

    for (cid, active) in per_comp_cached.iter().enumerate() {
        if active.is_empty() {
            continue;
        }
        let spec = &layout.components[cid];
        let off = spec.word_offset;
        let quads = spec.word_len() / 4;
        let eval_quads = |start: usize, end: usize| {
            let mut a0 = Gf128::ZERO;
            let mut a2 = Gf128::ZERO;
            if active.len() == 1 {
                let (eq0, fx0) = active[0];
                for q in start..end {
                    let base = off + 4 * q;
                    let g0 = eval_u128_tbl16(tbl_g, packed[base].0);
                    let g1 = eval_u128_tbl16(tbl_g, packed[base + 1].0);
                    let g2 = eval_u128_tbl16(tbl_g, packed[base + 2].0);
                    let g3 = eval_u128_tbl16(tbl_g, packed[base + 3].0);
                    let gh0 = g0 + fx_r7.mul(g1 + g0);
                    let gh1 = g2 + fx_r7.mul(g3 + g2);
                    let w0 = fx0.mul(eq0[2 * q]);
                    let w1 = fx0.mul(eq0[2 * q + 1]);
                    a0 += gh0 * w0;
                    a2 += (gh0 + gh1) * (w0 + w1);
                }
            } else {
                for q in start..end {
                    let base = off + 4 * q;
                    let g0 = eval_u128_tbl16(tbl_g, packed[base].0);
                    let g1 = eval_u128_tbl16(tbl_g, packed[base + 1].0);
                    let g2 = eval_u128_tbl16(tbl_g, packed[base + 2].0);
                    let g3 = eval_u128_tbl16(tbl_g, packed[base + 3].0);
                    let gh0 = g0 + fx_r7.mul(g1 + g0);
                    let gh1 = g2 + fx_r7.mul(g3 + g2);
                    let mut w0 = Gf128::ZERO;
                    let mut w1 = Gf128::ZERO;
                    for &(eq_s, fx) in active {
                        w0 += fx.mul(eq_s[2 * q]);
                        w1 += fx.mul(eq_s[2 * q + 1]);
                    }
                    a0 += gh0 * w0;
                    a2 += (gh0 + gh1) * (w0 + w1);
                }
            }
            (a0, a2)
        };
        let (s0, s2) = if quads >= 1024 {
            let nc = quads.div_ceil(1024);
            (0..nc)
                .into_par_iter()
                .map(|ci| eval_quads(ci * 1024, ((ci + 1) * 1024).min(quads)))
                .reduce(
                    || (Gf128::ZERO, Gf128::ZERO),
                    |(x0, x2), (y0, y2)| (x0 + y0, x2 + y2),
                )
        } else {
            eval_quads(0, quads)
        };
        total_c0 += s0;
        total_c2 += s2;
    }
    (total_c0, total_c2)
}

/// Materialize quarter-size `(g_quarter, w_quarter)` after folding Rounds 7 and 8 (`r7, r8`).
fn mosaic_p1b_build_quarter(
    layout: &MosaicLayout,
    packed: &[Gf128],
    lut_g_lo: &ByteBitLut,
    r7: Gf128,
    r8: Gf128,
    unique_hi_pts: &[&[Gf128]],
    hi_groups: &[Vec<usize>],
    claim_cids: &[usize],
    claim_lo_scales: &[Gf128],
) -> (Vec<Gf128>, Vec<Gf128>) {
    let q_words = packed.len() / 4;
    let mut w_quarter = vec![Gf128::ZERO; q_words];
    for (hi_pt, group_claims) in unique_hi_pts.iter().zip(hi_groups.iter()) {
        let comp_scales = group_comp_scales(group_claims, claim_cids, claim_lo_scales);
        if comp_scales.iter().all(|(_, s)| s.is_zero()) {
            continue;
        }
        if hi_pt.len() >= 2 {
            let fold78 = (Gf128::ONE + hi_pt[0] + r7) * (Gf128::ONE + hi_pt[1] + r8);
            let eq_q = eq_table(&hi_pt[2..]);
            for (cid, scale) in comp_scales {
                let eff = scale * fold78;
                if eff.is_zero() {
                    continue;
                }
                let spec = &layout.components[cid];
                let dst =
                    &mut w_quarter[spec.word_offset / 4..(spec.word_offset + spec.word_len()) / 4];
                if dst.len() >= 8192 {
                    dst.par_chunks_mut(4096)
                        .zip(eq_q.par_chunks(4096))
                        .for_each(|(d, e)| Gf128::axpy_slice(d, e, eff));
                } else {
                    Gf128::axpy_slice(dst, &eq_q, eff);
                }
            }
        } else {
            for (cid, scale) in comp_scales {
                if scale.is_zero() {
                    continue;
                }
                let spec = &layout.components[cid];
                let off = spec.word_offset;
                let f7 = if hi_pt.len() == 1 {
                    Gf128::ONE + hi_pt[0] + r7
                } else if (off & 1) == 0 {
                    Gf128::ONE + r7
                } else {
                    r7
                };
                let f8 = if (off & 2) == 0 { Gf128::ONE + r8 } else { r8 };
                w_quarter[off / 4] += scale * f7 * f8;
            }
        }
    }

    let tbl_g = lut_g_lo.as_tbl16();
    let fx_r7 = FixedGf128::new(r7);
    let fx_r8 = FixedGf128::new(r8);
    let mut g_quarter: Vec<Gf128> = Vec::with_capacity(q_words);
    unsafe {
        g_quarter.set_len(q_words);
    }
    g_quarter
        .par_chunks_mut(4096)
        .enumerate()
        .for_each(|(ci, gc)| {
            let base_q = ci * 4096;
            for j in 0..gc.len() {
                let idx = (base_q + j) * 4;
                let g0 = eval_u128_tbl16(tbl_g, packed[idx].0);
                let g1 = eval_u128_tbl16(tbl_g, packed[idx + 1].0);
                let g2 = eval_u128_tbl16(tbl_g, packed[idx + 2].0);
                let g3 = eval_u128_tbl16(tbl_g, packed[idx + 3].0);
                let gh0 = g0 + fx_r7.mul(g1 + g0);
                let gh1 = g2 + fx_r7.mul(g3 + g2);
                gc[j] = gh0 + fx_r8.mul(gh1 + gh0);
            }
        });
    (g_quarter, w_quarter)
}

/// Compute the 128 basis images `w[b] = L_{r_pp}(scale * X^b)` (`b in 0..128`) of the `F_2`-linear map
/// `e |-> L_{r_pp}(scale * e)`. Note: outer scalar folds `T_a(e) + r * T_b(e)` MUST combine these
/// 128 basis images *outside* `L_{r_pp}` (since `L_{r_pp}` is `F_2`-linear, not `GF(2^128)`-linear!).
fn rs_lane_basis_weights(lut_l: &ByteBitLut, scale: Gf128) -> [Gf128; 128] {
    let mut weights = [Gf128::ZERO; 128];
    if !scale.is_zero() {
        let tbl_l = lut_l.as_tbl16();
        let mut cur = scale;
        for w in &mut weights {
            *w = eval_u128_tbl16_dense(tbl_l, cur.0);
            cur = cur.mul_x();
        }
    }
    weights
}

/// Component-major single-pass Phase 1b builder: materializes `(g_full, w_full)` AND computes
/// Round 7 `(c0_7, c2_7)` in registers in ONE pass (eliminating upfront 256 MiB zeroing of active
/// subcubes, multi-pass `axpy` DRAM thrashing, and Round 7's 512 MiB DRAM re-read!).
#[allow(clippy::too_many_arguments)]
fn mosaic_p1b_build_full_and_round7(
    layout: &MosaicLayout,
    packed: &[Gf128],
    lut_g_lo: &ByteBitLut,
    unique_hi_pts: &[&[Gf128]],
    hi_groups: &[Vec<usize>],
    cached_eq_hi: &[Option<Vec<Gf128>>],
    claim_cids: &[usize],
    claim_lo_scales: &[Gf128],
) -> (Vec<Gf128>, Vec<Gf128>, Gf128, Gf128) {
    let packed_len = packed.len();
    let tbl_g = lut_g_lo.as_tbl16();

    // Ensure every unique `hi_pt` with non-zero scale has an `eq_hi` slice available.
    let mut owned_uncached: Vec<Option<Vec<Gf128>>> = vec![None; unique_hi_pts.len()];
    let mut per_comp: Vec<Vec<(usize, FixedGf128)>> = vec![Vec::new(); layout.components.len()];
    for (g_idx, (hi_pt, group_claims)) in unique_hi_pts.iter().zip(hi_groups.iter()).enumerate() {
        let comp_scales = group_comp_scales(group_claims, claim_cids, claim_lo_scales);
        let mut any_nz = false;
        for (cid, scale) in comp_scales {
            if !scale.is_zero() {
                any_nz = true;
                per_comp[cid].push((g_idx, FixedGf128::new(scale)));
            }
        }
        if any_nz && cached_eq_hi[g_idx].is_none() {
            owned_uncached[g_idx] = Some(eq_table(hi_pt));
        }
    }
    let eq_slices: Vec<Option<&[Gf128]>> = (0..unique_hi_pts.len())
        .map(|g_idx| {
            cached_eq_hi[g_idx]
                .as_deref()
                .or_else(|| owned_uncached[g_idx].as_deref())
        })
        .collect();

    let all_pair_aligned = layout
        .components
        .iter()
        .all(|s| (s.word_offset & 1) == 0 && (s.word_len() & 1) == 0);

    if !all_pair_aligned {
        // Tiny component (`log_bits == 7`, `word_len == 1`) fallback.
        let mut w_full = vec![Gf128::ZERO; packed_len];
        for (cid, eqs) in per_comp.iter().enumerate() {
            if eqs.is_empty() {
                continue;
            }
            let spec = &layout.components[cid];
            let dst = &mut w_full[spec.word_offset..spec.word_offset + spec.word_len()];
            for &(g_idx, fx_s) in eqs {
                let eq_hi = eq_slices[g_idx].unwrap();
                for (d, &e) in dst.iter_mut().zip(eq_hi.iter()) {
                    *d += fx_s.mul(e);
                }
            }
        }
        let mut g_full: Vec<Gf128> = Vec::with_capacity(packed_len);
        unsafe {
            g_full.set_len(packed_len);
        }
        g_full
            .par_chunks_mut(8192)
            .zip(packed.par_chunks(8192))
            .for_each(|(gc, pc)| {
                for (dst, &src) in gc.iter_mut().zip(pc.iter()) {
                    *dst = eval_u128_tbl16(tbl_g, src.0);
                }
            });
        let (c0_7, c2_7) = Gf128::product2_sum(&g_full, &w_full);
        return (g_full, w_full, c0_7, c2_7);
    }

    // Build sorted disjoint regions covering `[0..packed_len]` (`(start_word, len_words, Option<cid>)`).
    let mut order: Vec<usize> = (0..layout.components.len()).collect();
    order.sort_unstable_by_key(|&cid| layout.components[cid].word_offset);
    let mut comp_at_chunk: Vec<Option<(usize, usize)>> = Vec::new(); // for 8192-word tiles when aligned
    let _ = &mut comp_at_chunk;

    let mut g_full: Vec<Gf128> = Vec::with_capacity(packed_len);
    let mut w_full: Vec<Gf128> = Vec::with_capacity(packed_len);
    // SAFETY: The disjoint region slices below partition `0..packed_len` 100% exhaustively,
    // and every element of both `g_full` and `w_full` is initialized before any read.
    unsafe {
        g_full.set_len(packed_len);
        w_full.set_len(packed_len);
    }

    let mut total_c0 = Gf128::ZERO;
    let mut total_c2 = Gf128::ZERO;
    let mut cursor = 0usize;
    let mut g_rem: &mut [Gf128] = &mut g_full;
    let mut w_rem: &mut [Gf128] = &mut w_full;

    let fill_zero_w = |g_dst: &mut [Gf128], w_dst: &mut [Gf128], p_src: &[Gf128]| {
        if g_dst.len() >= 8192 {
            g_dst
                .par_chunks_mut(8192)
                .zip(w_dst.par_chunks_mut(8192))
                .zip(p_src.par_chunks(8192))
                .for_each(|((gc, wc), pc)| {
                    wc.fill(Gf128::ZERO);
                    for (d, &s) in gc.iter_mut().zip(pc.iter()) {
                        *d = eval_u128_tbl16(tbl_g, s.0);
                    }
                });
        } else {
            w_dst.fill(Gf128::ZERO);
            for (d, &s) in g_dst.iter_mut().zip(p_src.iter()) {
                *d = eval_u128_tbl16(tbl_g, s.0);
            }
        }
    };

    // Split into contiguous regions; group small components together or parallelize large ones!
    let mut small_tasks: Vec<(&mut [Gf128], &mut [Gf128], &[Gf128], Option<usize>)> = Vec::new();
    for cid in order {
        let spec = &layout.components[cid];
        if spec.word_offset > cursor {
            let gap = spec.word_offset - cursor;
            let (g_gap, g_next) = g_rem.split_at_mut(gap);
            let (w_gap, w_next) = w_rem.split_at_mut(gap);
            g_rem = g_next;
            w_rem = w_next;
            let p_gap = &packed[cursor..spec.word_offset];
            if gap >= 16_384 {
                fill_zero_w(g_gap, w_gap, p_gap);
            } else {
                small_tasks.push((g_gap, w_gap, p_gap, None));
            }
            cursor = spec.word_offset;
        }
        let wlen = spec.word_len();
        let (g_seg, g_next) = g_rem.split_at_mut(wlen);
        let (w_seg, w_next) = w_rem.split_at_mut(wlen);
        g_rem = g_next;
        w_rem = w_next;
        let p_seg = &packed[cursor..cursor + wlen];
        cursor += wlen;

        let active = &per_comp[cid];
        if active.is_empty() {
            if wlen >= 16_384 {
                fill_zero_w(g_seg, w_seg, p_seg);
            } else {
                small_tasks.push((g_seg, w_seg, p_seg, None));
            }
        } else if wlen >= 16_384 {
            let (s0, s2) = g_seg
                .par_chunks_mut(8192)
                .zip(w_seg.par_chunks_mut(8192))
                .zip(p_seg.par_chunks(8192))
                .enumerate()
                .map(|(ci, ((gc, wc), pc))| {
                    let base = ci * 8192;
                    let pairs = gc.len() / 2;
                    let mut a0 = Gf128::ZERO;
                    let mut a2 = Gf128::ZERO;
                    if active.len() == 1 {
                        let (g0_idx, fx0) = active[0];
                        let eq0 = &eq_slices[g0_idx].unwrap()[base..base + gc.len()];
                        for i in 0..pairs {
                            let w0 = fx0.mul(eq0[2 * i]);
                            let w1 = fx0.mul(eq0[2 * i + 1]);
                            let g0 = eval_u128_tbl16(tbl_g, pc[2 * i].0);
                            let g1 = eval_u128_tbl16(tbl_g, pc[2 * i + 1].0);
                            wc[2 * i] = w0;
                            wc[2 * i + 1] = w1;
                            gc[2 * i] = g0;
                            gc[2 * i + 1] = g1;
                            a0 += g0 * w0;
                            a2 += (g0 + g1) * (w0 + w1);
                        }
                    } else {
                        for i in 0..pairs {
                            let mut w0 = Gf128::ZERO;
                            let mut w1 = Gf128::ZERO;
                            for &(gi, fx) in active {
                                let eq_s = eq_slices[gi].unwrap();
                                w0 += fx.mul(eq_s[base + 2 * i]);
                                w1 += fx.mul(eq_s[base + 2 * i + 1]);
                            }
                            let g0 = eval_u128_tbl16(tbl_g, pc[2 * i].0);
                            let g1 = eval_u128_tbl16(tbl_g, pc[2 * i + 1].0);
                            wc[2 * i] = w0;
                            wc[2 * i + 1] = w1;
                            gc[2 * i] = g0;
                            gc[2 * i + 1] = g1;
                            a0 += g0 * w0;
                            a2 += (g0 + g1) * (w0 + w1);
                        }
                    }
                    (a0, a2)
                })
                .reduce(
                    || (Gf128::ZERO, Gf128::ZERO),
                    |(x0, x2), (y0, y2)| (x0 + y0, x2 + y2),
                );
            total_c0 += s0;
            total_c2 += s2;
        } else {
            small_tasks.push((g_seg, w_seg, p_seg, Some(cid)));
        }
    }
    if cursor < packed_len {
        let tail = packed_len - cursor;
        let p_tail = &packed[cursor..];
        if tail >= 16_384 {
            fill_zero_w(g_rem, w_rem, p_tail);
        } else {
            small_tasks.push((g_rem, w_rem, p_tail, None));
        }
    }

    if !small_tasks.is_empty() {
        let (s0, s2) = small_tasks
            .into_par_iter()
            .map(|(gc, wc, pc, opt_cid)| match opt_cid {
                None => {
                    wc.fill(Gf128::ZERO);
                    for (d, &s) in gc.iter_mut().zip(pc.iter()) {
                        *d = eval_u128_tbl16(tbl_g, s.0);
                    }
                    (Gf128::ZERO, Gf128::ZERO)
                }
                Some(cid) => {
                    let active = &per_comp[cid];
                    let pairs = gc.len() / 2;
                    let mut a0 = Gf128::ZERO;
                    let mut a2 = Gf128::ZERO;
                    for i in 0..pairs {
                        let mut w0 = Gf128::ZERO;
                        let mut w1 = Gf128::ZERO;
                        for &(gi, fx) in active {
                            let eq_s = eq_slices[gi].unwrap();
                            w0 += fx.mul(eq_s[2 * i]);
                            w1 += fx.mul(eq_s[2 * i + 1]);
                        }
                        let g0 = eval_u128_tbl16(tbl_g, pc[2 * i].0);
                        let g1 = eval_u128_tbl16(tbl_g, pc[2 * i + 1].0);
                        wc[2 * i] = w0;
                        wc[2 * i + 1] = w1;
                        gc[2 * i] = g0;
                        gc[2 * i + 1] = g1;
                        a0 += g0 * w0;
                        a2 += (g0 + g1) * (w0 + w1);
                    }
                    (a0, a2)
                }
            })
            .reduce(
                || (Gf128::ZERO, Gf128::ZERO),
                |(x0, x2), (y0, y2)| (x0 + y0, x2 + y2),
            );
        total_c0 += s0;
        total_c2 += s2;
    }

    (g_full, w_full, total_c0, total_c2)
}

/// Fused Ring-Switching Round 0 `(c0, c2)` directly from `packed` + quarter-size `eq_q`
/// via `F_2`-linear composite `ByteBitLut`s (ZERO `FixedGf128` muls per quad!).
fn mosaic_rs_round0_quad(
    packed: &[Gf128],
    eq_q: &[Gf128],
    f: [Gf128; 4],
    lut_l: &ByteBitLut,
) -> (Gf128, Gf128) {
    let q_words = eq_q.len();
    debug_assert_eq!(packed.len(), q_words * 4);
    let w_t0 = rs_lane_basis_weights(lut_l, f[0]);
    let w_t2 = rs_lane_basis_weights(lut_l, f[2]);
    let w_t01 = rs_lane_basis_weights(lut_l, f[0] + f[1]);
    let w_t23 = rs_lane_basis_weights(lut_l, f[2] + f[3]);
    let lut_t0 = ByteBitLut::from_weights(&w_t0);
    let lut_t2 = ByteBitLut::from_weights(&w_t2);
    let lut_t01 = ByteBitLut::from_weights(&w_t01);
    let lut_t23 = ByteBitLut::from_weights(&w_t23);
    let tbl_t0 = lut_t0.as_tbl16();
    let tbl_t2 = lut_t2.as_tbl16();
    let tbl_t01 = lut_t01.as_tbl16();
    let tbl_t23 = lut_t23.as_tbl16();
    let eval_chunk = |range: std::ops::Range<usize>| {
        let mut s0 = Gf128::ZERO;
        let mut s2 = Gf128::ZERO;
        for q in range {
            let eraw = eq_q[q].0;
            let a0 = eval_u128_tbl16_dense(tbl_t0, eraw);
            let a2 = eval_u128_tbl16_dense(tbl_t2, eraw);
            let a01 = eval_u128_tbl16_dense(tbl_t01, eraw);
            let a23 = eval_u128_tbl16_dense(tbl_t23, eraw);
            let base = q * 4;
            let p0 = packed[base];
            let p1 = packed[base + 1];
            let p2 = packed[base + 2];
            let p3 = packed[base + 3];
            s0 += p0 * a0 + p2 * a2;
            s2 += (p0 + p1) * a01 + (p2 + p3) * a23;
        }
        (s0, s2)
    };
    if q_words >= 4096 {
        let nc = q_words.div_ceil(2048);
        (0..nc)
            .into_par_iter()
            .map(|ci| eval_chunk(ci * 2048..((ci + 1) * 2048).min(q_words)))
            .reduce(
                || (Gf128::ZERO, Gf128::ZERO),
                |(x0, x2), (y0, y2)| (x0 + y0, x2 + y2),
            )
    } else {
        eval_chunk(0..q_words)
    }
}

/// Fused Ring-Switching Round 1 `(c0, c2)` directly from `packed` + quarter-size `eq_q` after `rs_r0`,
/// using ONLY 2 composite `F_2`-linear `ByteBitLut`s (`2x` fewer LUT evaluations and zero `FixedGf128` muls on `a`!).
fn mosaic_rs_round1_quad(
    packed: &[Gf128],
    eq_q: &[Gf128],
    f: [Gf128; 4],
    lut_l: &ByteBitLut,
    rs_r0: Gf128,
) -> (Gf128, Gf128) {
    let q_words = eq_q.len();
    debug_assert_eq!(packed.len(), q_words * 4);
    let w_t0 = rs_lane_basis_weights(lut_l, f[0]);
    let w_t2 = rs_lane_basis_weights(lut_l, f[2]);
    let w_t01 = rs_lane_basis_weights(lut_l, f[0] + f[1]);
    let w_t23 = rs_lane_basis_weights(lut_l, f[2] + f[3]);
    let fx_r0 = FixedGf128::new(rs_r0);
    let mut w_af0 = [Gf128::ZERO; 128];
    let mut w_af01 = [Gf128::ZERO; 128];
    for b in 0..128 {
        let af0_b = w_t0[b] + fx_r0.mul(w_t01[b]);
        let af1_b = w_t2[b] + fx_r0.mul(w_t23[b]);
        w_af0[b] = af0_b;
        w_af01[b] = af0_b + af1_b;
    }
    let lut_af0 = ByteBitLut::from_weights(&w_af0);
    let lut_af01 = ByteBitLut::from_weights(&w_af01);
    let tbl_af0 = lut_af0.as_tbl16();
    let tbl_af01 = lut_af01.as_tbl16();
    let eval_chunk = |range: std::ops::Range<usize>| {
        let mut s0 = Gf128::ZERO;
        let mut s2 = Gf128::ZERO;
        for q in range {
            let eraw = eq_q[q].0;
            let af0 = eval_u128_tbl16_dense(tbl_af0, eraw);
            let af01 = eval_u128_tbl16_dense(tbl_af01, eraw);
            let base = q * 4;
            let p0 = packed[base];
            let p1 = packed[base + 1];
            let p2 = packed[base + 2];
            let p3 = packed[base + 3];
            let pf0 = p0 + fx_r0.mul(p1 + p0);
            let pf01 = (p0 + p2) + fx_r0.mul(p0 + p1 + p2 + p3);
            s0 += pf0 * af0;
            s2 += pf01 * af01;
        }
        (s0, s2)
    };
    if q_words >= 4096 {
        let nc = q_words.div_ceil(2048);
        (0..nc)
            .into_par_iter()
            .map(|ci| eval_chunk(ci * 2048..((ci + 1) * 2048).min(q_words)))
            .reduce(
                || (Gf128::ZERO, Gf128::ZERO),
                |(x0, x2), (y0, y2)| (x0 + y0, x2 + y2),
            )
    } else {
        eval_chunk(0..q_words)
    }
}

/// Fold `eq_q` (in-place -> `a_quarter`) and `packed` (into `p_q`) across `(rs_r0, rs_r1)`
/// using ONE single composite `F_2`-linear `ByteBitLut` (`4x` fewer LUT calls, zero `FixedGf128` muls on `a`!).
fn mosaic_rs_fold_quad(
    packed: &[Gf128],
    eq_q: &mut [Gf128],
    p_q: &mut [Gf128],
    f: [Gf128; 4],
    lut_l: &ByteBitLut,
    rs_r0: Gf128,
    rs_r1: Gf128,
) {
    let q_words = eq_q.len();
    debug_assert_eq!(packed.len(), q_words * 4);
    debug_assert_eq!(p_q.len(), q_words);
    let w_t0 = rs_lane_basis_weights(lut_l, f[0]);
    let w_t2 = rs_lane_basis_weights(lut_l, f[2]);
    let w_t01 = rs_lane_basis_weights(lut_l, f[0] + f[1]);
    let w_t23 = rs_lane_basis_weights(lut_l, f[2] + f[3]);
    let fx_r0 = FixedGf128::new(rs_r0);
    let fx_r1 = FixedGf128::new(rs_r1);
    let mut w_fold = [Gf128::ZERO; 128];
    for b in 0..128 {
        let af0_b = w_t0[b] + fx_r0.mul(w_t01[b]);
        let af1_b = w_t2[b] + fx_r0.mul(w_t23[b]);
        w_fold[b] = af0_b + fx_r1.mul(af0_b + af1_b);
    }
    let lut_fold = ByteBitLut::from_weights(&w_fold);
    let tbl_fold = lut_fold.as_tbl16();
    eq_q.par_chunks_mut(4096)
        .zip(p_q.par_chunks_mut(4096))
        .enumerate()
        .for_each(|(ci, (ac, pc))| {
            let base_q = ci * 4096;
            for j in 0..ac.len() {
                ac[j] = eval_u128_tbl16_dense(tbl_fold, ac[j].0);

                let idx = (base_q + j) * 4;
                let p0 = packed[idx];
                let p1 = packed[idx + 1];
                let p2 = packed[idx + 2];
                let p3 = packed[idx + 3];
                let pf0 = p0 + fx_r0.mul(p1 + p0);
                let pf1 = p2 + fx_r0.mul(p3 + p2);
                pc[j] = pf0 + fx_r1.mul(pf1 + pf0);
            }
        });
}

/// Precomputed inverse of the 128x128 Moore matrix `M[j][k] = (X^j)^(2^k)` over `Gf128`.
///
/// For any `F_2`-linear map `L: K -> K` specified by `w_j = L(X^j)` (`j in 0..128`),
/// the linearized polynomial coefficients `lambda_k` such that
/// `L(z) = sum_{k=0}^{127} lambda_k * z^(2^k)` are given by:
/// `lambda_k = sum_{j=0}^{127} inv_moore[k][j] * w_j`.
fn inv_moore_matrix() -> &'static Vec<[Gf128; 128]> {
    static INV_MOORE: OnceLock<Vec<[Gf128; 128]>> = OnceLock::new();
    INV_MOORE.get_or_init(|| {
        // Build Moore matrix M[j][k] = (X^j)^(2^k) and invert via Gauss-Jordan over Gf128.
        let mut a = vec![[Gf128::ZERO; 128]; 128];
        let mut inv = vec![[Gf128::ZERO; 128]; 128];
        for j in 0..128 {
            let mut cur = Gf128(1u128 << j);
            for k in 0..128 {
                a[j][k] = cur;
                cur = cur.square();
            }
            inv[j][j] = Gf128::ONE;
        }
        // Gauss-Jordan elimination on columns 0..128
        for col in 0..128 {
            let pivot_row = (col..128)
                .find(|&r| !a[r][col].is_zero())
                .expect("Moore matrix over basis is invertible");
            if pivot_row != col {
                a.swap(col, pivot_row);
                inv.swap(col, pivot_row);
            }
            let inv_piv = a[col][col].inv().unwrap();
            for k in col..128 {
                a[col][k] *= inv_piv;
            }
            for k in 0..128 {
                inv[col][k] *= inv_piv;
            }
            let piv_a = a[col];
            let piv_inv = inv[col];
            for r in 0..128 {
                if r == col {
                    continue;
                }
                let factor = a[r][col];
                if factor.is_zero() {
                    continue;
                }
                for k in col..128 {
                    a[r][k] += factor * piv_a[k];
                }
                for k in 0..128 {
                    inv[r][k] += factor * piv_inv[k];
                }
            }
        }
        inv
    })
}

/// Evaluate `A_tilde(r_star)` where `A(v) = L_{r_pp}(eq(r_g_hi, v))` in `O(ell)` time!
fn eval_ring_switch_eq_indicator(r_pp: &[Gf128], r_g_hi: &[Gf128], r_star: &[Gf128]) -> Gf128 {
    let w = eq_table(r_pp); // length 128: w[j] = L(X^j)
    let inv_m = inv_moore_matrix();

    // lambda_k = sum_j inv_m[k][j] * w[j]
    // Then A_tilde(r_star) = sum_{k=0}^{127} lambda_k * eq(r_star, r_g_hi^(2^k))
    let mut r_hi_frob = r_g_hi.to_vec();
    let mut total = Gf128::ZERO;
    for k in 0..128 {
        let lambda_k = Gf128::dot(&inv_m[k], &w);
        total += lambda_k * eq_eval(r_star, &r_hi_frob);
        if k + 1 < 128 {
            for x in &mut r_hi_frob {
                *x = x.square();
            }
        }
    }
    total
}

/// Compute 128-entry bit-bucketed sums `s_vecs` across all claims, using GPU-resident `d_poly`
/// (`mosaic_p1a_bit_sums_resident_cuda`) when available to avoid `256 MiB` CPU `eq_hi` caching
/// and `1 GiB` CPU `committed.packed` scans!
fn compute_mosaic_p1a_s_vecs(
    committed: &MosaicCommitted,
    unique_hi_pts: &[&[Gf128]],
    hi_groups: &[Vec<usize>],
    claim_cids: &[usize],
) -> (Vec<Option<Vec<Gf128>>>, Vec<Vec<Gf128>>) {
    let layout = &committed.layout;
    let num_claims = claim_cids.len();

    #[cfg(feature = "cuda")]
    let gpu_opt = committed
        .ligerito
        .gpu_commit
        .as_deref()
        .filter(|g| g.has_resident_poly() && layout.packed_len() >= 65_536);
    #[cfg(not(feature = "cuda"))]
    let gpu_opt: Option<()> = None;

    let mut cached_eq_hi: Vec<Option<Vec<Gf128>>> = vec![None; unique_hi_pts.len()];
    if gpu_opt.is_none() {
        let mut order: Vec<usize> = (0..unique_hi_pts.len()).collect();
        order.sort_by_key(|&idx| unique_hi_pts[idx].len());
        let mut budget_elems: usize = 1usize << 25;
        let mut to_cache: Vec<usize> = Vec::new();
        for idx in order {
            let sz = 1usize << unique_hi_pts[idx].len();
            if sz <= budget_elems {
                budget_elems -= sz;
                to_cache.push(idx);
            }
        }
        let built: Vec<(usize, Vec<Gf128>)> = to_cache
            .into_par_iter()
            .map(|idx| (idx, eq_table(unique_hi_pts[idx])))
            .collect();
        for (idx, tbl) in built {
            cached_eq_hi[idx] = Some(tbl);
        }
    }

    let mut s_vecs: Vec<Vec<Gf128>> = vec![Vec::new(); num_claims];
    for (g_idx, (hi_pt, group_claims)) in unique_hi_pts.iter().zip(hi_groups.iter()).enumerate() {
        let mut unique_comps: Vec<usize> = Vec::new();
        for &ci in group_claims {
            let cid = claim_cids[ci];
            if !unique_comps.contains(&cid) {
                unique_comps.push(cid);
            }
        }

        #[cfg(feature = "cuda")]
        if let Some(gpu) = gpu_opt {
            if hi_pt.len() >= 12
                && unique_comps
                    .iter()
                    .all(|&cid| (layout.components[cid].word_offset & 3) == 0)
            {
                let word_offsets: Vec<usize> = unique_comps
                    .iter()
                    .map(|&cid| layout.components[cid].word_offset)
                    .collect();
                if let Some(gpu_sums) =
                    crate::gpu::mosaic_p1a_bit_sums_resident_cuda(gpu, hi_pt, &word_offsets)
                {
                    for &ci in group_claims {
                        let cid = claim_cids[ci];
                        let pos = unique_comps.iter().position(|&c| c == cid).unwrap();
                        s_vecs[ci] = gpu_sums[pos].to_vec();
                    }
                    continue;
                }
            }
        }

        let owned_eq;
        let eq_hi: &[Gf128] = match &cached_eq_hi[g_idx] {
            Some(tbl) => tbl.as_slice(),
            None => {
                owned_eq = eq_table(hi_pt);
                &owned_eq
            }
        };
        let use_inner_par = unique_comps.len() <= 2
            || unique_comps
                .iter()
                .any(|&cid| layout.components[cid].word_len() >= 131_072);
        let comp_sums: Vec<(usize, [Gf128; 128])> = if use_inner_par {
            unique_comps
                .iter()
                .map(|&cid| {
                    let spec = &layout.components[cid];
                    let slice =
                        &committed.packed[spec.word_offset..spec.word_offset + spec.word_len()];
                    (cid, accumulate_128_bit_sums(slice, eq_hi, true))
                })
                .collect()
        } else {
            unique_comps
                .par_iter()
                .map(|&cid| {
                    let spec = &layout.components[cid];
                    let slice =
                        &committed.packed[spec.word_offset..spec.word_offset + spec.word_len()];
                    (cid, accumulate_128_bit_sums(slice, eq_hi, false))
                })
                .collect()
        };
        for &ci in group_claims {
            let cid = claim_cids[ci];
            let (_, sums) = comp_sums.iter().find(|&&(c, _)| c == cid).unwrap();
            s_vecs[ci] = sums.to_vec();
        }
    }

    (cached_eq_hi, s_vecs)
}

#[cfg(feature = "cuda")]
fn build_mosaic_p1b_hi_tasks<'a>(
    layout: &MosaicLayout,
    unique_hi_pts: &[&'a [Gf128]],
    hi_groups: &[Vec<usize>],
    claim_cids: &[usize],
    claim_lo_scales: &[Gf128],
) -> Vec<(&'a [Gf128], Vec<(usize, usize, Gf128)>)> {
    unique_hi_pts
        .iter()
        .zip(hi_groups.iter())
        .map(|(&hi_pt, group_claims)| {
            let comp_scales = group_comp_scales(group_claims, claim_cids, claim_lo_scales);
            let mut comps = Vec::new();
            for (cid, scale) in comp_scales {
                if !scale.is_zero() {
                    let spec = &layout.components[cid];
                    comps.push((spec.word_offset, spec.word_len(), scale));
                }
            }
            (hi_pt, comps)
        })
        .collect()
}

/// Open all component claims simultaneously with ONE batching sum-check, ONE
/// ring-switching reduction, and ONE Ligerito opening proof!
pub fn open_mosaic(
    committed: MosaicCommitted,
    claims: &[BitClaim],
    transcript: &mut Transcript,
) -> Result<MosaicProof, MosaicError> {
    open_mosaic_inner(Some(committed), None, claims, transcript)
}

/// Borrowed variant of [`open_mosaic`] for reusable commitments (e.g., `CommittedRom`),
/// avoiding cloning the packed polynomial and Ligerito prover state!
pub fn open_mosaic_ref(
    committed: &MosaicCommitted,
    claims: &[BitClaim],
    transcript: &mut Transcript,
) -> Result<MosaicProof, MosaicError> {
    open_mosaic_inner(None, Some(committed), claims, transcript)
}

fn open_mosaic_inner(
    owned_committed: Option<MosaicCommitted>,
    ref_committed: Option<&MosaicCommitted>,
    claims: &[BitClaim],
    transcript: &mut Transcript,
) -> Result<MosaicProof, MosaicError> {
    let committed = owned_committed.as_ref().or(ref_committed).unwrap();
    assert!(!claims.is_empty(), "MosaicPCS requires at least one claim");
    let layout = &committed.layout;
    let total_log_bits = layout.total_log_bits;
    let packed_log_len = layout.packed_log_len;
    let packed_len = layout.packed_len();

    for claim in claims {
        let spec = layout
            .components
            .get(claim.comp_id)
            .ok_or(MosaicError::InvalidComponent(claim.comp_id))?;
        if claim.point.len() != spec.log_bits {
            return Err(MosaicError::ClaimPointMismatch {
                actual: claim.point.len(),
                expected: spec.log_bits,
            });
        }
    }

    // Absorb claim count + all claims & sample batching weights `alpha_k`.
    transcript.absorb_u64(b"mosaic-num-claims", claims.len() as u64);
    for claim in claims {
        transcript.absorb_u64(b"mosaic-cid", claim.comp_id as u64);
        transcript.absorb_gf128_slice(b"mosaic-pt", &claim.point);
        transcript.absorb_gf128(b"mosaic-val", claim.value);
    }
    let alphas = transcript.challenge_vec(claims.len());

    let prof = std::env::var_os("MAGNETAR_PROFILE_ALL").is_some();
    let tm0 = std::time::Instant::now();
    // =========================================================================
    // Phase 1: Batching sum-check over all `ell` bit variables of `G`.
    // =========================================================================
    // Sub-phase 1a: Bind the 7 low bit coordinates `u_0..u_6` using 128-entry
    // byte-bucketed sums `S_k[0..128]` per claim (zero full-bit expansion!).
    //
    // Deduplicate unique `point[7..]` vectors so we only allocate ONE `eq_hi` at a time
    // (<= 32 MiB at 2^22 instead of ~1 GiB!) and never recompute identical `(comp_id, point[7..])` sums.
    let mut unique_hi_pts: Vec<&[Gf128]> = Vec::new();
    let mut hi_groups: Vec<Vec<usize>> = Vec::new();
    for (ci, c) in claims.iter().enumerate() {
        let hi_pt = &c.point[7..];
        if let Some(pos) = unique_hi_pts.iter().position(|&p| p == hi_pt) {
            hi_groups[pos].push(ci);
        } else {
            unique_hi_pts.push(hi_pt);
            hi_groups.push(vec![ci]);
        }
    }

    let claim_cids: Vec<usize> = claims.iter().map(|c| c.comp_id).collect();
    let (mut cached_eq_hi, mut s_vecs) =
        compute_mosaic_p1a_s_vecs(committed, &unique_hi_pts, &hi_groups, &claim_cids);

    let mut e_vecs: Vec<Vec<Gf128>> = claims
        .iter()
        .zip(&alphas)
        .map(|(claim, &alpha)| {
            let mut eq_lo = eq_table(&claim.point[..7]);
            Gf128::mul_slice_assign(&mut eq_lo, alpha);
            eq_lo
        })
        .collect();

    let mut batch_rounds = Vec::with_capacity(total_log_bits);
    let mut r_g = Vec::with_capacity(total_log_bits);

    for _round in 0..7 {
        let half = s_vecs[0].len() / 2;
        let mut c0 = Gf128::ZERO;
        let mut c2 = Gf128::ZERO;
        for (e, s) in e_vecs.iter().zip(s_vecs.iter()) {
            for i in 0..half {
                let e0 = e[2 * i];
                let e1 = e[2 * i + 1];
                let s0 = s[2 * i];
                let s1 = s[2 * i + 1];
                c0 += e0 * s0;
                c2 += (e0 + e1) * (s0 + s1);
            }
        }
        let rp = RoundPoly {
            coeffs: vec![c0, c2],
        };
        transcript.absorb_gf128_slice(b"sc-round", &rp.coeffs);
        let r = transcript.challenge_gf128();
        batch_rounds.push(rp);
        r_g.push(r);
        for (e, s) in e_vecs.iter_mut().zip(s_vecs.iter_mut()) {
            fold_lsb_in_place(e, r);
            fold_lsb_in_place(s, r);
        }
    }

    // After 7 low rounds, `e_vecs[k][0] = alpha_k * eq(r_{k,lo}, r_{G,lo})`.
    let claim_lo_scales: Vec<Gf128> = e_vecs.into_iter().map(|v| v[0]).collect();
    drop(s_vecs);

    let tm1 = std::time::Instant::now();
    // Sub-phase 1b: Word-level rounds `7 .. ell`!
    let eq_r_g_lo = eq_table(&r_g[..7]);
    let lut_g_lo = ByteBitLut::from_weights(&eq_r_g_lo);
    let quarter_words = packed_len / 4;
    let use_quarter_fusion = packed_len > MOSAIC_QUARTER_FUSION_LEN;

    #[cfg(feature = "cuda")]
    let gpu_p1b = committed
        .ligerito
        .gpu_commit
        .as_deref()
        .filter(|g| g.has_resident_poly() && packed_len >= 65_536)
        .and_then(|gpu| {
            let hi_tasks = build_mosaic_p1b_hi_tasks(
                layout,
                &unique_hi_pts,
                &hi_groups,
                &claim_cids,
                &claim_lo_scales,
            );
            let init_state = (
                transcript.clone(),
                Vec::with_capacity(packed_log_len),
                Vec::with_capacity(packed_log_len),
            );
            crate::gpu::mosaic_p1b_resident_cuda(
                gpu,
                &eq_r_g_lo,
                &hi_tasks,
                init_state,
                |(t_loc, r_vec, c_vec), _rel_idx, c0, c2| {
                    let rp = RoundPoly {
                        coeffs: vec![c0, c2],
                    };
                    t_loc.absorb_gf128_slice(b"sc-round", &rp.coeffs);
                    let r = t_loc.challenge_gf128();
                    r_vec.push(rp);
                    c_vec.push(r);
                    r
                },
            )
        });
    #[cfg(not(feature = "cuda"))]
    let gpu_p1b: Option<(
        (Transcript, Vec<RoundPoly>, Vec<Gf128>),
        Vec<Gf128>,
        Vec<Gf128>,
        usize,
    )> = None;

    let tm1_w;
    let tm1_g;
    let (v_g, mut p_work_buf, mut w_work_buf) =
        if let Some(((t_after, r_vec, c_vec), mut g_rem, mut w_rem, done)) = gpu_p1b {
            cached_eq_hi.clear();
            drop(cached_eq_hi);
            *transcript = t_after;
            batch_rounds.extend(r_vec);
            r_g.extend(c_vec);
            tm1_w = std::time::Instant::now();
            tm1_g = tm1_w;
            if done < packed_log_len {
                let (tail_r, tail_c) = prove_product2_rounds(
                    &mut g_rem,
                    &mut w_rem,
                    packed_log_len - done,
                    transcript,
                );
                batch_rounds.extend(tail_r);
                r_g.extend(tail_c);
            }
            (g_rem[0], g_rem, w_rem)
        } else if !use_quarter_fusion {
            let (mut g_full, mut w_full, c0_7, c2_7) = mosaic_p1b_build_full_and_round7(
                layout,
                &committed.packed,
                &lut_g_lo,
                &unique_hi_pts,
                &hi_groups,
                &cached_eq_hi,
                &claim_cids,
                &claim_lo_scales,
            );
            cached_eq_hi.clear();
            drop(cached_eq_hi);
            tm1_w = std::time::Instant::now();
            tm1_g = tm1_w;

            let rp7 = RoundPoly {
                coeffs: vec![c0_7, c2_7],
            };
            transcript.absorb_gf128_slice(b"sc-round", &rp7.coeffs);
            let r7 = transcript.challenge_gf128();
            batch_rounds.push(rp7);
            r_g.push(r7);
            fold_lsb_many_in_place(&mut [&mut g_full, &mut w_full], r7);

            let (rest_rounds, rest_chal) =
                prove_product2_rounds(&mut g_full, &mut w_full, packed_log_len - 1, transcript);
            let v_g = g_full[0];
            batch_rounds.extend(rest_rounds);
            r_g.extend(rest_chal);
            (v_g, g_full, w_full)
        } else {
            // Huge trace (> 2^22 packed words): fuse Rounds 7 & 8 on the fly -> peak extra RAM = 0.5 * packed!
            let (c0_7, c2_7) = mosaic_p1b_round7_c0_c2(
                layout,
                &committed.packed,
                &lut_g_lo,
                &unique_hi_pts,
                &hi_groups,
                &cached_eq_hi,
                &claim_cids,
                &claim_lo_scales,
            );
            cached_eq_hi.clear();
            drop(cached_eq_hi);
            let rp7 = RoundPoly {
                coeffs: vec![c0_7, c2_7],
            };
            transcript.absorb_gf128_slice(b"sc-round", &rp7.coeffs);
            let r7 = transcript.challenge_gf128();
            batch_rounds.push(rp7);
            r_g.push(r7);

            let (c0_8, c2_8) = mosaic_p1b_round8_c0_c2(
                layout,
                &committed.packed,
                &lut_g_lo,
                r7,
                &unique_hi_pts,
                &hi_groups,
                &claim_cids,
                &claim_lo_scales,
            );
            let rp8 = RoundPoly {
                coeffs: vec![c0_8, c2_8],
            };
            transcript.absorb_gf128_slice(b"sc-round", &rp8.coeffs);
            let r8 = transcript.challenge_gf128();
            batch_rounds.push(rp8);
            r_g.push(r8);
            tm1_w = std::time::Instant::now();

            let (mut g_quarter, mut w_quarter) = mosaic_p1b_build_quarter(
                layout,
                &committed.packed,
                &lut_g_lo,
                r7,
                r8,
                &unique_hi_pts,
                &hi_groups,
                &claim_cids,
                &claim_lo_scales,
            );
            tm1_g = std::time::Instant::now();
            let (rest_rounds, rest_chal) = prove_product2_rounds(
                &mut g_quarter,
                &mut w_quarter,
                packed_log_len - 2,
                transcript,
            );
            let v_g = g_quarter[0];
            batch_rounds.extend(rest_rounds);
            r_g.extend(rest_chal);
            (v_g, g_quarter, w_quarter)
        };

    let batch_sumcheck = SumcheckProof {
        rounds: batch_rounds,
    };
    transcript.absorb_gf128(b"mosaic-vg", v_g);

    let tm2 = std::time::Instant::now();
    // =========================================================================
    // Phase 2: Ring Switching [DP24] from `G_tilde(r_G) = v_G` to `P_G_tilde(r*) = v*`
    // using quarter-size `F_2`-linear composite `ByteBitLut` deferred materialization!
    // =========================================================================
    let r_g_hi = &r_g[7..];
    let (rs_partials, rs_sumcheck, v_star, r_star) = {
        let f_vec = eq_table(&r_g_hi[..2]);
        let f: [Gf128; 4] = [f_vec[0], f_vec[1], f_vec[2], f_vec[3]];

        #[cfg(feature = "cuda")]
        let gpu_rs_opt = committed
            .ligerito
            .gpu_commit
            .as_deref()
            .filter(|g| g.has_resident_poly() && packed_len >= 65_536);

        let mut eq_q_opt: Option<Vec<Gf128>> = None;
        let rs_partials = {
            #[cfg(feature = "cuda")]
            let gp = gpu_rs_opt.and_then(|gpu| {
                crate::gpu::mosaic_p1a_bit_sums_resident_cuda(gpu, r_g_hi, &[0])
                    .map(|mut v| v.pop().unwrap().to_vec())
            });
            #[cfg(not(feature = "cuda"))]
            let gp: Option<Vec<Gf128>> = None;
            if let Some(p) = gp {
                p
            } else {
                w_work_buf.clear();
                if w_work_buf.capacity() < quarter_words {
                    w_work_buf.reserve_exact(quarter_words);
                }
                let mut eq_q = std::mem::take(&mut w_work_buf);
                eq_table_into(&mut eq_q, &r_g_hi[2..]);
                let p = accumulate_128_bit_sums_quad(&committed.packed, &eq_q, f).to_vec();
                eq_q_opt = Some(eq_q);
                p
            }
        };
        transcript.absorb_gf128_slice(b"rs-partials", &rs_partials);
        let r_pp = transcript.challenge_vec(7);

        let eq_r_pp = eq_table(&r_pp);
        let lut_l = ByteBitLut::from_weights(&eq_r_pp);

        #[cfg(feature = "cuda")]
        let gpu_rs_sc = gpu_rs_opt.and_then(|gpu| {
            let w_4x128 = [
                rs_lane_basis_weights(&lut_l, f[0]),
                rs_lane_basis_weights(&lut_l, f[2]),
                rs_lane_basis_weights(&lut_l, f[0] + f[1]),
                rs_lane_basis_weights(&lut_l, f[2] + f[3]),
            ];
            let init_state = (
                transcript.clone(),
                Vec::with_capacity(packed_log_len),
                Vec::with_capacity(packed_log_len),
            );
            crate::gpu::mosaic_rs_resident_cuda(
                gpu,
                r_g_hi,
                &w_4x128,
                init_state,
                |(t_loc, rv, cv), _rel_idx, c0, c2| {
                    let rp = RoundPoly {
                        coeffs: vec![c0, c2],
                    };
                    t_loc.absorb_gf128_slice(b"sc-round", &rp.coeffs);
                    let r = t_loc.challenge_gf128();
                    rv.push(rp);
                    cv.push(r);
                    r
                },
            )
        });
        #[cfg(not(feature = "cuda"))]
        let gpu_rs_sc: Option<(
            (Transcript, Vec<RoundPoly>, Vec<Gf128>),
            Vec<Gf128>,
            Vec<Gf128>,
            usize,
        )> = None;

        if let Some(((t_after, mut rs_rounds, mut r_star), mut p_rem, mut a_rem, done)) = gpu_rs_sc
        {
            *transcript = t_after;
            drop(p_work_buf);
            drop(w_work_buf);
            drop(eq_q_opt);
            if done < packed_log_len {
                let (tr, tc) = prove_product2_rounds(
                    &mut p_rem,
                    &mut a_rem,
                    packed_log_len - done,
                    transcript,
                );
                rs_rounds.extend(tr);
                r_star.extend(tc);
            }
            let v_star = p_rem[0];
            (
                rs_partials,
                SumcheckProof { rounds: rs_rounds },
                v_star,
                r_star,
            )
        } else {
            let mut eq_q = eq_q_opt.unwrap_or_else(|| {
                w_work_buf.clear();
                if w_work_buf.capacity() < quarter_words {
                    w_work_buf.reserve_exact(quarter_words);
                }
                let mut eq_q = w_work_buf;
                eq_table_into(&mut eq_q, &r_g_hi[2..]);
                eq_q
            });
            let (rs_c0_0, rs_c2_0) = mosaic_rs_round0_quad(&committed.packed, &eq_q, f, &lut_l);
            let rs_rp0 = RoundPoly {
                coeffs: vec![rs_c0_0, rs_c2_0],
            };
            transcript.absorb_gf128_slice(b"sc-round", &rs_rp0.coeffs);
            let rs_r0 = transcript.challenge_gf128();

            let (rs_c0_1, rs_c2_1) =
                mosaic_rs_round1_quad(&committed.packed, &eq_q, f, &lut_l, rs_r0);
            let rs_rp1 = RoundPoly {
                coeffs: vec![rs_c0_1, rs_c2_1],
            };
            transcript.absorb_gf128_slice(b"sc-round", &rs_rp1.coeffs);
            let rs_r1 = transcript.challenge_gf128();

            p_work_buf.clear();
            if p_work_buf.capacity() < quarter_words {
                p_work_buf.reserve_exact(quarter_words);
            }
            unsafe {
                p_work_buf.set_len(quarter_words);
            }
            mosaic_rs_fold_quad(
                &committed.packed,
                &mut eq_q,
                &mut p_work_buf,
                f,
                &lut_l,
                rs_r0,
                rs_r1,
            );
            let (rs_rest_rounds, rs_rest_chal) =
                prove_product2_rounds(&mut p_work_buf, &mut eq_q, packed_log_len - 2, transcript);
            let v_star = p_work_buf[0];
            drop(p_work_buf);
            drop(eq_q);

            let mut rs_rounds = Vec::with_capacity(packed_log_len);
            rs_rounds.push(rs_rp0);
            rs_rounds.push(rs_rp1);
            rs_rounds.extend(rs_rest_rounds);
            let mut r_star = Vec::with_capacity(packed_log_len);
            r_star.push(rs_r0);
            r_star.push(rs_r1);
            r_star.extend(rs_rest_chal);
            (
                rs_partials,
                SumcheckProof { rounds: rs_rounds },
                v_star,
                r_star,
            )
        }
    };
    transcript.absorb_gf128(b"rs-vstar", v_star);

    let tm3 = std::time::Instant::now();
    // =========================================================================
    // Phase 3: Single Ligerito multilinear opening for `P_G(r*) = v*`.
    // =========================================================================
    let ligerito_proof = match owned_committed {
        Some(owned) => {
            open_multilinear(owned.ligerito, &owned.packed, &r_star, v_star, transcript)?
        }
        None => {
            let c = ref_committed.unwrap();
            open_multilinear_ref(&c.ligerito, &c.packed, &r_star, v_star, transcript)?
        }
    };
    let tm4 = std::time::Instant::now();
    if prof {
        eprintln!(
            "    [mosaic_open {} claims] p1a={:.1}ms p1b={:.1}ms(w={:.1} g={:.1} sc={:.1}) rs={:.1}ms ligerito={:.1}ms",
            claims.len(),
            (tm1 - tm0).as_secs_f64() * 1e3,
            (tm2 - tm1).as_secs_f64() * 1e3,
            (tm1_w - tm1).as_secs_f64() * 1e3,
            (tm1_g - tm1_w).as_secs_f64() * 1e3,
            (tm2 - tm1_g).as_secs_f64() * 1e3,
            (tm3 - tm2).as_secs_f64() * 1e3,
            (tm4 - tm3).as_secs_f64() * 1e3,
        );
    }

    Ok(MosaicProof {
        batch_sumcheck,
        v_g,
        rs_partials,
        rs_sumcheck,
        v_star,
        ligerito_proof,
    })
}

/// Verify all component claims against the single commitment `cm_G`!
pub fn verify_mosaic(
    layout: &MosaicLayout,
    commitment: &LigeritoCommitment,
    claims: &[BitClaim],
    proof: &MosaicProof,
    transcript: &mut Transcript,
) -> Result<(), MosaicError> {
    if claims.is_empty() {
        return Err(MosaicError::Verify("empty claim list"));
    }
    layout.validate()?;
    if commitment.log_size != layout.packed_log_len {
        return Err(MosaicError::Verify("commitment log_size mismatch"));
    }
    for claim in claims {
        let spec = layout
            .components
            .get(claim.comp_id)
            .ok_or(MosaicError::InvalidComponent(claim.comp_id))?;
        if claim.point.len() != spec.log_bits {
            return Err(MosaicError::ClaimPointMismatch {
                actual: claim.point.len(),
                expected: spec.log_bits,
            });
        }
    }

    // 1. Absorb claim count + claims and derive batching challenges `alpha_k`.
    transcript.absorb_u64(b"mosaic-num-claims", claims.len() as u64);
    for claim in claims {
        transcript.absorb_u64(b"mosaic-cid", claim.comp_id as u64);
        transcript.absorb_gf128_slice(b"mosaic-pt", &claim.point);
        transcript.absorb_gf128(b"mosaic-val", claim.value);
    }
    let alphas = transcript.challenge_vec(claims.len());
    let batch_target = claims
        .iter()
        .zip(&alphas)
        .fold(Gf128::ZERO, |acc, (c, &a)| acc + a * c.value);

    // 2. Verify batching sum-check over all `total_log_bits`.
    let (r_g, batch_final) = verify_sumcheck(
        &proof.batch_sumcheck,
        batch_target,
        layout.total_log_bits,
        2,
        transcript,
    )
    .ok_or(MosaicError::Verify("batch sumcheck failed"))?;

    // Compute `W_tilde(r_G) = sum_k alpha_k * eq(r_k || s_i, r_G)` in O(M * ell).
    let mut w_at_rg = Gf128::ZERO;
    for (claim, &alpha) in claims.iter().zip(&alphas) {
        let spec = &layout.components[claim.comp_id];
        let local_eq = eq_eval(&claim.point, &r_g[..spec.log_bits]);
        let suffix_eq = eq_eval_bool(&r_g[spec.log_bits..], spec.suffix);
        w_at_rg += alpha * local_eq * suffix_eq;
    }
    if batch_final != proof.v_g * w_at_rg {
        return Err(MosaicError::Verify("batch sumcheck terminal mismatch"));
    }
    transcript.absorb_gf128(b"mosaic-vg", proof.v_g);

    // 3. Verify Ring Switching!
    if proof.rs_partials.len() != 128 {
        return Err(MosaicError::Verify("rs_partials length != 128"));
    }
    let eq_r_g_lo = eq_table(&r_g[..7]);
    let recomposed_vg = Gf128::dot(&proof.rs_partials, &eq_r_g_lo);
    if recomposed_vg != proof.v_g {
        return Err(MosaicError::Verify("ring switch partial sum != v_g"));
    }
    transcript.absorb_gf128_slice(b"rs-partials", &proof.rs_partials);
    let r_pp = transcript.challenge_vec(7);

    // Transpose the 128x128 bit matrix of `rs_partials` to get `t_0 .. t_127`:
    // `t_j = sum_{u=0}^{127} bit(s_u, j) * beta_u`.
    let mut t_vec = [Gf128::ZERO; 128];
    for (u, &su) in proof.rs_partials.iter().enumerate() {
        let bit_u = 1u128 << u;
        let mut raw = su.0;
        while raw != 0 {
            let j = raw.trailing_zeros() as usize;
            t_vec[j].0 |= bit_u;
            raw &= raw - 1;
        }
    }
    let eq_r_pp = eq_table(&r_pp);
    let rs_target = Gf128::dot(&t_vec, &eq_r_pp);

    let (r_star, rs_final) = verify_sumcheck(
        &proof.rs_sumcheck,
        rs_target,
        layout.packed_log_len,
        2,
        transcript,
    )
    .ok_or(MosaicError::Verify("ring switch sumcheck failed"))?;

    let a_at_rstar = eval_ring_switch_eq_indicator(&r_pp, &r_g[7..], &r_star);
    if rs_final != proof.v_star * a_at_rstar {
        return Err(MosaicError::Verify("ring switch terminal mismatch"));
    }
    transcript.absorb_gf128(b"rs-vstar", proof.v_star);

    // 4. Verify the single Ligerito opening for `P_G(r*) = v*`!
    verify_multilinear(
        commitment,
        &r_star,
        proof.v_star,
        &proof.ligerito_proof,
        transcript,
    )?;

    Ok(())
}

// ============================================================================
// Zero-Knowledge MosaicPCS (Phase 8A.4)
// ============================================================================

/// Complete Zero-Knowledge MosaicPCS proof (batching masked sumcheck, blinded Ring Switching,
/// ZK-Ligerito opening, and batched small-mask PCS opening).
///
/// **Zero-Knowledge model**: Achieves 120-bit computational / statistical NIZK in the
/// Fiat–Shamir Random Oracle Model (where `Transcript` challenge points lie outside the
/// boolean hypercube $\{0,1\}^k$ w.p. $\ge 1 - k \cdot 2^{-128}$, ensuring full-rank mask blinding).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MosaicZkProof {
    pub cm_sc_mask: Hash,
    pub sc_mask_log_m: usize,
    pub batch_sumcheck: ZkSumcheckProof,
    pub v_g: Gf128,
    pub rs_partials: Vec<Gf128>,
    pub rs_sumcheck: ZkSumcheckProof,
    pub v_star: Gf128,
    pub ligerito_proof: LigeritoZkProof,
    pub sc_mask_proof: ZkSmallVectorProof,
}

/// Commit a packed bit-vector `packed` in Zero-Knowledge mode, filling its reserved
/// `LIGERITO_ZK_BLIND_ROWS * n_0` tail words with uniform random blinding elements from `rng`.
pub fn commit_mosaic_zk(
    layout: MosaicLayout,
    mut packed: Vec<Gf128>,
    rng: &mut ZkRng,
) -> Result<MosaicCommitted, MosaicError> {
    assert_eq!(packed.len(), layout.packed_len());
    if layout.packed_log_len < LIGERITO_ZK_MIN_LOG_SIZE {
        return Err(MosaicError::Verify("ZK-Mosaic packed_log_len < 11"));
    }
    let cfg = LigeritoConfig::for_log_size_zk(layout.packed_log_len);
    let blind_words = LIGERITO_ZK_BLIND_ROWS * (1usize << cfg.initial_k);
    let cursor_words = layout
        .components
        .iter()
        .map(|c| c.word_offset + c.word_len())
        .max()
        .unwrap_or(0);
    if cursor_words + blind_words > packed.len() {
        return Err(MosaicError::Verify(
            "ZK-Mosaic layout overlaps blinding tail words",
        ));
    }
    let tail = rng.next_gf128_vec(blind_words);
    let tail_start = packed.len() - blind_words;
    packed[tail_start..].copy_from_slice(&tail);

    let ligerito = commit_zk(&packed)?;
    Ok(MosaicCommitted {
        layout,
        packed,
        ligerito,
    })
}

/// Open all component claims simultaneously in strict Zero-Knowledge.
pub fn open_mosaic_zk(
    committed: MosaicCommitted,
    claims: &[BitClaim],
    rng: &mut ZkRng,
    transcript: &mut Transcript,
) -> Result<MosaicZkProof, MosaicError> {
    assert!(!claims.is_empty(), "MosaicPCS requires at least one claim");
    let layout = &committed.layout;
    let total_log_bits = layout.total_log_bits;
    let packed_log_len = layout.packed_log_len;
    let packed_len = layout.packed_len();

    for claim in claims {
        let spec = layout
            .components
            .get(claim.comp_id)
            .ok_or(MosaicError::InvalidComponent(claim.comp_id))?;
        if claim.point.len() != spec.log_bits {
            return Err(MosaicError::ClaimPointMismatch {
                actual: claim.point.len(),
                expected: spec.log_bits,
            });
        }
    }

    transcript.absorb_bytes(b"mosaic-zk-root", &committed.ligerito.commitment().root);
    transcript.absorb_u64(b"mosaic-zk-log-size", packed_log_len as u64);
    transcript.absorb_u64(b"mosaic-num-claims", claims.len() as u64);
    for claim in claims {
        transcript.absorb_u64(b"mosaic-cid", claim.comp_id as u64);
        transcript.absorb_gf128_slice(b"mosaic-pt", &claim.point);
        transcript.absorb_gf128(b"mosaic-val", claim.value);
    }
    let alphas = transcript.challenge_vec(claims.len());

    // Sample & commit masks for `batch_sumcheck` (`total_log_bits`) and `rs_sumcheck` (`packed_log_len`).
    let batch_mask = Char2MaskPoly::random(total_log_bits, 2, rng);
    let rs_mask = Char2MaskPoly::random(packed_log_len, 2, rng);
    let rs_mask_off = batch_mask.coeffs.len();
    let mut sc_mask_vals = batch_mask.coeffs.clone();
    sc_mask_vals.extend_from_slice(&rs_mask.coeffs);
    let sc_mask_pcs = ZkSmallVectorPcs::commit(&sc_mask_vals, rng);
    let cm_sc_mask = sc_mask_pcs.commitment();
    let sc_mask_log_m = sc_mask_pcs.log_m;
    transcript.absorb_hash(b"mosaic-zk-sc-cm", &cm_sc_mask);
    transcript.absorb_u64(b"mosaic-zk-sc-logm", sc_mask_log_m as u64);

    // Phase 1a: Byte-bucketed 7 low bit rounds (masked!).
    let mut unique_hi_pts: Vec<&[Gf128]> = Vec::new();
    let mut hi_groups: Vec<Vec<usize>> = Vec::new();
    for (ci, c) in claims.iter().enumerate() {
        let hi_pt = &c.point[7..];
        if let Some(pos) = unique_hi_pts.iter().position(|&p| p == hi_pt) {
            hi_groups[pos].push(ci);
        } else {
            unique_hi_pts.push(hi_pt);
            hi_groups.push(vec![ci]);
        }
    }

    let claim_cids: Vec<usize> = claims.iter().map(|c| c.comp_id).collect();
    let (mut cached_eq_hi, mut s_vecs) =
        compute_mosaic_p1a_s_vecs(&committed, &unique_hi_pts, &hi_groups, &claim_cids);

    let mut e_vecs: Vec<Vec<Gf128>> = claims
        .iter()
        .zip(&alphas)
        .map(|(claim, &alpha)| {
            let mut eq_lo = eq_table(&claim.point[..7]);
            Gf128::mul_slice_assign(&mut eq_lo, alpha);
            eq_lo
        })
        .collect();

    let batch_mask_sum = batch_mask.total_sum();
    transcript.absorb_gf128(b"zk-sc-mask-sum", batch_mask_sum);
    let rho_batch = transcript.challenge_nonzero();

    let mut batch_rounds = Vec::with_capacity(total_log_bits);
    let mut r_g = Vec::with_capacity(total_log_bits);
    let mut acc_batch_mask = Gf128::ZERO;

    for round in 0..7 {
        let half = s_vecs[0].len() / 2;
        let mut c0 = Gf128::ZERO;
        let mut c2 = Gf128::ZERO;
        for (e, s) in e_vecs.iter().zip(s_vecs.iter()) {
            for i in 0..half {
                let e0 = e[2 * i];
                let e1 = e[2 * i + 1];
                let s0 = s[2 * i];
                let s1 = s[2 * i + 1];
                c0 += e0 * s0;
                c2 += (e0 + e1) * (s0 + s1);
            }
        }
        let r = push_masked_product2_round(
            c0,
            c2,
            round,
            &batch_mask,
            rho_batch,
            &mut acc_batch_mask,
            &mut batch_rounds,
            &mut r_g,
            transcript,
        );
        for (e, s) in e_vecs.iter_mut().zip(s_vecs.iter_mut()) {
            fold_lsb_in_place(e, r);
            fold_lsb_in_place(s, r);
        }
    }

    let claim_lo_scales: Vec<Gf128> = e_vecs.into_iter().map(|v| v[0]).collect();
    drop(s_vecs);

    // Phase 1b: Word-level rounds 7..ell
    let eq_r_g_lo = eq_table(&r_g[..7]);
    let lut_g_lo = ByteBitLut::from_weights(&eq_r_g_lo);
    let quarter_words = packed_len / 4;
    let use_quarter_fusion = packed_len > MOSAIC_QUARTER_FUSION_LEN;

    #[cfg(feature = "cuda")]
    let gpu_p1b_zk = committed
        .ligerito
        .gpu_commit
        .as_deref()
        .filter(|g| g.has_resident_poly() && packed_len >= 65_536)
        .and_then(|gpu| {
            let hi_tasks = build_mosaic_p1b_hi_tasks(
                layout,
                &unique_hi_pts,
                &hi_groups,
                &claim_cids,
                &claim_lo_scales,
            );
            let init_state = (
                transcript.clone(),
                acc_batch_mask,
                Vec::with_capacity(packed_log_len),
                Vec::with_capacity(packed_log_len),
            );
            crate::gpu::mosaic_p1b_resident_cuda(
                gpu,
                &eq_r_g_lo,
                &hi_tasks,
                init_state,
                |(t_loc, acc_loc, rv, cv), rel_idx, c0, c2| {
                    push_masked_product2_round(
                        c0,
                        c2,
                        7 + rel_idx,
                        &batch_mask,
                        rho_batch,
                        acc_loc,
                        rv,
                        cv,
                        t_loc,
                    )
                },
            )
        });
    #[cfg(not(feature = "cuda"))]
    let gpu_p1b_zk: Option<(
        (Transcript, Gf128, Vec<RoundPoly>, Vec<Gf128>),
        Vec<Gf128>,
        Vec<Gf128>,
        usize,
    )> = None;

    let (v_g, mut p_work_buf, mut w_work_buf) =
        if let Some(((t_after, acc_after, rv, cv), mut g_rem, mut w_rem, done)) = gpu_p1b_zk {
            cached_eq_hi.clear();
            drop(cached_eq_hi);
            *transcript = t_after;
            acc_batch_mask = acc_after;
            batch_rounds.extend(rv);
            r_g.extend(cv);
            if done < packed_log_len {
                prove_masked_product2_with_state(
                    &mut g_rem,
                    &mut w_rem,
                    7 + done,
                    total_log_bits,
                    &batch_mask,
                    rho_batch,
                    &mut acc_batch_mask,
                    &mut batch_rounds,
                    &mut r_g,
                    transcript,
                );
            }
            (g_rem[0], g_rem, w_rem)
        } else if !use_quarter_fusion {
            let (mut g_full, mut w_full, c0_7, c2_7) = mosaic_p1b_build_full_and_round7(
                layout,
                &committed.packed,
                &lut_g_lo,
                &unique_hi_pts,
                &hi_groups,
                &cached_eq_hi,
                &claim_cids,
                &claim_lo_scales,
            );
            cached_eq_hi.clear();
            drop(cached_eq_hi);

            let r7 = push_masked_product2_round(
                c0_7,
                c2_7,
                7,
                &batch_mask,
                rho_batch,
                &mut acc_batch_mask,
                &mut batch_rounds,
                &mut r_g,
                transcript,
            );
            fold_lsb_many_in_place(&mut [&mut g_full, &mut w_full], r7);

            prove_masked_product2_with_state(
                &mut g_full,
                &mut w_full,
                8,
                total_log_bits,
                &batch_mask,
                rho_batch,
                &mut acc_batch_mask,
                &mut batch_rounds,
                &mut r_g,
                transcript,
            );
            (g_full[0], g_full, w_full)
        } else {
            let (c0_7, c2_7) = mosaic_p1b_round7_c0_c2(
                layout,
                &committed.packed,
                &lut_g_lo,
                &unique_hi_pts,
                &hi_groups,
                &cached_eq_hi,
                &claim_cids,
                &claim_lo_scales,
            );
            cached_eq_hi.clear();
            drop(cached_eq_hi);
            let r7 = push_masked_product2_round(
                c0_7,
                c2_7,
                7,
                &batch_mask,
                rho_batch,
                &mut acc_batch_mask,
                &mut batch_rounds,
                &mut r_g,
                transcript,
            );
            let (c0_8, c2_8) = mosaic_p1b_round8_c0_c2(
                layout,
                &committed.packed,
                &lut_g_lo,
                r7,
                &unique_hi_pts,
                &hi_groups,
                &claim_cids,
                &claim_lo_scales,
            );
            let r8 = push_masked_product2_round(
                c0_8,
                c2_8,
                8,
                &batch_mask,
                rho_batch,
                &mut acc_batch_mask,
                &mut batch_rounds,
                &mut r_g,
                transcript,
            );
            let (mut g_quarter, mut w_quarter) = mosaic_p1b_build_quarter(
                layout,
                &committed.packed,
                &lut_g_lo,
                r7,
                r8,
                &unique_hi_pts,
                &hi_groups,
                &claim_cids,
                &claim_lo_scales,
            );
            prove_masked_product2_with_state(
                &mut g_quarter,
                &mut w_quarter,
                9,
                total_log_bits,
                &batch_mask,
                rho_batch,
                &mut acc_batch_mask,
                &mut batch_rounds,
                &mut r_g,
                transcript,
            );
            (g_quarter[0], g_quarter, w_quarter)
        };

    let batch_mask_eval = acc_batch_mask;
    transcript.absorb_gf128(b"zk-sc-mask-eval", batch_mask_eval);
    let batch_sumcheck = ZkSumcheckProof {
        mask_sum: batch_mask_sum,
        masked_rounds: SumcheckProof {
            rounds: batch_rounds,
        },
        mask_eval: batch_mask_eval,
    };
    transcript.absorb_gf128(b"mosaic-vg", v_g);

    // Phase 2: Ring Switching (blinded `rs_partials` + masked `rs_sumcheck`).
    let r_g_hi = &r_g[7..];
    let mut rs_rounds = Vec::with_capacity(packed_log_len);
    let mut r_star = Vec::with_capacity(packed_log_len);
    let mut acc_rs_mask = Gf128::ZERO;
    let (rs_partials, rs_mask_sum, v_star) = {
        let f_vec = eq_table(&r_g_hi[..2]);
        let f: [Gf128; 4] = [f_vec[0], f_vec[1], f_vec[2], f_vec[3]];

        #[cfg(feature = "cuda")]
        let gpu_rs_opt = committed
            .ligerito
            .gpu_commit
            .as_deref()
            .filter(|g| g.has_resident_poly() && packed_len >= 65_536);

        let mut eq_q_opt: Option<Vec<Gf128>> = None;
        let rs_partials = {
            #[cfg(feature = "cuda")]
            let gp = gpu_rs_opt.and_then(|gpu| {
                crate::gpu::mosaic_p1a_bit_sums_resident_cuda(gpu, r_g_hi, &[0])
                    .map(|mut v| v.pop().unwrap().to_vec())
            });
            #[cfg(not(feature = "cuda"))]
            let gp: Option<Vec<Gf128>> = None;
            if let Some(p) = gp {
                p
            } else {
                w_work_buf.clear();
                if w_work_buf.capacity() < quarter_words {
                    w_work_buf.reserve_exact(quarter_words);
                }
                let mut eq_q = std::mem::take(&mut w_work_buf);
                eq_table_into(&mut eq_q, &r_g_hi[2..]);
                let p = accumulate_128_bit_sums_quad(&committed.packed, &eq_q, f).to_vec();
                eq_q_opt = Some(eq_q);
                p
            }
        };
        transcript.absorb_gf128_slice(b"rs-partials", &rs_partials);
        let r_pp = transcript.challenge_vec(7);

        let eq_r_pp = eq_table(&r_pp);
        let lut_l = ByteBitLut::from_weights(&eq_r_pp);

        let rs_mask_sum = rs_mask.total_sum();
        transcript.absorb_gf128(b"zk-sc-mask-sum", rs_mask_sum);
        let rho_rs = transcript.challenge_nonzero();

        #[cfg(feature = "cuda")]
        let gpu_rs_sc = gpu_rs_opt.and_then(|gpu| {
            let w_4x128 = [
                rs_lane_basis_weights(&lut_l, f[0]),
                rs_lane_basis_weights(&lut_l, f[2]),
                rs_lane_basis_weights(&lut_l, f[0] + f[1]),
                rs_lane_basis_weights(&lut_l, f[2] + f[3]),
            ];
            let init_state = (
                transcript.clone(),
                acc_rs_mask,
                Vec::with_capacity(packed_log_len),
                Vec::with_capacity(packed_log_len),
            );
            crate::gpu::mosaic_rs_resident_cuda(
                gpu,
                r_g_hi,
                &w_4x128,
                init_state,
                |(t_loc, acc_loc, rv, cv), rel_idx, c0, c2| {
                    push_masked_product2_round(
                        c0, c2, rel_idx, &rs_mask, rho_rs, acc_loc, rv, cv, t_loc,
                    )
                },
            )
        });
        #[cfg(not(feature = "cuda"))]
        let gpu_rs_sc: Option<(
            (Transcript, Gf128, Vec<RoundPoly>, Vec<Gf128>),
            Vec<Gf128>,
            Vec<Gf128>,
            usize,
        )> = None;

        if let Some(((t_after, acc_after, rv, cv), mut p_rem, mut a_rem, done)) = gpu_rs_sc {
            *transcript = t_after;
            acc_rs_mask = acc_after;
            rs_rounds = rv;
            r_star = cv;
            drop(p_work_buf);
            drop(w_work_buf);
            drop(eq_q_opt);
            if done < packed_log_len {
                prove_masked_product2_with_state(
                    &mut p_rem,
                    &mut a_rem,
                    done,
                    packed_log_len,
                    &rs_mask,
                    rho_rs,
                    &mut acc_rs_mask,
                    &mut rs_rounds,
                    &mut r_star,
                    transcript,
                );
            }
            (rs_partials, rs_mask_sum, p_rem[0])
        } else {
            let mut eq_q = eq_q_opt.unwrap_or_else(|| {
                w_work_buf.clear();
                if w_work_buf.capacity() < quarter_words {
                    w_work_buf.reserve_exact(quarter_words);
                }
                let mut eq_q = w_work_buf;
                eq_table_into(&mut eq_q, &r_g_hi[2..]);
                eq_q
            });
            let (rs_c0_0, rs_c2_0) = mosaic_rs_round0_quad(&committed.packed, &eq_q, f, &lut_l);
            let rs_r0 = push_masked_product2_round(
                rs_c0_0,
                rs_c2_0,
                0,
                &rs_mask,
                rho_rs,
                &mut acc_rs_mask,
                &mut rs_rounds,
                &mut r_star,
                transcript,
            );
            let (rs_c0_1, rs_c2_1) =
                mosaic_rs_round1_quad(&committed.packed, &eq_q, f, &lut_l, rs_r0);
            let rs_r1 = push_masked_product2_round(
                rs_c0_1,
                rs_c2_1,
                1,
                &rs_mask,
                rho_rs,
                &mut acc_rs_mask,
                &mut rs_rounds,
                &mut r_star,
                transcript,
            );
            p_work_buf.clear();
            if p_work_buf.capacity() < quarter_words {
                p_work_buf.reserve_exact(quarter_words);
            }
            unsafe {
                p_work_buf.set_len(quarter_words);
            }
            mosaic_rs_fold_quad(
                &committed.packed,
                &mut eq_q,
                &mut p_work_buf,
                f,
                &lut_l,
                rs_r0,
                rs_r1,
            );
            prove_masked_product2_with_state(
                &mut p_work_buf,
                &mut eq_q,
                2,
                packed_log_len,
                &rs_mask,
                rho_rs,
                &mut acc_rs_mask,
                &mut rs_rounds,
                &mut r_star,
                transcript,
            );
            let v_star = p_work_buf[0];
            drop(p_work_buf);
            drop(eq_q);
            (rs_partials, rs_mask_sum, v_star)
        }
    };

    let rs_mask_eval = acc_rs_mask;
    transcript.absorb_gf128(b"zk-sc-mask-eval", rs_mask_eval);
    let rs_sumcheck = ZkSumcheckProof {
        mask_sum: rs_mask_sum,
        masked_rounds: SumcheckProof { rounds: rs_rounds },
        mask_eval: rs_mask_eval,
    };
    transcript.absorb_gf128(b"rs-vstar", v_star);

    // Phase 3: ZK-Ligerito opening for `P_G(r*) = v*`.
    let ligerito_proof = open_multilinear_zk(
        committed.ligerito,
        &committed.packed,
        &r_star,
        v_star,
        rng,
        transcript,
    )?;

    // Open both sumcheck masks cleanly in one `ZkSmallVectorPcs` proof.
    let sc_claims = vec![
        ZkSmallLinearClaim {
            offset: 0,
            weights: Char2MaskPoly::linear_weights_for_sum(total_log_bits, 2),
            value: batch_sumcheck.mask_sum,
        },
        ZkSmallLinearClaim {
            offset: 0,
            weights: Char2MaskPoly::linear_weights_for_eval(&r_g, 2),
            value: batch_sumcheck.mask_eval,
        },
        ZkSmallLinearClaim {
            offset: rs_mask_off,
            weights: Char2MaskPoly::linear_weights_for_sum(packed_log_len, 2),
            value: rs_sumcheck.mask_sum,
        },
        ZkSmallLinearClaim {
            offset: rs_mask_off,
            weights: Char2MaskPoly::linear_weights_for_eval(&r_star, 2),
            value: rs_sumcheck.mask_eval,
        },
    ];
    let sc_mask_proof = sc_mask_pcs.open_linear_claims(&sc_claims, rng, transcript);

    Ok(MosaicZkProof {
        cm_sc_mask,
        sc_mask_log_m,
        batch_sumcheck,
        v_g,
        rs_partials,
        rs_sumcheck,
        v_star,
        ligerito_proof,
        sc_mask_proof,
    })
}

/// Verify a Zero-Knowledge MosaicPCS opening against commitment `cm_G`.
pub fn verify_mosaic_zk(
    layout: &MosaicLayout,
    commitment: &LigeritoCommitment,
    claims: &[BitClaim],
    proof: &MosaicZkProof,
    transcript: &mut Transcript,
) -> Result<(), MosaicError> {
    if claims.is_empty() {
        return Err(MosaicError::Verify("empty claim list"));
    }
    layout.validate()?;
    if layout.packed_log_len < LIGERITO_ZK_MIN_LOG_SIZE {
        return Err(MosaicError::Verify("invalid ZK-Mosaic layout dimensions"));
    }
    if commitment.log_size != layout.packed_log_len {
        return Err(MosaicError::Verify("commitment log_size mismatch"));
    }
    let cfg = LigeritoConfig::for_log_size_zk(layout.packed_log_len);
    let blind_words = LIGERITO_ZK_BLIND_ROWS * (1usize << cfg.initial_k);
    for spec in &layout.components {
        if spec.word_offset + spec.word_len() > (1usize << layout.packed_log_len) - blind_words {
            return Err(MosaicError::Verify(
                "ZK-Mosaic component overlaps blinding region",
            ));
        }
    }
    for claim in claims {
        let spec = layout
            .components
            .get(claim.comp_id)
            .ok_or(MosaicError::InvalidComponent(claim.comp_id))?;
        if claim.point.len() != spec.log_bits {
            return Err(MosaicError::ClaimPointMismatch {
                actual: claim.point.len(),
                expected: spec.log_bits,
            });
        }
    }

    transcript.absorb_bytes(b"mosaic-zk-root", &commitment.root);
    transcript.absorb_u64(b"mosaic-zk-log-size", commitment.log_size as u64);
    transcript.absorb_u64(b"mosaic-num-claims", claims.len() as u64);
    for claim in claims {
        transcript.absorb_u64(b"mosaic-cid", claim.comp_id as u64);
        transcript.absorb_gf128_slice(b"mosaic-pt", &claim.point);
        transcript.absorb_gf128(b"mosaic-val", claim.value);
    }
    let alphas = transcript.challenge_vec(claims.len());
    let batch_target = claims
        .iter()
        .zip(&alphas)
        .fold(Gf128::ZERO, |acc, (c, &a)| acc + a * c.value);

    transcript.absorb_hash(b"mosaic-zk-sc-cm", &proof.cm_sc_mask);
    transcript.absorb_u64(b"mosaic-zk-sc-logm", proof.sc_mask_log_m as u64);

    let (r_g, batch_final, _) = verify_masked_sumcheck(
        &proof.batch_sumcheck,
        batch_target,
        layout.total_log_bits,
        2,
        transcript,
    )
    .ok_or(MosaicError::Verify("ZK batch sumcheck failed"))?;

    let mut w_at_rg = Gf128::ZERO;
    for (claim, &alpha) in claims.iter().zip(&alphas) {
        let spec = &layout.components[claim.comp_id];
        let local_eq = eq_eval(&claim.point, &r_g[..spec.log_bits]);
        let suffix_eq = eq_eval_bool(&r_g[spec.log_bits..], spec.suffix);
        w_at_rg += alpha * local_eq * suffix_eq;
    }
    if batch_final != proof.v_g * w_at_rg {
        return Err(MosaicError::Verify("ZK batch sumcheck terminal mismatch"));
    }
    transcript.absorb_gf128(b"mosaic-vg", proof.v_g);

    if proof.rs_partials.len() != 128 {
        return Err(MosaicError::Verify("rs_partials length != 128"));
    }
    let eq_r_g_lo = eq_table(&r_g[..7]);
    let recomposed_vg = Gf128::dot(&proof.rs_partials, &eq_r_g_lo);
    if recomposed_vg != proof.v_g {
        return Err(MosaicError::Verify("ZK ring switch partial sum != v_g"));
    }
    transcript.absorb_gf128_slice(b"rs-partials", &proof.rs_partials);
    let r_pp = transcript.challenge_vec(7);

    let mut t_vec = [Gf128::ZERO; 128];
    for (u, &su) in proof.rs_partials.iter().enumerate() {
        let bit_u = 1u128 << u;
        let mut raw = su.0;
        while raw != 0 {
            let j = raw.trailing_zeros() as usize;
            t_vec[j].0 |= bit_u;
            raw &= raw - 1;
        }
    }
    let eq_r_pp = eq_table(&r_pp);
    let rs_target = Gf128::dot(&t_vec, &eq_r_pp);

    let (r_star, rs_final, _) = verify_masked_sumcheck(
        &proof.rs_sumcheck,
        rs_target,
        layout.packed_log_len,
        2,
        transcript,
    )
    .ok_or(MosaicError::Verify("ZK ring switch sumcheck failed"))?;

    let a_at_rstar = eval_ring_switch_eq_indicator(&r_pp, &r_g[7..], &r_star);
    if rs_final != proof.v_star * a_at_rstar {
        return Err(MosaicError::Verify("ZK ring switch terminal mismatch"));
    }
    transcript.absorb_gf128(b"rs-vstar", proof.v_star);

    verify_multilinear_zk(
        commitment,
        &r_star,
        proof.v_star,
        &proof.ligerito_proof,
        transcript,
    )?;

    let rs_mask_off = layout.total_log_bits * 3;
    let sc_claims = vec![
        ZkSmallLinearClaim {
            offset: 0,
            weights: Char2MaskPoly::linear_weights_for_sum(layout.total_log_bits, 2),
            value: proof.batch_sumcheck.mask_sum,
        },
        ZkSmallLinearClaim {
            offset: 0,
            weights: Char2MaskPoly::linear_weights_for_eval(&r_g, 2),
            value: proof.batch_sumcheck.mask_eval,
        },
        ZkSmallLinearClaim {
            offset: rs_mask_off,
            weights: Char2MaskPoly::linear_weights_for_sum(layout.packed_log_len, 2),
            value: proof.rs_sumcheck.mask_sum,
        },
        ZkSmallLinearClaim {
            offset: rs_mask_off,
            weights: Char2MaskPoly::linear_weights_for_eval(&r_star, 2),
            value: proof.rs_sumcheck.mask_eval,
        },
    ];
    verify_small_linear_claims(
        &proof.cm_sc_mask,
        proof.sc_mask_log_m,
        &sc_claims,
        &proof.sc_mask_proof,
        transcript,
    )
    .map_err(MosaicError::Verify)?;

    Ok(())
}

// ============================================================================
// Shared-Context Zero-Knowledge MosaicPCS (`ZkProverCtx` / `ZkVerifierCtx`)
// ============================================================================

/// Prover-side MosaicPCS bit claim whose unblinded value is bound to `ZkProverCtx`.
#[derive(Clone, Debug)]
pub struct ZkBitClaim {
    pub comp_id: usize,
    pub point: Vec<Gf128>,
    pub value: ZkVal,
}

/// Verifier-side MosaicPCS bit claim whose symbolic value is bound to `ZkVerifierCtx`.
#[derive(Clone, Debug)]
pub struct ZkVerifyBitClaim {
    pub comp_id: usize,
    pub point: Vec<Gf128>,
    pub value_lin: ZkLinear,
}

/// Zero-Knowledge MosaicPCS proof sharing the caller's `ZkProverCtx` (`cm_zk_aux`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MosaicZkSharedProof {
    pub batch_sumcheck: SumcheckProof,
    pub v_g: Gf128,
    pub rs_partials: Vec<Gf128>,
    pub rs_sumcheck: SumcheckProof,
    pub v_star: Gf128,
    pub ligerito_proof: LigeritoZkProof,
}

fn prove_product2_with_masker(
    f: &mut Vec<Gf128>,
    g: &mut Vec<Gf128>,
    start_round: usize,
    end_round: usize,
    masker: &mut ZkRoundMasker,
    rounds_out: &mut Vec<RoundPoly>,
    challenges_out: &mut Vec<Gf128>,
    transcript: &mut Transcript,
) {
    crate::zk_sumcheck::prove_product2_with_opt_masker(
        f,
        g,
        start_round,
        end_round,
        Some(masker),
        rounds_out,
        challenges_out,
        transcript,
    );
}

/// Open all `ZkBitClaim`s simultaneously without absorbing secret claim values into the transcript,
/// masking both batching and ring-switching sumchecks inside `zk`.
pub fn open_mosaic_zk_with_ctx(
    committed: MosaicCommitted,
    claims: &[ZkBitClaim],
    zk: &mut ZkProverCtx,
    rng: &mut ZkRng,
    transcript: &mut Transcript,
) -> Result<MosaicZkSharedProof, MosaicError> {
    assert!(!claims.is_empty(), "MosaicPCS requires at least one claim");
    let layout = &committed.layout;
    let total_log_bits = layout.total_log_bits;
    let packed_log_len = layout.packed_log_len;
    let packed_len = layout.packed_len();

    for claim in claims {
        let spec = layout
            .components
            .get(claim.comp_id)
            .ok_or(MosaicError::InvalidComponent(claim.comp_id))?;
        if claim.point.len() != spec.log_bits {
            return Err(MosaicError::ClaimPointMismatch {
                actual: claim.point.len(),
                expected: spec.log_bits,
            });
        }
    }

    // Secret `claim.value` is bound via `ZkProverCtx` (`cm_zk_aux`), NEVER absorbed plaintext!
    transcript.absorb_u64(b"mosaic-num-claims", claims.len() as u64);
    for claim in claims {
        transcript.absorb_u64(b"mosaic-cid", claim.comp_id as u64);
        transcript.absorb_gf128_slice(b"mosaic-pt", &claim.point);
    }
    let alphas = transcript.challenge_vec(claims.len());

    let mut batch_target_val = Gf128::ZERO;
    let mut batch_target_lin = ZkLinear::zero();
    for (claim, &alpha) in claims.iter().zip(&alphas) {
        batch_target_val += alpha * claim.value.val;
        batch_target_lin.add_scaled_in_place(&claim.value.lin, alpha);
    }
    batch_target_lin.simplify();

    let mut unique_hi_pts: Vec<&[Gf128]> = Vec::new();
    let mut hi_groups: Vec<Vec<usize>> = Vec::new();
    for (ci, c) in claims.iter().enumerate() {
        let hi_pt = &c.point[7..];
        if let Some(pos) = unique_hi_pts.iter().position(|&p| p == hi_pt) {
            hi_groups[pos].push(ci);
        } else {
            unique_hi_pts.push(hi_pt);
            hi_groups.push(vec![ci]);
        }
    }

    let prof = std::env::var_os("MAGNETAR_PROFILE_ALL").is_some();
    let tm_all = std::time::Instant::now();
    let claim_cids: Vec<usize> = claims.iter().map(|c| c.comp_id).collect();
    let (mut cached_eq_hi, mut s_vecs) =
        compute_mosaic_p1a_s_vecs(&committed, &unique_hi_pts, &hi_groups, &claim_cids);

    let mut e_vecs: Vec<Vec<Gf128>> = claims
        .iter()
        .zip(&alphas)
        .map(|(claim, &alpha)| {
            let mut eq_lo = eq_table(&claim.point[..7]);
            Gf128::mul_slice_assign(&mut eq_lo, alpha);
            eq_lo
        })
        .collect();

    let mut batch_masker = zk.begin_sumcheck(
        total_log_bits,
        2,
        batch_target_val,
        &batch_target_lin,
        transcript,
    );
    let mut batch_rounds = Vec::with_capacity(total_log_bits);
    let mut r_g = Vec::with_capacity(total_log_bits);

    for round in 0..7 {
        let half = s_vecs[0].len() / 2;
        let mut c0 = Gf128::ZERO;
        let mut c2 = Gf128::ZERO;
        for (e, s) in e_vecs.iter().zip(s_vecs.iter()) {
            for i in 0..half {
                let e0 = e[2 * i];
                let e1 = e[2 * i + 1];
                let s0 = s[2 * i];
                let s1 = s[2 * i + 1];
                c0 += e0 * s0;
                c2 += (e0 + e1) * (s0 + s1);
            }
        }
        let plain_rp = RoundPoly {
            coeffs: vec![c0, c2],
        };
        let (sent_rp, r) = batch_masker.mask_and_absorb_round(round, &plain_rp, transcript);
        batch_rounds.push(sent_rp);
        r_g.push(r);
        for (e, s) in e_vecs.iter_mut().zip(s_vecs.iter_mut()) {
            fold_lsb_in_place(e, r);
            fold_lsb_in_place(s, r);
        }
    }

    let claim_lo_scales: Vec<Gf128> = e_vecs.into_iter().map(|v| v[0]).collect();
    drop(s_vecs);
    let tm_p1a = tm_all.elapsed().as_secs_f64() * 1e3;

    let eq_r_g_lo = eq_table(&r_g[..7]);
    let lut_g_lo = ByteBitLut::from_weights(&eq_r_g_lo);
    let quarter_words = packed_len / 4;
    let use_quarter_fusion = packed_len > MOSAIC_QUARTER_FUSION_LEN;

    #[cfg(feature = "cuda")]
    let gpu_p1b_ctx = committed
        .ligerito
        .gpu_commit
        .as_deref()
        .filter(|g| g.has_resident_poly() && packed_len >= 65_536)
        .and_then(|gpu| {
            let hi_tasks = build_mosaic_p1b_hi_tasks(
                layout,
                &unique_hi_pts,
                &hi_groups,
                &claim_cids,
                &claim_lo_scales,
            );
            let init_state = (
                transcript.clone(),
                batch_masker.clone(),
                Vec::with_capacity(packed_log_len),
                Vec::with_capacity(packed_log_len),
            );
            crate::gpu::mosaic_p1b_resident_cuda(
                gpu,
                &eq_r_g_lo,
                &hi_tasks,
                init_state,
                |(t_loc, m_loc, rv, cv), rel_idx, c0, c2| {
                    let plain_rp = RoundPoly {
                        coeffs: vec![c0, c2],
                    };
                    let (sent_rp, r) = m_loc.mask_and_absorb_round(7 + rel_idx, &plain_rp, t_loc);
                    rv.push(sent_rp);
                    cv.push(r);
                    r
                },
            )
        });
    #[cfg(not(feature = "cuda"))]
    let gpu_p1b_ctx: Option<(
        (Transcript, ZkRoundMasker, Vec<RoundPoly>, Vec<Gf128>),
        Vec<Gf128>,
        Vec<Gf128>,
        usize,
    )> = None;

    let (v_g, w_at_rg, mut p_work_buf, mut w_work_buf) =
        if let Some(((t_after, m_after, rv, cv), mut g_rem, mut w_rem, done)) = gpu_p1b_ctx {
            cached_eq_hi.clear();
            drop(cached_eq_hi);
            *transcript = t_after;
            batch_masker = m_after;
            batch_rounds.extend(rv);
            r_g.extend(cv);
            if done < packed_log_len {
                prove_product2_with_masker(
                    &mut g_rem,
                    &mut w_rem,
                    7 + done,
                    total_log_bits,
                    &mut batch_masker,
                    &mut batch_rounds,
                    &mut r_g,
                    transcript,
                );
            }
            (g_rem[0], w_rem[0], g_rem, w_rem)
        } else if !use_quarter_fusion {
            let (mut g_full, mut w_full, c0_7, c2_7) = mosaic_p1b_build_full_and_round7(
                layout,
                &committed.packed,
                &lut_g_lo,
                &unique_hi_pts,
                &hi_groups,
                &cached_eq_hi,
                &claim_cids,
                &claim_lo_scales,
            );
            cached_eq_hi.clear();
            drop(cached_eq_hi);

            let plain_rp7 = RoundPoly {
                coeffs: vec![c0_7, c2_7],
            };
            let (sent_rp7, r7) = batch_masker.mask_and_absorb_round(7, &plain_rp7, transcript);
            batch_rounds.push(sent_rp7);
            r_g.push(r7);
            fold_lsb_many_in_place(&mut [&mut g_full, &mut w_full], r7);

            prove_product2_with_masker(
                &mut g_full,
                &mut w_full,
                8,
                total_log_bits,
                &mut batch_masker,
                &mut batch_rounds,
                &mut r_g,
                transcript,
            );
            (g_full[0], w_full[0], g_full, w_full)
        } else {
            let (c0_7, c2_7) = mosaic_p1b_round7_c0_c2(
                layout,
                &committed.packed,
                &lut_g_lo,
                &unique_hi_pts,
                &hi_groups,
                &cached_eq_hi,
                &claim_cids,
                &claim_lo_scales,
            );
            cached_eq_hi.clear();
            drop(cached_eq_hi);
            let plain_rp7 = RoundPoly {
                coeffs: vec![c0_7, c2_7],
            };
            let (sent_rp7, r7) = batch_masker.mask_and_absorb_round(7, &plain_rp7, transcript);
            batch_rounds.push(sent_rp7);
            r_g.push(r7);

            let (c0_8, c2_8) = mosaic_p1b_round8_c0_c2(
                layout,
                &committed.packed,
                &lut_g_lo,
                r7,
                &unique_hi_pts,
                &hi_groups,
                &claim_cids,
                &claim_lo_scales,
            );
            let plain_rp8 = RoundPoly {
                coeffs: vec![c0_8, c2_8],
            };
            let (sent_rp8, r8) = batch_masker.mask_and_absorb_round(8, &plain_rp8, transcript);
            batch_rounds.push(sent_rp8);
            r_g.push(r8);

            let (mut g_quarter, mut w_quarter) = mosaic_p1b_build_quarter(
                layout,
                &committed.packed,
                &lut_g_lo,
                r7,
                r8,
                &unique_hi_pts,
                &hi_groups,
                &claim_cids,
                &claim_lo_scales,
            );
            prove_product2_with_masker(
                &mut g_quarter,
                &mut w_quarter,
                9,
                total_log_bits,
                &mut batch_masker,
                &mut batch_rounds,
                &mut r_g,
                transcript,
            );
            (g_quarter[0], w_quarter[0], g_quarter, w_quarter)
        };

    let batch_final_zv = zk.finish_sumcheck(batch_masker, &r_g, v_g * w_at_rg);
    zk.assert_eq(&batch_final_zv.lin, &ZkLinear::public(v_g * w_at_rg));
    transcript.absorb_gf128(b"mosaic-vg", v_g);
    let tm_p1b = tm_all.elapsed().as_secs_f64() * 1e3;

    // Phase 2: Ring Switching (quarter-size `F_2`-linear composite `ByteBitLut`)
    let r_g_hi = &r_g[7..];
    let mut rs_rounds = Vec::with_capacity(packed_log_len);
    let mut r_star = Vec::with_capacity(packed_log_len);
    let (rs_partials, v_star, a_star, rs_masker) = {
        let f_vec = eq_table(&r_g_hi[..2]);
        let f: [Gf128; 4] = [f_vec[0], f_vec[1], f_vec[2], f_vec[3]];

        #[cfg(feature = "cuda")]
        let gpu_rs_opt = committed
            .ligerito
            .gpu_commit
            .as_deref()
            .filter(|g| g.has_resident_poly() && packed_len >= 65_536);

        let mut eq_q_opt: Option<Vec<Gf128>> = None;
        let rs_partials = {
            #[cfg(feature = "cuda")]
            let gp = gpu_rs_opt.and_then(|gpu| {
                crate::gpu::mosaic_p1a_bit_sums_resident_cuda(gpu, r_g_hi, &[0])
                    .map(|mut v| v.pop().unwrap().to_vec())
            });
            #[cfg(not(feature = "cuda"))]
            let gp: Option<Vec<Gf128>> = None;
            if let Some(p) = gp {
                p
            } else {
                w_work_buf.clear();
                if w_work_buf.capacity() < quarter_words {
                    w_work_buf.reserve_exact(quarter_words);
                }
                let mut eq_q = std::mem::take(&mut w_work_buf);
                eq_table_into(&mut eq_q, &r_g_hi[2..]);
                let p = accumulate_128_bit_sums_quad(&committed.packed, &eq_q, f).to_vec();
                eq_q_opt = Some(eq_q);
                p
            }
        };
        transcript.absorb_gf128_slice(b"rs-partials", &rs_partials);
        let r_pp = transcript.challenge_vec(7);

        let eq_r_pp = eq_table(&r_pp);
        let lut_l = ByteBitLut::from_weights(&eq_r_pp);

        let mut t_vec = [Gf128::ZERO; 128];
        for (u, &su) in rs_partials.iter().enumerate() {
            let bit_u = 1u128 << u;
            let mut raw = su.0;
            while raw != 0 {
                let j = raw.trailing_zeros() as usize;
                t_vec[j].0 |= bit_u;
                raw &= raw - 1;
            }
        }
        let rs_target = Gf128::dot(&t_vec, &eq_r_pp);

        let mut rs_masker = zk.begin_sumcheck(
            packed_log_len,
            2,
            rs_target,
            &ZkLinear::public(rs_target),
            transcript,
        );

        #[cfg(feature = "cuda")]
        let gpu_rs_sc = gpu_rs_opt.and_then(|gpu| {
            let w_4x128 = [
                rs_lane_basis_weights(&lut_l, f[0]),
                rs_lane_basis_weights(&lut_l, f[2]),
                rs_lane_basis_weights(&lut_l, f[0] + f[1]),
                rs_lane_basis_weights(&lut_l, f[2] + f[3]),
            ];
            let init_state = (
                transcript.clone(),
                rs_masker.clone(),
                Vec::with_capacity(packed_log_len),
                Vec::with_capacity(packed_log_len),
            );
            crate::gpu::mosaic_rs_resident_cuda(
                gpu,
                r_g_hi,
                &w_4x128,
                init_state,
                |(t_loc, m_loc, rv, cv), rel_idx, c0, c2| {
                    let plain_rp = RoundPoly {
                        coeffs: vec![c0, c2],
                    };
                    let (sent_rp, r) = m_loc.mask_and_absorb_round(rel_idx, &plain_rp, t_loc);
                    rv.push(sent_rp);
                    cv.push(r);
                    r
                },
            )
        });
        #[cfg(not(feature = "cuda"))]
        let gpu_rs_sc: Option<(
            (Transcript, ZkRoundMasker, Vec<RoundPoly>, Vec<Gf128>),
            Vec<Gf128>,
            Vec<Gf128>,
            usize,
        )> = None;

        if let Some(((t_after, m_after, rv, cv), mut p_rem, mut a_rem, done)) = gpu_rs_sc {
            *transcript = t_after;
            rs_masker = m_after;
            rs_rounds = rv;
            r_star = cv;
            drop(p_work_buf);
            drop(w_work_buf);
            drop(eq_q_opt);
            if done < packed_log_len {
                prove_product2_with_masker(
                    &mut p_rem,
                    &mut a_rem,
                    done,
                    packed_log_len,
                    &mut rs_masker,
                    &mut rs_rounds,
                    &mut r_star,
                    transcript,
                );
            }
            (rs_partials, p_rem[0], a_rem[0], rs_masker)
        } else {
            let mut eq_q = eq_q_opt.unwrap_or_else(|| {
                w_work_buf.clear();
                if w_work_buf.capacity() < quarter_words {
                    w_work_buf.reserve_exact(quarter_words);
                }
                let mut eq_q = w_work_buf;
                eq_table_into(&mut eq_q, &r_g_hi[2..]);
                eq_q
            });
            let (rs_c0_0, rs_c2_0) = mosaic_rs_round0_quad(&committed.packed, &eq_q, f, &lut_l);
            let plain_rs0 = RoundPoly {
                coeffs: vec![rs_c0_0, rs_c2_0],
            };
            let (sent_rs0, rs_r0) = rs_masker.mask_and_absorb_round(0, &plain_rs0, transcript);
            rs_rounds.push(sent_rs0);
            r_star.push(rs_r0);

            let (rs_c0_1, rs_c2_1) =
                mosaic_rs_round1_quad(&committed.packed, &eq_q, f, &lut_l, rs_r0);
            let plain_rs1 = RoundPoly {
                coeffs: vec![rs_c0_1, rs_c2_1],
            };
            let (sent_rs1, rs_r1) = rs_masker.mask_and_absorb_round(1, &plain_rs1, transcript);
            rs_rounds.push(sent_rs1);
            r_star.push(rs_r1);

            p_work_buf.clear();
            if p_work_buf.capacity() < quarter_words {
                p_work_buf.reserve_exact(quarter_words);
            }
            unsafe {
                p_work_buf.set_len(quarter_words);
            }
            mosaic_rs_fold_quad(
                &committed.packed,
                &mut eq_q,
                &mut p_work_buf,
                f,
                &lut_l,
                rs_r0,
                rs_r1,
            );
            prove_product2_with_masker(
                &mut p_work_buf,
                &mut eq_q,
                2,
                packed_log_len,
                &mut rs_masker,
                &mut rs_rounds,
                &mut r_star,
                transcript,
            );
            let v_star = p_work_buf[0];
            let a_star = eq_q[0];
            drop(p_work_buf);
            drop(eq_q);
            (rs_partials, v_star, a_star, rs_masker)
        }
    };

    let rs_final_zv = zk.finish_sumcheck(rs_masker, &r_star, v_star * a_star);
    zk.assert_eq(&rs_final_zv.lin, &ZkLinear::public(v_star * a_star));
    transcript.absorb_gf128(b"rs-vstar", v_star);
    let tm_rs = tm_all.elapsed().as_secs_f64() * 1e3;

    let ligerito_proof = open_multilinear_zk_with_ctx(
        committed.ligerito,
        &committed.packed,
        &r_star,
        v_star,
        Some(zk),
        rng,
        transcript,
    )?;
    if prof {
        let tm_end = tm_all.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "    [mosaic_open_zk {} claims log={}] p1a={tm_p1a:.1}ms p1b={:.1}ms rs={:.1}ms ligerito={:.1}ms total={tm_end:.1}ms",
            claims.len(),
            packed_log_len,
            tm_p1b - tm_p1a,
            tm_rs - tm_p1b,
            tm_end - tm_rs,
        );
    }

    Ok(MosaicZkSharedProof {
        batch_sumcheck: SumcheckProof {
            rounds: batch_rounds,
        },
        v_g,
        rs_partials,
        rs_sumcheck: SumcheckProof { rounds: rs_rounds },
        v_star,
        ligerito_proof,
    })
}

/// Verify a Zero-Knowledge MosaicPCS opening against `cm_G`, binding all linear
/// sumcheck mask equations into the caller's `ZkVerifierCtx`.
pub fn verify_mosaic_zk_with_ctx(
    layout: &MosaicLayout,
    commitment: &LigeritoCommitment,
    claims: &[ZkVerifyBitClaim],
    proof: &MosaicZkSharedProof,
    zk: &mut ZkVerifierCtx<'_>,
    transcript: &mut Transcript,
) -> Result<(), MosaicError> {
    if claims.is_empty() {
        return Err(MosaicError::Verify("empty claim list"));
    }
    layout.validate()?;
    if layout.packed_log_len < LIGERITO_ZK_MIN_LOG_SIZE {
        return Err(MosaicError::Verify("invalid ZK-Mosaic layout dimensions"));
    }
    if commitment.log_size != layout.packed_log_len {
        return Err(MosaicError::Verify("commitment log_size mismatch"));
    }
    let cfg = LigeritoConfig::for_log_size_zk(layout.packed_log_len);
    let blind_words = LIGERITO_ZK_BLIND_ROWS * (1usize << cfg.initial_k);
    for spec in &layout.components {
        if spec.word_offset + spec.word_len() > (1usize << layout.packed_log_len) - blind_words {
            return Err(MosaicError::Verify(
                "ZK-Mosaic component overlaps blinding region",
            ));
        }
    }
    for claim in claims {
        let spec = layout
            .components
            .get(claim.comp_id)
            .ok_or(MosaicError::InvalidComponent(claim.comp_id))?;
        if claim.point.len() != spec.log_bits {
            return Err(MosaicError::ClaimPointMismatch {
                actual: claim.point.len(),
                expected: spec.log_bits,
            });
        }
    }

    transcript.absorb_u64(b"mosaic-num-claims", claims.len() as u64);
    for claim in claims {
        transcript.absorb_u64(b"mosaic-cid", claim.comp_id as u64);
        transcript.absorb_gf128_slice(b"mosaic-pt", &claim.point);
    }
    let alphas = transcript.challenge_vec(claims.len());
    let mut batch_target_lin = ZkLinear::zero();
    for (c, &alpha) in claims.iter().zip(&alphas) {
        batch_target_lin.add_scaled_in_place(&c.value_lin, alpha);
    }
    batch_target_lin.simplify();

    let (r_g, batch_final_lin) = zk
        .verify_sumcheck(
            &proof.batch_sumcheck,
            &batch_target_lin,
            layout.total_log_bits,
            2,
            transcript,
        )
        .map_err(MosaicError::Verify)?;

    let mut w_at_rg = Gf128::ZERO;
    for (claim, &alpha) in claims.iter().zip(&alphas) {
        let spec = &layout.components[claim.comp_id];
        let local_eq = eq_eval(&claim.point, &r_g[..spec.log_bits]);
        let suffix_eq = eq_eval_bool(&r_g[spec.log_bits..], spec.suffix);
        w_at_rg += alpha * local_eq * suffix_eq;
    }
    zk.assert_eq(&batch_final_lin, &ZkLinear::public(proof.v_g * w_at_rg));
    transcript.absorb_gf128(b"mosaic-vg", proof.v_g);

    if proof.rs_partials.len() != 128 {
        return Err(MosaicError::Verify("rs_partials length != 128"));
    }
    let eq_r_g_lo = eq_table(&r_g[..7]);
    let recomposed_vg = Gf128::dot(&proof.rs_partials, &eq_r_g_lo);
    if recomposed_vg != proof.v_g {
        return Err(MosaicError::Verify("ZK ring switch partial sum != v_g"));
    }
    transcript.absorb_gf128_slice(b"rs-partials", &proof.rs_partials);
    let r_pp = transcript.challenge_vec(7);

    let mut t_vec = [Gf128::ZERO; 128];
    for (u, &su) in proof.rs_partials.iter().enumerate() {
        let bit_u = 1u128 << u;
        let mut raw = su.0;
        while raw != 0 {
            let j = raw.trailing_zeros() as usize;
            t_vec[j].0 |= bit_u;
            raw &= raw - 1;
        }
    }
    let eq_r_pp = eq_table(&r_pp);
    let rs_target = Gf128::dot(&t_vec, &eq_r_pp);

    let (r_star, rs_final_lin) = zk
        .verify_sumcheck(
            &proof.rs_sumcheck,
            &ZkLinear::public(rs_target),
            layout.packed_log_len,
            2,
            transcript,
        )
        .map_err(MosaicError::Verify)?;

    let a_at_rstar = eval_ring_switch_eq_indicator(&r_pp, &r_g[7..], &r_star);
    zk.assert_eq(&rs_final_lin, &ZkLinear::public(proof.v_star * a_at_rstar));
    transcript.absorb_gf128(b"rs-vstar", proof.v_star);

    verify_multilinear_zk_with_ctx(
        commitment,
        &r_star,
        proof.v_star,
        &proof.ligerito_proof,
        Some(zk),
        transcript,
    )?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mosaic_pcs_heterogeneous_components_and_tamper() {
        // 4 components of wildly different power-of-two sizes (matching Magnetar's layout!)
        let log_bits = [14usize, 11, 10, 8];
        let layout = MosaicLayout::from_log_bits(&log_bits).unwrap();
        let mut packed = vec![Gf128::ZERO; layout.packed_len()];

        // Fill each component's subcube with deterministic pseudo-random bits
        for (cid, spec) in layout.components.iter().enumerate() {
            for w in 0..spec.word_len() {
                let v = ((cid as u128 + 1) << 100)
                    ^ ((w as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                    ^ ((w as u128).wrapping_mul(0xbf58_476d_1ce4_e5b9) << 64);
                packed[spec.word_offset + w] = Gf128(v);
            }
        }

        let committed = commit_mosaic(layout.clone(), packed.clone()).unwrap();
        let cm = committed.commitment();

        // Build 6 claims across all 4 components (including multiple claims on the same component!)
        let mut claims = Vec::new();
        for (cid, &lb) in log_bits.iter().enumerate() {
            let spec = &layout.components[cid];
            let words = &packed[spec.word_offset..spec.word_offset + spec.word_len()];
            for rep in 0..2 {
                let pt: Vec<Gf128> = (0..lb)
                    .map(|i| {
                        Gf128(
                            ((cid as u128 + 1) << 40)
                                ^ ((rep as u128 + 1) << 20)
                                ^ (i as u128 * 0x10101 + 7),
                        )
                    })
                    .collect();
                let val = eval_bit_component(words, &pt);
                claims.push(BitClaim {
                    comp_id: cid,
                    point: pt,
                    value: val,
                });
            }
        }

        let mut pt = Transcript::new(b"test-mosaic");
        let proof = open_mosaic(committed, &claims, &mut pt).unwrap();

        let mut vt = Transcript::new(b"test-mosaic");
        verify_mosaic(&layout, &cm, &claims, &proof, &mut vt).unwrap();

        // Tamper a claim value -> must reject
        let mut bad_claims = claims.clone();
        bad_claims[3].value += Gf128::ONE;
        let mut vt_bad = Transcript::new(b"test-mosaic");
        assert!(verify_mosaic(&layout, &cm, &bad_claims, &proof, &mut vt_bad).is_err());

        // Tamper rs_partials -> must reject
        let mut bad_proof = proof.clone();
        bad_proof.rs_partials[5] += Gf128::ONE;
        let mut vt_bad2 = Transcript::new(b"test-mosaic");
        assert!(verify_mosaic(&layout, &cm, &claims, &bad_proof, &mut vt_bad2).is_err());

        // Tamper v_star -> must reject
        let mut bad_proof3 = proof;
        bad_proof3.v_star += Gf128::ONE;
        let mut vt_bad3 = Transcript::new(b"test-mosaic");
        assert!(verify_mosaic(&layout, &cm, &claims, &bad_proof3, &mut vt_bad3).is_err());
    }

    #[test]
    fn zk_mosaic_pcs_heterogeneous_tamper_and_blinding() {
        let log_bits = [14usize, 11, 10, 8];
        let layout = MosaicLayout::from_log_bits_zk(&log_bits).unwrap();

        let make_instance = |seed: u8, wit_salt: u128| {
            let mut rng = ZkRng::from_seed([seed; 32]);
            let mut packed = vec![Gf128::ZERO; layout.packed_len()];
            for (cid, spec) in layout.components.iter().enumerate() {
                for w in 0..spec.word_len() {
                    let v = wit_salt
                        ^ ((cid as u128 + 1) << 100)
                        ^ ((w as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                        ^ ((w as u128).wrapping_mul(0xbf58_476d_1ce4_e5b9) << 64);
                    packed[spec.word_offset + w] = Gf128(v);
                }
            }
            let committed = commit_mosaic_zk(layout.clone(), packed.clone(), &mut rng).unwrap();
            let cm = committed.commitment();

            let mut claims = Vec::new();
            for (cid, &lb) in log_bits.iter().enumerate() {
                let spec = &layout.components[cid];
                let words = &packed[spec.word_offset..spec.word_offset + spec.word_len()];
                for rep in 0..2 {
                    let pt: Vec<Gf128> = (0..lb)
                        .map(|i| {
                            Gf128(
                                ((cid as u128 + 1) << 40)
                                    ^ ((rep as u128 + 1) << 20)
                                    ^ (i as u128 * 0x10101 + 7),
                            )
                        })
                        .collect();
                    let val = eval_bit_component(words, &pt);
                    claims.push(BitClaim {
                        comp_id: cid,
                        point: pt,
                        value: val,
                    });
                }
            }
            let mut pt = Transcript::new(b"test-zk-mosaic");
            let proof = open_mosaic_zk(committed, &claims, &mut rng, &mut pt).unwrap();
            (cm, claims, proof)
        };

        let (cm, claims, proof) = make_instance(0x77, 0);
        let mut vt = Transcript::new(b"test-zk-mosaic");
        verify_mosaic_zk(&layout, &cm, &claims, &proof, &mut vt).unwrap();

        // Tamper claim value -> reject
        let mut bad_claims = claims.clone();
        bad_claims[2].value += Gf128::ONE;
        let mut vt_b1 = Transcript::new(b"test-zk-mosaic");
        assert!(verify_mosaic_zk(&layout, &cm, &bad_claims, &proof, &mut vt_b1).is_err());

        // Tamper rs_partials -> reject
        let mut bad_p = proof.clone();
        bad_p.rs_partials[3] += Gf128::ONE;
        let mut vt_b2 = Transcript::new(b"test-zk-mosaic");
        assert!(verify_mosaic_zk(&layout, &cm, &claims, &bad_p, &mut vt_b2).is_err());

        // Tamper batch_sumcheck.mask_sum -> reject
        let mut bad_p3 = proof.clone();
        bad_p3.batch_sumcheck.mask_sum += Gf128::ONE;
        let mut vt_b3 = Transcript::new(b"test-zk-mosaic");
        assert!(verify_mosaic_zk(&layout, &cm, &claims, &bad_p3, &mut vt_b3).is_err());

        // Fresh randomness / distinct witness yields completely independent blinded proof elements
        let (_cm2, _claims2, proof2) = make_instance(0x88, 0);
        assert_ne!(proof.v_g, proof2.v_g);
        assert_ne!(proof.v_star, proof2.v_star);
        assert_ne!(proof.rs_partials, proof2.rs_partials);
        assert_ne!(
            proof.batch_sumcheck.masked_rounds,
            proof2.batch_sumcheck.masked_rounds
        );
    }

    #[test]
    fn zk_mosaic_shared_ctx_secret_claims_and_tamper() {
        let log_bits = [14usize, 11, 10, 8];
        let layout = MosaicLayout::from_log_bits_zk(&log_bits).unwrap();
        let mut rng = ZkRng::from_seed([0x99u8; 32]);

        let mut packed = vec![Gf128::ZERO; layout.packed_len()];
        for (cid, spec) in layout.components.iter().enumerate() {
            for w in 0..spec.word_len() {
                let v =
                    ((cid as u128 + 1) << 96) ^ ((w as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                packed[spec.word_offset + w] = Gf128(v);
            }
        }
        let committed = commit_mosaic_zk(layout.clone(), packed.clone(), &mut rng).unwrap();
        let cm = committed.commitment();

        let num_rand_slots = 512usize;
        let num_prods = 2usize;
        let mut zk_p = ZkProverCtx::new(num_rand_slots, num_prods, &mut rng);
        let cm_aux = zk_p.commitment();
        let aux_log_m = zk_p.log_m();

        let mut pt = Transcript::new(b"test-mosaic-shared-ctx");
        let mut p_claims = Vec::new();
        let mut meta = Vec::new();
        for (cid, &lb) in log_bits.iter().enumerate() {
            let spec = &layout.components[cid];
            let words = &packed[spec.word_offset..spec.word_offset + spec.word_len()];
            let point: Vec<Gf128> = (0..lb)
                .map(|i| Gf128(((cid as u128 + 1) << 30) ^ (i as u128 * 0x101 + 3)))
                .collect();
            let raw_val = eval_bit_component(words, &point);
            let (blind_val, zv) = zk_p.blind_wire(raw_val, b"secret-claim", &mut pt);
            meta.push((cid, point.clone(), blind_val));
            p_claims.push(ZkBitClaim {
                comp_id: cid,
                point,
                value: zv,
            });
        }
        let mosaic_proof =
            open_mosaic_zk_with_ctx(committed, &p_claims, &mut zk_p, &mut rng, &mut pt).unwrap();
        let (sc_inits, prods, aux_proof) = zk_p.finish(&mut rng, &mut pt);

        let verify_once = |flip_claim: bool, flip_vg: bool, flip_init: bool| {
            let mut vt = Transcript::new(b"test-mosaic-shared-ctx");
            let mut inits = sc_inits.clone();
            if flip_init {
                inits[0] += Gf128::ONE;
            }
            let mut zk_v =
                ZkVerifierCtx::new(cm_aux, aux_log_m, num_rand_slots, num_prods, &inits, &prods)
                    .unwrap();
            let mut v_claims = Vec::new();
            for (i, (cid, pt_v, bv)) in meta.iter().enumerate() {
                let b_use = if flip_claim && i == 1 {
                    *bv + Gf128::ONE
                } else {
                    *bv
                };
                let lin = zk_v.unblind_wire(b_use, b"secret-claim", &mut vt).unwrap();
                v_claims.push(ZkVerifyBitClaim {
                    comp_id: *cid,
                    point: pt_v.clone(),
                    value_lin: lin,
                });
            }
            let mut mp = mosaic_proof.clone();
            if flip_vg {
                mp.v_g += Gf128::ONE;
            }
            verify_mosaic_zk_with_ctx(&layout, &cm, &v_claims, &mp, &mut zk_v, &mut vt)?;
            zk_v.finish(&aux_proof, &mut vt)
                .map_err(MosaicError::Verify)
        };

        verify_once(false, false, false).unwrap();
        assert!(verify_once(true, false, false).is_err());
        assert!(verify_once(false, true, false).is_err());
        assert!(verify_once(false, false, true).is_err());
    }

    #[test]
    fn layout_bounds_return_errors_instead_of_panicking() {
        assert!(matches!(
            MosaicLayout::from_log_bits(&[6]),
            Err(MosaicError::TooSmallComponent(0, 6))
        ));
        assert!(matches!(
            MosaicLayout::from_log_bits(&[LIGERITO_MAX_LOG_SIZE + 8]),
            Err(MosaicError::LayoutTooLarge { .. })
        ));
        assert!(matches!(
            MosaicLayout::from_log_bits_zk(&[LIGERITO_MAX_LOG_SIZE + 7]),
            Err(MosaicError::LayoutTooLarge { .. })
        ));
    }

    #[test]
    fn quarter_fusion_helpers_match_materialized_bit_for_bit() {
        // Include components of word_len 1 (lb=7), 2 (lb=8), 4 (lb=9), 16 (lb=11), 64 (lb=13)
        // to exercise every single branch in `mosaic_p1b_*` and `mosaic_rs_*`!
        let log_bits = [13usize, 11, 9, 8, 7, 7, 8];
        let layout = MosaicLayout::from_log_bits(&log_bits).unwrap();
        let packed_len = layout.packed_len();
        let mut packed = vec![Gf128::ZERO; packed_len];
        for (cid, spec) in layout.components.iter().enumerate() {
            for w in 0..spec.word_len() {
                let v = ((cid as u128 + 3) << 96)
                    ^ ((w as u128 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                packed[spec.word_offset + w] = Gf128(v);
            }
        }
        let mut claims = Vec::new();
        for (cid, &lb) in log_bits.iter().enumerate() {
            let point: Vec<Gf128> = (0..lb)
                .map(|i| Gf128(((cid as u128 + 1) << 24) ^ (i as u128 * 0x1337 + 5)))
                .collect();
            let spec = &layout.components[cid];
            let val = eval_bit_component(
                &packed[spec.word_offset..spec.word_offset + spec.word_len()],
                &point,
            );
            claims.push(BitClaim {
                comp_id: cid,
                point,
                value: val,
            });
        }
        let claim_cids: Vec<usize> = claims.iter().map(|c| c.comp_id).collect();
        let claim_lo_scales: Vec<Gf128> = (0..claims.len())
            .map(|i| Gf128((i as u128 + 1) * 0xdead_beef_cafe_0001))
            .collect();
        let mut unique_hi_pts: Vec<&[Gf128]> = Vec::new();
        let mut hi_groups: Vec<Vec<usize>> = Vec::new();
        for (ci, c) in claims.iter().enumerate() {
            let hi_pt = &c.point[7..];
            if let Some(pos) = unique_hi_pts.iter().position(|&p| p == hi_pt) {
                hi_groups[pos].push(ci);
            } else {
                unique_hi_pts.push(hi_pt);
                hi_groups.push(vec![ci]);
            }
        }
        let cached_eq_hi: Vec<Option<Vec<Gf128>>> =
            unique_hi_pts.iter().map(|p| Some(eq_table(p))).collect();

        let r_g_lo: Vec<Gf128> = (0..7).map(|i| Gf128(0x1111 * (i as u128 + 1))).collect();
        let eq_r_g_lo = eq_table(&r_g_lo);
        let lut_g_lo = ByteBitLut::from_weights(&eq_r_g_lo);

        // Build materialized reference `w_full` and `g_full`.
        let mut w_full = vec![Gf128::ZERO; packed_len];
        for (g_idx, (_, group_claims)) in unique_hi_pts.iter().zip(hi_groups.iter()).enumerate() {
            let eq_hi = cached_eq_hi[g_idx].as_ref().unwrap();
            for (cid, sc) in group_comp_scales(group_claims, &claim_cids, &claim_lo_scales) {
                let spec = &layout.components[cid];
                Gf128::axpy_slice(
                    &mut w_full[spec.word_offset..spec.word_offset + spec.word_len()],
                    eq_hi,
                    sc,
                );
            }
        }
        let mut g_full: Vec<Gf128> = packed.iter().map(|&p| lut_g_lo.eval_u128(p.0)).collect();

        // Check Round 7
        let ref_r7 = Gf128::product2_sum(&g_full, &w_full);
        let fused_r7 = mosaic_p1b_round7_c0_c2(
            &layout,
            &packed,
            &lut_g_lo,
            &unique_hi_pts,
            &hi_groups,
            &cached_eq_hi,
            &claim_cids,
            &claim_lo_scales,
        );
        assert_eq!(fused_r7, ref_r7, "Round 7 quarter fusion mismatch");

        let r7 = Gf128(0x1234_5678_9abc_def0);
        fold_lsb_in_place(&mut g_full, r7);
        fold_lsb_in_place(&mut w_full, r7);

        // Check Round 8
        let ref_r8 = Gf128::product2_sum(&g_full, &w_full);
        let fused_r8 = mosaic_p1b_round8_c0_c2(
            &layout,
            &packed,
            &lut_g_lo,
            r7,
            &unique_hi_pts,
            &hi_groups,
            &claim_cids,
            &claim_lo_scales,
        );
        assert_eq!(fused_r8, ref_r8, "Round 8 quarter fusion mismatch");

        let r8 = Gf128(0xfedc_ba98_7654_3210);
        fold_lsb_in_place(&mut g_full, r8);
        fold_lsb_in_place(&mut w_full, r8);
        let (gq, wq) = mosaic_p1b_build_quarter(
            &layout,
            &packed,
            &lut_g_lo,
            r7,
            r8,
            &unique_hi_pts,
            &hi_groups,
            &claim_cids,
            &claim_lo_scales,
        );
        assert_eq!(gq, g_full, "g_quarter mismatch");
        assert_eq!(wq, w_full, "w_quarter mismatch");

        // Check Phase 2 Ring-Switching quad helpers!
        let r_g_hi: Vec<Gf128> = (0..layout.packed_log_len)
            .map(|i| Gf128(0x2222 * (i as u128 + 1) + 7))
            .collect();
        let mut a_full = eq_table(&r_g_hi);
        let ref_partials = accumulate_128_bit_sums(&packed, &a_full, true);

        let mut eq_q = eq_table(&r_g_hi[2..]);
        let fv = eq_table(&r_g_hi[..2]);
        let f = [fv[0], fv[1], fv[2], fv[3]];
        let quad_partials = accumulate_128_bit_sums_quad(&packed, &eq_q, f);
        assert_eq!(quad_partials, ref_partials, "rs_partials quad mismatch");

        let r_pp: Vec<Gf128> = (0..7).map(|i| Gf128(0x3333 * (i as u128 + 1))).collect();
        let eq_r_pp = eq_table(&r_pp);
        let lut_l = ByteBitLut::from_weights(&eq_r_pp);
        for v in &mut a_full {
            *v = lut_l.eval_u128(v.0);
        }
        let mut p_ref = packed.clone();
        assert_eq!(
            mosaic_rs_round0_quad(&packed, &eq_q, f, &lut_l),
            Gf128::product2_sum(&p_ref, &a_full),
            "RS Round 0 quad mismatch"
        );
        let rs_r0 = Gf128(0xaaaa_bbbb_cccc_dddd);
        fold_lsb_in_place(&mut p_ref, rs_r0);
        fold_lsb_in_place(&mut a_full, rs_r0);
        assert_eq!(
            mosaic_rs_round1_quad(&packed, &eq_q, f, &lut_l, rs_r0),
            Gf128::product2_sum(&p_ref, &a_full),
            "RS Round 1 quad mismatch"
        );
        let rs_r1 = Gf128(0x5555_6666_7777_8888);
        fold_lsb_in_place(&mut p_ref, rs_r1);
        fold_lsb_in_place(&mut a_full, rs_r1);
        let mut p_q = vec![Gf128::ZERO; packed_len / 4];
        mosaic_rs_fold_quad(&packed, &mut eq_q, &mut p_q, f, &lut_l, rs_r0, rs_r1);
        assert_eq!(eq_q, a_full, "RS folded a_quarter mismatch");
        assert_eq!(p_q, p_ref, "RS folded p_quarter mismatch");
    }
}
