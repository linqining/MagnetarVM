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
    eq_eval, eq_eval_bool, eq_table, eq_table_into, fold_lsb_from_slice, fold_lsb_in_place,
    ByteBitLut, Gf128,
};
use crate::ligerito::{
    commit, open_multilinear, verify_multilinear, LigeritoCommitment, LigeritoError, LigeritoProof,
    LigeritoProverState,
};
use crate::sumcheck::{prove_product2_rounds, verify_sumcheck, RoundPoly, SumcheckProof};
use crate::transcript::Transcript;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MosaicError {
    #[error("component {0} log_bits {1} must be >= 7 (128-bit aligned)")]
    TooSmallComponent(usize, usize),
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
        for &(id, lb) in &order {
            if lb < 7 {
                return Err(MosaicError::TooSmallComponent(id, lb));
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
            specs[id] = MosaicComponentSpec {
                id,
                log_bits: lb,
                word_offset: aligned,
                suffix: aligned >> (lb - 7),
            };
            cursor_words = aligned + wlen;
        }

        // Ligerito requires `packed_log_len >= 6` (at least 64 `Gf128` words).
        let packed_words = cursor_words.max(64).next_power_of_two();
        let packed_log_len = packed_words.trailing_zeros() as usize;
        let total_log_bits = packed_log_len + 7;

        Ok(Self {
            components: specs,
            total_log_bits,
            packed_log_len,
        })
    }

    #[inline]
    pub fn packed_len(&self) -> usize {
        1usize << self.packed_log_len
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
    let eq_hi = eq_table(&point[7..]);
    if words.len() >= 4096 {
        words
            .par_chunks(2048)
            .zip(eq_hi.par_chunks(2048))
            .map(|(w_chunk, e_chunk)| {
                let mut acc = Gf128::ZERO;
                for (&w, &e) in w_chunk.iter().zip(e_chunk.iter()) {
                    acc += lut.eval_u128(w.0) * e;
                }
                acc
            })
            .reduce(|| Gf128::ZERO, |a, b| a + b)
    } else {
        let mut acc = Gf128::ZERO;
        for (&w, &e) in words.iter().zip(eq_hi.iter()) {
            acc += lut.eval_u128(w.0) * e;
        }
        acc
    }
}

/// Accumulate `S[u] = sum_v bit(words[v], u) * weights[v]` for all `u in 0..128`
/// using 32-nibble L1-resident bucket accumulation (only 8 KiB, ZERO field multiplications!).
fn accumulate_128_bit_sums(words: &[Gf128], weights: &[Gf128], parallel: bool) -> [Gf128; 128] {
    debug_assert_eq!(words.len(), weights.len());
    let accum_into = |buckets: &mut [[Gf128; 16]], w_slice: &[Gf128], e_slice: &[Gf128]| {
        for (&w, &e) in w_slice.iter().zip(e_slice.iter()) {
            let raw = w.0;
            if raw == 0 {
                continue;
            }
            let lo = raw as u64;
            if lo != 0 {
                for n in 0..16 {
                    let nib = ((lo >> (n * 4)) & 0xf) as usize;
                    if nib != 0 {
                        buckets[n][nib] += e;
                    }
                }
            }
            let hi = (raw >> 64) as u64;
            if hi != 0 {
                for n in 0..16 {
                    let nib = ((hi >> (n * 4)) & 0xf) as usize;
                    if nib != 0 {
                        buckets[16 + n][nib] += e;
                    }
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
                || vec![[Gf128::ZERO; 16]; 32],
                |mut buckets, (ws, es)| {
                    accum_into(&mut buckets, ws, es);
                    buckets
                },
            )
            .reduce(
                || vec![[Gf128::ZERO; 16]; 32],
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
        let mut buckets = vec![[Gf128::ZERO; 16]; 32];
        accum_into(&mut buckets, words, weights);
        buckets
    };

    // Extract the 128 individual bit sums from the 32 x 16 nibble buckets.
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
fn eval_ring_switch_eq_indicator(
    r_pp: &[Gf128],
    r_g_hi: &[Gf128],
    r_star: &[Gf128],
) -> Gf128 {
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

/// Open all component claims simultaneously with ONE batching sum-check, ONE
/// ring-switching reduction, and ONE Ligerito opening proof!
pub fn open_mosaic(
    committed: MosaicCommitted,
    claims: &[BitClaim],
    transcript: &mut Transcript,
) -> Result<MosaicProof, MosaicError> {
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

    // Cache `eq_hi` tables in parallel within a 256 MiB memory budget (dropped BEFORE `g_full`
    // is allocated, so zero peak RAM increase while caching ALL unique `hi_pt`s up to 2^22!).
    let mut cached_eq_hi: Vec<Option<Vec<Gf128>>> = vec![None; unique_hi_pts.len()];
    {
        let mut order: Vec<usize> = (0..unique_hi_pts.len()).collect();
        order.sort_by_key(|&idx| unique_hi_pts[idx].len());
        let mut budget_elems: usize = 1usize << 24; // 256 MiB max total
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

    let mut s_vecs: Vec<Vec<Gf128>> = vec![Vec::new(); claims.len()];
    for (g_idx, (hi_pt, group_claims)) in unique_hi_pts.iter().zip(hi_groups.iter()).enumerate() {
        let owned_eq;
        let eq_hi: &[Gf128] = match &cached_eq_hi[g_idx] {
            Some(tbl) => tbl.as_slice(),
            None => {
                owned_eq = eq_table(hi_pt);
                &owned_eq
            }
        };
        // Deduplicate `comp_id` within this `hi_pt` group!
        let mut unique_comps: Vec<usize> = Vec::new();
        for &ci in group_claims {
            let cid = claims[ci].comp_id;
            if !unique_comps.contains(&cid) {
                unique_comps.push(cid);
            }
        }
        let use_inner_par = unique_comps.len() <= 2
            || unique_comps
                .iter()
                .any(|&cid| layout.components[cid].word_len() >= 131_072);
        let comp_sums: Vec<(usize, [Gf128; 128])> = if use_inner_par {
            unique_comps
                .iter()
                .map(|&cid| {
                    let spec = &layout.components[cid];
                    let slice = &committed.packed[spec.word_offset..spec.word_offset + spec.word_len()];
                    (cid, accumulate_128_bit_sums(slice, eq_hi, true))
                })
                .collect()
        } else {
            unique_comps
                .par_iter()
                .map(|&cid| {
                    let spec = &layout.components[cid];
                    let slice = &committed.packed[spec.word_offset..spec.word_offset + spec.word_len()];
                    (cid, accumulate_128_bit_sums(slice, eq_hi, false))
                })
                .collect()
        };
        for &ci in group_claims {
            let cid = claims[ci].comp_id;
            let (_, sums) = comp_sums.iter().find(|&&(c, _)| c == cid).unwrap();
            s_vecs[ci] = sums.to_vec();
        }
    }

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
    // Stream unique `hi_pt` groups into `w_full` (reusing cached `eq_hi` for small traces!).
    let mut w_full = vec![Gf128::ZERO; packed_len];
    for (g_idx, (hi_pt, group_claims)) in unique_hi_pts.iter().zip(hi_groups.iter()).enumerate() {
        let owned_eq;
        let eq_hi: &[Gf128] = match &cached_eq_hi[g_idx] {
            Some(tbl) => tbl.as_slice(),
            None => {
                owned_eq = eq_table(hi_pt);
                &owned_eq
            }
        };
        // Combine scales for claims hitting the SAME `comp_id` with this `hi_pt`!
        let mut comp_scales: Vec<(usize, Gf128)> = Vec::new();
        for &ci in group_claims {
            let cid = claims[ci].comp_id;
            let sc = claim_lo_scales[ci];
            if let Some(entry) = comp_scales.iter_mut().find(|(c, _)| *c == cid) {
                entry.1 += sc;
            } else {
                comp_scales.push((cid, sc));
            }
        }
        for (cid, scale) in comp_scales {
            if scale.is_zero() {
                continue;
            }
            let spec = &layout.components[cid];
            let dst = &mut w_full[spec.word_offset..spec.word_offset + spec.word_len()];
            if dst.len() >= 8192 {
                dst.par_chunks_mut(4096)
                    .zip(eq_hi.par_chunks(4096))
                    .for_each(|(d, e)| Gf128::axpy_slice(d, e, scale));
            } else {
                Gf128::axpy_slice(dst, eq_hi, scale);
            }
        }
    }
    cached_eq_hi.clear();
    drop(cached_eq_hi);
    let tm1_w = std::time::Instant::now();

    let eq_r_g_lo = eq_table(&r_g[..7]);
    let lut_g_lo = ByteBitLut::from_weights(&eq_r_g_lo);
    let half_words = packed_len / 2;

    // Keep both large buffers (`w_full` and `g_buf`) alive across Phase 1b -> Phase 2!
    // Because `fold_lsb_in_place` is zero-allocation in-place, both buffers retain their
    // already-faulted physical pages so Phase 2 does ZERO `mmap`/`munmap` and ZERO page faults!
    let tm1_g;
    let (v_g, mut p_half_buf) = if packed_len <= (1usize << 25) {
        // Evaluate `g_full` ONCE into an uninit buffer (every element overwritten in parallel!).
        let mut g_full: Vec<Gf128> = Vec::with_capacity(packed_len);
        // SAFETY: Every element is written in the parallel loop immediately below before any read.
        unsafe {
            g_full.set_len(packed_len);
        }
        g_full
            .par_chunks_mut(8192)
            .zip(committed.packed.par_chunks(8192))
            .for_each(|(gc, pc)| {
                for (dst, &src) in gc.iter_mut().zip(pc.iter()) {
                    *dst = lut_g_lo.eval_u128(src.0);
                }
            });
        tm1_g = std::time::Instant::now();
        let (rest_rounds, rest_chal) =
            prove_product2_rounds(&mut g_full, &mut w_full, packed_log_len, transcript);
        let v_g = g_full[0];
        batch_rounds.extend(rest_rounds);
        r_g.extend(rest_chal);
        (v_g, g_full)
    } else {
        tm1_g = std::time::Instant::now();
        // Huge trace (> 2^22 cycles): fuse Round 7 on the fly so `g_half` is half-size!
        let (c0, c2) = (0..half_words)
            .into_par_iter()
            .chunks(2048)
            .map(|chunk| {
                let mut s0 = Gf128::ZERO;
                let mut s2 = Gf128::ZERO;
                for i in chunk {
                    let g0 = lut_g_lo.eval_u128(committed.packed[2 * i].0);
                    let g1 = lut_g_lo.eval_u128(committed.packed[2 * i + 1].0);
                    let w0 = w_full[2 * i];
                    let w1 = w_full[2 * i + 1];
                    s0 += g0 * w0;
                    s2 += (g0 + g1) * (w0 + w1);
                }
                (s0, s2)
            })
            .reduce(
                || (Gf128::ZERO, Gf128::ZERO),
                |(a0, a2), (b0, b2)| (a0 + b0, a2 + b2),
            );
        let rp7 = RoundPoly {
            coeffs: vec![c0, c2],
        };
        transcript.absorb_gf128_slice(b"sc-round", &rp7.coeffs);
        let r7 = transcript.challenge_gf128();
        batch_rounds.push(rp7);
        r_g.push(r7);

        fold_lsb_in_place(&mut w_full, r7);
        let mut g_half: Vec<Gf128> = Vec::with_capacity(half_words);
        unsafe {
            g_half.set_len(half_words);
        }
        g_half
            .par_chunks_mut(4096)
            .enumerate()
            .for_each(|(ci, gc)| {
                let base = ci * 4096;
                for j in 0..gc.len() {
                    let idx = (base + j) * 2;
                    let g0 = lut_g_lo.eval_u128(committed.packed[idx].0);
                    let g1 = lut_g_lo.eval_u128(committed.packed[idx + 1].0);
                    gc[j] = g0 + r7 * (g1 + g0);
                }
            });
        let (rest_rounds, rest_chal) =
            prove_product2_rounds(&mut g_half, &mut w_full, packed_log_len - 1, transcript);
        let v_g = g_half[0];
        batch_rounds.extend(rest_rounds);
        r_g.extend(rest_chal);
        (v_g, g_half)
    };

    let batch_sumcheck = SumcheckProof {
        rounds: batch_rounds,
    };
    transcript.absorb_gf128(b"mosaic-vg", v_g);

    let tm2 = std::time::Instant::now();
    // =========================================================================
    // Phase 2: Ring Switching [DP24] from `G_tilde(r_G) = v_G` to `P_G_tilde(r*) = v*`.
    // =========================================================================
    // Reuse `w_full`'s already-faulted physical memory for `a_full` (ZERO mmap/page faults!).
    let r_g_hi = &r_g[7..];
    let mut a_full = w_full;
    eq_table_into(&mut a_full, r_g_hi);

    // Compute the 128 partial sums `s_u = sum_v G(u, v) * eq(r_g_hi, v)`.
    let rs_partials = accumulate_128_bit_sums(&committed.packed, &a_full, true).to_vec();
    transcript.absorb_gf128_slice(b"rs-partials", &rs_partials);
    let r_pp = transcript.challenge_vec(7);

    // Transform `a_full[v] = L_{r_pp}(eq(r_g_hi, v))` IN PLACE (single LUT pass, ZERO extra RAM!)
    let eq_r_pp = eq_table(&r_pp);
    let lut_l = ByteBitLut::from_weights(&eq_r_pp);
    a_full.par_chunks_mut(8192).for_each(|chunk| {
        for v in chunk.iter_mut() {
            *v = lut_l.eval_u128(v.0);
        }
    });

    // Fused Round 0 of ring-switching sumcheck: `sum_v P_G[v] * a_full[v] = T_rs` (pure-NEON deferred!)
    let (rs_c0, rs_c2) = if half_words >= 8192 {
        committed
            .packed
            .par_chunks(8192)
            .zip(a_full.par_chunks(8192))
            .map(|(pc, ac)| Gf128::product2_sum(pc, ac))
            .reduce(
                || (Gf128::ZERO, Gf128::ZERO),
                |(a0, a2), (b0, b2)| (a0 + b0, a2 + b2),
            )
    } else {
        Gf128::product2_sum(&committed.packed, &a_full)
    };
    let rs_rp0 = RoundPoly {
        coeffs: vec![rs_c0, rs_c2],
    };
    transcript.absorb_gf128_slice(b"sc-round", &rs_rp0.coeffs);
    let rs_r0 = transcript.challenge_gf128();

    fold_lsb_in_place(&mut a_full, rs_r0);
    // Reuse `p_half_buf`'s already-faulted physical memory with pure-NEON `fold_lsb_from_slice`!
    p_half_buf.clear();
    if p_half_buf.capacity() < half_words {
        p_half_buf.reserve_exact(half_words);
    }
    unsafe {
        p_half_buf.set_len(half_words);
    }
    fold_lsb_from_slice(&committed.packed, &mut p_half_buf, rs_r0);

    let (rs_rest_rounds, rs_rest_chal) =
        prove_product2_rounds(&mut p_half_buf, &mut a_full, packed_log_len - 1, transcript);
    let v_star = p_half_buf[0];
    drop(p_half_buf);
    drop(a_full);

    let mut rs_rounds = Vec::with_capacity(packed_log_len);
    rs_rounds.push(rs_rp0);
    rs_rounds.extend(rs_rest_rounds);
    let mut r_star = Vec::with_capacity(packed_log_len);
    r_star.push(rs_r0);
    r_star.extend(rs_rest_chal);

    let rs_sumcheck = SumcheckProof { rounds: rs_rounds };
    transcript.absorb_gf128(b"rs-vstar", v_star);

    let tm3 = std::time::Instant::now();
    // =========================================================================
    // Phase 3: Single Ligerito multilinear opening for `P_G(r*) = v*`.
    // =========================================================================
    let ligerito_proof = open_multilinear(
        committed.ligerito,
        &committed.packed,
        &r_star,
        v_star,
        transcript,
    )?;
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
    if layout.total_log_bits != layout.packed_log_len + 7 || layout.packed_log_len < 6 {
        return Err(MosaicError::Verify("invalid Mosaic layout dimensions"));
    }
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
                    .map(|i| Gf128(((cid as u128 + 1) << 40) ^ ((rep as u128 + 1) << 20) ^ (i as u128 * 0x10101 + 7)))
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
}
