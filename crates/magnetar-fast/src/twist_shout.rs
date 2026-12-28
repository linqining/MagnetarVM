//! Linear-time BinaryTwist, BinaryShout, Frobenius One-Hot Collision Check,
//! Row-Sum-1 Check, and d-Component Address Virtualization (Paper §4.3, §5.4).
//!
//! All protocols operate strictly over `F_2` / `GF(2^128)` with SHA-256 Fiat–Shamir
//! and emit committed bit-polynomial claims directly into `MosaicPCS`.

use crate::field::{
    eq_eval, eq_table, eq_table_scaled, eq_table_scaled_into, fold_lsb_in_place,
    fold_lsb_many_in_place, lt_eval, lt_table, mle_eval, ByteBitLut, FixedGf128, Gf128,
};
use crate::sparse_ram::{SparseInitialRam, SplitEqLookup};
use crate::sumcheck::{verify_sumcheck, RoundPoly, SumcheckProof};
use crate::transcript::Transcript;
use crate::zk_sumcheck::{
    prove_product2_rounds_opt, prove_product2_with_opt_masker, ZkLinear, ZkProverCtx,
    ZkRoundMasker, ZkVal, ZkVerifierCtx,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum TwistShoutError {
    #[error("Twist/Shout verification failed: {0}")]
    Verify(&'static str),
}

/// A single-point evaluation claim on one committed one-hot component `A_i(r_u, r_j) = value`
/// (with `r_u` of length `c`, `r_j` of length `n`, total MosaicPCS point `[r_u || r_j]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OneHotClaim {
    pub comp_idx: usize,
    pub r_u: Vec<Gf128>,
    pub r_j: Vec<Gf128>,
    pub value: Gf128,
}

/// A single-point evaluation claim on a 64-bit word component `W(r_bit, r_j) = value`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WordClaim {
    pub r_bit: Vec<Gf128>,
    pub r_j: Vec<Gf128>,
    pub value: Gf128,
}

/// Prover-side ZK one-hot claim carrying `(val, ZkLinear)`.
#[derive(Clone, Debug)]
pub struct ZkOneHotClaim {
    pub comp_idx: usize,
    pub r_u: Vec<Gf128>,
    pub r_j: Vec<Gf128>,
    pub value: ZkVal,
}

/// Verifier-side ZK one-hot claim carrying `ZkLinear`.
#[derive(Clone, Debug)]
pub struct ZkVerifyOneHotClaim {
    pub comp_idx: usize,
    pub r_u: Vec<Gf128>,
    pub r_j: Vec<Gf128>,
    pub value_lin: ZkLinear,
}

/// Prover-side ZK word claim carrying `(val, ZkLinear)`.
#[derive(Clone, Debug)]
pub struct ZkWordClaim {
    pub r_bit: Vec<Gf128>,
    pub r_j: Vec<Gf128>,
    pub value: ZkVal,
}

/// Verifier-side ZK word claim carrying `ZkLinear`.
#[derive(Clone, Debug)]
pub struct ZkVerifyWordClaim {
    pub r_bit: Vec<Gf128>,
    pub r_j: Vec<Gf128>,
    pub value_lin: ZkLinear,
}

// ============================================================================
// 1. Frobenius One-Hot Collision Check + Row-Sum-1 Check (Paper §5.4)
// ============================================================================

/// Proof that `M` committed bit arrays `A_0..A_{M-1}` (each `W = 2^c` bits per cycle,
/// `c in {3, 4}`) are strictly one-hot (Hamming weight == 1) on every cycle `j in {0,1}^n`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OneHotProof {
    /// `n`-round degree-4 Frobenius collision sumcheck (`Delta*(j; r) = 0`).
    pub collision_proof: SumcheckProof,
    /// `A_i(r, r_coll)` for `i in 0..M`.
    pub evals_at_r: Vec<Gf128>,
    /// `A_i(r', r_coll)` for `i in 0..M`.
    pub evals_at_r_prime: Vec<Gf128>,
    /// `c`-round degree-1 row-sum-1 sumcheck (`sum_u A_i(u, rho) = 1`).
    pub row_sum_proof: SumcheckProof,
    /// `A_i(r_u, rho)` for `i in 0..M`.
    pub evals_at_rho: Vec<Gf128>,
}

/// Given `r[0..c]` with `1 + r_t + r_t^2 != 0`, compute `(r', C(r))` such that
/// `eq(r, u)^3 == C(r) * eq(r', u)` for EVERY `u in {0,1}^c`!
pub fn frobenius_r_prime_and_c(r: &[Gf128]) -> Option<(Vec<Gf128>, Gf128)> {
    let mut r_prime = Vec::with_capacity(r.len());
    let mut c_prod = Gf128::ONE;
    for &rt in r {
        let rt2 = rt.square();
        let ct = Gf128::ONE + rt + rt2;
        let ct_inv = ct.inv()?;
        let rt3 = rt2 * rt;
        r_prime.push(rt3 * ct_inv);
        c_prod *= ct;
    }
    Some((r_prime, c_prod))
}

/// Build Gruen eq-factored degree-4 round polynomial for
/// `p(t) = ((1 + tau_i) + t) * (q0 + q1*t + q2*t^2 + q3*t^3)`.
#[inline]
fn gruen_deg4_round(
    tau_i: Gf128,
    claim: Gf128,
    eq_prefix: Gf128,
    q0_raw: Gf128,
    q2_raw: Gf128,
    q3_raw: Gf128,
    q1_raw_if_zero: Gf128,
) -> RoundPoly {
    let q0 = q0_raw * eq_prefix;
    let q2 = q2_raw * eq_prefix;
    let q3 = q3_raw * eq_prefix;
    let q1 = if tau_i.is_zero() {
        q1_raw_if_zero * eq_prefix
    } else {
        (claim + q0) * tau_i.inv().unwrap() + q2 + q3
    };
    let one_plus_t = Gf128::ONE + tau_i;
    let c0 = one_plus_t * q0;
    let c2 = one_plus_t * q2 + q1;
    let c3 = one_plus_t * q3 + q2;
    let c4 = q3;
    RoundPoly {
        coeffs: vec![c0, c2, c3, c4],
    }
}

/// Prove that `M` committed one-hot components (each given as `digits[i][j] in 0..2^c`)
/// have Hamming weight == 1 on EVERY cycle `j in 0..2^n`!
///
/// Emits `3 * M` committed component claims (`A_i(r, r_coll)`, `A_i(r', r_coll)`, `A_i(r_u, rho)`).
pub fn prove_onehot_batch(
    digits: &[&[u8]],
    c_bits: usize,
    log_cycles: usize,
    transcript: &mut Transcript,
) -> (OneHotProof, Vec<OneHotClaim>) {
    let (proof, claims, _) = prove_onehot_batch_inner(digits, c_bits, log_cycles, None, transcript);
    (proof, claims)
}

pub(crate) fn prove_onehot_batch_inner(
    digits: &[&[u8]],
    c_bits: usize,
    log_cycles: usize,
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (OneHotProof, Vec<OneHotClaim>, Option<Vec<ZkOneHotClaim>>) {
    let m = digits.len();
    let w_size = 1usize << c_bits;
    let n = log_cycles;
    let t = 1usize << n;
    let half0 = t / 2;
    debug_assert!(m >= 1 && c_bits <= 4);

    // 1. Sample Frobenius-safe `r`, collision batch weights `lam`, and cycle zero-check `tau`.
    let r: Vec<Gf128> = (0..c_bits)
        .map(|_| transcript.challenge_frobenius_safe())
        .collect();
    let (r_prime, c_r) = frobenius_r_prime_and_c(&r).unwrap();
    let lam = transcript.challenge_vec(m);
    let tau = transcript.challenge_vec(n);

    let mut coll_masker = zk
        .as_deref_mut()
        .map(|z| z.begin_sumcheck(n, 4, Gf128::ZERO, &ZkLinear::zero(), transcript));

    let eq_r = eq_table(&r);
    let eq_rp = eq_table(&r_prime);

    // Precompute 256-entry pair LUT for Round 0 (ONLY `W * W <= 256` entries!):
    // For `(d0, d1)`: `a0 = eq_r[d0], a1 = eq_r[d1], da = a0 + a1`,
    // `q0_term = a0^3 + c_r * eq_rp[d0]`, `q2_term = a0 * da^2`, `q3_term = da^3`, `q1_term = a0^2*da + c_r*(eq_rp[d0]+eq_rp[d1])`.
    // Precompute per-component `lam`-baked pair LUTs for Round 0 (`m * W * W * 16 <= 24 KiB`!):
    // Zero `Gf128` multiplies per component in Round 0!
    let mut base_q0 = vec![Gf128::ZERO; w_size * w_size];
    let mut base_q1 = vec![Gf128::ZERO; w_size * w_size];
    let mut base_q2 = vec![Gf128::ZERO; w_size * w_size];
    let mut base_q3 = vec![Gf128::ZERO; w_size * w_size];
    let mut any_q0_nonzero = false;
    for d0 in 0..w_size {
        let a0 = eq_r[d0];
        let a0_2 = a0.square();
        let a0_3 = a0_2 * a0;
        let l0 = c_r * eq_rp[d0];
        for d1 in 0..w_size {
            let a1 = eq_r[d1];
            let da = a0 + a1;
            let da_2 = da.square();
            let l1 = c_r * eq_rp[d1];
            let idx = (d0 << c_bits) | d1;
            base_q0[idx] = a0_3 + l0;
            if !base_q0[idx].is_zero() {
                any_q0_nonzero = true;
            }
            base_q1[idx] = a0_2 * da + (l0 + l1);
            base_q2[idx] = a0 * da_2;
            base_q3[idx] = da_2 * da;
        }
    }
    let ww = w_size * w_size;
    let mut baked_q2 = vec![Gf128::ZERO; m * ww];
    let mut baked_q3 = vec![Gf128::ZERO; m * ww];
    for comp in 0..m {
        let li = lam[comp];
        let off = comp * ww;
        for idx in 0..ww {
            baked_q2[off + idx] = li * base_q2[idx];
            baked_q3[off + idx] = li * base_q3[idx];
        }
    }

    let mut rounds = Vec::with_capacity(n);
    let mut r_coll = Vec::with_capacity(n);
    let mut claim = Gf128::ZERO;
    let mut eq_prefix = Gf128::ONE;

    // --- Round 0 (fused on the fly via baked pair LUTs + Split-Eq: ZERO muls per component!) ---
    let tau_0 = tau[0];
    let need_q1_0 = tau_0.is_zero();
    let rem0 = &tau[1..];
    let lo_bits0 = rem0.len() / 2;
    let eq_lo0 = eq_table(&rem0[..lo_bits0]);
    let eq_hi0 = eq_table(&rem0[lo_bits0..]);
    let lo_mask0 = (1usize << lo_bits0) - 1;

    let nc0 = half0.div_ceil(1024);
    let (q0_0, q1_0, q2_0, q3_0) = (0..nc0)
        .into_par_iter()
        .map(|ci| {
            let start = ci * 1024;
            let end = (start + 1024).min(half0);
            let mut s0 = Gf128::ZERO;
            let mut s1 = Gf128::ZERO;
            let mut s2 = Gf128::ZERO;
            let mut s3 = Gf128::ZERO;
            for i in start..end {
                let w = eq_lo0[i & lo_mask0] * eq_hi0[i >> lo_bits0];
                let mut t0 = Gf128::ZERO;
                let mut t1 = Gf128::ZERO;
                let mut t2 = Gf128::ZERO;
                let mut t3 = Gf128::ZERO;
                for comp in 0..m {
                    let d0 = digits[comp][2 * i] as usize;
                    let d1 = digits[comp][2 * i + 1] as usize;
                    if d0 == d1 && !any_q0_nonzero {
                        continue;
                    }
                    let idx = (d0 << c_bits) | d1;
                    let off = comp * ww + idx;
                    t2 += baked_q2[off];
                    t3 += baked_q3[off];
                    if any_q0_nonzero && !base_q0[idx].is_zero() {
                        t0 += lam[comp] * base_q0[idx];
                    }
                    if need_q1_0 && !base_q1[idx].is_zero() {
                        t1 += lam[comp] * base_q1[idx];
                    }
                }
                if any_q0_nonzero {
                    s0 += w * t0;
                }
                s2 += w * t2;
                s3 += w * t3;
                if need_q1_0 {
                    s1 += w * t1;
                }
            }
            (s0, s1, s2, s3)
        })
        .reduce(
            || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
            |(a0, a1, a2, a3), (b0, b1, b2, b3)| (a0 + b0, a1 + b1, a2 + b2, a3 + b3),
        );

    let rp0 = gruen_deg4_round(tau_0, claim, eq_prefix, q0_0, q2_0, q3_0, q1_0);
    let (sent_rp0, r0) =
        ZkRoundMasker::opt_mask_round(coll_masker.as_mut(), 0, rp0.clone(), transcript);
    claim = rp0.eval_at(claim, r0);
    eq_prefix *= Gf128::ONE + tau_0 + r0;
    rounds.push(sent_rp0);
    r_coll.push(r0);

    // Precompute 256-entry `eq_r_fold[pair] = a0 + r0*(a0+a1)` and `lin_fold_luts` (L1-resident <= 28 KiB!).
    let mut eq_r_fold = vec![Gf128::ZERO; ww];
    for d0 in 0..w_size {
        let a0 = eq_r[d0];
        for d1 in 0..w_size {
            eq_r_fold[(d0 << c_bits) | d1] = a0 + r0 * (a0 + eq_r[d1]);
        }
    }
    let mut lin_fold_luts = vec![Gf128::ZERO; m * ww];
    for comp in 0..m {
        let lc = lam[comp] * c_r;
        let off = comp * ww;
        for d0 in 0..w_size {
            let l0 = eq_rp[d0];
            for d1 in 0..w_size {
                lin_fold_luts[off + ((d0 << c_bits) | d1)] = lc * (l0 + r0 * (l0 + eq_rp[d1]));
            }
        }
    }

    let fx_lams: Vec<FixedGf128> = lam.iter().map(|&li| FixedGf128::new(li)).collect();

    // 2-round small-field (`u8` digit + L1 `pair_lut`) deferred materialization (`T/4` instead of `T/2`!):
    let (mut a_arrs, mut lin_arr, start_round) = if n >= 2 {
        let quarter = t / 4;
        let tau_1 = tau[1];
        let need_q1_1 = tau_1.is_zero();
        let rem1 = &tau[2..];
        let lo_bits1 = rem1.len() / 2;
        let eq_lo1 = eq_table(&rem1[..lo_bits1]);
        let eq_hi1 = eq_table(&rem1[lo_bits1..]);
        let lo_mask1 = (1usize << lo_bits1) - 1;

        let eval_r1_chunk = |range: std::ops::Range<usize>| {
            let mut s0 = Gf128::ZERO;
            let mut s1 = Gf128::ZERO;
            let mut s2 = Gf128::ZERO;
            let mut s3 = Gf128::ZERO;
            for i in range {
                let w = eq_lo1[i & lo_mask1] * eq_hi1[i >> lo_bits1];
                let base4 = 4 * i;
                let mut t0 = Gf128::ZERO;
                let mut t1 = Gf128::ZERO;
                let mut t2 = Gf128::ZERO;
                let mut t3 = Gf128::ZERO;
                for comp in 0..m {
                    let dig = digits[comp];
                    let p0 = ((dig[base4] as usize) << c_bits) | (dig[base4 + 1] as usize);
                    let p1 = ((dig[base4 + 2] as usize) << c_bits) | (dig[base4 + 3] as usize);
                    let l0_c = lin_fold_luts[comp * ww + p0];
                    let a0 = eq_r_fold[p0];
                    let a0_2 = a0.square();
                    let fx_li = fx_lams[comp];
                    let li_a0 = fx_li.mul(a0);
                    t0 += l0_c + li_a0 * a0_2;
                    if p0 != p1 {
                        let da = a0 + eq_r_fold[p1];
                        let da_2 = da.square();
                        let li_da2 = fx_li.mul(da_2);
                        t2 += a0 * li_da2;
                        t3 += da * li_da2;
                        if need_q1_1 {
                            t1 += (l0_c + lin_fold_luts[comp * ww + p1]) + li_a0 * (a0 * da);
                        }
                    }
                }
                s0 += w * t0;
                s2 += w * t2;
                s3 += w * t3;
                if need_q1_1 {
                    s1 += w * t1;
                }
            }
            (s0, s1, s2, s3)
        };

        let (q0_1, q1_1, q2_1, q3_1) = if quarter >= 4096 {
            let nc1 = quarter.div_ceil(1024);
            (0..nc1)
                .into_par_iter()
                .map(|ci| eval_r1_chunk(ci * 1024..((ci + 1) * 1024).min(quarter)))
                .reduce(
                    || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                    |(a0, a1, a2, a3), (b0, b1, b2, b3)| (a0 + b0, a1 + b1, a2 + b2, a3 + b3),
                )
        } else {
            eval_r1_chunk(0..quarter)
        };

        let rp1 = gruen_deg4_round(tau_1, claim, eq_prefix, q0_1, q2_1, q3_1, q1_1);
        let (sent_rp1, r1) =
            ZkRoundMasker::opt_mask_round(coll_masker.as_mut(), 1, rp1.clone(), transcript);
        claim = rp1.eval_at(claim, r1);
        eq_prefix *= Gf128::ONE + tau_1 + r1;
        rounds.push(sent_rp1);
        r_coll.push(r1);

        let fx_r1 = FixedGf128::new(r1);
        let a_q: Vec<Vec<Gf128>> = (0..m)
            .map(|comp| {
                let dig = digits[comp];
                let mut out: Vec<Gf128> = Vec::with_capacity(quarter);
                unsafe {
                    out.set_len(quarter);
                }
                if quarter >= 16_384 {
                    out.par_chunks_mut(16_384)
                        .enumerate()
                        .for_each(|(ci, chunk)| {
                            let base = ci * 16_384;
                            for (k, dst) in chunk.iter_mut().enumerate() {
                                let base4 = (base + k) * 4;
                                let p0 =
                                    ((dig[base4] as usize) << c_bits) | (dig[base4 + 1] as usize);
                                let p1 = ((dig[base4 + 2] as usize) << c_bits)
                                    | (dig[base4 + 3] as usize);
                                let a0 = eq_r_fold[p0];
                                *dst = if p0 == p1 {
                                    a0
                                } else {
                                    a0 + fx_r1.mul(a0 + eq_r_fold[p1])
                                };
                            }
                        });
                } else {
                    for (i, dst) in out.iter_mut().enumerate() {
                        let base4 = i * 4;
                        let p0 = ((dig[base4] as usize) << c_bits) | (dig[base4 + 1] as usize);
                        let p1 = ((dig[base4 + 2] as usize) << c_bits) | (dig[base4 + 3] as usize);
                        let a0 = eq_r_fold[p0];
                        *dst = if p0 == p1 {
                            a0
                        } else {
                            a0 + fx_r1.mul(a0 + eq_r_fold[p1])
                        };
                    }
                }
                out
            })
            .collect();

        let mut lin_q: Vec<Gf128> = Vec::with_capacity(quarter);
        unsafe {
            lin_q.set_len(quarter);
        }
        if quarter >= 16_384 {
            lin_q
                .par_chunks_mut(16_384)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    let base = ci * 16_384;
                    for (k, dst) in chunk.iter_mut().enumerate() {
                        let base4 = (base + k) * 4;
                        let mut l0_sum = Gf128::ZERO;
                        let mut dl_sum = Gf128::ZERO;
                        for comp in 0..m {
                            let dig = digits[comp];
                            let p0 = ((dig[base4] as usize) << c_bits) | (dig[base4 + 1] as usize);
                            let p1 =
                                ((dig[base4 + 2] as usize) << c_bits) | (dig[base4 + 3] as usize);
                            let v0 = lin_fold_luts[comp * ww + p0];
                            l0_sum += v0;
                            if p0 != p1 {
                                dl_sum += v0 + lin_fold_luts[comp * ww + p1];
                            }
                        }
                        *dst = l0_sum + fx_r1.mul(dl_sum);
                    }
                });
        } else {
            for (i, dst) in lin_q.iter_mut().enumerate() {
                let base4 = i * 4;
                let mut l0_sum = Gf128::ZERO;
                let mut dl_sum = Gf128::ZERO;
                for comp in 0..m {
                    let dig = digits[comp];
                    let p0 = ((dig[base4] as usize) << c_bits) | (dig[base4 + 1] as usize);
                    let p1 = ((dig[base4 + 2] as usize) << c_bits) | (dig[base4 + 3] as usize);
                    let v0 = lin_fold_luts[comp * ww + p0];
                    l0_sum += v0;
                    if p0 != p1 {
                        dl_sum += v0 + lin_fold_luts[comp * ww + p1];
                    }
                }
                *dst = l0_sum + fx_r1.mul(dl_sum);
            }
        }
        (a_q, lin_q, 2usize)
    } else {
        let a_h: Vec<Vec<Gf128>> = (0..m)
            .map(|comp| {
                let dig = digits[comp];
                (0..half0)
                    .map(|i| {
                        eq_r_fold[((dig[2 * i] as usize) << c_bits) | (dig[2 * i + 1] as usize)]
                    })
                    .collect()
            })
            .collect();
        let lin_h: Vec<Gf128> = (0..half0)
            .map(|i| {
                let mut acc = Gf128::ZERO;
                for comp in 0..m {
                    let dig = digits[comp];
                    let idx = ((dig[2 * i] as usize) << c_bits) | (dig[2 * i + 1] as usize);
                    acc += lin_fold_luts[comp * ww + idx];
                }
                acc
            })
            .collect();
        (a_h, lin_h, 1usize)
    };

    // --- Remaining rounds `start_round..n` (Split-Eq in-place folding with 10-instruction FixedGf128!) ---
    for round in start_round..n {
        let half = lin_arr.len() / 2;
        let tau_i = tau[round];
        let need_q1 = tau_i.is_zero();
        let rem = &tau[round + 1..];
        let lo_bits = rem.len() / 2;
        let eq_lo = eq_table(&rem[..lo_bits]);
        let eq_hi = eq_table(&rem[lo_bits..]);
        let lo_mask = (1usize << lo_bits) - 1;

        let compute_chunk = |range: std::ops::Range<usize>| {
            let mut s0 = Gf128::ZERO;
            let mut s1 = Gf128::ZERO;
            let mut s2 = Gf128::ZERO;
            let mut s3 = Gf128::ZERO;
            for i in range {
                let w = eq_lo[i & lo_mask] * eq_hi[i >> lo_bits];
                let mut t0 = lin_arr[2 * i];
                let mut t1 = if need_q1 {
                    lin_arr[2 * i] + lin_arr[2 * i + 1]
                } else {
                    Gf128::ZERO
                };
                let mut t2 = Gf128::ZERO;
                let mut t3 = Gf128::ZERO;
                for comp in 0..m {
                    let arr = &a_arrs[comp];
                    let a0 = arr[2 * i];
                    let da = a0 + arr[2 * i + 1];
                    let a0_2 = a0.square();
                    let da_2 = da.square();
                    let fx_li = fx_lams[comp];
                    let li_a0 = fx_li.mul(a0);
                    let li_da2 = fx_li.mul(da_2);
                    t0 += li_a0 * a0_2;
                    t2 += a0 * li_da2;
                    t3 += da * li_da2;
                    if need_q1 {
                        t1 += li_a0 * (a0 * da);
                    }
                }
                s0 += w * t0;
                s2 += w * t2;
                s3 += w * t3;
                if need_q1 {
                    s1 += w * t1;
                }
            }
            (s0, s1, s2, s3)
        };

        let (q0, q1, q2, q3) = if half >= 4096 {
            let nc = half.div_ceil(1024);
            (0..nc)
                .into_par_iter()
                .map(|ci| compute_chunk(ci * 1024..((ci + 1) * 1024).min(half)))
                .reduce(
                    || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                    |(a0, a1, a2, a3), (b0, b1, b2, b3)| (a0 + b0, a1 + b1, a2 + b2, a3 + b3),
                )
        } else {
            compute_chunk(0..half)
        };

        let rp = gruen_deg4_round(tau_i, claim, eq_prefix, q0, q2, q3, q1);
        let (sent_rp, rc) =
            ZkRoundMasker::opt_mask_round(coll_masker.as_mut(), round, rp.clone(), transcript);
        claim = rp.eval_at(claim, rc);
        eq_prefix *= Gf128::ONE + tau_i + rc;
        rounds.push(sent_rp);
        r_coll.push(rc);

        let mut fold_refs: Vec<&mut Vec<Gf128>> = Vec::with_capacity(m + 1);
        for arr in &mut a_arrs {
            fold_refs.push(arr);
        }
        fold_refs.push(&mut lin_arr);
        fold_lsb_many_in_place(&mut fold_refs, rc);
    }

    let coll_final_zv = coll_masker.map(|m_sk| {
        zk.as_deref_mut()
            .unwrap()
            .finish_sumcheck(m_sk, &r_coll, claim)
    });
    let evals_at_r: Vec<Gf128> = a_arrs.iter().map(|a| a[0]).collect();
    drop(a_arrs);
    drop(lin_arr);

    // Compute `evals_at_r_prime[comp] = A_comp(r', r_coll)` in one zero-mul bucket pass!
    let eq_r_coll = eq_table(&r_coll);
    let hist_coll = (0..t)
        .into_par_iter()
        .fold(
            || vec![[Gf128::ZERO; 16]; m],
            |mut acc, j| {
                let w = eq_r_coll[j];
                for comp in 0..m {
                    acc[comp][digits[comp][j] as usize] += w;
                }
                acc
            },
        )
        .reduce(
            || vec![[Gf128::ZERO; 16]; m],
            |mut a, b| {
                for comp in 0..m {
                    for u in 0..w_size {
                        a[comp][u] += b[comp][u];
                    }
                }
                a
            },
        );
    drop(eq_r_coll);

    let evals_at_r_prime: Vec<Gf128> = (0..m)
        .map(|comp| {
            let mut acc = Gf128::ZERO;
            for u in 0..w_size {
                acc += hist_coll[comp][u] * eq_rp[u];
            }
            acc
        })
        .collect();

    let (r_sent, r_zvs, rp_sent, rp_zvs) = if let Some(z) = zk.as_deref_mut() {
        let (rs, rz) = z.blind_wires(&evals_at_r, b"oh-evals-r", transcript);
        let (rps, rpz) = z.blind_wires(&evals_at_r_prime, b"oh-evals-rp", transcript);
        let mut rhs = ZkLinear::zero();
        for comp in 0..m {
            let sq = z.prove_product(&rz[comp], &rz[comp], transcript);
            let cube = z.prove_product(&sq, &rz[comp], transcript);
            rhs.add_scaled_in_place(&cube.lin, lam[comp]);
            rhs.add_scaled_in_place(&rpz[comp].lin, lam[comp] * c_r);
        }
        rhs.simplify();
        z.assert_eq(
            &coll_final_zv.unwrap().lin,
            &rhs.scale(eq_eval(&tau, &r_coll)),
        );
        (rs, Some(rz), rps, Some(rpz))
    } else {
        transcript.absorb_gf128_slice(b"oh-evals-r", &evals_at_r);
        transcript.absorb_gf128_slice(b"oh-evals-rp", &evals_at_r_prime);
        (evals_at_r.clone(), None, evals_at_r_prime.clone(), None)
    };

    // 2. Row-Sum-1 Check at fresh random `rho` (`c`-round degree-1 sumcheck!)
    let rho = transcript.challenge_vec(n);
    let mu = transcript.challenge_vec(m);
    let eq_rho = eq_table(&rho);
    let hist_rho = (0..t)
        .into_par_iter()
        .fold(
            || vec![[Gf128::ZERO; 16]; m],
            |mut acc, j| {
                let w = eq_rho[j];
                for comp in 0..m {
                    acc[comp][digits[comp][j] as usize] += w;
                }
                acc
            },
        )
        .reduce(
            || vec![[Gf128::ZERO; 16]; m],
            |mut a, b| {
                for comp in 0..m {
                    for u in 0..w_size {
                        a[comp][u] += b[comp][u];
                    }
                }
                a
            },
        );
    drop(eq_rho);

    // Combined vector `f[u] = sum_comp mu[comp] * hist_rho[comp][u]` (length `W <= 16`)
    let mut f_comb = vec![Gf128::ZERO; w_size];
    for comp in 0..m {
        for u in 0..w_size {
            f_comb[u] += mu[comp] * hist_rho[comp][u];
        }
    }
    let rs_init_sum: Gf128 = mu.iter().copied().fold(Gf128::ZERO, |a, b| a + b);
    let mut rs_masker = zk.as_deref_mut().map(|z| {
        z.begin_sumcheck(
            c_bits,
            1,
            rs_init_sum,
            &ZkLinear::public(rs_init_sum),
            transcript,
        )
    });
    let mut rs_rounds = Vec::with_capacity(c_bits);
    let mut r_u = Vec::with_capacity(c_bits);
    for round in 0..c_bits {
        let half = f_comb.len() / 2;
        let mut c0 = Gf128::ZERO;
        for i in 0..half {
            c0 += f_comb[2 * i];
        }
        let rp = RoundPoly { coeffs: vec![c0] };
        let (sent_rp, rc) =
            ZkRoundMasker::opt_mask_round(rs_masker.as_mut(), round, rp, transcript);
        rs_rounds.push(sent_rp);
        r_u.push(rc);
        fold_lsb_in_place(&mut f_comb, rc);
    }
    let rs_plain_final = f_comb[0];
    let rs_final_zv = rs_masker.map(|m_sk| {
        zk.as_deref_mut()
            .unwrap()
            .finish_sumcheck(m_sk, &r_u, rs_plain_final)
    });

    let eq_ru = eq_table(&r_u);
    let evals_at_rho: Vec<Gf128> = (0..m)
        .map(|comp| {
            let mut acc = Gf128::ZERO;
            for u in 0..w_size {
                acc += hist_rho[comp][u] * eq_ru[u];
            }
            acc
        })
        .collect();
    let (rho_sent, rho_zvs) = if let Some(z) = zk {
        let (rhos, rhoz) = z.blind_wires(&evals_at_rho, b"oh-evals-rho", transcript);
        let mut rs_rhs = ZkLinear::zero();
        for comp in 0..m {
            rs_rhs.add_scaled_in_place(&rhoz[comp].lin, mu[comp]);
        }
        rs_rhs.simplify();
        z.assert_eq(&rs_final_zv.unwrap().lin, &rs_rhs);
        (rhos, Some(rhoz))
    } else {
        transcript.absorb_gf128_slice(b"oh-evals-rho", &evals_at_rho);
        (evals_at_rho.clone(), None)
    };

    let mut claims = Vec::with_capacity(3 * m);
    for comp in 0..m {
        claims.push(OneHotClaim {
            comp_idx: comp,
            r_u: r.clone(),
            r_j: r_coll.clone(),
            value: evals_at_r[comp],
        });
        claims.push(OneHotClaim {
            comp_idx: comp,
            r_u: r_prime.clone(),
            r_j: r_coll.clone(),
            value: evals_at_r_prime[comp],
        });
        claims.push(OneHotClaim {
            comp_idx: comp,
            r_u: r_u.clone(),
            r_j: rho.clone(),
            value: evals_at_rho[comp],
        });
    }
    let zk_claims = if let (Some(rz), Some(rpz), Some(rhoz)) = (r_zvs, rp_zvs, rho_zvs) {
        let mut out = Vec::with_capacity(3 * m);
        for comp in 0..m {
            out.push(ZkOneHotClaim {
                comp_idx: comp,
                r_u: r.clone(),
                r_j: r_coll.clone(),
                value: rz[comp].clone(),
            });
            out.push(ZkOneHotClaim {
                comp_idx: comp,
                r_u: r_prime.clone(),
                r_j: r_coll.clone(),
                value: rpz[comp].clone(),
            });
            out.push(ZkOneHotClaim {
                comp_idx: comp,
                r_u: r_u.clone(),
                r_j: rho.clone(),
                value: rhoz[comp].clone(),
            });
        }
        Some(out)
    } else {
        None
    };

    let proof = OneHotProof {
        collision_proof: SumcheckProof { rounds },
        evals_at_r: r_sent,
        evals_at_r_prime: rp_sent,
        row_sum_proof: SumcheckProof { rounds: rs_rounds },
        evals_at_rho: rho_sent,
    };

    (proof, claims, zk_claims)
}

/// Statement-only verifier for `OneHotProof`, returning the `3 * M` committed claims.
pub fn verify_onehot_batch(
    num_components: usize,
    c_bits: usize,
    log_cycles: usize,
    proof: &OneHotProof,
    transcript: &mut Transcript,
) -> Result<Vec<OneHotClaim>, TwistShoutError> {
    let (claims_opt, _) =
        verify_onehot_batch_inner(num_components, c_bits, log_cycles, proof, None, transcript)?;
    Ok(claims_opt.unwrap())
}

pub(crate) fn verify_onehot_batch_inner(
    num_components: usize,
    c_bits: usize,
    log_cycles: usize,
    proof: &OneHotProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    transcript: &mut Transcript,
) -> Result<(Option<Vec<OneHotClaim>>, Option<Vec<ZkVerifyOneHotClaim>>), TwistShoutError> {
    let m = num_components;
    if proof.evals_at_r.len() != m
        || proof.evals_at_r_prime.len() != m
        || proof.evals_at_rho.len() != m
    {
        return Err(TwistShoutError::Verify("onehot eval count mismatch"));
    }

    let r: Vec<Gf128> = (0..c_bits)
        .map(|_| transcript.challenge_frobenius_safe())
        .collect();
    let (r_prime, c_r) = frobenius_r_prime_and_c(&r)
        .ok_or(TwistShoutError::Verify("invalid frobenius challenge"))?;
    let lam = transcript.challenge_vec(m);
    let tau = transcript.challenge_vec(log_cycles);

    let (r_coll, r_lins, rp_lins) = if let Some(z) = zk.as_deref_mut() {
        let (rc, coll_final_lin) = z
            .verify_sumcheck(
                &proof.collision_proof,
                &ZkLinear::zero(),
                log_cycles,
                4,
                transcript,
            )
            .map_err(TwistShoutError::Verify)?;
        let rlins = z
            .unblind_wires(&proof.evals_at_r, b"oh-evals-r", transcript)
            .map_err(TwistShoutError::Verify)?;
        let rplins = z
            .unblind_wires(&proof.evals_at_r_prime, b"oh-evals-rp", transcript)
            .map_err(TwistShoutError::Verify)?;
        let mut rhs = ZkLinear::zero();
        for comp in 0..m {
            let sq = z
                .verify_product(&rlins[comp], &rlins[comp], transcript)
                .map_err(TwistShoutError::Verify)?;
            let cube = z
                .verify_product(&sq, &rlins[comp], transcript)
                .map_err(TwistShoutError::Verify)?;
            rhs.add_scaled_in_place(&cube, lam[comp]);
            rhs.add_scaled_in_place(&rplins[comp], lam[comp] * c_r);
        }
        rhs.simplify();
        z.assert_eq(&coll_final_lin, &rhs.scale(eq_eval(&tau, &rc)));
        (rc, Some(rlins), Some(rplins))
    } else {
        let (rc, coll_final) = verify_sumcheck(
            &proof.collision_proof,
            Gf128::ZERO,
            log_cycles,
            4,
            transcript,
        )
        .ok_or(TwistShoutError::Verify("onehot collision sumcheck failed"))?;

        let mut rhs = Gf128::ZERO;
        for comp in 0..m {
            let vr = proof.evals_at_r[comp];
            let vrp = proof.evals_at_r_prime[comp];
            rhs += lam[comp] * (vr.square() * vr + c_r * vrp);
        }
        if coll_final != eq_eval(&tau, &rc) * rhs {
            return Err(TwistShoutError::Verify(
                "onehot collision final check failed",
            ));
        }
        transcript.absorb_gf128_slice(b"oh-evals-r", &proof.evals_at_r);
        transcript.absorb_gf128_slice(b"oh-evals-rp", &proof.evals_at_r_prime);
        (rc, None, None)
    };

    let rho = transcript.challenge_vec(log_cycles);
    let mu = transcript.challenge_vec(m);
    let init_sum: Gf128 = mu.iter().copied().fold(Gf128::ZERO, |a, b| a + b);
    let (r_u, rho_lins) = if let Some(z) = zk.as_deref_mut() {
        let (ru, rs_final_lin) = z
            .verify_sumcheck(
                &proof.row_sum_proof,
                &ZkLinear::public(init_sum),
                c_bits,
                1,
                transcript,
            )
            .map_err(TwistShoutError::Verify)?;
        let rholins = z
            .unblind_wires(&proof.evals_at_rho, b"oh-evals-rho", transcript)
            .map_err(TwistShoutError::Verify)?;
        let mut rs_rhs = ZkLinear::zero();
        for comp in 0..m {
            rs_rhs.add_scaled_in_place(&rholins[comp], mu[comp]);
        }
        rs_rhs.simplify();
        z.assert_eq(&rs_final_lin, &rs_rhs);
        (ru, Some(rholins))
    } else {
        let (ru, rs_final) = verify_sumcheck(&proof.row_sum_proof, init_sum, c_bits, 1, transcript)
            .ok_or(TwistShoutError::Verify("onehot row-sum-1 sumcheck failed"))?;
        let mut rs_rhs = Gf128::ZERO;
        for comp in 0..m {
            rs_rhs += mu[comp] * proof.evals_at_rho[comp];
        }
        if rs_final != rs_rhs {
            return Err(TwistShoutError::Verify(
                "onehot row-sum-1 final check failed",
            ));
        }
        transcript.absorb_gf128_slice(b"oh-evals-rho", &proof.evals_at_rho);
        (ru, None)
    };

    if let (Some(rl), Some(rpl), Some(rhol)) = (r_lins, rp_lins, rho_lins) {
        let mut out = Vec::with_capacity(3 * m);
        for comp in 0..m {
            out.push(ZkVerifyOneHotClaim {
                comp_idx: comp,
                r_u: r.clone(),
                r_j: r_coll.clone(),
                value_lin: rl[comp].clone(),
            });
            out.push(ZkVerifyOneHotClaim {
                comp_idx: comp,
                r_u: r_prime.clone(),
                r_j: r_coll.clone(),
                value_lin: rpl[comp].clone(),
            });
            out.push(ZkVerifyOneHotClaim {
                comp_idx: comp,
                r_u: r_u.clone(),
                r_j: rho.clone(),
                value_lin: rhol[comp].clone(),
            });
        }
        Ok((None, Some(out)))
    } else {
        let mut claims = Vec::with_capacity(3 * m);
        for comp in 0..m {
            claims.push(OneHotClaim {
                comp_idx: comp,
                r_u: r.clone(),
                r_j: r_coll.clone(),
                value: proof.evals_at_r[comp],
            });
            claims.push(OneHotClaim {
                comp_idx: comp,
                r_u: r_prime.clone(),
                r_j: r_coll.clone(),
                value: proof.evals_at_r_prime[comp],
            });
            claims.push(OneHotClaim {
                comp_idx: comp,
                r_u: r_u.clone(),
                r_j: rho.clone(),
                value: proof.evals_at_rho[comp],
            });
        }
        Ok((Some(claims), None))
    }
}

// ============================================================================
// 2. Shared d-Component Address Virtualization (Supports Batched Weights!)
// ============================================================================

/// Proof reducing `sum_g mu_g * A(r_k, r_j^(g))` to `d` committed component evaluations
/// `A_i(r_k^(i), r_j')` (where `A(k, j) = prod_{i=0}^{d-1} A_i(k^(i), j)`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AddrVirtProof {
    /// `n`-round degree-`(d + 1)` sumcheck (empty if `d == 1` — direct claim!).
    pub sumcheck: SumcheckProof,
    /// `A_i(r_k^(i), r_j')` for `i in 0..d` (empty if `d == 1`).
    pub comp_evals: Vec<Gf128>,
}

/// Maximum supported number of tensor address components in Address Virtualization (`d = 8` -> 32-bit addresses at `c = 4`).
pub const MAX_AV_D: usize = 8;

/// Fast char-2 product accumulator for `d` factors (`1..=8`) + weight `w` at `{0, inf, X, ...}`
/// (ZERO `pmull`s to evaluate linear factors; skips `t = 1` via `claim`!).
#[inline(always)]
fn accum_addr_virt(
    acc: &mut [Gf128; MAX_AV_D + 1],
    d: usize,
    w0: Gf128,
    dw: Gf128,
    f0: &[Gf128; MAX_AV_D],
    df: &[Gf128; MAX_AV_D],
) {
    match d {
        1 => {
            acc[0] += w0 * f0[0];
            acc[MAX_AV_D] += dw * df[0];
        }
        2 => {
            // Degree 3: `{0, inf, X}` -> ONLY 6 muls/pair!
            acc[0] += (w0 * f0[0]) * f0[1];
            acc[MAX_AV_D] += (dw * df[0]) * df[1];
            let wx = w0 + dw.mul_x();
            let f0x = f0[0] + df[0].mul_x();
            let f1x = f0[1] + df[1].mul_x();
            acc[1] += (wx * f0x) * f1x;
        }
        3 => {
            // Degree 4: `{0, inf, X, X+1}` -> ONLY 12 muls/pair!
            acc[0] += (w0 * f0[0]) * (f0[1] * f0[2]);
            acc[MAX_AV_D] += (dw * df[0]) * (df[1] * df[2]);
            let wx = w0 + dw.mul_x();
            let f0x = f0[0] + df[0].mul_x();
            let f1x = f0[1] + df[1].mul_x();
            let f2x = f0[2] + df[2].mul_x();
            acc[1] += (wx * f0x) * (f1x * f2x);
            acc[2] += ((wx + dw) * (f0x + df[0])) * ((f1x + df[1]) * (f2x + df[2]));
        }
        4 => {
            // Degree 5: `{0, inf, X, X+1, X^2}` -> ONLY 20 muls/pair!
            acc[0] += (w0 * f0[0]) * (f0[1] * f0[2]) * f0[3];
            acc[MAX_AV_D] += (dw * df[0]) * (df[1] * df[2]) * df[3];
            let dwx = dw.mul_x();
            let d0x = df[0].mul_x();
            let d1x = df[1].mul_x();
            let d2x = df[2].mul_x();
            let d3x = df[3].mul_x();
            let wx = w0 + dwx;
            let f0x = f0[0] + d0x;
            let f1x = f0[1] + d1x;
            let f2x = f0[2] + d2x;
            let f3x = f0[3] + d3x;
            acc[1] += (wx * f0x) * (f1x * f2x) * f3x;
            acc[2] += ((wx + dw) * (f0x + df[0])) * ((f1x + df[1]) * (f2x + df[2])) * (f3x + df[3]);
            let wx2 = w0 + dwx.mul_x();
            let f0x2 = f0[0] + d0x.mul_x();
            let f1x2 = f0[1] + d1x.mul_x();
            let f2x2 = f0[2] + d2x.mul_x();
            let f3x2 = f0[3] + d3x.mul_x();
            acc[3] += (wx2 * f0x2) * (f1x2 * f2x2) * f3x2;
        }
        5..=MAX_AV_D => {
            let mut p0 = w0;
            let mut pinf = dw;
            for c in 0..d {
                p0 *= f0[c];
                pinf *= df[c];
            }
            acc[0] += p0;
            acc[MAX_AV_D] += pinf;
            // Extra interpolation points `Gf128(k)` for `k in 2..=d` (`d - 1` points, stored at `acc[k - 1]`).
            for k in 2..=d {
                let x = Gf128(k as u128);
                let mut prod = w0 + dw * x;
                for c in 0..d {
                    prod *= f0[c] + df[c] * x;
                }
                acc[k - 1] += prod;
            }
        }
        _ => unreachable!("unsupported d={d} (max {MAX_AV_D})"),
    }
}

#[inline]
fn round_poly_from_av_acc(d: usize, claim: Gf128, acc: &[Gf128; MAX_AV_D + 1]) -> RoundPoly {
    match d {
        1 => RoundPoly {
            coeffs: vec![acc[0], acc[MAX_AV_D]],
        },
        2 => RoundPoly::from_claim_evals_and_inf(
            claim,
            acc[0],
            &[Gf128(2)],
            &[acc[1]],
            acc[MAX_AV_D],
        ),
        3 => RoundPoly::from_claim_evals_and_inf(
            claim,
            acc[0],
            &[Gf128(2), Gf128(3)],
            &[acc[1], acc[2]],
            acc[MAX_AV_D],
        ),
        4 => RoundPoly::from_claim_evals_and_inf(
            claim,
            acc[0],
            &[Gf128(2), Gf128(3), Gf128(4)],
            &[acc[1], acc[2], acc[3]],
            acc[MAX_AV_D],
        ),
        5..=MAX_AV_D => {
            let pts: Vec<Gf128> = (2..=d).map(|k| Gf128(k as u128)).collect();
            RoundPoly::from_claim_evals_and_inf(claim, acc[0], &pts, &acc[1..d], acc[MAX_AV_D])
        }
        _ => unreachable!("unsupported d={d}"),
    }
}

fn mul_chain_prover(items: &[ZkVal], zk: &mut ZkProverCtx, transcript: &mut Transcript) -> ZkVal {
    let mut acc = items[0].clone();
    for x in &items[1..] {
        acc = zk.prove_product(&acc, x, transcript);
    }
    acc
}

fn mul_chain_verifier(
    items: &[ZkLinear],
    zk: &mut ZkVerifierCtx<'_>,
    transcript: &mut Transcript,
) -> Result<ZkLinear, &'static str> {
    let mut acc = items[0].clone();
    for x in &items[1..] {
        acc = zk.verify_product(&acc, x, transcript)?;
    }
    Ok(acc)
}

/// Prove `sum_g mu_g * A(r_k, r_j^(g)) = initial_claim` for a `d`-component tensor address `A`
/// (with `c_bits` per component, `r_k` length `d * c_bits`).
///
/// If `d == 1` and `r_js.len() == 1`, emits the direct claim with ZERO sumcheck rounds!
pub fn prove_addr_virtualization(
    comp_digits: &[&[u8]],
    c_bits: usize,
    r_k: &[Gf128],
    r_js: &[&[Gf128]],
    mus: &[Gf128],
    initial_claim: Gf128,
    transcript: &mut Transcript,
) -> (AddrVirtProof, Vec<OneHotClaim>) {
    let (proof, claims, _) = prove_addr_virtualization_inner(
        comp_digits,
        c_bits,
        r_k,
        r_js,
        mus,
        initial_claim,
        None,
        None,
        transcript,
    );
    (proof, claims)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_addr_virtualization_inner(
    comp_digits: &[&[u8]],
    c_bits: usize,
    r_k: &[Gf128],
    r_js: &[&[Gf128]],
    mus: &[Gf128],
    initial_claim: Gf128,
    init_lin: Option<&ZkLinear>,
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (AddrVirtProof, Vec<OneHotClaim>, Option<Vec<ZkOneHotClaim>>) {
    let d = comp_digits.len();
    debug_assert_eq!(r_k.len(), d * c_bits);
    debug_assert_eq!(r_js.len(), mus.len());
    let n = r_js[0].len();
    let t = 1usize << n;

    // Fast path: `d == 1` and single `r_j` needs NO virtualization sumcheck!
    if d == 1 && r_js.len() == 1 {
        let mu_inv = mus[0].inv().unwrap();
        let val = initial_claim * mu_inv;
        let zk_claims = init_lin.map(|lin| {
            vec![ZkOneHotClaim {
                comp_idx: 0,
                r_u: r_k.to_vec(),
                r_j: r_js[0].to_vec(),
                value: ZkVal {
                    val,
                    lin: lin.scale(mu_inv),
                },
            }]
        });
        return (
            AddrVirtProof {
                sumcheck: SumcheckProof { rounds: Vec::new() },
                comp_evals: Vec::new(),
            },
            vec![OneHotClaim {
                comp_idx: 0,
                r_u: r_k.to_vec(),
                r_j: r_js[0].to_vec(),
                value: val,
            }],
            zk_claims,
        );
    }

    let eq_ks: Vec<Vec<Gf128>> = (0..d)
        .map(|i| eq_table(&r_k[i * c_bits..(i + 1) * c_bits]))
        .collect();

    // Build combined weight vector `w_full[j] = sum_g mu_g * eq(r_j^(g), j)`:
    // - O(1) fast path for boolean points (e.g. `entry_mpc` at 0 and `halt_mpc` at T-1 in BytecodeShout)!
    // - Deduplicate identical non-boolean `r_j` points and initialize `w_full` directly via parallel
    //   `eq_table_scaled_into` on the first non-boolean group (ZERO extra 64 MiB allocation!).
    let mut bool_updates: Vec<(usize, Gf128)> = Vec::new();
    let mut non_bool_groups: Vec<(&[Gf128], Gf128)> = Vec::new();
    for (&rj, &mu) in r_js.iter().zip(mus.iter()) {
        if mu.is_zero() {
            continue;
        }
        let mut is_bool = true;
        let mut b_idx = 0usize;
        for (bit, &rb) in rj.iter().enumerate() {
            if rb == Gf128::ONE {
                b_idx |= 1usize << bit;
            } else if rb != Gf128::ZERO {
                is_bool = false;
                break;
            }
        }
        if is_bool {
            bool_updates.push((b_idx, mu));
        } else if let Some(existing) = non_bool_groups.iter_mut().find(|(p, _)| *p == rj) {
            existing.1 += mu;
        } else {
            non_bool_groups.push((rj, mu));
        }
    }

    let mut w_full = Vec::new();
    let mut initialized = false;
    for &(rj, scale) in &non_bool_groups {
        if scale.is_zero() {
            continue;
        }
        if !initialized {
            w_full.reserve_exact(t);
            eq_table_scaled_into(&mut w_full, rj, scale);
            initialized = true;
        } else {
            let eq_g = eq_table(rj);
            Gf128::par_axpy_slice(&mut w_full, &eq_g, scale);
        }
    }
    if !initialized {
        w_full.resize(t, Gf128::ZERO);
    }
    for (b_idx, mu) in bool_updates {
        w_full[b_idx] += mu;
    }

    let mut masker = zk
        .as_deref_mut()
        .map(|z| z.begin_sumcheck(n, d + 1, initial_claim, init_lin.unwrap(), transcript));

    let half0 = t / 2;
    let mut rounds = Vec::with_capacity(n);
    let mut r_jp = Vec::with_capacity(n);
    let mut claim = initial_claim;

    // --- Round 0 fused on the fly (NO full `T`-length component arrays allocated!) ---
    let nc0 = half0.div_ceil(1024);
    let acc0 = (0..nc0)
        .into_par_iter()
        .map(|ci| {
            let start = ci * 1024;
            let end = (start + 1024).min(half0);
            let mut acc = [Gf128::ZERO; MAX_AV_D + 1];
            for i in start..end {
                let w0 = w_full[2 * i];
                let dw = w0 + w_full[2 * i + 1];
                let mut f0 = [Gf128::ZERO; MAX_AV_D];
                let mut df = [Gf128::ZERO; MAX_AV_D];
                for c in 0..d {
                    let a0 = eq_ks[c][comp_digits[c][2 * i] as usize];
                    let a1 = eq_ks[c][comp_digits[c][2 * i + 1] as usize];
                    f0[c] = a0;
                    df[c] = a0 + a1;
                }
                accum_addr_virt(&mut acc, d, w0, dw, &f0, &df);
            }
            acc
        })
        .reduce(
            || [Gf128::ZERO; MAX_AV_D + 1],
            |mut a, b| {
                for i in 0..=MAX_AV_D {
                    a[i] += b[i];
                }
                a
            },
        );
    let rp0 = round_poly_from_av_acc(d, claim, &acc0);
    let (sent_rp0, r0) = ZkRoundMasker::opt_mask_round(masker.as_mut(), 0, rp0.clone(), transcript);
    claim = rp0.eval_at(claim, r0);
    rounds.push(sent_rp0);
    r_jp.push(r0);

    // Fold `w_full` for Round 0 and build L1-resident 256-entry `pair_luts` (`<= 32 KiB`).
    fold_lsb_in_place(&mut w_full, r0);
    let w_size = 1usize << c_bits;
    let pair_luts: Vec<Vec<Gf128>> = (0..d)
        .map(|c| {
            let eqk = &eq_ks[c];
            let mut pair_lut = vec![Gf128::ZERO; w_size * w_size];
            for d0 in 0..w_size {
                let a0 = eqk[d0];
                for d1 in 0..w_size {
                    pair_lut[(d0 << c_bits) | d1] = a0 + r0 * (a0 + eqk[d1]);
                }
            }
            pair_lut
        })
        .collect();

    // 2-round small-field (`u8` digit + L1 `pair_luts`) deferred materialization (`T/4` instead of `T/2`!):
    let (mut f_arrs, start_round) = if n >= 2 {
        let quarter = t / 4;
        let eval_r1_chunk = |range: std::ops::Range<usize>| {
            let mut acc = [Gf128::ZERO; MAX_AV_D + 1];
            for i in range {
                let w0 = w_full[2 * i];
                let dw = w0 + w_full[2 * i + 1];
                let base4 = 4 * i;
                let mut f0 = [Gf128::ZERO; MAX_AV_D];
                let mut df = [Gf128::ZERO; MAX_AV_D];
                for c in 0..d {
                    let dig = comp_digits[c];
                    let lut = &pair_luts[c];
                    let p0 = ((dig[base4] as usize) << c_bits) | (dig[base4 + 1] as usize);
                    let p1 = ((dig[base4 + 2] as usize) << c_bits) | (dig[base4 + 3] as usize);
                    let a0 = lut[p0];
                    f0[c] = a0;
                    df[c] = if p0 == p1 { Gf128::ZERO } else { a0 + lut[p1] };
                }
                accum_addr_virt(&mut acc, d, w0, dw, &f0, &df);
            }
            acc
        };
        let acc1 = if quarter >= 4096 {
            let nc1 = quarter.div_ceil(1024);
            (0..nc1)
                .into_par_iter()
                .map(|ci| eval_r1_chunk(ci * 1024..((ci + 1) * 1024).min(quarter)))
                .reduce(
                    || [Gf128::ZERO; MAX_AV_D + 1],
                    |mut a, b| {
                        for i in 0..=MAX_AV_D {
                            a[i] += b[i];
                        }
                        a
                    },
                )
        } else {
            eval_r1_chunk(0..quarter)
        };
        let rp1 = round_poly_from_av_acc(d, claim, &acc1);
        let (sent_rp1, r1) =
            ZkRoundMasker::opt_mask_round(masker.as_mut(), 1, rp1.clone(), transcript);
        claim = rp1.eval_at(claim, r1);
        rounds.push(sent_rp1);
        r_jp.push(r1);
        fold_lsb_in_place(&mut w_full, r1);

        let fx_r1 = FixedGf128::new(r1);
        let f_q: Vec<Vec<Gf128>> = (0..d)
            .map(|c| {
                let dig = comp_digits[c];
                let lut = &pair_luts[c];
                let mut out: Vec<Gf128> = Vec::with_capacity(quarter);
                unsafe {
                    out.set_len(quarter);
                }
                if quarter >= 16_384 {
                    out.par_chunks_mut(16_384)
                        .enumerate()
                        .for_each(|(ci, chunk)| {
                            let base = ci * 16_384;
                            for (k, dst) in chunk.iter_mut().enumerate() {
                                let base4 = (base + k) * 4;
                                let p0 =
                                    ((dig[base4] as usize) << c_bits) | (dig[base4 + 1] as usize);
                                let p1 = ((dig[base4 + 2] as usize) << c_bits)
                                    | (dig[base4 + 3] as usize);
                                let a0 = lut[p0];
                                *dst = if p0 == p1 {
                                    a0
                                } else {
                                    a0 + fx_r1.mul(a0 + lut[p1])
                                };
                            }
                        });
                } else {
                    for (i, dst) in out.iter_mut().enumerate() {
                        let base4 = i * 4;
                        let p0 = ((dig[base4] as usize) << c_bits) | (dig[base4 + 1] as usize);
                        let p1 = ((dig[base4 + 2] as usize) << c_bits) | (dig[base4 + 3] as usize);
                        let a0 = lut[p0];
                        *dst = if p0 == p1 {
                            a0
                        } else {
                            a0 + fx_r1.mul(a0 + lut[p1])
                        };
                    }
                }
                out
            })
            .collect();
        (f_q, 2usize)
    } else {
        let f_h: Vec<Vec<Gf128>> = (0..d)
            .map(|c| {
                let dig = comp_digits[c];
                let lut = &pair_luts[c];
                (0..half0)
                    .map(|i| lut[((dig[2 * i] as usize) << c_bits) | (dig[2 * i + 1] as usize)])
                    .collect()
            })
            .collect();
        (f_h, 1usize)
    };

    // --- Remaining rounds `start_round..n` ---
    for round in start_round..n {
        let half = w_full.len() / 2;
        let eval_chunk = |range: std::ops::Range<usize>| {
            let mut acc = [Gf128::ZERO; MAX_AV_D + 1];
            for i in range {
                let w0 = w_full[2 * i];
                let dw = w0 + w_full[2 * i + 1];
                let mut f0 = [Gf128::ZERO; MAX_AV_D];
                let mut df = [Gf128::ZERO; MAX_AV_D];
                for c in 0..d {
                    let a0 = f_arrs[c][2 * i];
                    f0[c] = a0;
                    df[c] = a0 + f_arrs[c][2 * i + 1];
                }
                accum_addr_virt(&mut acc, d, w0, dw, &f0, &df);
            }
            acc
        };
        let acc = if half >= 4096 {
            let nc = half.div_ceil(1024);
            (0..nc)
                .into_par_iter()
                .map(|ci| eval_chunk(ci * 1024..((ci + 1) * 1024).min(half)))
                .reduce(
                    || [Gf128::ZERO; MAX_AV_D + 1],
                    |mut a, b| {
                        for i in 0..=MAX_AV_D {
                            a[i] += b[i];
                        }
                        a
                    },
                )
        } else {
            eval_chunk(0..half)
        };
        let rp = round_poly_from_av_acc(d, claim, &acc);
        let (sent_rp, rc) =
            ZkRoundMasker::opt_mask_round(masker.as_mut(), round, rp.clone(), transcript);
        claim = rp.eval_at(claim, rc);
        rounds.push(sent_rp);
        r_jp.push(rc);
        let mut fold_refs: Vec<&mut Vec<Gf128>> = Vec::with_capacity(d + 1);
        fold_refs.push(&mut w_full);
        for f in &mut f_arrs {
            fold_refs.push(f);
        }
        fold_lsb_many_in_place(&mut fold_refs, rc);
    }

    let av_final_zv = masker.map(|m_sk| {
        zk.as_deref_mut()
            .unwrap()
            .finish_sumcheck(m_sk, &r_jp, claim)
    });
    let comp_evals: Vec<Gf128> = f_arrs.iter().map(|f| f[0]).collect();
    let (comp_sent, comp_zvs) = if let Some(z) = zk {
        let (sent, zvs) = z.blind_wires(&comp_evals, b"av-comp-evals", transcript);
        let prod_zv = mul_chain_prover(&zvs, z, transcript);
        let mut w_eval = Gf128::ZERO;
        for (rj, &mu) in r_js.iter().zip(mus.iter()) {
            w_eval += mu * eq_eval(rj, &r_jp);
        }
        z.assert_eq(&av_final_zv.unwrap().lin, &prod_zv.lin.scale(w_eval));
        (sent, Some(zvs))
    } else {
        transcript.absorb_gf128_slice(b"av-comp-evals", &comp_evals);
        (comp_evals.clone(), None)
    };

    let claims: Vec<OneHotClaim> = (0..d)
        .map(|c| OneHotClaim {
            comp_idx: c,
            r_u: r_k[c * c_bits..(c + 1) * c_bits].to_vec(),
            r_j: r_jp.clone(),
            value: comp_evals[c],
        })
        .collect();
    let zk_claims = comp_zvs.map(|zvs| {
        (0..d)
            .map(|c| ZkOneHotClaim {
                comp_idx: c,
                r_u: r_k[c * c_bits..(c + 1) * c_bits].to_vec(),
                r_j: r_jp.clone(),
                value: zvs[c].clone(),
            })
            .collect()
    });

    (
        AddrVirtProof {
            sumcheck: SumcheckProof { rounds },
            comp_evals: comp_sent,
        },
        claims,
        zk_claims,
    )
}

/// Batched multi-port address virtualization (used when `num_addr_ports > 1`, e.g. Registers
/// with `p_cnt = 3, d = 2`): proves ALL `p_cnt` ports at `(r_k, r_j)` PLUS write port `wa`
/// at `(r_k, r_jp)` in ONE SINGLE `n`-round degree-`(d + 1)` sumcheck!
pub fn prove_multi_port_virt(
    comp_digits: &[&[u8]], // length `p_cnt * d`
    p_cnt: usize,
    d: usize,
    c_bits: usize,
    r_k: &[Gf128],
    r_j: &[Gf128],
    r_jp: &[Gf128],
    port_lams: &[Gf128],
    mu_wa: Gf128,
    initial_claim: Gf128,
    transcript: &mut Transcript,
) -> (AddrVirtProof, Vec<OneHotClaim>) {
    let (proof, claims, _) = prove_multi_port_virt_inner(
        comp_digits,
        p_cnt,
        d,
        c_bits,
        r_k,
        r_j,
        r_jp,
        port_lams,
        mu_wa,
        initial_claim,
        None,
        None,
        transcript,
    );
    (proof, claims)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_multi_port_virt_inner(
    comp_digits: &[&[u8]], // length `p_cnt * d`
    p_cnt: usize,
    d: usize,
    c_bits: usize,
    r_k: &[Gf128],
    r_j: &[Gf128],
    r_jp: &[Gf128],
    port_lams: &[Gf128],
    mu_wa: Gf128,
    initial_claim: Gf128,
    init_lin: Option<&ZkLinear>,
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (AddrVirtProof, Vec<OneHotClaim>, Option<Vec<ZkOneHotClaim>>) {
    let wa_port = p_cnt - 1;
    let total_comps = p_cnt * d;
    let n = r_j.len();
    let t = 1usize << n;
    let half0 = t / 2;

    let eq_ks: Vec<Vec<Gf128>> = (0..d)
        .map(|i| eq_table(&r_k[i * c_bits..(i + 1) * c_bits]))
        .collect();
    let mut w_rj = eq_table(r_j);
    let mut w_wa = eq_table_scaled(r_jp, mu_wa);
    Gf128::par_axpy_slice(&mut w_wa, &w_rj, port_lams[wa_port]);

    let mut masker = zk
        .as_deref_mut()
        .map(|z| z.begin_sumcheck(n, d + 1, initial_claim, init_lin.unwrap(), transcript));

    let mut rounds = Vec::with_capacity(n);
    let mut r_out = Vec::with_capacity(n);
    let mut claim = initial_claim;

    let fx_port_lams: Vec<FixedGf128> = port_lams.iter().map(|&lp| FixedGf128::new(lp)).collect();

    // Specialized factored fast path for `d == 2, p_cnt == 3` (`RegTwist`: `rs1, rs2, rd`!):
    // Factors `wr0`, `dwr`, `wrx` out of read ports `p = 0, 1` -> cuts field muls from 22 to 17 in Round 0
    // and from 22 to 15 in Rounds 1..n (baking `port_lams[0], port_lams[1]` into `f_arrs[0], f_arrs[2]`)!
    let nc0 = half0.div_ceil(1024);
    let acc0 = if d == 2 && p_cnt == 3 {
        let fx_l0 = fx_port_lams[0];
        let fx_l1 = fx_port_lams[1];
        let eqk0 = &eq_ks[0];
        let eqk1 = &eq_ks[1];
        let dig00 = comp_digits[0];
        let dig01 = comp_digits[1];
        let dig10 = comp_digits[2];
        let dig11 = comp_digits[3];
        let dig20 = comp_digits[4];
        let dig21 = comp_digits[5];
        (0..nc0)
            .into_par_iter()
            .map(|ci| {
                let start = ci * 1024;
                let end = (start + 1024).min(half0);
                let mut acc = [Gf128::ZERO; MAX_AV_D + 1];
                for i in start..end {
                    let wr0 = w_rj[2 * i];
                    let dwr = wr0 + w_rj[2 * i + 1];
                    let wrx = wr0 + dwr.mul_x();

                    let f00 = fx_l0.mul(eqk0[dig00[2 * i] as usize]);
                    let df00 = f00 + fx_l0.mul(eqk0[dig00[2 * i + 1] as usize]);
                    let f01 = eqk1[dig01[2 * i] as usize];
                    let df01 = f01 + eqk1[dig01[2 * i + 1] as usize];

                    let f10 = fx_l1.mul(eqk0[dig10[2 * i] as usize]);
                    let df10 = f10 + fx_l1.mul(eqk0[dig10[2 * i + 1] as usize]);
                    let f11 = eqk1[dig11[2 * i] as usize];
                    let df11 = f11 + eqk1[dig11[2 * i + 1] as usize];

                    let w20 = w_wa[2 * i];
                    let dw2 = w20 + w_wa[2 * i + 1];
                    let w2x = w20 + dw2.mul_x();
                    let f20 = eqk0[dig20[2 * i] as usize];
                    let df20 = f20 + eqk0[dig20[2 * i + 1] as usize];
                    let f21 = eqk1[dig21[2 * i] as usize];
                    let df21 = f21 + eqk1[dig21[2 * i + 1] as usize];

                    acc[0] += wr0 * (f00 * f01 + f10 * f11) + (w20 * f20) * f21;
                    acc[MAX_AV_D] += dwr * (df00 * df01 + df10 * df11) + (dw2 * df20) * df21;
                    acc[1] += wrx
                        * ((f00 + df00.mul_x()) * (f01 + df01.mul_x())
                            + (f10 + df10.mul_x()) * (f11 + df11.mul_x()))
                        + (w2x * (f20 + df20.mul_x())) * (f21 + df21.mul_x());
                }
                acc
            })
            .reduce(
                || [Gf128::ZERO; MAX_AV_D + 1],
                |mut a, b| {
                    a[0] += b[0];
                    a[1] += b[1];
                    a[MAX_AV_D] += b[MAX_AV_D];
                    a
                },
            )
    } else {
        (0..nc0)
            .into_par_iter()
            .map(|ci| {
                let start = ci * 1024;
                let end = (start + 1024).min(half0);
                let mut acc = [Gf128::ZERO; MAX_AV_D + 1];
                for i in start..end {
                    let wr0 = w_rj[2 * i];
                    let dwr = wr0 + w_rj[2 * i + 1];
                    for p in 0..p_cnt {
                        let (w0, dw) = if p == wa_port {
                            let a = w_wa[2 * i];
                            (a, a + w_wa[2 * i + 1])
                        } else {
                            let fx_lp = fx_port_lams[p];
                            (fx_lp.mul(wr0), fx_lp.mul(dwr))
                        };
                        let mut f0 = [Gf128::ZERO; MAX_AV_D];
                        let mut df = [Gf128::ZERO; MAX_AV_D];
                        for c in 0..d {
                            let dig = comp_digits[p * d + c];
                            let a0 = eq_ks[c][dig[2 * i] as usize];
                            let a1 = eq_ks[c][dig[2 * i + 1] as usize];
                            f0[c] = a0;
                            df[c] = a0 + a1;
                        }
                        accum_addr_virt(&mut acc, d, w0, dw, &f0, &df);
                    }
                }
                acc
            })
            .reduce(
                || [Gf128::ZERO; MAX_AV_D + 1],
                |mut a, b| {
                    for i in 0..=MAX_AV_D {
                        a[i] += b[i];
                    }
                    a
                },
            )
    };
    let rp0 = round_poly_from_av_acc(d, claim, &acc0);
    let (sent_rp0, r0) = ZkRoundMasker::opt_mask_round(masker.as_mut(), 0, rp0.clone(), transcript);
    claim = rp0.eval_at(claim, r0);
    rounds.push(sent_rp0);
    r_out.push(r0);

    fold_lsb_many_in_place(&mut [&mut w_rj, &mut w_wa], r0);
    let w_size = 1usize << c_bits;
    let pair_luts: Vec<Vec<Gf128>> = (0..d)
        .map(|c| {
            let eqk = &eq_ks[c];
            let mut lut = vec![Gf128::ZERO; w_size * w_size];
            for d0 in 0..w_size {
                let a0 = eqk[d0];
                for d1 in 0..w_size {
                    lut[(d0 << c_bits) | d1] = a0 + r0 * (a0 + eqk[d1]);
                }
            }
            lut
        })
        .collect();
    let bake_d2_p3 = d == 2 && p_cnt == 3 && !port_lams[0].is_zero() && !port_lams[1].is_zero();
    let comp_luts: Vec<Vec<Gf128>> = (0..total_comps)
        .map(|idx| {
            let base_lut = &pair_luts[idx % d];
            if bake_d2_p3 && idx == 0 {
                base_lut.iter().map(|&v| v * port_lams[0]).collect()
            } else if bake_d2_p3 && idx == 2 {
                base_lut.iter().map(|&v| v * port_lams[1]).collect()
            } else {
                base_lut.clone()
            }
        })
        .collect();

    // 2-round small-field (`u8` digit + L1 `comp_luts`) deferred materialization (`T/4` instead of `T/2`!):
    let (mut f_arrs, start_round) = if n >= 2 {
        let quarter = t / 4;
        let eval_r1_c = |range: std::ops::Range<usize>| {
            let mut acc = [Gf128::ZERO; MAX_AV_D + 1];
            if bake_d2_p3 {
                let l00 = &comp_luts[0];
                let l01 = &comp_luts[1];
                let l10 = &comp_luts[2];
                let l11 = &comp_luts[3];
                let l20 = &comp_luts[4];
                let l21 = &comp_luts[5];
                let d00 = comp_digits[0];
                let d01 = comp_digits[1];
                let d10 = comp_digits[2];
                let d11 = comp_digits[3];
                let d20 = comp_digits[4];
                let d21 = comp_digits[5];
                for i in range {
                    let wr0 = w_rj[2 * i];
                    let dwr = wr0 + w_rj[2 * i + 1];
                    let wrx = wr0 + dwr.mul_x();
                    let b4 = 4 * i;

                    let f00 = l00[((d00[b4] as usize) << c_bits) | (d00[b4 + 1] as usize)];
                    let df00 =
                        f00 + l00[((d00[b4 + 2] as usize) << c_bits) | (d00[b4 + 3] as usize)];
                    let f01 = l01[((d01[b4] as usize) << c_bits) | (d01[b4 + 1] as usize)];
                    let df01 =
                        f01 + l01[((d01[b4 + 2] as usize) << c_bits) | (d01[b4 + 3] as usize)];

                    let f10 = l10[((d10[b4] as usize) << c_bits) | (d10[b4 + 1] as usize)];
                    let df10 =
                        f10 + l10[((d10[b4 + 2] as usize) << c_bits) | (d10[b4 + 3] as usize)];
                    let f11 = l11[((d11[b4] as usize) << c_bits) | (d11[b4 + 1] as usize)];
                    let df11 =
                        f11 + l11[((d11[b4 + 2] as usize) << c_bits) | (d11[b4 + 3] as usize)];

                    let w20 = w_wa[2 * i];
                    let dw2 = w20 + w_wa[2 * i + 1];
                    let w2x = w20 + dw2.mul_x();
                    let f20 = l20[((d20[b4] as usize) << c_bits) | (d20[b4 + 1] as usize)];
                    let df20 =
                        f20 + l20[((d20[b4 + 2] as usize) << c_bits) | (d20[b4 + 3] as usize)];
                    let f21 = l21[((d21[b4] as usize) << c_bits) | (d21[b4 + 1] as usize)];
                    let df21 =
                        f21 + l21[((d21[b4 + 2] as usize) << c_bits) | (d21[b4 + 3] as usize)];

                    acc[0] += wr0 * (f00 * f01 + f10 * f11) + (w20 * f20) * f21;
                    acc[MAX_AV_D] += dwr * (df00 * df01 + df10 * df11) + (dw2 * df20) * df21;
                    acc[1] += wrx
                        * ((f00 + df00.mul_x()) * (f01 + df01.mul_x())
                            + (f10 + df10.mul_x()) * (f11 + df11.mul_x()))
                        + (w2x * (f20 + df20.mul_x())) * (f21 + df21.mul_x());
                }
            } else {
                for i in range {
                    let wr0 = w_rj[2 * i];
                    let dwr = wr0 + w_rj[2 * i + 1];
                    let b4 = 4 * i;
                    for p in 0..p_cnt {
                        let (w0, dw) = if p == wa_port {
                            let a = w_wa[2 * i];
                            (a, a + w_wa[2 * i + 1])
                        } else {
                            let fx_lp = fx_port_lams[p];
                            (fx_lp.mul(wr0), fx_lp.mul(dwr))
                        };
                        let mut f0 = [Gf128::ZERO; MAX_AV_D];
                        let mut df = [Gf128::ZERO; MAX_AV_D];
                        for c in 0..d {
                            let idx = p * d + c;
                            let dig = comp_digits[idx];
                            let lut = &comp_luts[idx];
                            let a0 = lut[((dig[b4] as usize) << c_bits) | (dig[b4 + 1] as usize)];
                            let a1 =
                                lut[((dig[b4 + 2] as usize) << c_bits) | (dig[b4 + 3] as usize)];
                            f0[c] = a0;
                            df[c] = a0 + a1;
                        }
                        accum_addr_virt(&mut acc, d, w0, dw, &f0, &df);
                    }
                }
            }
            acc
        };
        let acc1 = if quarter >= 4096 {
            let nc1 = quarter.div_ceil(1024);
            (0..nc1)
                .into_par_iter()
                .map(|ci| eval_r1_c(ci * 1024..((ci + 1) * 1024).min(quarter)))
                .reduce(
                    || [Gf128::ZERO; MAX_AV_D + 1],
                    |mut a, b| {
                        for i in 0..=MAX_AV_D {
                            a[i] += b[i];
                        }
                        a
                    },
                )
        } else {
            eval_r1_c(0..quarter)
        };
        let rp1 = round_poly_from_av_acc(d, claim, &acc1);
        let (sent_rp1, r1) =
            ZkRoundMasker::opt_mask_round(masker.as_mut(), 1, rp1.clone(), transcript);
        claim = rp1.eval_at(claim, r1);
        rounds.push(sent_rp1);
        r_out.push(r1);
        fold_lsb_many_in_place(&mut [&mut w_rj, &mut w_wa], r1);

        let fx_r1 = FixedGf128::new(r1);
        let f_q: Vec<Vec<Gf128>> = (0..total_comps)
            .map(|idx| {
                let dig = comp_digits[idx];
                let lut = &comp_luts[idx];
                let mut out: Vec<Gf128> = Vec::with_capacity(quarter);
                unsafe {
                    out.set_len(quarter);
                }
                if quarter >= 16_384 {
                    out.par_chunks_mut(16_384)
                        .enumerate()
                        .for_each(|(ci, chunk)| {
                            let base = ci * 16_384;
                            for (k, dst) in chunk.iter_mut().enumerate() {
                                let b4 = (base + k) * 4;
                                let p0 = ((dig[b4] as usize) << c_bits) | (dig[b4 + 1] as usize);
                                let p1 =
                                    ((dig[b4 + 2] as usize) << c_bits) | (dig[b4 + 3] as usize);
                                let a0 = lut[p0];
                                *dst = if p0 == p1 {
                                    a0
                                } else {
                                    a0 + fx_r1.mul(a0 + lut[p1])
                                };
                            }
                        });
                } else {
                    for (i, dst) in out.iter_mut().enumerate() {
                        let b4 = i * 4;
                        let p0 = ((dig[b4] as usize) << c_bits) | (dig[b4 + 1] as usize);
                        let p1 = ((dig[b4 + 2] as usize) << c_bits) | (dig[b4 + 3] as usize);
                        let a0 = lut[p0];
                        *dst = if p0 == p1 {
                            a0
                        } else {
                            a0 + fx_r1.mul(a0 + lut[p1])
                        };
                    }
                }
                out
            })
            .collect();
        (f_q, 2usize)
    } else {
        let f_h: Vec<Vec<Gf128>> = (0..total_comps)
            .map(|idx| {
                let dig = comp_digits[idx];
                let lut = &comp_luts[idx];
                (0..half0)
                    .map(|i| lut[((dig[2 * i] as usize) << c_bits) | (dig[2 * i + 1] as usize)])
                    .collect()
            })
            .collect();
        (f_h, 1usize)
    };

    for round in start_round..n {
        let half = w_rj.len() / 2;
        let eval_c = |range: std::ops::Range<usize>| {
            let mut acc = [Gf128::ZERO; MAX_AV_D + 1];
            if bake_d2_p3 {
                let fa00 = &f_arrs[0];
                let fa01 = &f_arrs[1];
                let fa10 = &f_arrs[2];
                let fa11 = &f_arrs[3];
                let fa20 = &f_arrs[4];
                let fa21 = &f_arrs[5];
                for i in range {
                    let wr0 = w_rj[2 * i];
                    let dwr = wr0 + w_rj[2 * i + 1];
                    let wrx = wr0 + dwr.mul_x();

                    let f00 = fa00[2 * i];
                    let df00 = f00 + fa00[2 * i + 1];
                    let f01 = fa01[2 * i];
                    let df01 = f01 + fa01[2 * i + 1];

                    let f10 = fa10[2 * i];
                    let df10 = f10 + fa10[2 * i + 1];
                    let f11 = fa11[2 * i];
                    let df11 = f11 + fa11[2 * i + 1];

                    let w20 = w_wa[2 * i];
                    let dw2 = w20 + w_wa[2 * i + 1];
                    let w2x = w20 + dw2.mul_x();
                    let f20 = fa20[2 * i];
                    let df20 = f20 + fa20[2 * i + 1];
                    let f21 = fa21[2 * i];
                    let df21 = f21 + fa21[2 * i + 1];

                    acc[0] += wr0 * (f00 * f01 + f10 * f11) + (w20 * f20) * f21;
                    acc[MAX_AV_D] += dwr * (df00 * df01 + df10 * df11) + (dw2 * df20) * df21;
                    acc[1] += wrx
                        * ((f00 + df00.mul_x()) * (f01 + df01.mul_x())
                            + (f10 + df10.mul_x()) * (f11 + df11.mul_x()))
                        + (w2x * (f20 + df20.mul_x())) * (f21 + df21.mul_x());
                }
            } else {
                for i in range {
                    let wr0 = w_rj[2 * i];
                    let dwr = wr0 + w_rj[2 * i + 1];
                    for p in 0..p_cnt {
                        let (w0, dw) = if p == wa_port {
                            let a = w_wa[2 * i];
                            (a, a + w_wa[2 * i + 1])
                        } else {
                            let fx_lp = fx_port_lams[p];
                            (fx_lp.mul(wr0), fx_lp.mul(dwr))
                        };
                        let mut f0 = [Gf128::ZERO; MAX_AV_D];
                        let mut df = [Gf128::ZERO; MAX_AV_D];
                        for c in 0..d {
                            let a0 = f_arrs[p * d + c][2 * i];
                            f0[c] = a0;
                            df[c] = a0 + f_arrs[p * d + c][2 * i + 1];
                        }
                        accum_addr_virt(&mut acc, d, w0, dw, &f0, &df);
                    }
                }
            }
            acc
        };
        let acc = if half >= 4096 {
            let nc = half.div_ceil(1024);
            (0..nc)
                .into_par_iter()
                .map(|ci| eval_c(ci * 1024..((ci + 1) * 1024).min(half)))
                .reduce(
                    || [Gf128::ZERO; MAX_AV_D + 1],
                    |mut a, b| {
                        for i in 0..=MAX_AV_D {
                            a[i] += b[i];
                        }
                        a
                    },
                )
        } else {
            eval_c(0..half)
        };
        let rp = round_poly_from_av_acc(d, claim, &acc);
        let (sent_rp, rc) =
            ZkRoundMasker::opt_mask_round(masker.as_mut(), round, rp.clone(), transcript);
        claim = rp.eval_at(claim, rc);
        rounds.push(sent_rp);
        r_out.push(rc);
        let mut fold_refs: Vec<&mut Vec<Gf128>> = Vec::with_capacity(total_comps + 2);
        fold_refs.push(&mut w_rj);
        fold_refs.push(&mut w_wa);
        for f in &mut f_arrs {
            fold_refs.push(f);
        }
        fold_lsb_many_in_place(&mut fold_refs, rc);
    }

    let mpv_final_zv = masker.map(|m_sk| {
        zk.as_deref_mut()
            .unwrap()
            .finish_sumcheck(m_sk, &r_out, claim)
    });
    let mut comp_evals: Vec<Gf128> = f_arrs.iter().map(|f| f[0]).collect();
    if bake_d2_p3 {
        comp_evals[0] *= port_lams[0].inv().unwrap();
        comp_evals[2] *= port_lams[1].inv().unwrap();
    }
    let (comp_sent, comp_zvs) = if let Some(z) = zk {
        let (sent, zvs) = z.blind_wires(&comp_evals, b"mpv-comp-evals", transcript);
        let w_rj_eval = eq_eval(r_j, &r_out);
        let w_wa_eval = port_lams[wa_port] * w_rj_eval + mu_wa * eq_eval(r_jp, &r_out);
        let mut rhs = ZkLinear::zero();
        for p in 0..p_cnt {
            let w_p = if p == wa_port {
                w_wa_eval
            } else {
                port_lams[p] * w_rj_eval
            };
            let prod_p = mul_chain_prover(&zvs[p * d..(p + 1) * d], z, transcript);
            rhs.add_scaled_in_place(&prod_p.lin, w_p);
        }
        rhs.simplify();
        z.assert_eq(&mpv_final_zv.unwrap().lin, &rhs);
        (sent, Some(zvs))
    } else {
        transcript.absorb_gf128_slice(b"mpv-comp-evals", &comp_evals);
        (comp_evals.clone(), None)
    };

    let claims: Vec<OneHotClaim> = (0..total_comps)
        .map(|idx| {
            let c = idx % d;
            OneHotClaim {
                comp_idx: idx,
                r_u: r_k[c * c_bits..(c + 1) * c_bits].to_vec(),
                r_j: r_out.clone(),
                value: comp_evals[idx],
            }
        })
        .collect();
    let zk_claims = comp_zvs.map(|zvs| {
        (0..total_comps)
            .map(|idx| {
                let c = idx % d;
                ZkOneHotClaim {
                    comp_idx: idx,
                    r_u: r_k[c * c_bits..(c + 1) * c_bits].to_vec(),
                    r_j: r_out.clone(),
                    value: zvs[idx].clone(),
                }
            })
            .collect()
    });

    (
        AddrVirtProof {
            sumcheck: SumcheckProof { rounds },
            comp_evals: comp_sent,
        },
        claims,
        zk_claims,
    )
}

/// Statement-only verifier for `prove_multi_port_virt`.
pub fn verify_multi_port_virt(
    p_cnt: usize,
    d: usize,
    c_bits: usize,
    r_k: &[Gf128],
    r_j: &[Gf128],
    r_jp: &[Gf128],
    port_lams: &[Gf128],
    mu_wa: Gf128,
    initial_claim: Gf128,
    proof: &AddrVirtProof,
    transcript: &mut Transcript,
) -> Result<Vec<OneHotClaim>, TwistShoutError> {
    let (claims_opt, _) = verify_multi_port_virt_inner(
        p_cnt,
        d,
        c_bits,
        r_k,
        r_j,
        r_jp,
        port_lams,
        mu_wa,
        initial_claim,
        None,
        proof,
        None,
        transcript,
    )?;
    Ok(claims_opt.unwrap())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_multi_port_virt_inner(
    p_cnt: usize,
    d: usize,
    c_bits: usize,
    r_k: &[Gf128],
    r_j: &[Gf128],
    r_jp: &[Gf128],
    port_lams: &[Gf128],
    mu_wa: Gf128,
    initial_claim: Gf128,
    init_lin: Option<&ZkLinear>,
    proof: &AddrVirtProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    transcript: &mut Transcript,
) -> Result<(Option<Vec<OneHotClaim>>, Option<Vec<ZkVerifyOneHotClaim>>), TwistShoutError> {
    let total_comps = p_cnt * d;
    let wa_port = p_cnt - 1;
    if proof.comp_evals.len() != total_comps {
        return Err(TwistShoutError::Verify("mpv comp_evals len mismatch"));
    }
    let n = r_j.len();
    if let Some(z) = zk.as_deref_mut() {
        let (r_out, final_lin) = z
            .verify_sumcheck(&proof.sumcheck, init_lin.unwrap(), n, d + 1, transcript)
            .map_err(TwistShoutError::Verify)?;
        let clins = z
            .unblind_wires(&proof.comp_evals, b"mpv-comp-evals", transcript)
            .map_err(TwistShoutError::Verify)?;
        let w_rj = eq_eval(r_j, &r_out);
        let w_wa = port_lams[wa_port] * w_rj + mu_wa * eq_eval(r_jp, &r_out);
        let mut rhs = ZkLinear::zero();
        for p in 0..p_cnt {
            let w_p = if p == wa_port {
                w_wa
            } else {
                port_lams[p] * w_rj
            };
            let prod_p = mul_chain_verifier(&clins[p * d..(p + 1) * d], z, transcript)
                .map_err(TwistShoutError::Verify)?;
            rhs.add_scaled_in_place(&prod_p, w_p);
        }
        rhs.simplify();
        z.assert_eq(&final_lin, &rhs);
        let zk_claims = (0..total_comps)
            .map(|idx| {
                let c = idx % d;
                ZkVerifyOneHotClaim {
                    comp_idx: idx,
                    r_u: r_k[c * c_bits..(c + 1) * c_bits].to_vec(),
                    r_j: r_out.clone(),
                    value_lin: clins[idx].clone(),
                }
            })
            .collect();
        return Ok((None, Some(zk_claims)));
    }

    let (r_out, final_claim) =
        verify_sumcheck(&proof.sumcheck, initial_claim, n, d + 1, transcript)
            .ok_or(TwistShoutError::Verify("mpv sumcheck failed"))?;

    let w_rj = eq_eval(r_j, &r_out);
    let w_wa = port_lams[wa_port] * w_rj + mu_wa * eq_eval(r_jp, &r_out);
    let mut rhs = Gf128::ZERO;
    for p in 0..p_cnt {
        let mut prod = if p == wa_port {
            w_wa
        } else {
            port_lams[p] * w_rj
        };
        for c in 0..d {
            prod *= proof.comp_evals[p * d + c];
        }
        rhs += prod;
    }
    if final_claim != rhs {
        return Err(TwistShoutError::Verify("mpv final check failed"));
    }
    transcript.absorb_gf128_slice(b"mpv-comp-evals", &proof.comp_evals);

    Ok((
        Some(
            (0..total_comps)
                .map(|idx| {
                    let c = idx % d;
                    OneHotClaim {
                        comp_idx: idx,
                        r_u: r_k[c * c_bits..(c + 1) * c_bits].to_vec(),
                        r_j: r_out.clone(),
                        value: proof.comp_evals[idx],
                    }
                })
                .collect(),
        ),
        None,
    ))
}

/// Statement-only verifier for `AddrVirtProof`.
pub fn verify_addr_virtualization(
    d: usize,
    c_bits: usize,
    r_k: &[Gf128],
    r_js: &[&[Gf128]],
    mus: &[Gf128],
    initial_claim: Gf128,
    proof: &AddrVirtProof,
    transcript: &mut Transcript,
) -> Result<Vec<OneHotClaim>, TwistShoutError> {
    let (claims_opt, _) = verify_addr_virtualization_inner(
        d,
        c_bits,
        r_k,
        r_js,
        mus,
        initial_claim,
        None,
        proof,
        None,
        transcript,
    )?;
    Ok(claims_opt.unwrap())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_addr_virtualization_inner(
    d: usize,
    c_bits: usize,
    r_k: &[Gf128],
    r_js: &[&[Gf128]],
    mus: &[Gf128],
    initial_claim: Gf128,
    init_lin: Option<&ZkLinear>,
    proof: &AddrVirtProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    transcript: &mut Transcript,
) -> Result<(Option<Vec<OneHotClaim>>, Option<Vec<ZkVerifyOneHotClaim>>), TwistShoutError> {
    if d == 0
        || c_bits == 0
        || r_js.is_empty()
        || r_js.len() != mus.len()
        || r_k.len() != d * c_bits
    {
        return Err(TwistShoutError::Verify("invalid addr virt parameters"));
    }
    let n = r_js[0].len();
    if r_js.iter().any(|rj| rj.len() != n) {
        return Err(TwistShoutError::Verify("addr virt r_j length mismatch"));
    }
    if d == 1 && r_js.len() == 1 {
        if !proof.sumcheck.rounds.is_empty() || !proof.comp_evals.is_empty() {
            return Err(TwistShoutError::Verify("unexpected rounds for d=1"));
        }
        let mu_inv = mus[0].inv().ok_or(TwistShoutError::Verify("zero mu"))?;
        if let Some(lin) = init_lin {
            return Ok((
                None,
                Some(vec![ZkVerifyOneHotClaim {
                    comp_idx: 0,
                    r_u: r_k.to_vec(),
                    r_j: r_js[0].to_vec(),
                    value_lin: lin.scale(mu_inv),
                }]),
            ));
        }
        return Ok((
            Some(vec![OneHotClaim {
                comp_idx: 0,
                r_u: r_k.to_vec(),
                r_j: r_js[0].to_vec(),
                value: initial_claim * mu_inv,
            }]),
            None,
        ));
    }

    if proof.comp_evals.len() != d {
        return Err(TwistShoutError::Verify("addr virt comp_evals len mismatch"));
    }
    if let Some(z) = zk.as_deref_mut() {
        let (r_jp, final_lin) = z
            .verify_sumcheck(&proof.sumcheck, init_lin.unwrap(), n, d + 1, transcript)
            .map_err(TwistShoutError::Verify)?;
        let clins = z
            .unblind_wires(&proof.comp_evals, b"av-comp-evals", transcript)
            .map_err(TwistShoutError::Verify)?;
        let mut w_eval = Gf128::ZERO;
        for (rj, &mu) in r_js.iter().zip(mus.iter()) {
            w_eval += mu * eq_eval(rj, &r_jp);
        }
        let prod_lin =
            mul_chain_verifier(&clins, z, transcript).map_err(TwistShoutError::Verify)?;
        z.assert_eq(&final_lin, &prod_lin.scale(w_eval));
        let zk_claims = (0..d)
            .map(|c| ZkVerifyOneHotClaim {
                comp_idx: c,
                r_u: r_k[c * c_bits..(c + 1) * c_bits].to_vec(),
                r_j: r_jp.clone(),
                value_lin: clins[c].clone(),
            })
            .collect();
        return Ok((None, Some(zk_claims)));
    }

    let (r_jp, final_claim) = verify_sumcheck(&proof.sumcheck, initial_claim, n, d + 1, transcript)
        .ok_or(TwistShoutError::Verify("addr virt sumcheck failed"))?;

    let mut w_eval = Gf128::ZERO;
    for (rj, &mu) in r_js.iter().zip(mus.iter()) {
        w_eval += mu * eq_eval(rj, &r_jp);
    }
    let mut prod = w_eval;
    for &ev in &proof.comp_evals {
        prod *= ev;
    }
    if final_claim != prod {
        return Err(TwistShoutError::Verify("addr virt final check failed"));
    }
    transcript.absorb_gf128_slice(b"av-comp-evals", &proof.comp_evals);

    Ok((
        Some(
            (0..d)
                .map(|c| OneHotClaim {
                    comp_idx: c,
                    r_u: r_k[c * c_bits..(c + 1) * c_bits].to_vec(),
                    r_j: r_jp.clone(),
                    value: proof.comp_evals[c],
                })
                .collect(),
        ),
        None,
    ))
}

// ============================================================================
// 3. Linear-Time Address-Bit Consistency Check (4-bit or 3-bit chunks -> MosaicPCS)
// ============================================================================

/// Tiny `c`-round sumcheck proving that `target_eval = sum_m sum_u w_m(u) * A_m(u, r_cyc)`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AddrBitsProof {
    pub sumcheck: SumcheckProof,
    /// `A_m(r_u, r_cyc)` for each one-hot component `m`.
    pub comp_evals: Vec<Gf128>,
}

/// Build the public `w_m(u)` weight table (`num_chunks x 2^c_bits`) for checking
/// bit-MLE at `r_bit` (length `log_addr_bits`) against `d` chunks of `c_bits` each
/// for `active_addr_bits` real address bits (upper bits `>= active_addr_bits` get weight 0!).
fn build_addr_bit_weights(
    r_bit: &[Gf128],
    d: usize,
    c_bits: usize,
    active_addr_bits: usize,
) -> Vec<Vec<Gf128>> {
    let eq_b = eq_table(r_bit);
    let w_size = 1usize << c_bits;
    let mut weights = vec![vec![Gf128::ZERO; w_size]; d];
    for m in 0..d {
        for u in 0..w_size {
            let mut acc = Gf128::ZERO;
            for t in 0..c_bits {
                let bit_pos = m * c_bits + t;
                if bit_pos < active_addr_bits && bit_pos < eq_b.len() && ((u >> t) & 1) != 0 {
                    acc += eq_b[bit_pos];
                }
            }
            weights[m][u] = acc;
        }
    }
    weights
}

/// Prove `sum_{p=0}^{P-1} eta^p * target_p == sum_{p,m,u} eta^p * w_m(u) * A_{p,m}(u, r_cyc)`
/// across `P` address ports (each with `d` components of `c_bits` bits).
pub fn prove_addr_bits_consistency(
    comp_digits: &[&[u8]], // length `P * d`
    num_ports: usize,
    d: usize,
    c_bits: usize,
    active_addr_bits: usize,
    r_bit: &[Gf128],
    r_cyc: &[Gf128],
    port_etas: &[Gf128],
    transcript: &mut Transcript,
) -> (AddrBitsProof, Vec<OneHotClaim>) {
    let (proof, claims, _) = prove_addr_bits_consistency_inner(
        comp_digits,
        num_ports,
        d,
        c_bits,
        active_addr_bits,
        r_bit,
        r_cyc,
        port_etas,
        None,
        None,
        transcript,
    );
    (proof, claims)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_addr_bits_consistency_inner(
    comp_digits: &[&[u8]], // length `P * d`
    num_ports: usize,
    d: usize,
    c_bits: usize,
    active_addr_bits: usize,
    r_bit: &[Gf128],
    r_cyc: &[Gf128],
    port_etas: &[Gf128],
    init_lin: Option<&ZkLinear>,
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (AddrBitsProof, Vec<OneHotClaim>, Option<Vec<ZkOneHotClaim>>) {
    assert!(
        num_ports > 0
            && d > 0
            && c_bits > 0
            && port_etas.len() == num_ports
            && r_bit.len() < usize::BITS as usize
            && d * c_bits <= active_addr_bits
            && d * c_bits <= (1usize << r_bit.len()),
        "invalid addr bits parameters"
    );
    let total_comps = num_ports * d;
    debug_assert_eq!(comp_digits.len(), total_comps);
    debug_assert_eq!(port_etas.len(), num_ports);
    let w_size = 1usize << c_bits;
    let t = comp_digits[0].len();

    let eq_cyc = eq_table(r_cyc);
    let hist = (0..t)
        .into_par_iter()
        .fold(
            || vec![[Gf128::ZERO; 16]; total_comps],
            |mut acc, j| {
                let w = eq_cyc[j];
                for c in 0..total_comps {
                    acc[c][comp_digits[c][j] as usize] += w;
                }
                acc
            },
        )
        .reduce(
            || vec![[Gf128::ZERO; 16]; total_comps],
            |mut a, b| {
                for c in 0..total_comps {
                    for u in 0..w_size {
                        a[c][u] += b[c][u];
                    }
                }
                a
            },
        );
    drop(eq_cyc);

    let weights = build_addr_bit_weights(r_bit, d, c_bits, active_addr_bits);
    let mut w_vecs: Vec<Vec<Gf128>> = Vec::with_capacity(total_comps);
    let mut a_vecs: Vec<Vec<Gf128>> = Vec::with_capacity(total_comps);
    for p in 0..num_ports {
        let eta = port_etas[p];
        for m in 0..d {
            let idx = p * d + m;
            w_vecs.push(weights[m].iter().map(|&v| v * eta).collect());
            a_vecs.push(hist[idx][..w_size].to_vec());
        }
    }

    // `c_bits`-round degree-2 sumcheck on `sum_u sum_c w_vecs[c][u] * a_vecs[c][u]`
    let mut masker = zk.as_deref_mut().map(|z| {
        let mut init_val = Gf128::ZERO;
        for c in 0..total_comps {
            init_val += Gf128::dot(&w_vecs[c], &a_vecs[c]);
        }
        z.begin_sumcheck(c_bits, 2, init_val, init_lin.unwrap(), transcript)
    });
    let mut rounds = Vec::with_capacity(c_bits);
    let mut r_u = Vec::with_capacity(c_bits);
    for round in 0..c_bits {
        let half = a_vecs[0].len() / 2;
        let mut c0 = Gf128::ZERO;
        let mut c2 = Gf128::ZERO;
        for c in 0..total_comps {
            let w = &w_vecs[c];
            let a = &a_vecs[c];
            for i in 0..half {
                let w0 = w[2 * i];
                let a0 = a[2 * i];
                c0 += w0 * a0;
                c2 += (w0 + w[2 * i + 1]) * (a0 + a[2 * i + 1]);
            }
        }
        let rp = RoundPoly {
            coeffs: vec![c0, c2],
        };
        let (sent_rp, rc) = ZkRoundMasker::opt_mask_round(masker.as_mut(), round, rp, transcript);
        rounds.push(sent_rp);
        r_u.push(rc);
        for c in 0..total_comps {
            fold_lsb_in_place(&mut w_vecs[c], rc);
            fold_lsb_in_place(&mut a_vecs[c], rc);
        }
    }

    let plain_final: Gf128 = (0..total_comps)
        .map(|c| w_vecs[c][0] * a_vecs[c][0])
        .fold(Gf128::ZERO, |a, b| a + b);
    let final_zv = masker.map(|m_sk| {
        zk.as_deref_mut()
            .unwrap()
            .finish_sumcheck(m_sk, &r_u, plain_final)
    });
    let comp_evals: Vec<Gf128> = a_vecs.iter().map(|a| a[0]).collect();
    let (comp_sent, comp_zvs) = if let Some(z) = zk {
        let (sent, zvs) = z.blind_wires(&comp_evals, b"ab-comp-evals", transcript);
        let mut rhs = ZkLinear::zero();
        for c in 0..total_comps {
            rhs.add_scaled_in_place(&zvs[c].lin, w_vecs[c][0]);
        }
        rhs.simplify();
        z.assert_eq(&final_zv.unwrap().lin, &rhs);
        (sent, Some(zvs))
    } else {
        transcript.absorb_gf128_slice(b"ab-comp-evals", &comp_evals);
        (comp_evals.clone(), None)
    };

    let claims = (0..total_comps)
        .map(|c| OneHotClaim {
            comp_idx: c,
            r_u: r_u.clone(),
            r_j: r_cyc.to_vec(),
            value: comp_evals[c],
        })
        .collect();
    let zk_claims = comp_zvs.map(|zvs| {
        (0..total_comps)
            .map(|c| ZkOneHotClaim {
                comp_idx: c,
                r_u: r_u.clone(),
                r_j: r_cyc.to_vec(),
                value: zvs[c].clone(),
            })
            .collect()
    });

    (
        AddrBitsProof {
            sumcheck: SumcheckProof { rounds },
            comp_evals: comp_sent,
        },
        claims,
        zk_claims,
    )
}

/// Statement-only verifier for `AddrBitsProof`.
pub fn verify_addr_bits_consistency(
    num_ports: usize,
    d: usize,
    c_bits: usize,
    active_addr_bits: usize,
    r_bit: &[Gf128],
    r_cyc: &[Gf128],
    port_etas: &[Gf128],
    initial_claim: Gf128,
    proof: &AddrBitsProof,
    transcript: &mut Transcript,
) -> Result<Vec<OneHotClaim>, TwistShoutError> {
    let (claims_opt, _) = verify_addr_bits_consistency_inner(
        num_ports,
        d,
        c_bits,
        active_addr_bits,
        r_bit,
        r_cyc,
        port_etas,
        initial_claim,
        None,
        proof,
        None,
        transcript,
    )?;
    Ok(claims_opt.unwrap())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_addr_bits_consistency_inner(
    num_ports: usize,
    d: usize,
    c_bits: usize,
    active_addr_bits: usize,
    r_bit: &[Gf128],
    r_cyc: &[Gf128],
    port_etas: &[Gf128],
    initial_claim: Gf128,
    init_lin: Option<&ZkLinear>,
    proof: &AddrBitsProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    transcript: &mut Transcript,
) -> Result<(Option<Vec<OneHotClaim>>, Option<Vec<ZkVerifyOneHotClaim>>), TwistShoutError> {
    if num_ports == 0
        || d == 0
        || c_bits == 0
        || port_etas.len() != num_ports
        || r_bit.len() >= usize::BITS as usize
        || d * c_bits > active_addr_bits
        || d * c_bits > (1usize << r_bit.len())
    {
        return Err(TwistShoutError::Verify("invalid addr bits parameters"));
    }
    let total_comps = num_ports * d;
    if proof.comp_evals.len() != total_comps {
        return Err(TwistShoutError::Verify("addr bits comp_evals len mismatch"));
    }
    if let Some(z) = zk.as_deref_mut() {
        let (r_u, final_lin) = z
            .verify_sumcheck(&proof.sumcheck, init_lin.unwrap(), c_bits, 2, transcript)
            .map_err(TwistShoutError::Verify)?;
        let clins = z
            .unblind_wires(&proof.comp_evals, b"ab-comp-evals", transcript)
            .map_err(TwistShoutError::Verify)?;
        let weights = build_addr_bit_weights(r_bit, d, c_bits, active_addr_bits);
        let mut rhs = ZkLinear::zero();
        for p in 0..num_ports {
            let eta = port_etas[p];
            for m in 0..d {
                let wm_ru = mle_eval(&weights[m], &r_u);
                rhs.add_scaled_in_place(&clins[p * d + m], eta * wm_ru);
            }
        }
        rhs.simplify();
        z.assert_eq(&final_lin, &rhs);
        let zk_claims = (0..total_comps)
            .map(|c| ZkVerifyOneHotClaim {
                comp_idx: c,
                r_u: r_u.clone(),
                r_j: r_cyc.to_vec(),
                value_lin: clins[c].clone(),
            })
            .collect();
        return Ok((None, Some(zk_claims)));
    }

    let (r_u, final_claim) = verify_sumcheck(&proof.sumcheck, initial_claim, c_bits, 2, transcript)
        .ok_or(TwistShoutError::Verify("addr bits sumcheck failed"))?;
    let weights = build_addr_bit_weights(r_bit, d, c_bits, active_addr_bits);
    let mut rhs = Gf128::ZERO;
    for p in 0..num_ports {
        let eta = port_etas[p];
        for m in 0..d {
            let wm_ru = mle_eval(&weights[m], &r_u);
            rhs += eta * wm_ru * proof.comp_evals[p * d + m];
        }
    }
    if final_claim != rhs {
        return Err(TwistShoutError::Verify("addr bits final check failed"));
    }
    transcript.absorb_gf128_slice(b"ab-comp-evals", &proof.comp_evals);

    Ok((
        Some(
            (0..total_comps)
                .map(|c| OneHotClaim {
                    comp_idx: c,
                    r_u: r_u.clone(),
                    r_j: r_cyc.to_vec(),
                    value: proof.comp_evals[c],
                })
                .collect(),
        ),
        None,
    ))
}

// ============================================================================
// 4. Linear-Time BinaryTwist (Registers AND RAM via Sparse-to-Dense Block Merge!)
// ============================================================================

/// Sparse active-cell record inside one time block of the linear-time RW sumcheck.
/// `is_const` fits inside existing 16-byte alignment padding (zero extra bytes!) and marks cells
/// whose 64-bit word value never mutated across the block (`val_folded == eval(start) == eval(end)`).
#[derive(Clone, Copy, Debug)]
struct SparseCellEntry {
    r_val: Gf128,
    val_folded: Gf128,
    start_word: u64,
    end_word: u64,
    cell: u32,
    is_const: bool,
}

/// Proof for one BinaryTwist memory instance (either Registers `K=64, p=2+1` or RAM `K=2^16, p=1`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BinaryTwistProof {
    /// For Registers (when `has_write_val_claim` is true): `Inc(r_bit, r_cyc)`.
    pub inc_at_rcyc: Option<Gf128>,
    /// `(n + a)`-round RW sumcheck (`n` cycle rounds deg-3 + `a` addr rounds deg-2).
    pub rw_cyc_proof: SumcheckProof,
    pub rw_addr_proof: SumcheckProof,
    /// `[port_0(r_k, r_j), ..., port_{P-1}(r_k, r_j)]` (for Reg: `[ra1, ra2, wa]`; for RAM: `[wa]`).
    pub rw_port_evals: Vec<Gf128>,
    /// `Val(r_bit, r_k, r_j)`.
    pub rw_val_eval: Gf128,
    /// `n`-round degree-3 Val-evaluation sumcheck (`sum_{j'} LT(j', r_j) * wa(r_k, j') * Inc(r_bit, j')`).
    pub val_eval_proof: SumcheckProof,
    /// `wa(r_k, r_jp)`.
    pub val_wa_eval: Gf128,
    /// `Inc(r_bit, r_jp)`.
    pub val_inc_eval: Gf128,
    /// Single batched address virtualization proof covering ALL address ports (and `wa` at `r_jp`)!
    pub port_virt_proof: AddrVirtProof,
    /// Frobenius one-hot + Row-Sum-1 proof covering ALL `P * d` address components!
    pub onehot_proof: OneHotProof,
}

/// Output claims emitted by BinaryTwist into MosaicPCS.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinaryTwistClaims {
    /// Committed one-hot claims (`comp_idx` in `0..num_addr_ports * d`).
    pub onehot_claims: Vec<OneHotClaim>,
    /// Committed 64-bit `Inc` word claims (1 for RAM, 2 for Reg).
    pub inc_claims: Vec<WordClaim>,
    /// Random address-evaluation point `r_k` (`addr_bits` elements) from Step 2.
    pub r_k: Vec<Gf128>,
}

/// Prover-side ZK claims emitted by BinaryTwist.
#[derive(Clone, Debug)]
pub struct BinaryTwistZkClaims {
    pub onehot_claims: Vec<ZkOneHotClaim>,
    pub inc_claims: Vec<ZkWordClaim>,
    pub r_k: Vec<Gf128>,
    pub m0_blinded: Option<(Gf128, ZkVal)>,
}

/// Verifier-side ZK claims emitted by BinaryTwist.
#[derive(Clone, Debug)]
pub struct BinaryTwistVerifyZkClaims {
    pub onehot_claims: Vec<ZkVerifyOneHotClaim>,
    pub inc_claims: Vec<ZkVerifyWordClaim>,
    pub r_k: Vec<Gf128>,
    pub m0_lin: Option<ZkLinear>,
}

/// Port address slice abstraction: supports zero-copy `&[u16]` (Registers) and `&[u32]` (28-bit RAM).
#[derive(Clone, Copy)]
pub enum PortAddrs<'a> {
    U16(&'a [u16]),
    U32(&'a [u32]),
}

impl<'a> PortAddrs<'a> {
    #[inline(always)]
    pub fn len(self) -> usize {
        match self {
            PortAddrs::U16(s) => s.len(),
            PortAddrs::U32(s) => s.len(),
        }
    }

    #[inline(always)]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    #[inline(always)]
    pub fn get(self, idx: usize) -> u32 {
        match self {
            PortAddrs::U16(s) => s[idx] as u32,
            PortAddrs::U32(s) => s[idx],
        }
    }
}

/// Configuration for one BinaryTwist memory instance.
#[derive(Clone, Copy, Debug)]
pub struct TwistConfig {
    pub addr_bits: usize,
    pub d: usize,
    pub c_bits: usize,
    /// Number of distinct committed address ports (`3` for Reg: `ra1, ra2, wa`; `1` for RAM: `wa`).
    /// The LAST port (`num_addr_ports - 1`) is ALWAYS the write port `wa`!
    pub num_addr_ports: usize,
    /// True for Registers (where the write port ALSO checks `rd_val = Val(wa) ^ Inc`!).
    pub has_write_val_claim: bool,
}

/// One self-contained sparse block chunk (`(entries, local_offsets)` where `offsets[0] == 0`).
/// Keeping chunks separate across rounds eliminates ALL cross-chunk flattening/memcpy and lets
/// `into_par_iter()` free each chunk as soon as it merges!
type SparseChunk = (Vec<SparseCellEntry>, Vec<u32>);

/// Build the chunked Round-1 sparse block representation directly from the execution trace
/// while computing Round 0 of the RW sumcheck on the fly!
///
/// Works uniformly for BOTH RAM (`num_addr_ports = 1`) and Registers (`num_addr_ports = 3`)!
#[allow(clippy::too_many_arguments)]
fn rw_round0_and_build_sparse(
    cfg: TwistConfig,
    port_addrs: &[PortAddrs<'_>], // length `num_addr_ports`; last one is `wa`!
    wa_old_words: &[u64],         // `Val(wa[j], j)` BEFORE cycle `j`'s write
    wa_inc_words: &[u64],         // `Inc[j]` XOR delta at cycle `j`
    port_read_words: &[&[u64]],   // length `num_addr_ports - 1`: `Val(ra_m[j], j)` BEFORE write
    port_betas: &[Gf128],         // length `num_addr_ports`
    bit_lut: &ByteBitLut,
    tau: &[Gf128],
    claim: &mut Gf128,
    eq_prefix: &mut Gf128,
    masker: Option<&mut ZkRoundMasker>,
    transcript: &mut Transcript,
) -> (RoundPoly, Gf128, Vec<SparseChunk>) {
    let n = tau.len();
    let t = 1usize << n;
    let half0 = t / 2;
    let p_cnt = cfg.num_addr_ports;
    let wa_port = p_cnt - 1;

    let tau_0 = tau[0];
    let need_q1_0 = tau_0.is_zero();
    let rem0 = &tau[1..];
    let lo_bits0 = rem0.len() / 2;
    let eq_lo0 = eq_table(&rem0[..lo_bits0]);
    let eq_hi0 = eq_table(&rem0[lo_bits0..]);
    let lo_mask0 = (1usize << lo_bits0) - 1;

    // Helper: build the <= `p_cnt` sorted unique cell entries for a single cycle `j`.
    let cycle_entries = |j: usize, out: &mut [(u32, Gf128, u64, u64); 4]| -> usize {
        let wa_cell = port_addrs[wa_port].get(j);
        let wa_old = wa_old_words[j];
        let wa_end = wa_old ^ wa_inc_words[j];

        // Push write port first
        out[0] = (wa_cell, port_betas[wa_port], wa_old, wa_end);
        let mut len = 1usize;

        // Push read ports (merging if same cell as an already-inserted port!)
        for m in 0..wa_port {
            let cell = port_addrs[m].get(j);
            let beta = port_betas[m];
            let mut found = false;
            for idx in 0..len {
                if out[idx].0 == cell {
                    out[idx].1 += beta;
                    found = true;
                    break;
                }
            }
            if !found {
                let rw = port_read_words[m][j];
                out[len] = (cell, beta, rw, rw);
                len += 1;
            }
        }
        // Tiny insertion sort (`len <= 3`) by `cell`
        for a in 1..len {
            let key = out[a];
            let mut b = a;
            while b > 0 && out[b - 1].0 > key.0 {
                out[b] = out[b - 1];
                b -= 1;
            }
            out[b] = key;
        }
        len
    };

    // Pass 1: Round 0 (q0, q1, q2) on the fly!
    let nc0 = half0.div_ceil(1024);
    let (q0, q1, q2) = (0..nc0)
        .into_par_iter()
        .map(|ci| {
            let start = ci * 1024;
            let end = (start + 1024).min(half0);
            let mut s0 = Gf128::ZERO;
            let mut s1 = Gf128::ZERO;
            let mut s2 = Gf128::ZERO;
            let mut e0_buf = [(0u32, Gf128::ZERO, 0u64, 0u64); 4];
            let mut e1_buf = [(0u32, Gf128::ZERO, 0u64, 0u64); 4];
            for i in start..end {
                let w = eq_lo0[i & lo_mask0] * eq_hi0[i >> lo_bits0];
                let l0 = cycle_entries(2 * i, &mut e0_buf);
                let l1 = cycle_entries(2 * i + 1, &mut e1_buf);
                let mut p0 = 0;
                let mut p1 = 0;
                let mut t0 = Gf128::ZERO;
                let mut t1 = Gf128::ZERO;
                let mut t2 = Gf128::ZERO;
                while p0 < l0 || p1 < l1 {
                    let take0 = p0 < l0 && (p1 == l1 || e0_buf[p0].0 <= e1_buf[p1].0);
                    let take1 = p1 < l1 && (p0 == l0 || e1_buf[p1].0 <= e0_buf[p0].0);
                    if take0 && take1 {
                        let a = e0_buf[p0];
                        let b = e1_buf[p1];
                        p0 += 1;
                        p1 += 1;
                        let v0 = bit_lut.eval_u64(a.2);
                        let v1 = if a.2 == b.2 {
                            v0
                        } else {
                            bit_lut.eval_u64(b.2)
                        };
                        let dr = a.1 + b.1;
                        let dv = v0 + v1;
                        t0 += a.1 * v0;
                        if !dv.is_zero() {
                            t2 += dr * dv;
                        }
                        if need_q1_0 {
                            t1 += a.1 * dv + dr * v0;
                        }
                    } else if take0 {
                        let a = e0_buf[p0];
                        p0 += 1;
                        let v0 = bit_lut.eval_u64(a.2);
                        t0 += a.1 * v0;
                        let v1 = if a.2 == a.3 {
                            v0
                        } else {
                            let v1 = bit_lut.eval_u64(a.3);
                            let dv = v0 + v1;
                            t2 += a.1 * dv;
                            v1
                        };
                        if need_q1_0 {
                            t1 += a.1 * v1;
                        }
                    } else {
                        // `r0 == 0` and `v0 == v1 == bv` -> `dv == 0`, so `t0` and `t2` are 0!
                        let b = e1_buf[p1];
                        p1 += 1;
                        if need_q1_0 {
                            t1 += b.1 * bit_lut.eval_u64(b.2);
                        }
                    }
                }
                s0 += w * t0;
                s2 += w * t2;
                if need_q1_0 {
                    s1 += w * t1;
                }
            }
            (s0, s1, s2)
        })
        .reduce(
            || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
            |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
        );

    let rp0 = crate::sumcheck::gruen_deg3_round(tau_0, *claim, *eq_prefix, q0, q2, q1);
    let (sent_rp0, r_ch) = ZkRoundMasker::opt_mask_round(masker, 0, rp0.clone(), transcript);
    let r_ch_1 = Gf128::ONE + r_ch;
    *claim = rp0.eval_at(*claim, r_ch);
    *eq_prefix *= Gf128::ONE + tau_0 + r_ch;

    // Pass 2: Build 64 independent power-of-2 sparse chunks directly (ZERO flattening/memcpy!).
    let num_chunks = 64usize.min(half0.max(1));
    let blocks_per_chunk = half0 / num_chunks;
    let chunks: Vec<SparseChunk> = (0..num_chunks)
        .into_par_iter()
        .map(|cid| {
            let start = cid * blocks_per_chunk;
            let end = start + blocks_per_chunk;
            let mut entries = Vec::with_capacity(blocks_per_chunk * p_cnt.max(2));
            let mut offsets = Vec::with_capacity(blocks_per_chunk + 1);
            offsets.push(0u32);
            let mut e0_buf = [(0u32, Gf128::ZERO, 0u64, 0u64); 4];
            let mut e1_buf = [(0u32, Gf128::ZERO, 0u64, 0u64); 4];
            for i in start..end {
                let l0 = cycle_entries(2 * i, &mut e0_buf);
                let l1 = cycle_entries(2 * i + 1, &mut e1_buf);
                let mut p0 = 0;
                let mut p1 = 0;
                while p0 < l0 || p1 < l1 {
                    let take0 = p0 < l0 && (p1 == l1 || e0_buf[p0].0 <= e1_buf[p1].0);
                    let take1 = p1 < l1 && (p0 == l0 || e1_buf[p1].0 <= e0_buf[p0].0);
                    if take0 && take1 {
                        let a = e0_buf[p0];
                        let b = e1_buf[p1];
                        p0 += 1;
                        p1 += 1;
                        let v0 = bit_lut.eval_u64(a.2);
                        let is_const = a.2 == a.3 && b.2 == b.3;
                        let val_folded = if a.2 == b.2 {
                            v0
                        } else {
                            let v1 = bit_lut.eval_u64(b.2);
                            v0 + r_ch * (v0 + v1)
                        };
                        entries.push(SparseCellEntry {
                            r_val: if a.1 == b.1 {
                                a.1
                            } else {
                                a.1 + r_ch * (a.1 + b.1)
                            },
                            val_folded,
                            start_word: a.2,
                            end_word: b.3,
                            cell: a.0,
                            is_const,
                        });
                    } else if take0 {
                        let a = e0_buf[p0];
                        p0 += 1;
                        let v0 = bit_lut.eval_u64(a.2);
                        let is_const = a.2 == a.3;
                        let val_folded = if is_const {
                            v0
                        } else {
                            let v1 = bit_lut.eval_u64(a.3);
                            v0 + r_ch * (v0 + v1)
                        };
                        entries.push(SparseCellEntry {
                            r_val: r_ch_1 * a.1,
                            val_folded,
                            start_word: a.2,
                            end_word: a.3,
                            cell: a.0,
                            is_const,
                        });
                    } else {
                        let b = e1_buf[p1];
                        p1 += 1;
                        let bv = bit_lut.eval_u64(b.2);
                        entries.push(SparseCellEntry {
                            r_val: r_ch * b.1,
                            val_folded: bv,
                            start_word: b.2,
                            end_word: b.3,
                            cell: b.0,
                            is_const: b.2 == b.3,
                        });
                    }
                }
                offsets.push(entries.len() as u32);
            }
            (entries, offsets)
        })
        .collect();

    (sent_rp0, r_ch, chunks)
}

/// Evaluate one sparse pair `(left, right)` contributing to `(t0, t1, t2)`.
#[inline(always)]
fn eval_sparse_pair(
    left: &[SparseCellEntry],
    right: &[SparseCellEntry],
    bit_lut: &ByteBitLut,
    need_q1: bool,
) -> (Gf128, Gf128, Gf128) {
    let mut i0 = 0;
    let mut i1 = 0;
    let mut t0 = Gf128::ZERO;
    let mut t1 = Gf128::ZERO;
    let mut t2 = Gf128::ZERO;
    while i0 < left.len() || i1 < right.len() {
        let take0 = i0 < left.len() && (i1 == right.len() || left[i0].cell <= right[i1].cell);
        let take1 = i1 < right.len() && (i0 == left.len() || right[i1].cell <= left[i0].cell);
        if take0 && take1 {
            let a = &left[i0];
            let b = &right[i1];
            i0 += 1;
            i1 += 1;
            t0 += a.r_val * a.val_folded;
            if a.is_const && b.is_const {
                if need_q1 {
                    t1 += (a.r_val + b.r_val) * a.val_folded;
                }
            } else {
                let dr = a.r_val + b.r_val;
                let dv = a.val_folded + b.val_folded;
                if !dv.is_zero() {
                    t2 += dr * dv;
                }
                if need_q1 {
                    t1 += a.r_val * dv + dr * a.val_folded;
                }
            }
        } else if take0 {
            let a = &left[i0];
            i0 += 1;
            let p0 = a.r_val * a.val_folded;
            t0 += p0;
            if a.is_const {
                if need_q1 {
                    t1 += p0;
                }
            } else {
                let v1 = bit_lut.eval_u64(a.end_word);
                let dv = a.val_folded + v1;
                if !dv.is_zero() {
                    t2 += a.r_val * dv;
                }
                if need_q1 {
                    t1 += a.r_val * v1;
                }
            }
        } else {
            let b = &right[i1];
            i1 += 1;
            if b.is_const {
                if need_q1 {
                    t1 += b.r_val * b.val_folded;
                }
            } else {
                let v0 = bit_lut.eval_u64(b.start_word);
                let dv = v0 + b.val_folded;
                if !dv.is_zero() {
                    t2 += b.r_val * dv;
                }
                if need_q1 {
                    t1 += b.r_val * v0;
                }
            }
        }
    }
    (t0, t1, t2)
}

/// Merge one sparse pair `(left, right)` into `out_e` at challenge `r_ch`.
#[inline(always)]
fn merge_sparse_pair(
    left: &[SparseCellEntry],
    right: &[SparseCellEntry],
    bit_lut: &ByteBitLut,
    r_ch: Gf128,
    r_ch_1: Gf128,
    out_e: &mut Vec<SparseCellEntry>,
) {
    let mut i0 = 0;
    let mut i1 = 0;
    while i0 < left.len() || i1 < right.len() {
        let take0 = i0 < left.len() && (i1 == right.len() || left[i0].cell <= right[i1].cell);
        let take1 = i1 < right.len() && (i0 == left.len() || right[i1].cell <= left[i0].cell);
        if take0 && take1 {
            let a = &left[i0];
            let b = &right[i1];
            i0 += 1;
            i1 += 1;
            let both_const = a.is_const && b.is_const;
            out_e.push(SparseCellEntry {
                r_val: a.r_val + r_ch * (a.r_val + b.r_val),
                val_folded: if both_const || a.val_folded == b.val_folded {
                    a.val_folded
                } else {
                    a.val_folded + r_ch * (a.val_folded + b.val_folded)
                },
                start_word: a.start_word,
                end_word: b.end_word,
                cell: a.cell,
                is_const: both_const,
            });
        } else if take0 {
            let a = &left[i0];
            i0 += 1;
            let val_folded = if a.is_const {
                a.val_folded
            } else {
                let v1 = bit_lut.eval_u64(a.end_word);
                if a.val_folded == v1 {
                    a.val_folded
                } else {
                    a.val_folded + r_ch * (a.val_folded + v1)
                }
            };
            out_e.push(SparseCellEntry {
                r_val: r_ch_1 * a.r_val,
                val_folded,
                start_word: a.start_word,
                end_word: a.end_word,
                cell: a.cell,
                is_const: a.is_const,
            });
        } else {
            let b = &right[i1];
            i1 += 1;
            let val_folded = if b.is_const {
                b.val_folded
            } else {
                let v0 = bit_lut.eval_u64(b.start_word);
                if v0 == b.val_folded {
                    v0
                } else {
                    v0 + r_ch * (v0 + b.val_folded)
                }
            };
            out_e.push(SparseCellEntry {
                r_val: r_ch * b.r_val,
                val_folded,
                start_word: b.start_word,
                end_word: b.end_word,
                cell: b.cell,
                is_const: b.is_const,
            });
        }
    }
}

/// One chunked sparse cycle round: ZERO cross-chunk flattening or memcpy!
/// Each chunk merges its own pairs in parallel and immediately drops its old buffer.
#[allow(clippy::too_many_arguments)]
fn rw_sparse_round_chunked(
    chunks: Vec<SparseChunk>,
    bit_lut: &ByteBitLut,
    round_idx: usize,
    tau_i: Gf128,
    rem_tau: &[Gf128],
    claim: &mut Gf128,
    eq_prefix: &mut Gf128,
    masker: Option<&mut ZkRoundMasker>,
    transcript: &mut Transcript,
) -> (RoundPoly, Gf128, Vec<SparseChunk>) {
    let bpc = chunks[0].1.len() - 1;
    let need_q1 = tau_i.is_zero();
    let lo_bits = rem_tau.len() / 2;
    let eq_lo = eq_table(&rem_tau[..lo_bits]);
    let eq_hi = eq_table(&rem_tau[lo_bits..]);
    let lo_mask = (1usize << lo_bits) - 1;

    if bpc >= 2 {
        let pairs_per_chunk = bpc / 2;
        let eval_chunk = |(cid, (entries, offsets)): (usize, &SparseChunk)| {
            let p_base = cid * pairs_per_chunk;
            let mut s0 = Gf128::ZERO;
            let mut s1 = Gf128::ZERO;
            let mut s2 = Gf128::ZERO;
            for dp in 0..pairs_per_chunk {
                let p = p_base + dp;
                let w = eq_lo[p & lo_mask] * eq_hi[p >> lo_bits];
                let left = &entries[offsets[2 * dp] as usize..offsets[2 * dp + 1] as usize];
                let right = &entries[offsets[2 * dp + 1] as usize..offsets[2 * dp + 2] as usize];
                let (t0, t1, t2) = eval_sparse_pair(left, right, bit_lut, need_q1);
                s0 += w * t0;
                s2 += w * t2;
                if need_q1 {
                    s1 += w * t1;
                }
            }
            (s0, s1, s2)
        };

        let (q0, q1, q2) = if chunks.len() * pairs_per_chunk >= 512 {
            chunks.par_iter().enumerate().map(eval_chunk).reduce(
                || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
            )
        } else {
            chunks.iter().enumerate().map(eval_chunk).fold(
                (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
            )
        };

        let rp = crate::sumcheck::gruen_deg3_round(tau_i, *claim, *eq_prefix, q0, q2, q1);
        let (sent_rp, r_ch) =
            ZkRoundMasker::opt_mask_round(masker, round_idx, rp.clone(), transcript);
        let r_ch_1 = Gf128::ONE + r_ch;
        *claim = rp.eval_at(*claim, r_ch);
        *eq_prefix *= Gf128::ONE + tau_i + r_ch;

        let merge_one = |(entries, offsets): SparseChunk| -> SparseChunk {
            let mut out_e = Vec::with_capacity(entries.len());
            let mut out_o = Vec::with_capacity(pairs_per_chunk + 1);
            out_o.push(0u32);
            for dp in 0..pairs_per_chunk {
                let left = &entries[offsets[2 * dp] as usize..offsets[2 * dp + 1] as usize];
                let right = &entries[offsets[2 * dp + 1] as usize..offsets[2 * dp + 2] as usize];
                merge_sparse_pair(left, right, bit_lut, r_ch, r_ch_1, &mut out_e);
                out_o.push(out_e.len() as u32);
            }
            (out_e, out_o)
        };

        let next_chunks = if chunks.len() * pairs_per_chunk >= 256 {
            chunks.into_par_iter().map(merge_one).collect()
        } else {
            chunks.into_iter().map(merge_one).collect()
        };
        (sent_rp, r_ch, next_chunks)
    } else {
        // `bpc == 1`: pair adjacent single-block chunks (`chunks.len() <= 64`).
        let half = chunks.len() / 2;
        let mut q0 = Gf128::ZERO;
        let mut q1 = Gf128::ZERO;
        let mut q2 = Gf128::ZERO;
        for p in 0..half {
            let w = eq_lo[p & lo_mask] * eq_hi[p >> lo_bits];
            let (t0, t1, t2) =
                eval_sparse_pair(&chunks[2 * p].0, &chunks[2 * p + 1].0, bit_lut, need_q1);
            q0 += w * t0;
            q2 += w * t2;
            if need_q1 {
                q1 += w * t1;
            }
        }
        let rp = crate::sumcheck::gruen_deg3_round(tau_i, *claim, *eq_prefix, q0, q2, q1);
        let (sent_rp, r_ch) =
            ZkRoundMasker::opt_mask_round(masker, round_idx, rp.clone(), transcript);
        let r_ch_1 = Gf128::ONE + r_ch;
        *claim = rp.eval_at(*claim, r_ch);
        *eq_prefix *= Gf128::ONE + tau_i + r_ch;

        let mut next_chunks = Vec::with_capacity(half);
        let mut it = chunks.into_iter();
        for _ in 0..half {
            let (l, _) = it.next().unwrap();
            let (r, _) = it.next().unwrap();
            let mut out_e = Vec::with_capacity(l.len() + r.len());
            merge_sparse_pair(&l, &r, bit_lut, r_ch, r_ch_1, &mut out_e);
            let len = out_e.len() as u32;
            next_chunks.push((out_e, vec![0u32, len]));
        }
        (sent_rp, r_ch, next_chunks)
    }
}

/// Convert chunked sparse blocks `(num_blocks, K)` into exact dense `(r_dense, v_dense)` arrays
/// (`len = num_blocks * K`), filling untouched cells from `initial_mem`!
/// Caller must ensure `num_blocks * k_size` is bounded (e.g. `<= 1 << 21`).
fn sparse_to_dense_chunked(
    chunks: &[SparseChunk],
    k_size: usize,
    initial_mem: &SparseInitialRam,
    bit_lut: &ByteBitLut,
) -> (Vec<Gf128>, Vec<Gf128>) {
    let num_blocks: usize = chunks.iter().map(|(_, o)| o.len() - 1).sum();
    let mut r_dense = vec![Gf128::ZERO; num_blocks * k_size];
    let mut v_dense = vec![Gf128::ZERO; num_blocks * k_size];
    let mut cur_val = vec![Gf128::ZERO; k_size];
    for &(idx, w) in &initial_mem.entries {
        if (idx as usize) < k_size {
            cur_val[idx as usize] = bit_lut.eval_u64(w);
        }
    }

    let mut gb = 0usize;
    for (entries, offsets) in chunks {
        for b in 0..offsets.len() - 1 {
            let base = gb * k_size;
            v_dense[base..base + k_size].copy_from_slice(&cur_val);
            let blk = &entries[offsets[b] as usize..offsets[b + 1] as usize];
            for e in blk {
                let k = e.cell as usize;
                r_dense[base + k] = e.r_val;
                v_dense[base + k] = e.val_folded;
                cur_val[k] = if e.is_const {
                    e.val_folded
                } else {
                    bit_lut.eval_u64(e.end_word)
                };
            }
            gb += 1;
        }
    }
    (r_dense, v_dense)
}

#[allow(clippy::too_many_arguments)]
fn prove_sparse_addr_sumcheck(
    chunks: Vec<SparseChunk>,
    initial_mem: &SparseInitialRam,
    bit_lut: &ByteBitLut,
    addr_bits: usize,
    plain_init: Option<Gf128>,
    init_lin: Option<&ZkLinear>,
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (SumcheckProof, Vec<Gf128>, Gf128, Option<ZkVal>) {
    // Flatten single-block sparse entries (1 block remains after all `n` cycle rounds).
    let touched = if chunks.len() == 1 {
        chunks.into_iter().next().unwrap().0
    } else {
        chunks
            .into_iter()
            .flat_map(|(e, _)| e.into_iter())
            .collect()
    };

    // Merge sorted `touched` with sorted `initial_mem.entries` into `(cell, r_val, v_val)`.
    let init = &initial_mem.entries;
    let mut items: Vec<(u32, Gf128, Gf128)> = Vec::with_capacity(touched.len() + init.len());
    let (mut i0, mut i1) = (0usize, 0usize);
    while i0 < touched.len() || i1 < init.len() {
        let take0 = i0 < touched.len() && (i1 == init.len() || touched[i0].cell <= init[i1].0);
        let take1 = i1 < init.len() && (i0 == touched.len() || init[i1].0 <= touched[i0].cell);
        if take0 && take1 {
            // `touched[i0].val_folded` already includes `initial_mem` at `cell`!
            items.push((touched[i0].cell, touched[i0].r_val, touched[i0].val_folded));
            i0 += 1;
            i1 += 1;
        } else if take0 {
            items.push((touched[i0].cell, touched[i0].r_val, touched[i0].val_folded));
            i0 += 1;
        } else {
            items.push((init[i1].0, Gf128::ZERO, bit_lut.eval_u64(init[i1].1)));
            i1 += 1;
        }
    }
    drop(touched);

    let mut masker = zk.as_deref_mut().map(|z| {
        z.begin_sumcheck(
            addr_bits,
            2,
            plain_init.unwrap(),
            init_lin.unwrap(),
            transcript,
        )
    });
    let mut rounds = Vec::with_capacity(addr_bits);
    let mut r_k = Vec::with_capacity(addr_bits);

    for round_idx in 0..addr_bits {
        let rem_bits = addr_bits - round_idx;
        if rem_bits <= 15 && (1usize << rem_bits) <= items.len().saturating_mul(3) {
            let dense_len = 1usize << rem_bits;
            let mut r_dense = vec![Gf128::ZERO; dense_len];
            let mut v_dense = vec![Gf128::ZERO; dense_len];
            for (idx, rv, vv) in items {
                r_dense[idx as usize] = rv;
                v_dense[idx as usize] = vv;
            }
            prove_product2_with_opt_masker(
                &mut r_dense,
                &mut v_dense,
                round_idx,
                addr_bits,
                masker.as_mut(),
                &mut rounds,
                &mut r_k,
                transcript,
            );
            let final_zv = masker.map(|m_sk| {
                zk.as_deref_mut()
                    .unwrap()
                    .finish_sumcheck(m_sk, &r_k, r_dense[0] * v_dense[0])
            });
            return (SumcheckProof { rounds }, r_k, v_dense[0], final_zv);
        }

        let mut c0 = Gf128::ZERO;
        let mut c2 = Gf128::ZERO;
        let len = items.len();
        let mut i = 0usize;
        while i < len {
            let cell = items[i].0;
            let pair_odd = cell | 1;
            if (cell & 1) == 0 && i + 1 < len && items[i + 1].0 == pair_odd {
                let r0 = items[i].1;
                let v0 = items[i].2;
                let r1 = items[i + 1].1;
                let v1 = items[i + 1].2;
                c0 += r0 * v0;
                c2 += (r0 + r1) * (v0 + v1);
                i += 2;
            } else if (cell & 1) == 0 {
                let p = items[i].1 * items[i].2;
                c0 += p;
                c2 += p;
                i += 1;
            } else {
                c2 += items[i].1 * items[i].2;
                i += 1;
            }
        }

        let rp = RoundPoly {
            coeffs: vec![c0, c2],
        };
        let (sent_rp, rc) =
            ZkRoundMasker::opt_mask_round(masker.as_mut(), round_idx, rp, transcript);
        let rc1 = Gf128::ONE + rc;
        rounds.push(sent_rp);
        r_k.push(rc);

        let mut write = 0usize;
        let mut i = 0usize;
        while i < len {
            let cell = items[i].0;
            let pair_odd = cell | 1;
            let parent = cell >> 1;
            if (cell & 1) == 0 && i + 1 < len && items[i + 1].0 == pair_odd {
                let r0 = items[i].1;
                let v0 = items[i].2;
                let r1 = items[i + 1].1;
                let v1 = items[i + 1].2;
                items[write] = (parent, r0 + rc * (r0 + r1), v0 + rc * (v0 + v1));
                write += 1;
                i += 2;
            } else if (cell & 1) == 0 {
                items[write] = (parent, rc1 * items[i].1, rc1 * items[i].2);
                write += 1;
                i += 1;
            } else {
                items[write] = (parent, rc * items[i].1, rc * items[i].2);
                write += 1;
                i += 1;
            }
        }
        items.truncate(write);
    }

    let (rw_r_eval, rw_val_eval) = items
        .first()
        .map(|x| (x.1, x.2))
        .unwrap_or((Gf128::ZERO, Gf128::ZERO));
    let final_zv = masker.map(|m_sk| {
        zk.unwrap()
            .finish_sumcheck(m_sk, &r_k, rw_r_eval * rw_val_eval)
    });
    (SumcheckProof { rounds }, r_k, rw_val_eval, final_zv)
}

/// Prove one complete BinaryTwist instance (Registers OR RAM)!
///
/// Arguments:
/// - `port_addrs`: `num_addr_ports` slices of length `T` (last one is `wa`).
/// - `comp_digits`: `num_addr_ports * d` slices of length `T` (one-hot digit per cycle in `0..2^c`).
/// - `port_read_words`: `num_addr_ports - 1` slices of length `T` (`Val(ra_m[j], j)`).
/// - `wa_old_words`: length `T` (`Val(wa[j], j)` before write).
/// - `wa_inc_words`: length `T` (`Inc[j]` XOR delta).
/// - `initial_mem`: sparse `M_0` (empty treated as all-zero, e.g. for Registers).
/// - `r_bit`: 6-var bit point from Virtual Spartan.
/// - `r_cyc`: `n`-var cycle point from Virtual Spartan.
/// - `port_claims`: claimed MLE values at `(r_bit, r_cyc)` for each port (for Reg: `[reg_rs1, reg_rs2, reg_rd]`; for RAM: `[ram_old]`).
#[allow(clippy::too_many_arguments)]
pub fn prove_binary_twist(
    cfg: TwistConfig,
    port_addrs: &[PortAddrs<'_>],
    comp_digits: &[&[u8]],
    port_read_words: &[&[u64]],
    wa_old_words: &[u64],
    wa_inc_words: &[u64],
    initial_mem: &SparseInitialRam,
    r_bit: &[Gf128],
    r_cyc: &[Gf128],
    port_claims: &[Gf128],
    transcript: &mut Transcript,
) -> (BinaryTwistProof, BinaryTwistClaims) {
    let (proof, claims, _) = prove_binary_twist_inner(
        cfg,
        port_addrs,
        comp_digits,
        port_read_words,
        wa_old_words,
        wa_inc_words,
        initial_mem,
        r_bit,
        r_cyc,
        port_claims,
        None,
        false,
        None,
        transcript,
    );
    (proof, claims)
}

/// Prove one complete BinaryTwist instance with optional shared ZK prover context.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_binary_twist_inner(
    cfg: TwistConfig,
    port_addrs: &[PortAddrs<'_>],
    comp_digits: &[&[u8]],
    port_read_words: &[&[u64]],
    wa_old_words: &[u64],
    wa_inc_words: &[u64],
    initial_mem: &SparseInitialRam,
    r_bit: &[Gf128],
    r_cyc: &[Gf128],
    port_claims: &[Gf128],
    port_lins: Option<&[ZkLinear]>,
    blind_m0: bool,
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (
    BinaryTwistProof,
    BinaryTwistClaims,
    Option<BinaryTwistZkClaims>,
) {
    let n = r_cyc.len();
    let t = 1usize << n;
    let k_size = 1usize << cfg.addr_bits;
    let p_cnt = cfg.num_addr_ports;
    let wa_port = p_cnt - 1;
    debug_assert_eq!(port_addrs.len(), p_cnt);
    debug_assert_eq!(comp_digits.len(), p_cnt * cfg.d);
    debug_assert_eq!(port_read_words.len(), p_cnt - 1);
    debug_assert_eq!(port_claims.len(), p_cnt);
    debug_assert_eq!(zk.is_some(), port_lins.is_some());

    let eq_bit = eq_table(r_bit);
    let bit_lut = ByteBitLut::from_weights(&eq_bit);

    let mut inc_claims = Vec::with_capacity(2);
    let mut zk_inc_claims = Vec::with_capacity(2);
    let mut adj_port_claims = port_claims.to_vec();
    let mut adj_port_lins: Vec<ZkLinear> = port_lins.map(|l| l.to_vec()).unwrap_or_default();

    // For Registers (`has_write_val_claim`), subtract `Inc(r_bit, r_cyc)` from `reg_rd` claim!
    let inc_at_rcyc = if cfg.has_write_val_claim {
        let eq_c = eq_table(r_cyc);
        let nc_t = t.div_ceil(1024);
        let v_inc = (0..nc_t)
            .into_par_iter()
            .map(|ci| {
                let start = ci * 1024;
                let end = (start + 1024).min(t);
                let mut acc = Gf128::ZERO;
                for j in start..end {
                    let w = wa_inc_words[j];
                    if w != 0 {
                        acc += eq_c[j] * bit_lut.eval_u64(w);
                    }
                }
                acc
            })
            .reduce(|| Gf128::ZERO, |a, b| a + b);
        drop(eq_c);
        adj_port_claims[wa_port] += v_inc;
        let sent_v_inc = if let Some(z) = zk.as_deref_mut() {
            let (vb, zv) = z.blind_wire(v_inc, b"twist-inc-rcyc", transcript);
            adj_port_lins[wa_port].add_scaled_in_place(&zv.lin, Gf128::ONE);
            zk_inc_claims.push(ZkWordClaim {
                r_bit: r_bit.to_vec(),
                r_j: r_cyc.to_vec(),
                value: zv,
            });
            vb
        } else {
            transcript.absorb_gf128(b"twist-inc-rcyc", v_inc);
            inc_claims.push(WordClaim {
                r_bit: r_bit.to_vec(),
                r_j: r_cyc.to_vec(),
                value: v_inc,
            });
            v_inc
        };
        Some(sent_v_inc)
    } else {
        None
    };

    // Sample port batching weights `[1, beta, beta^2, ...]`
    let beta = if p_cnt > 1 {
        transcript.challenge_gf128()
    } else {
        Gf128::ONE
    };
    let mut port_betas = Vec::with_capacity(p_cnt);
    let mut bpow = Gf128::ONE;
    for _ in 0..p_cnt {
        port_betas.push(bpow);
        bpow *= beta;
    }

    let mut rw_claim = Gf128::ZERO;
    for m in 0..p_cnt {
        rw_claim += port_betas[m] * adj_port_claims[m];
    }

    let mut rw_masker = zk.as_deref_mut().map(|z| {
        let mut rw_init_lin = ZkLinear::zero();
        for m in 0..p_cnt {
            rw_init_lin.add_scaled_in_place(&adj_port_lins[m], port_betas[m]);
        }
        z.begin_sumcheck(n, 3, rw_claim, &rw_init_lin, transcript)
    });

    let prof = std::env::var_os("MAGNETAR_PROFILE_ALL").is_some();
    let t_p0 = std::time::Instant::now();
    // --- Step 1: Linear-Time Sparse-to-Dense RW Cycle Sumcheck (`n` rounds, Gruen deg-3) ---
    let mut rw_cyc_rounds = Vec::with_capacity(n);
    let mut r_j = Vec::with_capacity(n);
    let mut eq_prefix = Gf128::ONE;

    let (rp0, r0, mut sp_chunks) = rw_round0_and_build_sparse(
        cfg,
        port_addrs,
        wa_old_words,
        wa_inc_words,
        port_read_words,
        &port_betas,
        &bit_lut,
        r_cyc,
        &mut rw_claim,
        &mut eq_prefix,
        rw_masker.as_mut(),
        transcript,
    );
    rw_cyc_rounds.push(rp0);
    r_j.push(r0);

    let mut dense_state: Option<(Vec<Gf128>, Vec<Gf128>)> = None;

    for round in 1..n {
        let num_blocks = 1usize << (n - round);
        // Switch from sparse to dense once `num_blocks * K` is compact (`<= 1 << 21`, 32 MiB/vec)
        // and comparable to the active sparse entry count!
        if dense_state.is_none() && num_blocks * k_size <= (1usize << 21) {
            let active_entries: usize = sp_chunks.iter().map(|(e, _)| e.len()).sum();
            if num_blocks * k_size <= active_entries.saturating_mul(3).max(k_size) {
                let (rd, vd) = sparse_to_dense_chunked(&sp_chunks, k_size, initial_mem, &bit_lut);
                sp_chunks = Vec::new();
                dense_state = Some((rd, vd));
            }
        }

        let tau_i = r_cyc[round];
        let rem = &r_cyc[round + 1..];

        if let Some((ref mut r_d, ref mut v_d)) = dense_state {
            let half = num_blocks / 2;
            let need_q1 = tau_i.is_zero();
            let lo_bits = rem.len() / 2;
            let eq_lo = eq_table(&rem[..lo_bits]);
            let eq_hi = eq_table(&rem[lo_bits..]);
            let lo_mask = (1usize << lo_bits) - 1;

            let eval_dense = |range: std::ops::Range<usize>| {
                let mut s0 = Gf128::ZERO;
                let mut s1 = Gf128::ZERO;
                let mut s2 = Gf128::ZERO;
                if !need_q1 {
                    for p in range {
                        let w = eq_lo[p & lo_mask] * eq_hi[p >> lo_bits];
                        let b0 = (2 * p) * k_size;
                        let b1 = b0 + k_size;
                        let (t0, t2) = Gf128::product2_sum_disjoint(
                            &r_d[b0..b0 + k_size],
                            &r_d[b1..b1 + k_size],
                            &v_d[b0..b0 + k_size],
                            &v_d[b1..b1 + k_size],
                        );
                        s0 += w * t0;
                        s2 += w * t2;
                    }
                } else {
                    for p in range {
                        let w = eq_lo[p & lo_mask] * eq_hi[p >> lo_bits];
                        let b0 = (2 * p) * k_size;
                        let b1 = (2 * p + 1) * k_size;
                        let mut t0 = Gf128::ZERO;
                        let mut t1 = Gf128::ZERO;
                        let mut t2 = Gf128::ZERO;
                        for k in 0..k_size {
                            let r0 = r_d[b0 + k];
                            let r1 = r_d[b1 + k];
                            if r0.is_zero() && r1.is_zero() {
                                continue;
                            }
                            let v0 = v_d[b0 + k];
                            let v1 = v_d[b1 + k];
                            let dr = r0 + r1;
                            let dv = v0 + v1;
                            t0 += r0 * v0;
                            t2 += dr * dv;
                            t1 += r0 * dv + dr * v0;
                        }
                        s0 += w * t0;
                        s2 += w * t2;
                        s1 += w * t1;
                    }
                }
                (s0, s1, s2)
            };

            let (q0, q1, q2) = if half * k_size >= 16384 && half >= 4 {
                let chunk_b = (half / 32).max(1);
                let nc = half.div_ceil(chunk_b);
                (0..nc)
                    .into_par_iter()
                    .map(|c| eval_dense(c * chunk_b..((c + 1) * chunk_b).min(half)))
                    .reduce(
                        || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                        |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                    )
            } else {
                eval_dense(0..half)
            };

            let rp = crate::sumcheck::gruen_deg3_round(tau_i, rw_claim, eq_prefix, q0, q2, q1);
            let (sent_rp, rc) =
                ZkRoundMasker::opt_mask_round(rw_masker.as_mut(), round, rp.clone(), transcript);
            rw_claim = rp.eval_at(rw_claim, rc);
            eq_prefix *= Gf128::ONE + tau_i + rc;
            rw_cyc_rounds.push(sent_rp);
            r_j.push(rc);

            // Fold dense blocks `(2*p, 2*p+1)` in-place via `fold_lsb_in_place`-style dyadic zero-alloc parallel pass!
            let fx_rc = FixedGf128::new(rc);
            if half * k_size >= 32_768 && half >= 4 {
                let base_p = (16_384 / k_size).max(1).min(half);
                for p in 0..base_p {
                    let dst = p * k_size;
                    let s0 = (2 * p) * k_size;
                    let s1 = s0 + k_size;
                    for k in 0..k_size {
                        let ra = r_d[s0 + k];
                        let rb = r_d[s1 + k];
                        r_d[dst + k] = if ra.is_zero() && rb.is_zero() {
                            Gf128::ZERO
                        } else {
                            ra + fx_rc.mul(ra + rb)
                        };
                        let va = v_d[s0 + k];
                        let vb = v_d[s1 + k];
                        v_d[dst + k] = if va == vb {
                            va
                        } else {
                            va + fx_rc.mul(va + vb)
                        };
                    }
                }
                let mut sp = base_p;
                while sp < half {
                    let end_p = (sp * 2).min(half);
                    let cnt_p = end_p - sp;
                    let (r_left, r_right) = r_d.split_at_mut(2 * sp * k_size);
                    let (v_left, v_right) = v_d.split_at_mut(2 * sp * k_size);
                    let nr_all = &mut r_left[sp * k_size..end_p * k_size];
                    let nv_all = &mut v_left[sp * k_size..end_p * k_size];
                    let sr_all = &r_right[..2 * cnt_p * k_size];
                    let sv_all = &v_right[..2 * cnt_p * k_size];
                    let blocks_per_chunk = (2048 / k_size).max(1);
                    let chunk_elems = blocks_per_chunk * k_size;
                    nr_all
                        .par_chunks_mut(chunk_elems)
                        .zip(nv_all.par_chunks_mut(chunk_elems))
                        .enumerate()
                        .for_each(|(cid, (nr, nv))| {
                            let p_base = cid * blocks_per_chunk;
                            let p_cnt_c = nr.len() / k_size;
                            for dp in 0..p_cnt_c {
                                let p = p_base + dp;
                                let dst = dp * k_size;
                                let s0 = (2 * p) * k_size;
                                let s1 = s0 + k_size;
                                for k in 0..k_size {
                                    let ra = sr_all[s0 + k];
                                    let rb = sr_all[s1 + k];
                                    nr[dst + k] = if ra.is_zero() && rb.is_zero() {
                                        Gf128::ZERO
                                    } else {
                                        ra + fx_rc.mul(ra + rb)
                                    };
                                    let va = sv_all[s0 + k];
                                    let vb = sv_all[s1 + k];
                                    nv[dst + k] = if va == vb {
                                        va
                                    } else {
                                        va + fx_rc.mul(va + vb)
                                    };
                                }
                            }
                        });
                    sp = end_p;
                }
                r_d.truncate(half * k_size);
                v_d.truncate(half * k_size);
            } else {
                for p in 0..half {
                    let dst = p * k_size;
                    let s0 = (2 * p) * k_size;
                    let s1 = (2 * p + 1) * k_size;
                    for k in 0..k_size {
                        let ra = r_d[s0 + k];
                        let rb = r_d[s1 + k];
                        r_d[dst + k] = if ra.is_zero() && rb.is_zero() {
                            Gf128::ZERO
                        } else {
                            ra + fx_rc.mul(ra + rb)
                        };
                        let va = v_d[s0 + k];
                        let vb = v_d[s1 + k];
                        v_d[dst + k] = if va == vb {
                            va
                        } else {
                            va + fx_rc.mul(va + vb)
                        };
                    }
                }
                r_d.truncate(half * k_size);
                v_d.truncate(half * k_size);
            }
        } else {
            let (rp, rc, next_chunks) = rw_sparse_round_chunked(
                std::mem::take(&mut sp_chunks),
                &bit_lut,
                round,
                tau_i,
                rem,
                &mut rw_claim,
                &mut eq_prefix,
                rw_masker.as_mut(),
                transcript,
            );
            rw_cyc_rounds.push(rp);
            r_j.push(rc);
            sp_chunks = next_chunks;
        }
    }

    let rw_cyc_final_zv = rw_masker.map(|m_sk| {
        zk.as_deref_mut()
            .unwrap()
            .finish_sumcheck(m_sk, &r_j, rw_claim)
    });

    let eq_inv = eq_eval(r_cyc, &r_j).inv().unwrap();
    let addr_claim_plain = rw_claim * eq_inv;
    let addr_claim_lin = rw_cyc_final_zv.as_ref().map(|z| z.lin.scale(eq_inv));

    // --- Step 2: `a`-round Address Sumcheck (dense when compact, sparse when K > 2^18) ---
    let (rw_addr_proof, r_k, rw_val_eval, addr_final_zv) = match dense_state {
        Some((mut r_final, mut v_final)) => {
            drop(sp_chunks);
            let (rounds, rk, final_zv) = prove_product2_rounds_opt(
                &mut r_final,
                &mut v_final,
                cfg.addr_bits,
                Some(addr_claim_plain),
                addr_claim_lin.as_ref(),
                zk.as_deref_mut(),
                transcript,
            );
            (SumcheckProof { rounds }, rk, v_final[0], final_zv)
        }
        None if k_size <= (1usize << 18) && cfg.addr_bits <= 18 => {
            let (mut r_final, mut v_final) =
                sparse_to_dense_chunked(&sp_chunks, k_size, initial_mem, &bit_lut);
            drop(sp_chunks);
            let (rounds, rk, final_zv) = prove_product2_rounds_opt(
                &mut r_final,
                &mut v_final,
                cfg.addr_bits,
                Some(addr_claim_plain),
                addr_claim_lin.as_ref(),
                zk.as_deref_mut(),
                transcript,
            );
            (SumcheckProof { rounds }, rk, v_final[0], final_zv)
        }
        None => prove_sparse_addr_sumcheck(
            sp_chunks,
            initial_mem,
            &bit_lut,
            cfg.addr_bits,
            Some(addr_claim_plain),
            addr_claim_lin.as_ref(),
            zk.as_deref_mut(),
            transcript,
        ),
    };

    // Evaluate each distinct port's full address `A_p(r_k, r_j)`.
    // For small tables (`k_size <= 256`, e.g. Registers), run ONE zero-mul L1 histogram pass!
    let eq_rk = SplitEqLookup::new(&r_k);
    let eq_rj = eq_table(&r_j);
    let rw_port_evals: Vec<Gf128> = if k_size <= 256 {
        let SplitEqLookup::Flat(ref eq_rk_flat) = eq_rk else {
            unreachable!()
        };
        let nc_h = t.div_ceil(8192);
        let hist = (0..nc_h)
            .into_par_iter()
            .map(|ci| {
                let start = ci * 8192;
                let end = (start + 8192).min(t);
                let mut h = vec![Gf128::ZERO; p_cnt * k_size];
                for j in start..end {
                    let w = eq_rj[j];
                    for p in 0..p_cnt {
                        h[p * k_size + port_addrs[p].get(j) as usize] += w;
                    }
                }
                h
            })
            .reduce(
                || vec![Gf128::ZERO; p_cnt * k_size],
                |mut a, b| {
                    Gf128::xor_assign_slice(&mut a, &b);
                    a
                },
            );
        (0..p_cnt)
            .map(|p| Gf128::dot(&hist[p * k_size..(p + 1) * k_size], eq_rk_flat))
            .collect()
    } else {
        let nc_h = t.div_ceil(2048);
        (0..p_cnt)
            .map(|p| {
                let addrs = port_addrs[p];
                (0..nc_h)
                    .into_par_iter()
                    .map(|ci| {
                        let start = ci * 2048;
                        let end = (start + 2048).min(t);
                        let mut acc = Gf128::ZERO;
                        for j in start..end {
                            acc += eq_rj[j] * eq_rk.get(addrs.get(j) as usize);
                        }
                        acc
                    })
                    .reduce(|| Gf128::ZERO, |a, b| a + b)
            })
            .collect()
    };
    drop(eq_rj);

    let (sent_rw_port_evals, rw_port_zvs, sent_rw_val_eval, rw_val_zv) = if let Some(z) =
        zk.as_deref_mut()
    {
        let (sent_ports, port_zvs) = z.blind_wires(&rw_port_evals, b"twist-rw-ports", transcript);
        let (sent_val, val_zv) = z.blind_wire(rw_val_eval, b"twist-rw-val", transcript);
        let mut r_comb_zv = ZkVal::zero();
        for m in 0..p_cnt {
            r_comb_zv.val += port_zvs[m].val * port_betas[m];
            r_comb_zv
                .lin
                .add_scaled_in_place(&port_zvs[m].lin, port_betas[m]);
        }
        let rw_prod = z.prove_product(&r_comb_zv, &val_zv, transcript);
        z.assert_eq(&addr_final_zv.unwrap().lin, &rw_prod.lin);
        (sent_ports, port_zvs, sent_val, Some(val_zv))
    } else {
        transcript.absorb_gf128_slice(b"twist-rw-ports", &rw_port_evals);
        transcript.absorb_gf128(b"twist-rw-val", rw_val_eval);
        (rw_port_evals.clone(), Vec::new(), rw_val_eval, None)
    };

    let t_p1 = std::time::Instant::now();
    // --- Step 3: Linear-Time Val-Evaluation Sumcheck (`n` rounds, deg-3 via `{0, inf, X}`!) ---
    // `rw_val_eval + M_0(r_bit, r_k) = sum_{j'} LT(j', r_j) * wa(r_k, j') * Inc(r_bit, j')`
    let m0_eval = if initial_mem.is_empty() {
        Gf128::ZERO
    } else {
        let mut acc = Gf128::ZERO;
        for &(k, w) in &initial_mem.entries {
            acc += eq_rk.get(k as usize) * bit_lut.eval_u64(w);
        }
        acc
    };
    let mut val_claim = rw_val_eval + m0_eval;

    let mut m0_blinded = None;
    let mut val_masker = if let Some(z) = zk.as_deref_mut() {
        let val_init_lin = if blind_m0 {
            let (sent_m0, m0_zv) = z.blind_wire(m0_eval, b"twist-m0-blind", transcript);
            let lin = rw_val_zv.unwrap().lin.add(&m0_zv.lin);
            m0_blinded = Some((sent_m0, m0_zv));
            lin
        } else {
            rw_val_zv.unwrap().lin.add(&ZkLinear::public(m0_eval))
        };
        Some(z.begin_sumcheck(n, 3, val_claim, &val_init_lin, transcript))
    } else {
        None
    };

    let mut lt_arr = lt_table(&r_j);
    let wa_addrs = port_addrs[wa_port];
    let half0 = t / 2;

    let mut val_rounds = Vec::with_capacity(n);
    let mut r_jp = Vec::with_capacity(n);

    // Round 0 fused on the fly (zero-skip on `inc == 0` + `{0, inf, X}` with `mul_x`!)
    let nc_v0 = half0.div_ceil(1024);
    let (p0_0, px_0, pinf_0) = (0..nc_v0)
        .into_par_iter()
        .map(|ci| {
            let start = ci * 1024;
            let end = (start + 1024).min(half0);
            let mut s0 = Gf128::ZERO;
            let mut sx = Gf128::ZERO;
            let mut sinf = Gf128::ZERO;
            for i in start..end {
                let w_inc0 = wa_inc_words[2 * i];
                let w_inc1 = wa_inc_words[2 * i + 1];
                if w_inc0 == 0 && w_inc1 == 0 {
                    continue;
                }
                let i0 = bit_lut.eval_u64(w_inc0);
                let di = i0 + bit_lut.eval_u64(w_inc1);
                let l0 = lt_arr[2 * i];
                let dl = l0 + lt_arr[2 * i + 1];
                let w0 = eq_rk.get(wa_addrs.get(2 * i) as usize);
                let dw = w0 + eq_rk.get(wa_addrs.get(2 * i + 1) as usize);
                s0 += (l0 * w0) * i0;
                sinf += (dl * dw) * di;
                sx += ((l0 + dl.mul_x()) * (w0 + dw.mul_x())) * (i0 + di.mul_x());
            }
            (s0, sx, sinf)
        })
        .reduce(
            || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
            |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
        );
    let vrp0 = RoundPoly::from_claim_evals_and_inf(val_claim, p0_0, &[Gf128(2)], &[px_0], pinf_0);
    let (sent_vrp0, vr0) =
        ZkRoundMasker::opt_mask_round(val_masker.as_mut(), 0, vrp0.clone(), transcript);
    val_claim = vrp0.eval_at(val_claim, vr0);
    val_rounds.push(sent_vrp0);
    r_jp.push(vr0);

    fold_lsb_in_place(&mut lt_arr, vr0);
    let mut wa_arr = vec![Gf128::ZERO; half0];
    let mut inc_arr = vec![Gf128::ZERO; half0];
    (wa_arr.par_chunks_mut(1024), inc_arr.par_chunks_mut(1024))
        .into_par_iter()
        .enumerate()
        .for_each(|(blk, (cw, ci))| {
            let base = blk * 1024;
            for k in 0..cw.len() {
                let i = base + k;
                let w0 = eq_rk.get(wa_addrs.get(2 * i) as usize);
                let w1 = eq_rk.get(wa_addrs.get(2 * i + 1) as usize);
                cw[k] = w0 + vr0 * (w0 + w1);
                let w_inc0 = wa_inc_words[2 * i];
                let w_inc1 = wa_inc_words[2 * i + 1];
                if w_inc0 != 0 || w_inc1 != 0 {
                    let i0 = bit_lut.eval_u64(w_inc0);
                    let i1 = bit_lut.eval_u64(w_inc1);
                    ci[k] = i0 + vr0 * (i0 + i1);
                }
            }
        });
    drop(eq_rk);

    for r_idx in 1..n {
        let half = lt_arr.len() / 2;
        let eval_c = |range: std::ops::Range<usize>| {
            let mut s0 = Gf128::ZERO;
            let mut sx = Gf128::ZERO;
            let mut sinf = Gf128::ZERO;
            for i in range {
                let i0 = inc_arr[2 * i];
                let i1 = inc_arr[2 * i + 1];
                if i0.is_zero() && i1.is_zero() {
                    continue;
                }
                let di = i0 + i1;
                let l0 = lt_arr[2 * i];
                let dl = l0 + lt_arr[2 * i + 1];
                let w0 = wa_arr[2 * i];
                let dw = w0 + wa_arr[2 * i + 1];
                s0 += (l0 * w0) * i0;
                sinf += (dl * dw) * di;
                sx += ((l0 + dl.mul_x()) * (w0 + dw.mul_x())) * (i0 + di.mul_x());
            }
            (s0, sx, sinf)
        };
        let (p0, px, pinf) = if half >= 4096 {
            let nc = half.div_ceil(1024);
            (0..nc)
                .into_par_iter()
                .map(|ci| eval_c(ci * 1024..((ci + 1) * 1024).min(half)))
                .reduce(
                    || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                    |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                )
        } else {
            eval_c(0..half)
        };
        let rp = RoundPoly::from_claim_evals_and_inf(val_claim, p0, &[Gf128(2)], &[px], pinf);
        let (sent_rp, rc) =
            ZkRoundMasker::opt_mask_round(val_masker.as_mut(), r_idx, rp.clone(), transcript);
        val_claim = rp.eval_at(val_claim, rc);
        val_rounds.push(sent_rp);
        r_jp.push(rc);
        fold_lsb_in_place(&mut lt_arr, rc);
        fold_lsb_in_place(&mut wa_arr, rc);
        fold_lsb_in_place(&mut inc_arr, rc);
    }

    let val_wa_eval = wa_arr[0];
    let val_inc_eval = inc_arr[0];
    let val_plain_final = lt_arr[0] * val_wa_eval * val_inc_eval;
    drop(lt_arr);
    drop(wa_arr);
    drop(inc_arr);

    let val_final_zv = val_masker.map(|m_sk| {
        zk.as_deref_mut()
            .unwrap()
            .finish_sumcheck(m_sk, &r_jp, val_plain_final)
    });

    let (sent_val_wa_eval, val_wa_zv, sent_val_inc_eval) = if let Some(z) = zk.as_deref_mut() {
        let (sent_wa, wa_zv) = z.blind_wire(val_wa_eval, b"twist-val-wa", transcript);
        let (sent_inc, inc_zv) = z.blind_wire(val_inc_eval, b"twist-val-inc", transcript);
        let wa_inc_prod = z.prove_product(&wa_zv, &inc_zv, transcript);
        let lt_val = lt_eval(&r_jp, &r_j);
        z.assert_eq(&val_final_zv.unwrap().lin, &wa_inc_prod.lin.scale(lt_val));
        zk_inc_claims.push(ZkWordClaim {
            r_bit: r_bit.to_vec(),
            r_j: r_jp.clone(),
            value: inc_zv,
        });
        (sent_wa, Some(wa_zv), sent_inc)
    } else {
        transcript.absorb_gf128(b"twist-val-wa", val_wa_eval);
        transcript.absorb_gf128(b"twist-val-inc", val_inc_eval);
        inc_claims.push(WordClaim {
            r_bit: r_bit.to_vec(),
            r_j: r_jp.clone(),
            value: val_inc_eval,
        });
        (val_wa_eval, None, val_inc_eval)
    };

    let t_p2 = std::time::Instant::now();
    // --- Step 4: Single Batched Address Virtualization covering ALL ports! ---
    let (port_virt_proof, mut onehot_claims, zk_virt_oh) = if p_cnt == 1 {
        let mu_wa = transcript.challenge_gf128();
        let wa_comb = rw_port_evals[0] + mu_wa * val_wa_eval;
        let wa_comb_lin = val_wa_zv.as_ref().map(|wz| {
            let mut l = rw_port_zvs[0].lin.clone();
            l.add_scaled_in_place(&wz.lin, mu_wa);
            l
        });
        prove_addr_virtualization_inner(
            comp_digits,
            cfg.c_bits,
            &r_k,
            &[&r_j, &r_jp],
            &[Gf128::ONE, mu_wa],
            wa_comb,
            wa_comb_lin.as_ref(),
            zk.as_deref_mut(),
            transcript,
        )
    } else {
        let port_lams = transcript.challenge_vec(p_cnt);
        let mu_wa = transcript.challenge_gf128();
        let mut mpv_claim = mu_wa * val_wa_eval;
        for p in 0..p_cnt {
            mpv_claim += port_lams[p] * rw_port_evals[p];
        }
        let mpv_lin = val_wa_zv.as_ref().map(|wz| {
            let mut l = wz.lin.scale(mu_wa);
            for p in 0..p_cnt {
                l.add_scaled_in_place(&rw_port_zvs[p].lin, port_lams[p]);
            }
            l
        });
        prove_multi_port_virt_inner(
            comp_digits,
            p_cnt,
            cfg.d,
            cfg.c_bits,
            &r_k,
            &r_j,
            &r_jp,
            &port_lams,
            mu_wa,
            mpv_claim,
            mpv_lin.as_ref(),
            zk.as_deref_mut(),
            transcript,
        )
    };

    let t_p3 = std::time::Instant::now();
    // --- Step 5: Frobenius One-Hot Collision + Row-Sum-1 on ALL `P * d` components ---
    let (onehot_proof, oh_claims, zk_batch_oh) =
        prove_onehot_batch_inner(comp_digits, cfg.c_bits, n, zk.as_deref_mut(), transcript);
    onehot_claims.extend(oh_claims);
    let t_p4 = std::time::Instant::now();
    if prof {
        eprintln!(
            "    [twist p={} K={}] rw={:.1}ms val={:.1}ms virt={:.1}ms onehot={:.1}ms",
            p_cnt,
            k_size,
            (t_p1 - t_p0).as_secs_f64() * 1e3,
            (t_p2 - t_p1).as_secs_f64() * 1e3,
            (t_p3 - t_p2).as_secs_f64() * 1e3,
            (t_p4 - t_p3).as_secs_f64() * 1e3,
        );
    }

    let zk_claims = if let (Some(mut v_oh), Some(b_oh)) = (zk_virt_oh, zk_batch_oh) {
        v_oh.extend(b_oh);
        Some(BinaryTwistZkClaims {
            onehot_claims: v_oh,
            inc_claims: zk_inc_claims,
            r_k: r_k.clone(),
            m0_blinded,
        })
    } else {
        None
    };

    let proof = BinaryTwistProof {
        inc_at_rcyc,
        rw_cyc_proof: SumcheckProof {
            rounds: rw_cyc_rounds,
        },
        rw_addr_proof,
        rw_port_evals: sent_rw_port_evals,
        rw_val_eval: sent_rw_val_eval,
        val_eval_proof: SumcheckProof { rounds: val_rounds },
        val_wa_eval: sent_val_wa_eval,
        val_inc_eval: sent_val_inc_eval,
        port_virt_proof,
        onehot_proof,
    };

    (
        proof,
        BinaryTwistClaims {
            onehot_claims,
            inc_claims,
            r_k,
        },
        zk_claims,
    )
}

/// Statement-only verifier for `BinaryTwistProof`!
pub fn verify_binary_twist(
    cfg: TwistConfig,
    initial_mem: &SparseInitialRam,
    r_bit: &[Gf128],
    r_cyc: &[Gf128],
    port_claims: &[Gf128],
    proof: &BinaryTwistProof,
    transcript: &mut Transcript,
) -> Result<BinaryTwistClaims, TwistShoutError> {
    verify_binary_twist_with_m0_eval(
        cfg,
        Some(initial_mem),
        None,
        r_bit,
        r_cyc,
        port_claims,
        proof,
        transcript,
    )
}

/// Statement-only verifier for `BinaryTwistProof` supporting a dynamic `m0_resolver`
/// `(r_bit, r_k) -> M_0(r_bit, r_k)` (used by chained multi-segment continuations).
#[allow(clippy::too_many_arguments)]
pub fn verify_binary_twist_with_m0_eval(
    cfg: TwistConfig,
    initial_mem: Option<&SparseInitialRam>,
    m0_resolver: Option<&mut dyn FnMut(&[Gf128], &[Gf128]) -> Result<Gf128, TwistShoutError>>,
    r_bit: &[Gf128],
    r_cyc: &[Gf128],
    port_claims: &[Gf128],
    proof: &BinaryTwistProof,
    transcript: &mut Transcript,
) -> Result<BinaryTwistClaims, TwistShoutError> {
    let (claims, _) = verify_binary_twist_with_m0_eval_inner(
        cfg,
        initial_mem,
        m0_resolver,
        r_bit,
        r_cyc,
        port_claims,
        None,
        proof,
        None,
        transcript,
    )?;
    Ok(claims)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_binary_twist_with_m0_eval_inner(
    cfg: TwistConfig,
    initial_mem: Option<&SparseInitialRam>,
    mut m0_resolver: Option<&mut dyn FnMut(&[Gf128], &[Gf128]) -> Result<Gf128, TwistShoutError>>,
    r_bit: &[Gf128],
    r_cyc: &[Gf128],
    port_claims: &[Gf128],
    port_lins: Option<&[ZkLinear]>,
    proof: &BinaryTwistProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    transcript: &mut Transcript,
) -> Result<(BinaryTwistClaims, Option<BinaryTwistVerifyZkClaims>), TwistShoutError> {
    if cfg.num_addr_ports == 0
        || cfg.d == 0
        || cfg.c_bits == 0
        || cfg.d > MAX_AV_D
        || cfg.addr_bits != cfg.d * cfg.c_bits
        || cfg.addr_bits >= usize::BITS as usize
        || r_bit.len() != 6
    {
        return Err(TwistShoutError::Verify(
            "invalid twist config or input lengths",
        ));
    }
    if m0_resolver.is_none() {
        let mem = initial_mem.ok_or(TwistShoutError::Verify("missing initial_mem"))?;
        if mem.validate(cfg.addr_bits).is_err() {
            return Err(TwistShoutError::Verify("invalid initial_mem"));
        }
    }
    let n = r_cyc.len();
    let p_cnt = cfg.num_addr_ports;
    let wa_port = p_cnt - 1;
    if port_claims.len() != p_cnt || proof.rw_port_evals.len() != p_cnt {
        return Err(TwistShoutError::Verify("twist port count mismatch"));
    }
    if zk.is_some() != port_lins.is_some() {
        return Err(TwistShoutError::Verify("twist zk context/lins mismatch"));
    }
    if let Some(pl) = port_lins {
        if pl.len() != p_cnt {
            return Err(TwistShoutError::Verify(
                "twist zk port_lins length mismatch",
            ));
        }
    }

    let mut inc_claims = Vec::with_capacity(2);
    let mut zk_inc_claims = Vec::with_capacity(2);
    let mut adj_port_claims = port_claims.to_vec();
    let mut adj_port_lins: Vec<ZkLinear> = port_lins.map(|l| l.to_vec()).unwrap_or_default();

    if cfg.has_write_val_claim {
        let v_inc = proof
            .inc_at_rcyc
            .ok_or(TwistShoutError::Verify("missing inc_at_rcyc"))?;
        if let Some(z) = zk.as_deref_mut() {
            let inc_lin = z
                .unblind_wire(v_inc, b"twist-inc-rcyc", transcript)
                .map_err(TwistShoutError::Verify)?;
            adj_port_lins[wa_port].add_scaled_in_place(&inc_lin, Gf128::ONE);
            zk_inc_claims.push(ZkVerifyWordClaim {
                r_bit: r_bit.to_vec(),
                r_j: r_cyc.to_vec(),
                value_lin: inc_lin,
            });
        } else {
            transcript.absorb_gf128(b"twist-inc-rcyc", v_inc);
            adj_port_claims[wa_port] += v_inc;
            inc_claims.push(WordClaim {
                r_bit: r_bit.to_vec(),
                r_j: r_cyc.to_vec(),
                value: v_inc,
            });
        }
    } else if proof.inc_at_rcyc.is_some() {
        return Err(TwistShoutError::Verify("unexpected inc_at_rcyc"));
    }

    let beta = if p_cnt > 1 {
        transcript.challenge_gf128()
    } else {
        Gf128::ONE
    };
    let mut port_betas = Vec::with_capacity(p_cnt);
    let mut bpow = Gf128::ONE;
    for _ in 0..p_cnt {
        port_betas.push(bpow);
        bpow *= beta;
    }

    let mut rw_claim = Gf128::ZERO;
    for m in 0..p_cnt {
        rw_claim += port_betas[m] * adj_port_claims[m];
    }

    // Step 1 & Step 2: RW cycle sumcheck + RW address sumcheck
    let (r_j, cyc_final_plain, cyc_final_lin) = if let Some(z) = zk.as_deref_mut() {
        let mut rw_init_lin = ZkLinear::zero();
        for m in 0..p_cnt {
            rw_init_lin.add_scaled_in_place(&adj_port_lins[m], port_betas[m]);
        }
        let (rj, f_lin) = z
            .verify_sumcheck(&proof.rw_cyc_proof, &rw_init_lin, n, 3, transcript)
            .map_err(TwistShoutError::Verify)?;
        (rj, Gf128::ZERO, Some(f_lin))
    } else {
        let (rj, f_plain) = verify_sumcheck(&proof.rw_cyc_proof, rw_claim, n, 3, transcript)
            .ok_or(TwistShoutError::Verify("twist rw cycle sumcheck failed"))?;
        (rj, f_plain, None)
    };

    let eq_inv = eq_eval(r_cyc, &r_j)
        .inv()
        .ok_or(TwistShoutError::Verify("zero eq(r_cyc, r_j)"))?;
    let addr_claim = cyc_final_plain * eq_inv;
    let addr_claim_lin = cyc_final_lin.map(|l| l.scale(eq_inv));

    let (r_k, addr_final_plain, addr_final_lin) = if let Some(z) = zk.as_deref_mut() {
        let (rk, f_lin) = z
            .verify_sumcheck(
                &proof.rw_addr_proof,
                addr_claim_lin.as_ref().unwrap(),
                cfg.addr_bits,
                2,
                transcript,
            )
            .map_err(TwistShoutError::Verify)?;
        (rk, Gf128::ZERO, Some(f_lin))
    } else {
        let (rk, f_plain) = verify_sumcheck(
            &proof.rw_addr_proof,
            addr_claim,
            cfg.addr_bits,
            2,
            transcript,
        )
        .ok_or(TwistShoutError::Verify("twist rw addr sumcheck failed"))?;
        (rk, f_plain, None)
    };

    let (rw_port_lins, rw_val_lin) = if let Some(z) = zk.as_deref_mut() {
        let port_lins = z
            .unblind_wires(&proof.rw_port_evals, b"twist-rw-ports", transcript)
            .map_err(TwistShoutError::Verify)?;
        let val_lin = z
            .unblind_wire(proof.rw_val_eval, b"twist-rw-val", transcript)
            .map_err(TwistShoutError::Verify)?;
        let mut r_comb_lin = ZkLinear::zero();
        for m in 0..p_cnt {
            r_comb_lin.add_scaled_in_place(&port_lins[m], port_betas[m]);
        }
        let prod_lin = z
            .verify_product(&r_comb_lin, &val_lin, transcript)
            .map_err(TwistShoutError::Verify)?;
        z.assert_eq(addr_final_lin.as_ref().unwrap(), &prod_lin);
        (port_lins, Some(val_lin))
    } else {
        let mut r_comb = Gf128::ZERO;
        for m in 0..p_cnt {
            r_comb += port_betas[m] * proof.rw_port_evals[m];
        }
        if addr_final_plain != r_comb * proof.rw_val_eval {
            return Err(TwistShoutError::Verify("twist rw final check failed"));
        }
        transcript.absorb_gf128_slice(b"twist-rw-ports", &proof.rw_port_evals);
        transcript.absorb_gf128(b"twist-rw-val", proof.rw_val_eval);
        (Vec::new(), None)
    };

    // Step 3: Val-evaluation sumcheck (`O(|initial_mem.entries|)` sparse evaluation or resolver!)
    let has_m0_override = m0_resolver.is_some();
    let m0_eval = if let Some(resolver) = m0_resolver.as_deref_mut() {
        resolver(r_bit, &r_k)?
    } else {
        let mem = initial_mem.unwrap();
        if mem.is_empty() {
            Gf128::ZERO
        } else {
            let eq_bit = eq_table(r_bit);
            let bit_lut = ByteBitLut::from_weights(&eq_bit);
            mem.eval_mle(&bit_lut, &r_k)
        }
    };

    let mut m0_lin_out = None;
    let (r_jp, val_wa_lin) = if let Some(z) = zk.as_deref_mut() {
        let val_init_lin = if has_m0_override {
            let m0_lin = z
                .unblind_wire(m0_eval, b"twist-m0-blind", transcript)
                .map_err(TwistShoutError::Verify)?;
            let lin = rw_val_lin.unwrap().add(&m0_lin);
            m0_lin_out = Some(m0_lin);
            lin
        } else {
            rw_val_lin.unwrap().add(&ZkLinear::public(m0_eval))
        };
        let (rjp, val_final_lin) = z
            .verify_sumcheck(&proof.val_eval_proof, &val_init_lin, n, 3, transcript)
            .map_err(TwistShoutError::Verify)?;
        let wa_lin = z
            .unblind_wire(proof.val_wa_eval, b"twist-val-wa", transcript)
            .map_err(TwistShoutError::Verify)?;
        let inc_lin = z
            .unblind_wire(proof.val_inc_eval, b"twist-val-inc", transcript)
            .map_err(TwistShoutError::Verify)?;
        let wa_inc_prod = z
            .verify_product(&wa_lin, &inc_lin, transcript)
            .map_err(TwistShoutError::Verify)?;
        z.assert_eq(&val_final_lin, &wa_inc_prod.scale(lt_eval(&rjp, &r_j)));
        zk_inc_claims.push(ZkVerifyWordClaim {
            r_bit: r_bit.to_vec(),
            r_j: rjp.clone(),
            value_lin: inc_lin,
        });
        (rjp, Some(wa_lin))
    } else {
        let val_sc_claim = proof.rw_val_eval + m0_eval;
        let (rjp, val_final) =
            verify_sumcheck(&proof.val_eval_proof, val_sc_claim, n, 3, transcript)
                .ok_or(TwistShoutError::Verify("twist val-eval sumcheck failed"))?;
        let expected_val = lt_eval(&rjp, &r_j) * proof.val_wa_eval * proof.val_inc_eval;
        if val_final != expected_val {
            return Err(TwistShoutError::Verify("twist val-eval final check failed"));
        }
        transcript.absorb_gf128(b"twist-val-wa", proof.val_wa_eval);
        transcript.absorb_gf128(b"twist-val-inc", proof.val_inc_eval);
        inc_claims.push(WordClaim {
            r_bit: r_bit.to_vec(),
            r_j: rjp.clone(),
            value: proof.val_inc_eval,
        });
        (rjp, None)
    };

    // Step 4: Single batched address virtualization covering ALL ports
    let (virt_plain, virt_zk) = if p_cnt == 1 {
        let mu_wa = transcript.challenge_gf128();
        let wa_comb = proof.rw_port_evals[0] + mu_wa * proof.val_wa_eval;
        let wa_comb_lin = val_wa_lin.as_ref().map(|wl| {
            let mut l = rw_port_lins[0].clone();
            l.add_scaled_in_place(wl, mu_wa);
            l
        });
        verify_addr_virtualization_inner(
            cfg.d,
            cfg.c_bits,
            &r_k,
            &[&r_j, &r_jp],
            &[Gf128::ONE, mu_wa],
            wa_comb,
            wa_comb_lin.as_ref(),
            &proof.port_virt_proof,
            zk.as_deref_mut(),
            transcript,
        )?
    } else {
        let port_lams = transcript.challenge_vec(p_cnt);
        let mu_wa = transcript.challenge_gf128();
        let mut mpv_claim = mu_wa * proof.val_wa_eval;
        for p in 0..p_cnt {
            mpv_claim += port_lams[p] * proof.rw_port_evals[p];
        }
        let mpv_lin = val_wa_lin.as_ref().map(|wl| {
            let mut l = wl.scale(mu_wa);
            for p in 0..p_cnt {
                l.add_scaled_in_place(&rw_port_lins[p], port_lams[p]);
            }
            l
        });
        verify_multi_port_virt_inner(
            p_cnt,
            cfg.d,
            cfg.c_bits,
            &r_k,
            &r_j,
            &r_jp,
            &port_lams,
            mu_wa,
            mpv_claim,
            mpv_lin.as_ref(),
            &proof.port_virt_proof,
            zk.as_deref_mut(),
            transcript,
        )?
    };

    // Step 5: Frobenius One-Hot + Row-Sum-1
    let (batch_plain, batch_zk) = verify_onehot_batch_inner(
        p_cnt * cfg.d,
        cfg.c_bits,
        n,
        &proof.onehot_proof,
        zk.as_deref_mut(),
        transcript,
    )?;

    let mut onehot_claims = virt_plain.unwrap_or_default();
    if let Some(b) = batch_plain {
        onehot_claims.extend(b);
    }

    let zk_claims = if let (Some(mut v_oh), Some(b_oh)) = (virt_zk, batch_zk) {
        v_oh.extend(b_oh);
        Some(BinaryTwistVerifyZkClaims {
            onehot_claims: v_oh,
            inc_claims: zk_inc_claims,
            r_k: r_k.clone(),
            m0_lin: m0_lin_out,
        })
    } else {
        None
    };

    Ok((
        BinaryTwistClaims {
            onehot_claims,
            inc_claims,
            r_k,
        },
        zk_claims,
    ))
}

// ============================================================================
// 5. Batched BinaryShout for Bytecode ROM (Paper §4.3, §5.4)
// ============================================================================

/// One group of public ROM table evaluations sharing the same cycle point `r_j`.
#[derive(Clone, Debug)]
pub struct ShoutGroup {
    pub r_j: Vec<Gf128>,
    /// Public table `val_table[0..K_rom]` (already batched over columns sharing `r_j`).
    pub val_table: Vec<Gf128>,
    /// Claimed scalar `sum_{k} val_table[k] * fetch(k, r_j)`.
    pub claim: Gf128,
}

/// Proof for batched BinaryShout authenticating arbitrarily many bytecode claims across
/// multiple cycle points with ONE `a_rom`-round sumcheck + ONE address virtualization!
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BinaryShoutProof {
    /// `a_rom`-round degree-2 sumcheck over `k in {0,1}^{a_rom}`.
    pub read_proof: SumcheckProof,
    /// `fetch(r_k, r_j^(g))` for each group `g in 0..G`.
    pub group_fetch_evals: Vec<Gf128>,
    /// Single batched `d`-component address virtualization over all `G` cycle points!
    pub addr_virt_proof: AddrVirtProof,
    /// Frobenius one-hot + Row-Sum-1 proof on `fetch_0..fetch_{d-1}`.
    pub onehot_proof: OneHotProof,
}

/// Prove batched BinaryShout across `groups`, returning `(proof, claims, lams, r_k)`.
pub fn prove_binary_shout_ext(
    mpc: &[u32],
    comp_digits: &[&[u8]],
    rom_addr_bits: usize,
    c_bits: usize,
    groups: &[ShoutGroup],
    transcript: &mut Transcript,
) -> (BinaryShoutProof, Vec<OneHotClaim>, Vec<Gf128>, Vec<Gf128>) {
    let (proof, claims, lams, r_k, _) = prove_binary_shout_ext_inner(
        mpc,
        comp_digits,
        rom_addr_bits,
        c_bits,
        groups,
        None,
        true,
        None,
        transcript,
    );
    (proof, claims, lams, r_k)
}

/// Prove batched BinaryShout across `groups`, with optional shared ZK prover context.
///
/// When `assert_inline_terminal == true`, binds `read_final == sum_g lams[g] * val_table[g](r_k) * fetch[g]`.
/// When `false` (`CommittedRom`), returns `(read_final_zv, fetch_zvs)` in the ZK tuple so the caller
/// binds `read_final` via `RomOpening` instead.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn prove_binary_shout_ext_inner(
    mpc: &[u32],
    comp_digits: &[&[u8]],
    rom_addr_bits: usize,
    c_bits: usize,
    groups: &[ShoutGroup],
    group_lins: Option<&[ZkLinear]>,
    assert_inline_terminal: bool,
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (
    BinaryShoutProof,
    Vec<OneHotClaim>,
    Vec<Gf128>,
    Vec<Gf128>,
    Option<(Vec<ZkOneHotClaim>, ZkVal, Vec<ZkVal>)>,
) {
    let d = comp_digits.len();
    let k_size = 1usize << rom_addr_bits;
    let t = mpc.len();
    let n = t.trailing_zeros() as usize;
    let g_cnt = groups.len();
    debug_assert!(g_cnt >= 1 && d * c_bits == rom_addr_bits);
    debug_assert_eq!(zk.is_some(), group_lins.is_some());

    let lams = transcript.challenge_vec(g_cnt);

    // Deduplicate identical `r_j` points across ShoutGroups AND separate 1-hot boolean `r_j`s
    // (`j = 0`, `j = T - 1`, `j = active - 1`, `j = active`) from dense non-boolean `r_j`s!
    // By F_2-bilinearity of `fold_lsb`, all groups `g` sharing `r_j^(u)` combine into ONE
    // value table `V_u[k] = sum_{g : uid(g) == u} lam_g * val_g[k]`, cutting memory & work
    // from `2 * G * K_rom` down to `2 * U_dense * K_rom` (and `O(1)` for boolean `r_j`s!).
    let detect_bool_idx = |rj: &[Gf128]| -> Option<usize> {
        let mut idx = 0usize;
        for (bit, &x) in rj.iter().enumerate() {
            if x == Gf128::ZERO {
                // bit = 0
            } else if x == Gf128::ONE {
                idx |= 1usize << bit;
            } else {
                return None;
            }
        }
        Some(idx)
    };

    let mut unique_rjs: Vec<&[Gf128]> = Vec::new();
    let mut unique_bool_mpc: Vec<Option<usize>> = Vec::new();
    let mut group_to_unique: Vec<usize> = Vec::with_capacity(g_cnt);
    for grp in groups {
        if let Some(pos) = unique_rjs.iter().position(|&p| p == grp.r_j.as_slice()) {
            group_to_unique.push(pos);
        } else {
            group_to_unique.push(unique_rjs.len());
            unique_bool_mpc.push(detect_bool_idx(&grp.r_j).map(|bi| mpc[bi] as usize));
            unique_rjs.push(grp.r_j.as_slice());
        }
    }
    let u_cnt = unique_rjs.len();

    // Build dense histograms ONLY for non-boolean unique `r_j`s (via GPU L2 atomicXor or parallel CPU!).
    let dense_uids: Vec<usize> = (0..u_cnt)
        .filter(|&u| unique_bool_mpc[u].is_none())
        .collect();
    let dense_rjs: Vec<&[Gf128]> = dense_uids.iter().map(|&u| unique_rjs[u]).collect();

    let build_h_rj_cpu = |rj: &[Gf128]| -> Vec<Gf128> {
        let eq_g = eq_table(rj);
        if k_size <= 65536 {
            let nc = t.div_ceil(65536);
            (0..nc)
                .into_par_iter()
                .map(|ci| {
                    let start = ci * 65536;
                    let end = (start + 65536).min(t);
                    let mut acc = vec![Gf128::ZERO; k_size];
                    for j in start..end {
                        acc[mpc[j] as usize] += eq_g[j];
                    }
                    acc
                })
                .reduce(
                    || vec![Gf128::ZERO; k_size],
                    |mut a, b| {
                        Gf128::xor_assign_slice(&mut a, &b);
                        a
                    },
                )
        } else {
            // Partition `k in 0..k_size` into 64K-entry L2-resident bands if parallelizing over `u` is small,
            // or accumulate directly (`dense_rjs.par_iter()` already parallelizes across all unique points!).
            let mut h = vec![Gf128::ZERO; k_size];
            for j in 0..t {
                h[mpc[j] as usize] += eq_g[j];
            }
            h
        }
    };

    let built_dense_h: Vec<Vec<Gf128>> = {
        #[cfg(feature = "cuda")]
        {
            if let Some(gpu_hs) = crate::gpu::shout_histograms_cuda(mpc, &dense_rjs, k_size) {
                gpu_hs
            } else {
                dense_rjs.par_iter().map(|&rj| build_h_rj_cpu(rj)).collect()
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            dense_rjs.par_iter().map(|&rj| build_h_rj_cpu(rj)).collect()
        }
    };

    let mut dense_h_by_uid: Vec<Option<Vec<Gf128>>> = vec![None; u_cnt];
    for (&uid, h) in dense_uids.iter().zip(built_dense_h.into_iter()) {
        dense_h_by_uid[uid] = Some(h);
    }

    // Build ONE combined `V_u[k] = sum_{g : uid(g) == u} lam_g * val_g[k]` per unique `r_j`!
    let mut u_v_tables: Vec<Vec<Gf128>> = (0..u_cnt)
        .into_par_iter()
        .map(|uid| {
            let mut v_acc = vec![Gf128::ZERO; k_size];
            for (g, grp) in groups.iter().enumerate() {
                if group_to_unique[g] == uid {
                    Gf128::axpy_slice(&mut v_acc, &grp.val_table, lams[g]);
                }
            }
            v_acc
        })
        .collect();

    // Track 1-sparse `(cur_idx, cur_scale)` state for boolean unique points (`O(1)` per round!).
    let mut bool_sparse_state: Vec<Option<(usize, Gf128)>> = unique_bool_mpc
        .iter()
        .map(|opt_k| opt_k.map(|k0| (k0, Gf128::ONE)))
        .collect();

    let mut read_masker = zk.as_deref_mut().map(|z| {
        let mut init_claim = Gf128::ZERO;
        let mut init_lin = ZkLinear::zero();
        let glins = group_lins.unwrap();
        for g in 0..g_cnt {
            init_claim += lams[g] * groups[g].claim;
            init_lin.add_scaled_in_place(&glins[g], lams[g]);
        }
        z.begin_sumcheck(rom_addr_bits, 2, init_claim, &init_lin, transcript)
    });

    // `a_rom`-round degree-2 sumcheck on `sum_k sum_{u=0}^{U-1} V_u[k] * H_u[k]`
    let mut read_rounds = Vec::with_capacity(rom_addr_bits);
    let mut r_k = Vec::with_capacity(rom_addr_bits);
    for round_idx in 0..rom_addr_bits {
        let half = u_v_tables[0].len() / 2;
        let mut c0 = Gf128::ZERO;
        let mut c2 = Gf128::ZERO;

        for uid in 0..u_cnt {
            let v = &u_v_tables[uid];
            if let Some((cur_k, scale)) = bool_sparse_state[uid] {
                let pair = cur_k >> 1;
                let v0 = v[2 * pair];
                let v1 = v[2 * pair + 1];
                if (cur_k & 1) == 0 {
                    c0 += v0 * scale;
                }
                c2 += (v0 + v1) * scale;
            } else {
                let h = dense_h_by_uid[uid].as_ref().unwrap();
                let (s0, s2) = if half >= 8192 {
                    v.par_chunks(8192)
                        .zip(h.par_chunks(8192))
                        .map(|(vc, hc)| Gf128::product2_sum(vc, hc))
                        .reduce(
                            || (Gf128::ZERO, Gf128::ZERO),
                            |(a0, a2), (b0, b2)| (a0 + b0, a2 + b2),
                        )
                } else {
                    Gf128::product2_sum(v, h)
                };
                c0 += s0;
                c2 += s2;
            }
        }
        let rp = RoundPoly {
            coeffs: vec![c0, c2],
        };
        let (sent_rp, rc) =
            ZkRoundMasker::opt_mask_round(read_masker.as_mut(), round_idx, rp, transcript);
        read_rounds.push(sent_rp);
        r_k.push(rc);

        u_v_tables
            .par_iter_mut()
            .for_each(|v| fold_lsb_in_place(v, rc));
        dense_h_by_uid.par_iter_mut().for_each(|opt_h| {
            if let Some(h) = opt_h {
                fold_lsb_in_place(h, rc);
            }
        });
        for st_opt in &mut bool_sparse_state {
            if let Some((cur_k, scale)) = st_opt {
                let factor = if (*cur_k & 1) == 0 {
                    Gf128::ONE + rc
                } else {
                    rc
                };
                *scale *= factor;
                *cur_k >>= 1;
            }
        }
    }

    let unique_fetch_evals: Vec<Gf128> = (0..u_cnt)
        .map(|uid| {
            if let Some((_, scale)) = bool_sparse_state[uid] {
                scale
            } else {
                dense_h_by_uid[uid].as_ref().unwrap()[0]
            }
        })
        .collect();
    let group_fetch_evals: Vec<Gf128> = (0..g_cnt)
        .map(|g| unique_fetch_evals[group_to_unique[g]])
        .collect();
    let read_final_zv = read_masker.map(|m_sk| {
        let mut plain_final = Gf128::ZERO;
        for uid in 0..u_cnt {
            plain_final += u_v_tables[uid][0] * unique_fetch_evals[uid];
        }
        zk.as_deref_mut()
            .unwrap()
            .finish_sumcheck(m_sk, &r_k, plain_final)
    });

    let (sent_fetch_evals, fetch_zvs) = if let Some(z) = zk.as_deref_mut() {
        let (sent_f, f_zvs) = z.blind_wires(&group_fetch_evals, b"shout-fetch-evals", transcript);
        if assert_inline_terminal {
            let eq_rk = eq_table(&r_k);
            let mut rhs_lin = ZkLinear::zero();
            for g in 0..g_cnt {
                let val_rk = Gf128::dot(&groups[g].val_table, &eq_rk);
                rhs_lin.add_scaled_in_place(&f_zvs[g].lin, lams[g] * val_rk);
            }
            z.assert_eq(&read_final_zv.as_ref().unwrap().lin, &rhs_lin);
        }
        (sent_f, f_zvs)
    } else {
        transcript.absorb_gf128_slice(b"shout-fetch-evals", &group_fetch_evals);
        (group_fetch_evals.clone(), Vec::new())
    };

    // Single batched address virtualization across ALL `G` cycle points!
    let mus = transcript.challenge_vec(g_cnt);
    let mut virt_claim = Gf128::ZERO;
    for g in 0..g_cnt {
        virt_claim += mus[g] * group_fetch_evals[g];
    }
    let virt_lin = if zk.is_some() {
        let mut l = ZkLinear::zero();
        for g in 0..g_cnt {
            l.add_scaled_in_place(&fetch_zvs[g].lin, mus[g]);
        }
        Some(l)
    } else {
        None
    };

    let r_js: Vec<&[Gf128]> = groups.iter().map(|g| g.r_j.as_slice()).collect();
    let (addr_virt_proof, mut claims, zk_virt_oh) = prove_addr_virtualization_inner(
        comp_digits,
        c_bits,
        &r_k,
        &r_js,
        &mus,
        virt_claim,
        virt_lin.as_ref(),
        zk.as_deref_mut(),
        transcript,
    );

    // Frobenius one-hot + Row-Sum-1 on `fetch_0..fetch_{d-1}`
    let (onehot_proof, oh_claims, zk_batch_oh) =
        prove_onehot_batch_inner(comp_digits, c_bits, n, zk.as_deref_mut(), transcript);
    claims.extend(oh_claims);

    let zk_out =
        if let (Some(mut v_oh), Some(b_oh), Some(rf)) = (zk_virt_oh, zk_batch_oh, read_final_zv) {
            v_oh.extend(b_oh);
            Some((v_oh, rf, fetch_zvs))
        } else {
            None
        };

    (
        BinaryShoutProof {
            read_proof: SumcheckProof {
                rounds: read_rounds,
            },
            group_fetch_evals: sent_fetch_evals,
            addr_virt_proof,
            onehot_proof,
        },
        claims,
        lams,
        r_k,
        zk_out,
    )
}

/// Prove batched BinaryShout across `groups` sharing ONE committed fetch address `mpc[0..T]`.
pub fn prove_binary_shout(
    mpc: &[u32],
    comp_digits: &[&[u8]],
    rom_addr_bits: usize,
    c_bits: usize,
    groups: &[ShoutGroup],
    transcript: &mut Transcript,
) -> (BinaryShoutProof, Vec<OneHotClaim>) {
    let (proof, claims, _lams, _r_k) =
        prove_binary_shout_ext(mpc, comp_digits, rom_addr_bits, c_bits, groups, transcript);
    (proof, claims)
}

/// Statement-only verifier for `BinaryShoutProof`.
pub fn verify_binary_shout(
    rom_addr_bits: usize,
    d: usize,
    c_bits: usize,
    log_cycles: usize,
    groups: &[ShoutGroup],
    proof: &BinaryShoutProof,
    transcript: &mut Transcript,
) -> Result<Vec<OneHotClaim>, TwistShoutError> {
    let (plain, _) = verify_binary_shout_inner(
        rom_addr_bits,
        d,
        c_bits,
        log_cycles,
        groups,
        None,
        proof,
        None,
        transcript,
    )?;
    Ok(plain.unwrap_or_default())
}

/// Inner inline-ROM verifier for `BinaryShoutProof` with optional shared ZK context.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_binary_shout_inner(
    rom_addr_bits: usize,
    d: usize,
    c_bits: usize,
    log_cycles: usize,
    groups: &[ShoutGroup],
    group_lins: Option<&[ZkLinear]>,
    proof: &BinaryShoutProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    transcript: &mut Transcript,
) -> Result<(Option<Vec<OneHotClaim>>, Option<Vec<ZkVerifyOneHotClaim>>), TwistShoutError> {
    let g_cnt = groups.len();
    if g_cnt == 0
        || d == 0
        || c_bits == 0
        || d * c_bits != rom_addr_bits
        || rom_addr_bits >= usize::BITS as usize
        || proof.group_fetch_evals.len() != g_cnt
    {
        return Err(TwistShoutError::Verify("shout group or dimension mismatch"));
    }
    if zk.is_some() != group_lins.is_some() {
        return Err(TwistShoutError::Verify("shout zk context/lins mismatch"));
    }
    if let Some(gl) = group_lins {
        if gl.len() != g_cnt {
            return Err(TwistShoutError::Verify("shout zk group_lins mismatch"));
        }
    }
    let rom_len = 1usize << rom_addr_bits;
    for g in groups {
        if g.r_j.len() != log_cycles || g.val_table.len() != rom_len {
            return Err(TwistShoutError::Verify("shout group table or r_j mismatch"));
        }
    }

    let lams = transcript.challenge_vec(g_cnt);
    let mut init_claim = Gf128::ZERO;
    for g in 0..g_cnt {
        init_claim += lams[g] * groups[g].claim;
    }

    if let Some(z) = zk.as_deref_mut() {
        let glins = group_lins.unwrap();
        let mut init_lin = ZkLinear::zero();
        for g in 0..g_cnt {
            init_lin.add_scaled_in_place(&glins[g], lams[g]);
        }
        let (rk, read_final_lin) = z
            .verify_sumcheck(&proof.read_proof, &init_lin, rom_addr_bits, 2, transcript)
            .map_err(TwistShoutError::Verify)?;
        let flins = z
            .unblind_wires(&proof.group_fetch_evals, b"shout-fetch-evals", transcript)
            .map_err(TwistShoutError::Verify)?;
        let mut rhs_lin = ZkLinear::zero();
        for g in 0..g_cnt {
            let val_rk = mle_eval(&groups[g].val_table, &rk);
            rhs_lin.add_scaled_in_place(&flins[g], lams[g] * val_rk);
        }
        z.assert_eq(&read_final_lin, &rhs_lin);
        let mus = transcript.challenge_vec(g_cnt);
        let mut v_lin = ZkLinear::zero();
        for g in 0..g_cnt {
            v_lin.add_scaled_in_place(&flins[g], mus[g]);
        }
        let r_js: Vec<&[Gf128]> = groups.iter().map(|g| g.r_j.as_slice()).collect();
        let (v_plain, v_zk) = verify_addr_virtualization_inner(
            d,
            c_bits,
            &rk,
            &r_js,
            &mus,
            Gf128::ZERO,
            Some(&v_lin),
            &proof.addr_virt_proof,
            Some(z),
            transcript,
        )?;
        let (b_plain, b_zk) = verify_onehot_batch_inner(
            d,
            c_bits,
            log_cycles,
            &proof.onehot_proof,
            Some(z),
            transcript,
        )?;
        let mut plain_all = v_plain.unwrap_or_default();
        if let Some(b) = b_plain {
            plain_all.extend(b);
        }
        let mut zk_all = v_zk.unwrap_or_default();
        if let Some(b) = b_zk {
            zk_all.extend(b);
        }
        let _ = flins;
        return Ok((
            if plain_all.is_empty() {
                None
            } else {
                Some(plain_all)
            },
            Some(zk_all),
        ));
    } else {
        let (rk, read_final) =
            verify_sumcheck(&proof.read_proof, init_claim, rom_addr_bits, 2, transcript)
                .ok_or(TwistShoutError::Verify("shout read sumcheck failed"))?;
        let mut rhs = Gf128::ZERO;
        for g in 0..g_cnt {
            let val_rk = mle_eval(&groups[g].val_table, &rk);
            rhs += lams[g] * val_rk * proof.group_fetch_evals[g];
        }
        if read_final != rhs {
            return Err(TwistShoutError::Verify("shout read final check failed"));
        }
        transcript.absorb_gf128_slice(b"shout-fetch-evals", &proof.group_fetch_evals);
        let mus = transcript.challenge_vec(g_cnt);
        let mut vc = Gf128::ZERO;
        for g in 0..g_cnt {
            vc += mus[g] * proof.group_fetch_evals[g];
        }
        let r_js: Vec<&[Gf128]> = groups.iter().map(|g| g.r_j.as_slice()).collect();
        let mut claims = verify_addr_virtualization(
            d,
            c_bits,
            &rk,
            &r_js,
            &mus,
            vc,
            &proof.addr_virt_proof,
            transcript,
        )?;
        let oh_claims =
            verify_onehot_batch(d, c_bits, log_cycles, &proof.onehot_proof, transcript)?;
        claims.extend(oh_claims);
        return Ok((Some(claims), None));
    }
}

/// Deferred-ROM-evaluation verifier for `BinaryShoutProof` when the ROM table
/// is committed via `CommittedRom` (returns `(claims, lams, r_k, read_final)`).
pub fn verify_binary_shout_deferred(
    rom_addr_bits: usize,
    d: usize,
    c_bits: usize,
    log_cycles: usize,
    group_claims: &[Gf128],
    r_js: &[&[Gf128]],
    proof: &BinaryShoutProof,
    transcript: &mut Transcript,
) -> Result<(Vec<OneHotClaim>, Vec<Gf128>, Vec<Gf128>, Gf128), TwistShoutError> {
    let g_cnt = group_claims.len();
    if g_cnt == 0
        || d == 0
        || c_bits == 0
        || d * c_bits != rom_addr_bits
        || rom_addr_bits >= usize::BITS as usize
        || r_js.len() != g_cnt
        || proof.group_fetch_evals.len() != g_cnt
        || r_js.iter().any(|rj| rj.len() != log_cycles)
    {
        return Err(TwistShoutError::Verify("shout group or dimension mismatch"));
    }

    let lams = transcript.challenge_vec(g_cnt);
    let mut init_claim = Gf128::ZERO;
    for g in 0..g_cnt {
        init_claim += lams[g] * group_claims[g];
    }

    let (r_k, read_final) =
        verify_sumcheck(&proof.read_proof, init_claim, rom_addr_bits, 2, transcript)
            .ok_or(TwistShoutError::Verify("shout read sumcheck failed"))?;

    transcript.absorb_gf128_slice(b"shout-fetch-evals", &proof.group_fetch_evals);

    let mus = transcript.challenge_vec(g_cnt);
    let mut virt_claim = Gf128::ZERO;
    for g in 0..g_cnt {
        virt_claim += mus[g] * proof.group_fetch_evals[g];
    }
    let mut claims = verify_addr_virtualization(
        d,
        c_bits,
        &r_k,
        r_js,
        &mus,
        virt_claim,
        &proof.addr_virt_proof,
        transcript,
    )?;

    let oh_claims = verify_onehot_batch(d, c_bits, log_cycles, &proof.onehot_proof, transcript)?;
    claims.extend(oh_claims);
    Ok((claims, lams, r_k, read_final))
}

/// ZK deferred-ROM-evaluation verifier for `BinaryShoutProof` when the ROM table
/// is committed via `CommittedRom`.
/// Returns `(zk_oh_claims, lams, r_k, read_final_lin, fetch_lins)`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn verify_binary_shout_deferred_zk(
    rom_addr_bits: usize,
    d: usize,
    c_bits: usize,
    log_cycles: usize,
    group_lins: &[ZkLinear],
    r_js: &[&[Gf128]],
    proof: &BinaryShoutProof,
    zk: &mut ZkVerifierCtx<'_>,
    transcript: &mut Transcript,
) -> Result<
    (
        Vec<ZkVerifyOneHotClaim>,
        Vec<Gf128>,
        Vec<Gf128>,
        ZkLinear,
        Vec<ZkLinear>,
    ),
    TwistShoutError,
> {
    let g_cnt = group_lins.len();
    if g_cnt == 0
        || d == 0
        || c_bits == 0
        || d * c_bits != rom_addr_bits
        || rom_addr_bits >= usize::BITS as usize
        || r_js.len() != g_cnt
        || proof.group_fetch_evals.len() != g_cnt
        || r_js.iter().any(|rj| rj.len() != log_cycles)
    {
        return Err(TwistShoutError::Verify("shout group or dimension mismatch"));
    }

    let lams = transcript.challenge_vec(g_cnt);
    let mut init_lin = ZkLinear::zero();
    for g in 0..g_cnt {
        init_lin.add_scaled_in_place(&group_lins[g], lams[g]);
    }

    let (r_k, read_final_lin) =
        z_verify_shout_sumcheck(zk, &proof.read_proof, &init_lin, rom_addr_bits, transcript)?;

    let fetch_lins = zk
        .unblind_wires(&proof.group_fetch_evals, b"shout-fetch-evals", transcript)
        .map_err(TwistShoutError::Verify)?;

    let mus = transcript.challenge_vec(g_cnt);
    let mut virt_lin = ZkLinear::zero();
    for g in 0..g_cnt {
        virt_lin.add_scaled_in_place(&fetch_lins[g], mus[g]);
    }
    let (_, v_zk) = verify_addr_virtualization_inner(
        d,
        c_bits,
        &r_k,
        r_js,
        &mus,
        Gf128::ZERO,
        Some(&virt_lin),
        &proof.addr_virt_proof,
        Some(zk),
        transcript,
    )?;
    let (_, b_zk) = verify_onehot_batch_inner(
        d,
        c_bits,
        log_cycles,
        &proof.onehot_proof,
        Some(zk),
        transcript,
    )?;
    let mut claims = v_zk.unwrap_or_default();
    if let Some(b) = b_zk {
        claims.extend(b);
    }
    Ok((claims, lams, r_k, read_final_lin, fetch_lins))
}

#[inline]
fn z_verify_shout_sumcheck(
    zk: &mut ZkVerifierCtx<'_>,
    proof: &SumcheckProof,
    init_lin: &ZkLinear,
    rom_addr_bits: usize,
    transcript: &mut Transcript,
) -> Result<(Vec<Gf128>, ZkLinear), TwistShoutError> {
    zk.verify_sumcheck(proof, init_lin, rom_addr_bits, 2, transcript)
        .map_err(TwistShoutError::Verify)
}

/// Helper: evaluate a one-hot digit slice `digits[0..T]` at `(r_u, r_j)` (for tests).
pub fn eval_onehot_digits(digits: &[u8], r_u: &[Gf128], r_j: &[Gf128]) -> Gf128 {
    let eq_u = eq_table(r_u);
    let eq_j = eq_table(r_j);
    let mut acc = Gf128::ZERO;
    for (j, &d) in digits.iter().enumerate() {
        acc += eq_j[j] * eq_u[d as usize];
    }
    acc
}

/// Helper: split a `u16` address slice `addrs[0..T]` into `d` digit slices of `c_bits` bits each.
pub fn split_addr_digits(addrs: &[u16], d: usize, c_bits: usize) -> Vec<Vec<u8>> {
    let mask = ((1u16 << c_bits) - 1) as u16;
    let n = addrs.len();
    (0..d)
        .map(|c| {
            let shift = c * c_bits;
            let mut out: Vec<u8> = Vec::with_capacity(n);
            unsafe {
                out.set_len(n);
            }
            if n >= 32_768 {
                out.par_chunks_mut(16_384)
                    .zip(addrs.par_chunks(16_384))
                    .for_each(|(dst, src)| {
                        for (o, &a) in dst.iter_mut().zip(src.iter()) {
                            *o = ((a >> shift) & mask) as u8;
                        }
                    });
            } else {
                for (o, &a) in out.iter_mut().zip(addrs.iter()) {
                    *o = ((a >> shift) & mask) as u8;
                }
            }
            out
        })
        .collect()
}

/// Helper: split a `u32` address slice `addrs[0..T]` into `d` digit slices of `c_bits` bits each.
pub fn split_addr_digits_u32(addrs: &[u32], d: usize, c_bits: usize) -> Vec<Vec<u8>> {
    let mask = (1u32 << c_bits) - 1;
    let n = addrs.len();
    (0..d)
        .map(|c| {
            let shift = c * c_bits;
            let mut out: Vec<u8> = Vec::with_capacity(n);
            unsafe {
                out.set_len(n);
            }
            if n >= 32_768 {
                out.par_chunks_mut(16_384)
                    .zip(addrs.par_chunks(16_384))
                    .for_each(|(dst, src)| {
                        for (o, &a) in dst.iter_mut().zip(src.iter()) {
                            *o = ((a >> shift) & mask) as u8;
                        }
                    });
            } else {
                for (o, &a) in out.iter_mut().zip(addrs.iter()) {
                    *o = ((a >> shift) & mask) as u8;
                }
            }
            out
        })
        .collect()
}

/// Helper: pack a digit slice `digits[0..T]` (values in `0..2^c_bits`, `c_bits in {3, 4}`)
/// into dense one-hot bitmasks directly inside a `&mut [u8]` slice (`T` bytes for `c=3`, `2*T` bytes for `c=4`).
pub fn pack_onehot_into_bytes(digits: &[u8], c_bits: usize, dst: &mut [u8]) {
    if c_bits == 3 {
        debug_assert_eq!(dst.len(), digits.len());
        if digits.len() >= 32_768 {
            dst.par_chunks_mut(16_384)
                .zip(digits.par_chunks(16_384))
                .for_each(|(out_c, dig_c)| {
                    for (out, &d) in out_c.iter_mut().zip(dig_c.iter()) {
                        *out = 1u8 << d;
                    }
                });
        } else {
            for (out, &d) in dst.iter_mut().zip(digits.iter()) {
                *out = 1u8 << d;
            }
        }
    } else if c_bits == 4 {
        debug_assert_eq!(dst.len(), digits.len() * 2);
        if digits.len() >= 32_768 {
            dst.par_chunks_mut(32_768)
                .zip(digits.par_chunks(16_384))
                .for_each(|(out_c, dig_c)| {
                    for (out, &d) in out_c.chunks_exact_mut(2).zip(dig_c.iter()) {
                        let mask = 1u16 << d;
                        out[0] = mask as u8;
                        out[1] = (mask >> 8) as u8;
                    }
                });
        } else {
            for (out, &d) in dst.chunks_exact_mut(2).zip(digits.iter()) {
                let mask = 1u16 << d;
                out[0] = mask as u8;
                out[1] = (mask >> 8) as u8;
            }
        }
    } else {
        panic!("unsupported c_bits={c_bits}");
    }
}

/// Placeholder removed.

#[cfg(test)]
mod tests {
    use super::*;

    fn eval_words(words: &[u64], r_bit: &[Gf128], r_j: &[Gf128]) -> Gf128 {
        let eq_b = eq_table(r_bit);
        let lut = ByteBitLut::from_weights(&eq_b);
        let eq_j = eq_table(r_j);
        let mut acc = Gf128::ZERO;
        for (j, &w) in words.iter().enumerate() {
            acc += eq_j[j] * lut.eval_u64(w);
        }
        acc
    }

    #[test]
    fn binary_twist_ram_and_reg_prove_verify_and_tamper() {
        // --- 1. RAM Twist (K = 2^12 = 4096, d = 3? Use K = 2^8 = 256, d = 2, c = 4 AND K = 2^16, d = 4, c = 4!) ---
        let n = 8usize; // T = 256 cycles
        let t = 1usize << n;
        let k_bits = 16usize;
        let mut init_ram = vec![0u64; 1 << k_bits];
        init_ram[0] = 0x1111_2222_3333_4444;
        init_ram[7] = 0xdead_beef_cafe_babe;
        init_ram[12345] = 0x0123_4567_89ab_cdef;

        let mut mem = init_ram.clone();
        let mut wa = vec![0u16; t];
        let mut old_w = vec![0u64; t];
        let mut inc_w = vec![0u64; t];
        for j in 0..t {
            let cell = match j % 5 {
                0 => 0u16,
                1 => 7u16,
                2 => 12345u16,
                3 => ((j * 37) & 0xffff) as u16,
                _ => 7u16,
            };
            wa[j] = cell;
            old_w[j] = mem[cell as usize];
            let inc = if j % 2 == 0 {
                (j as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x55aa
            } else {
                0
            };
            inc_w[j] = inc;
            mem[cell as usize] ^= inc;
        }

        let r_bit: Vec<Gf128> = (0..6u128).map(|i| Gf128(0x100 + i * 17)).collect();
        let r_cyc: Vec<Gf128> = (0..n).map(|i| Gf128(0x200 + (i as u128) * 31)).collect();
        let ram_old_claim = eval_words(&old_w, &r_bit, &r_cyc);

        let digits = split_addr_digits(&wa, 4, 4);
        let digit_refs: Vec<&[u8]> = digits.iter().map(|v| v.as_slice()).collect();
        let cfg = TwistConfig {
            addr_bits: k_bits,
            d: 4,
            c_bits: 4,
            num_addr_ports: 1,
            has_write_val_claim: false,
        };

        let sp_init = SparseInitialRam::from_words_slice(&init_ram);

        let mut pt = Transcript::new(b"twist-ram");
        let (proof, p_claims) = prove_binary_twist(
            cfg,
            &[PortAddrs::U16(&wa)],
            &digit_refs,
            &[],
            &old_w,
            &inc_w,
            &sp_init,
            &r_bit,
            &r_cyc,
            &[ram_old_claim],
            &mut pt,
        );

        let mut vt = Transcript::new(b"twist-ram");
        let v_claims = verify_binary_twist(
            cfg,
            &sp_init,
            &r_bit,
            &r_cyc,
            &[ram_old_claim],
            &proof,
            &mut vt,
        )
        .expect("honest RAM Twist must verify");
        assert_eq!(p_claims, v_claims);
        assert_eq!(pt.challenge_gf128(), vt.challenge_gf128());

        // Check every emitted MosaicPCS claim matches ground truth!
        for cl in &v_claims.onehot_claims {
            assert_eq!(
                cl.value,
                eval_onehot_digits(&digits[cl.comp_idx], &cl.r_u, &cl.r_j)
            );
        }
        for cl in &v_claims.inc_claims {
            assert_eq!(cl.value, eval_words(&inc_w, &cl.r_bit, &cl.r_j));
        }

        // Tamper test: fake `ram_old_claim` must fail!
        let mut vt_bad = Transcript::new(b"twist-ram");
        assert!(verify_binary_twist(
            cfg,
            &sp_init,
            &r_bit,
            &r_cyc,
            &[ram_old_claim + Gf128::ONE],
            &proof,
            &mut vt_bad,
        )
        .is_err());

        // --- 2. Register Twist (K = 64, d = 2, c = 3, 3 ports: ra1, ra2, wa + write_val_claim) ---
        let mut regs = [0u64; 64];
        let mut ra1 = vec![0u16; t];
        let mut ra2 = vec![0u16; t];
        let mut wa_r = vec![0u16; t];
        let mut r1_v = vec![0u64; t];
        let mut r2_v = vec![0u64; t];
        let mut wa_old = vec![0u64; t];
        let mut rd_v = vec![0u64; t];
        let mut reg_inc = vec![0u64; t];
        for j in 0..t {
            let s1 = ((j * 3) & 63) as u16;
            let s2 = ((j * 7 + 1) & 63) as u16;
            let d_reg = ((j * 5) & 63) as u16;
            ra1[j] = s1;
            ra2[j] = s2;
            wa_r[j] = d_reg;
            r1_v[j] = regs[s1 as usize];
            r2_v[j] = regs[s2 as usize];
            wa_old[j] = regs[d_reg as usize];
            if d_reg != 0 {
                let nv = r1_v[j].wrapping_add(r2_v[j]).wrapping_add(j as u64 + 1);
                rd_v[j] = nv;
                reg_inc[j] = wa_old[j] ^ nv;
                regs[d_reg as usize] = nv;
            } else {
                rd_v[j] = 0;
                reg_inc[j] = 0;
            }
        }
        let reg_claims = [
            eval_words(&r1_v, &r_bit, &r_cyc),
            eval_words(&r2_v, &r_bit, &r_cyc),
            eval_words(&rd_v, &r_bit, &r_cyc),
        ];
        let mut all_reg_digits = split_addr_digits(&ra1, 2, 3);
        all_reg_digits.extend(split_addr_digits(&ra2, 2, 3));
        all_reg_digits.extend(split_addr_digits(&wa_r, 2, 3));
        let reg_drefs: Vec<&[u8]> = all_reg_digits.iter().map(|v| v.as_slice()).collect();
        let reg_cfg = TwistConfig {
            addr_bits: 6,
            d: 2,
            c_bits: 3,
            num_addr_ports: 3,
            has_write_val_claim: true,
        };
        let empty_init = SparseInitialRam::new();
        let mut rpt = Transcript::new(b"twist-reg");
        let (rproof, rp_claims) = prove_binary_twist(
            reg_cfg,
            &[
                PortAddrs::U16(&ra1),
                PortAddrs::U16(&ra2),
                PortAddrs::U16(&wa_r),
            ],
            &reg_drefs,
            &[&r1_v, &r2_v],
            &wa_old,
            &reg_inc,
            &empty_init,
            &r_bit,
            &r_cyc,
            &reg_claims,
            &mut rpt,
        );
        let mut rvt = Transcript::new(b"twist-reg");
        let rv_claims = verify_binary_twist(
            reg_cfg,
            &empty_init,
            &r_bit,
            &r_cyc,
            &reg_claims,
            &rproof,
            &mut rvt,
        )
        .expect("honest Reg Twist must verify");
        assert_eq!(rp_claims, rv_claims);
        for cl in &rv_claims.onehot_claims {
            assert_eq!(
                cl.value,
                eval_onehot_digits(&all_reg_digits[cl.comp_idx], &cl.r_u, &cl.r_j)
            );
        }
        for cl in &rv_claims.inc_claims {
            assert_eq!(cl.value, eval_words(&reg_inc, &cl.r_bit, &cl.r_j));
        }

        // --- 3. Address-Bits Consistency Test ---
        let r_addr_bit: Vec<Gf128> = (0..4).map(|i| Gf128(0x77 + i * 19)).collect();
        let wa_u64: Vec<u64> = wa.iter().map(|&a| a as u64).collect();
        let wa_bit_eval = {
            let eq_b = eq_table(&r_addr_bit);
            let eq_c = eq_table(&r_cyc);
            let mut acc = Gf128::ZERO;
            for (j, &a) in wa_u64.iter().enumerate() {
                let mut v = Gf128::ZERO;
                for b in 0..16 {
                    if ((a >> b) & 1) != 0 {
                        v += eq_b[b];
                    }
                }
                acc += eq_c[j] * v;
            }
            acc
        };
        let mut apt = Transcript::new(b"addr-bits");
        let (aproof, ap_claims) = prove_addr_bits_consistency(
            &digit_refs,
            1,
            4,
            4,
            16,
            &r_addr_bit,
            &r_cyc,
            &[Gf128::ONE],
            &mut apt,
        );
        let mut avt = Transcript::new(b"addr-bits");
        let av_claims = verify_addr_bits_consistency(
            1,
            4,
            4,
            16,
            &r_addr_bit,
            &r_cyc,
            &[Gf128::ONE],
            wa_bit_eval,
            &aproof,
            &mut avt,
        )
        .expect("addr bits consistency must verify");
        assert_eq!(ap_claims, av_claims);
        for cl in &av_claims {
            assert_eq!(
                cl.value,
                eval_onehot_digits(&digits[cl.comp_idx], &cl.r_u, &cl.r_j)
            );
        }
    }

    #[test]
    fn binary_shout_batched_prove_verify_and_tamper() {
        let n = 7usize; // T = 128
        let t = 1usize << n;
        let rom_bits = 8usize; // K_rom = 256, d = 2, c = 4
        let k_size = 1usize << rom_bits;

        let rom_col_a: Vec<Gf128> = (0..k_size).map(|k| Gf128((k as u128) * 13 + 7)).collect();
        let rom_col_b: Vec<Gf128> = (0..k_size)
            .map(|k| Gf128((k as u128) * 29 ^ 0xabc))
            .collect();
        let mpc: Vec<u32> = (0..t).map(|j| ((j * 11 + 3) & 0xff) as u32).collect();
        let digits = split_addr_digits_u32(&mpc, 2, 4);
        let drefs: Vec<&[u8]> = digits.iter().map(|v| v.as_slice()).collect();

        let rj0: Vec<Gf128> = (0..n).map(|i| Gf128(0x10 + i as u128)).collect();
        let rj1: Vec<Gf128> = vec![Gf128::ZERO; n];
        let rj2: Vec<Gf128> = vec![Gf128::ONE; n];

        let eval_grp = |tbl: &[Gf128], rj: &[Gf128]| {
            let eq_j = eq_table(rj);
            (0..t).fold(Gf128::ZERO, |acc, j| acc + eq_j[j] * tbl[mpc[j] as usize])
        };
        let groups = vec![
            ShoutGroup {
                r_j: rj0.clone(),
                val_table: rom_col_a.clone(),
                claim: eval_grp(&rom_col_a, &rj0),
            },
            ShoutGroup {
                r_j: rj1.clone(),
                val_table: rom_col_b.clone(),
                claim: rom_col_b[mpc[0] as usize],
            },
            ShoutGroup {
                r_j: rj2.clone(),
                val_table: rom_col_b.clone(),
                claim: rom_col_b[mpc[t - 1] as usize],
            },
        ];

        let mut pt = Transcript::new(b"shout-test");
        let (proof, p_claims) = prove_binary_shout(&mpc, &drefs, rom_bits, 4, &groups, &mut pt);
        let mut vt = Transcript::new(b"shout-test");
        let v_claims = verify_binary_shout(rom_bits, 2, 4, n, &groups, &proof, &mut vt)
            .expect("honest Shout must verify");
        assert_eq!(p_claims, v_claims);
        for cl in &v_claims {
            assert_eq!(
                cl.value,
                eval_onehot_digits(&digits[cl.comp_idx], &cl.r_u, &cl.r_j)
            );
        }

        // Tamper test: corrupt claim in group 0
        let mut bad_groups = groups.clone();
        bad_groups[0].claim += Gf128::ONE;
        let mut vt_bad = Transcript::new(b"shout-test");
        assert!(verify_binary_shout(rom_bits, 2, 4, n, &bad_groups, &proof, &mut vt_bad).is_err());
    }

    #[test]
    fn binary_twist_28bit_sparse_ram_prove_verify_and_tamper() {
        // Exercises K = 2^28 (2 GiB address space!), d = 7, c = 4 without dense K allocation!
        let n = 6usize; // T = 64 cycles
        let t = 1usize << n;
        let k_bits = 28usize;
        let mut init_pairs = vec![
            (0u32, 0x1111_2222_3333_4444u64),
            (1u32 << 20, 0xdead_beef_cafe_babeu64),
            ((1u32 << 28) - 1, 0x0123_4567_89ab_cdefu64), // top of 2 GiB RAM!
        ];
        let sp_init = SparseInitialRam::from_pairs(init_pairs.drain(..));

        let mut mem = std::collections::HashMap::<u32, u64>::new();
        for &(k, v) in &sp_init.entries {
            mem.insert(k, v);
        }
        let mut wa = vec![0u32; t];
        let mut old_w = vec![0u64; t];
        let mut inc_w = vec![0u64; t];
        for j in 0..t {
            let cell = match j % 4 {
                0 => 0u32,
                1 => 1u32 << 20,
                2 => (1u32 << 28) - 1,
                _ => ((j as u32) * 0x0101_0001) & ((1u32 << 28) - 1),
            };
            wa[j] = cell;
            let old = *mem.get(&cell).unwrap_or(&0);
            old_w[j] = old;
            let inc = if j % 2 == 0 {
                (j as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234
            } else {
                0
            };
            inc_w[j] = inc;
            mem.insert(cell, old ^ inc);
        }

        let r_bit: Vec<Gf128> = (0..6u128).map(|i| Gf128(0x100 + i * 17)).collect();
        let r_cyc: Vec<Gf128> = (0..n).map(|i| Gf128(0x200 + (i as u128) * 31)).collect();
        let ram_old_claim = eval_words(&old_w, &r_bit, &r_cyc);

        let digits = split_addr_digits_u32(&wa, 7, 4);
        let digit_refs: Vec<&[u8]> = digits.iter().map(|v| v.as_slice()).collect();
        let cfg = TwistConfig {
            addr_bits: k_bits,
            d: 7,
            c_bits: 4,
            num_addr_ports: 1,
            has_write_val_claim: false,
        };

        let mut pt = Transcript::new(b"twist-ram-28");
        let (proof, p_claims) = prove_binary_twist(
            cfg,
            &[PortAddrs::U32(&wa)],
            &digit_refs,
            &[],
            &old_w,
            &inc_w,
            &sp_init,
            &r_bit,
            &r_cyc,
            &[ram_old_claim],
            &mut pt,
        );

        let mut vt = Transcript::new(b"twist-ram-28");
        let v_claims = verify_binary_twist(
            cfg,
            &sp_init,
            &r_bit,
            &r_cyc,
            &[ram_old_claim],
            &proof,
            &mut vt,
        )
        .expect("honest 28-bit sparse RAM Twist must verify");
        assert_eq!(p_claims, v_claims);
        for cl in &v_claims.onehot_claims {
            assert_eq!(
                cl.value,
                eval_onehot_digits(&digits[cl.comp_idx], &cl.r_u, &cl.r_j)
            );
        }
        for cl in &v_claims.inc_claims {
            assert_eq!(cl.value, eval_words(&inc_w, &cl.r_bit, &cl.r_j));
        }

        // Tamper test: modify one initial RAM entry
        let bad_init = SparseInitialRam::from_pairs([(0u32, 0x9999u64)]);
        let mut vt_bad = Transcript::new(b"twist-ram-28");
        assert!(verify_binary_twist(
            cfg,
            &bad_init,
            &r_bit,
            &r_cyc,
            &[ram_old_claim],
            &proof,
            &mut vt_bad,
        )
        .is_err());
    }

    #[test]
    fn twist_shout_zk_roundtrip_and_tamper() {
        use crate::rng::ZkRng;
        use crate::zk_sumcheck::ZkProverCtx;

        let mut rng = ZkRng::from_seed([0x42u8; 32]);
        let n = 4usize;
        let t = 1usize << n;
        let addr_bits = 6usize;
        let cfg = TwistConfig {
            addr_bits,
            d: 2,
            c_bits: 3,
            num_addr_ports: 1,
            has_write_val_claim: false,
        };

        // Tiny RAM trace
        let mut mem = vec![0u64; 1 << addr_bits];
        let mut wa = vec![0u32; t];
        let mut old_w = vec![0u64; t];
        let mut inc_w = vec![0u64; t];
        for j in 0..t {
            let a = ((j * 7 + 3) & ((1 << addr_bits) - 1)) as u32;
            wa[j] = a;
            old_w[j] = mem[a as usize];
            let new_v = (j as u64 + 1) * 0x10101;
            inc_w[j] = old_w[j] ^ new_v;
            mem[a as usize] = new_v;
        }
        let digits = split_addr_digits_u32(&wa, cfg.d, cfg.c_bits);
        let digit_refs: Vec<&[u8]> = digits.iter().map(|v| v.as_slice()).collect();
        let sp_init = SparseInitialRam::default();

        // Shout trace (1 group)
        let mpc: Vec<u32> = (0..t).map(|j| ((j * 3 + 1) & 0x3f) as u32).collect();
        let rom_digits = split_addr_digits_u32(&mpc, 2, 3);
        let rom_digit_refs: Vec<&[u8]> = rom_digits.iter().map(|v| v.as_slice()).collect();
        let val_table: Vec<Gf128> = (0..64).map(|k| Gf128(k as u128 * 17 + 5)).collect();

        let mut ctx = ZkProverCtx::new(2048, 32, &mut rng);
        let cm_zk = ctx.commitment();
        let log_m = ctx.log_m();
        let num_rand = ctx.num_rand_slots;
        let num_prod = ctx.num_prods;

        let mut pt = Transcript::new(b"twist-shout-zk-test");
        pt.absorb_hash(b"zk-aux-cm", &cm_zk);
        let r_bit = pt.challenge_vec(6);
        let r_cyc = pt.challenge_vec(n);
        let ram_old_claim = eval_words(&old_w, &r_bit, &r_cyc);
        let (sent_ram_claim, ram_claim_zv) = ctx.blind_wire(ram_old_claim, b"ram-old", &mut pt);

        let (twist_proof, _, twist_zk) = prove_binary_twist_inner(
            cfg,
            &[PortAddrs::U32(&wa)],
            &digit_refs,
            &[],
            &old_w,
            &inc_w,
            &sp_init,
            &r_bit,
            &r_cyc,
            &[ram_old_claim],
            Some(&[ram_claim_zv.lin]),
            false,
            Some(&mut ctx),
            &mut pt,
        );
        let twist_zk = twist_zk.unwrap();

        let eq_rj = eq_table(&r_cyc);
        let mut shout_claim = Gf128::ZERO;
        for j in 0..t {
            shout_claim += eq_rj[j] * val_table[mpc[j] as usize];
        }
        let (sent_shout_claim, shout_claim_zv) =
            ctx.blind_wire(shout_claim, b"shout-claim", &mut pt);
        let grp = ShoutGroup {
            r_j: r_cyc.clone(),
            val_table: val_table.clone(),
            claim: shout_claim,
        };
        let (shout_proof, _, _, _, shout_zk) = prove_binary_shout_ext_inner(
            &mpc,
            &rom_digit_refs,
            addr_bits,
            cfg.c_bits,
            &[grp],
            Some(&[shout_claim_zv.lin]),
            true,
            Some(&mut ctx),
            &mut pt,
        );
        let (shout_oh_zk, _, _) = shout_zk.unwrap();

        for cl in &twist_zk.onehot_claims {
            let expected = eval_onehot_digits(&digits[cl.comp_idx], &cl.r_u, &cl.r_j);
            assert_eq!(cl.value.val, expected);
            ctx.assert_eq(&cl.value.lin, &ZkLinear::public(expected));
        }
        for cl in &twist_zk.inc_claims {
            let expected = eval_words(&inc_w, &cl.r_bit, &cl.r_j);
            assert_eq!(cl.value.val, expected);
            ctx.assert_eq(&cl.value.lin, &ZkLinear::public(expected));
        }
        for cl in &shout_oh_zk {
            let expected = eval_onehot_digits(&rom_digits[cl.comp_idx], &cl.r_u, &cl.r_j);
            assert_eq!(cl.value.val, expected);
            ctx.assert_eq(&cl.value.lin, &ZkLinear::public(expected));
        }

        let (sc_masked_inits, zk_products, aux_proof) = ctx.finish(&mut rng, &mut pt);

        // Verify
        let run_verify = |bad_claim_shift: Gf128| -> Result<(), String> {
            let mut vt = Transcript::new(b"twist-shout-zk-test");
            vt.absorb_hash(b"zk-aux-cm", &cm_zk);
            let vr_bit = vt.challenge_vec(6);
            let vr_cyc = vt.challenge_vec(n);
            let mut vctx = ZkVerifierCtx::new(
                cm_zk,
                log_m,
                num_rand,
                num_prod,
                &sc_masked_inits,
                &zk_products,
            )
            .map_err(|e| e.to_string())?;
            let ram_lin = vctx
                .unblind_wire(sent_ram_claim + bad_claim_shift, b"ram-old", &mut vt)
                .map_err(|e| e.to_string())?;
            let (_, v_twist) = verify_binary_twist_with_m0_eval_inner(
                cfg,
                Some(&sp_init),
                None,
                &vr_bit,
                &vr_cyc,
                &[Gf128::ZERO],
                Some(&[ram_lin]),
                &twist_proof,
                Some(&mut vctx),
                &mut vt,
            )
            .map_err(|e| format!("{e:?}"))?;
            let v_twist = v_twist.unwrap();

            let shout_lin = vctx
                .unblind_wire(sent_shout_claim, b"shout-claim", &mut vt)
                .map_err(|e| e.to_string())?;
            let vgrp = ShoutGroup {
                r_j: vr_cyc.clone(),
                val_table: val_table.clone(),
                claim: Gf128::ZERO,
            };
            let (_, v_shout) = verify_binary_shout_inner(
                addr_bits,
                cfg.d,
                cfg.c_bits,
                n,
                &[vgrp],
                Some(&[shout_lin]),
                &shout_proof,
                Some(&mut vctx),
                &mut vt,
            )
            .map_err(|e| format!("{e:?}"))?;
            let v_shout = v_shout.unwrap();

            for cl in &v_twist.onehot_claims {
                let expected = eval_onehot_digits(&digits[cl.comp_idx], &cl.r_u, &cl.r_j);
                vctx.assert_eq(&cl.value_lin, &ZkLinear::public(expected));
            }
            for cl in &v_twist.inc_claims {
                let expected = eval_words(&inc_w, &cl.r_bit, &cl.r_j);
                vctx.assert_eq(&cl.value_lin, &ZkLinear::public(expected));
            }
            for cl in &v_shout {
                let expected = eval_onehot_digits(&rom_digits[cl.comp_idx], &cl.r_u, &cl.r_j);
                vctx.assert_eq(&cl.value_lin, &ZkLinear::public(expected));
            }

            vctx.finish(&aux_proof, &mut vt).map_err(|e| e.to_string())
        };

        run_verify(Gf128::ZERO).expect("ZK BinaryTwist + BinaryShout must verify");
        assert!(run_verify(Gf128::ONE).is_err(), "tampered claim must fail");
    }
}
