//! Zero-knowledge Libra-style characteristic-2 masked sumcheck,
//! 1-level standalone ZK linear-opening PCS (`ZkSmallVectorPcs`),
//! and blinded scalar product proof (`BlindedProductProof`).

use crate::field::{
    dual_r1cs_gruen_range, eq_table, fold_lsb_in_place, fold_lsb_many_in_place, Gf128,
};
use crate::merkle::{
    hash_leaf_batch, hash_leaf_bytes, verify_pruned, Hash, MerkleTree, PrunedMerkleProof,
};
use crate::ntt::BinaryRsCode;
use crate::rng::ZkRng;
use crate::sumcheck::{
    eval_poly_monomial, univariate_skip_vanishing_eval, verify_sumcheck, verify_sumcheck_rounds,
    RoundPoly, SumcheckProof,
};
use crate::transcript::Transcript;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Number of uniform random low-degree basis elements blinding `ZkSmallVectorPcs` (`B = 256 > Q = 145`).
pub const ZK_SMALL_BLIND_LEN: usize = 256;
pub const ZK_SMALL_LOG_INV_RATE: usize = 3;
pub const ZK_SMALL_POW_BITS: u32 = 22;
/// Rate `1/8` (`accept = 9/16`) with `22`-bit Fiat-Shamir PoW grinding and `Q = 145`:
/// - Classical: `(9/16)^145 * 2^(-22) = 2^(-142.36)`.
/// - Post-quantum (Grover): `(9/16)^145 * 2^(-11) = 2^(-131.36)` (`> 128.78` across 6 levels).
pub const ZK_SMALL_QUERIES_120BIT: usize = 145;

// ============================================================================
// 1. Characteristic-2 Libra Mask Polynomial & Masked Sumcheck
// ============================================================================

/// Low-degree separable characteristic-2 mask polynomial in `n` variables and univariate degree `d`:
///
/// ```text
/// g(x_0, ..., x_{n-1}) = sum_{k=0}^{n-1} ( prod_{m=k+1}^{n-1} (1 + x_m) ) * g_k(x_k)
/// ```
/// where `g_k(t) = sum_{j=0}^{d} a_{k,j} * t^j`.
/// Coefficients are stored flat as `coeffs[k * (degree + 1) + j] = a_{k,j}`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Char2MaskPoly {
    pub num_vars: usize,
    pub degree: usize,
    pub coeffs: Vec<Gf128>,
}

impl Char2MaskPoly {
    /// Sample a fresh uniform random mask polynomial of `num_vars` variables and per-variable degree `degree`.
    pub fn random(num_vars: usize, degree: usize, rng: &mut ZkRng) -> Self {
        assert!(degree >= 1);
        let len = num_vars * (degree + 1);
        let coeffs = rng.next_gf128_vec(len);
        Self {
            num_vars,
            degree,
            coeffs,
        }
    }

    /// Construct from flat coefficients (`len == num_vars * (degree + 1)`).
    pub fn from_coeffs(num_vars: usize, degree: usize, coeffs: Vec<Gf128>) -> Self {
        assert!(degree >= 1);
        assert_eq!(coeffs.len(), num_vars * (degree + 1));
        Self {
            num_vars,
            degree,
            coeffs,
        }
    }

    #[inline]
    pub fn stride(&self) -> usize {
        self.degree + 1
    }

    #[inline]
    fn univar_eval(&self, k: usize, t: Gf128) -> Gf128 {
        let base = k * (self.degree + 1);
        let slice = &self.coeffs[base..base + self.degree + 1];
        let mut acc = Gf128::ZERO;
        for &c in slice.iter().rev() {
            acc = acc * t + c;
        }
        acc
    }

    #[inline]
    fn univar_pair_sum(&self, k: usize) -> Gf128 {
        // g_k(0) + g_k(1) = a_{k,0} + (a_{k,0} + sum_{j=1..=d} a_{k,j}) = sum_{j=1..=d} a_{k,j}
        let base = k * (self.degree + 1);
        let mut s = Gf128::ZERO;
        for j in 1..=self.degree {
            s += self.coeffs[base + j];
        }
        s
    }

    /// Hypercube sum `sum_{x in {0,1}^n} g(x)`.
    pub fn total_sum(&self) -> Gf128 {
        if self.num_vars == 0 {
            return Gf128::ZERO;
        }
        self.univar_pair_sum(0)
    }

    /// Compute the compact degree-`d` sumcheck round polynomial `p_{g,k}(t)`
    /// given the running folded accumulator `acc_k` from variables `0..k`.
    pub fn round_poly(&self, k: usize, acc_k: Gf128) -> RoundPoly {
        debug_assert!(k < self.num_vars);
        let base = k * (self.degree + 1);
        let next_pair_sum = if k + 1 < self.num_vars {
            self.univar_pair_sum(k + 1)
        } else {
            Gf128::ZERO
        };
        let c0 = self.coeffs[base] + acc_k + next_pair_sum;
        let mut coeffs = Vec::with_capacity(self.degree);
        coeffs.push(c0);
        for j in 2..=self.degree {
            coeffs.push(self.coeffs[base + j]);
        }
        RoundPoly { coeffs }
    }

    /// Advance accumulator `acc_k` to `acc_{k+1}` upon fixing variable `k` to `r_k`.
    #[inline]
    pub fn advance_acc(&self, k: usize, acc_k: Gf128, r_k: Gf128) -> Gf128 {
        (Gf128::ONE + r_k) * acc_k + self.univar_eval(k, r_k)
    }

    /// Evaluate `g(r_0, ..., r_{n-1})` directly.
    pub fn eval_at(&self, r: &[Gf128]) -> Gf128 {
        debug_assert_eq!(r.len(), self.num_vars);
        let mut acc = Gf128::ZERO;
        for (k, &rk) in r.iter().enumerate() {
            acc = self.advance_acc(k, acc, rk);
        }
        acc
    }

    /// Linear functional weights `<coeffs, w> == total_sum()` over `{0,1}^n`.
    pub fn linear_weights_for_sum(num_vars: usize, degree: usize) -> Vec<Gf128> {
        let mut w = vec![Gf128::ZERO; num_vars * (degree + 1)];
        if num_vars > 0 {
            for j in 1..=degree {
                w[j] = Gf128::ONE;
            }
        }
        w
    }

    /// Linear functional weights `<coeffs, w> == eval_at(r)`.
    pub fn linear_weights_for_eval(r: &[Gf128], degree: usize) -> Vec<Gf128> {
        let n = r.len();
        let stride = degree + 1;
        let mut w = vec![Gf128::ZERO; n * stride];
        if n == 0 {
            return w;
        }
        let mut suf = Gf128::ONE;
        for k in (0..n).rev() {
            let mut pow = suf;
            for j in 0..=degree {
                w[k * stride + j] = pow;
                pow *= r[k];
            }
            suf *= Gf128::ONE + r[k];
        }
        w
    }
}

/// Complete masked sumcheck proof using a `Char2MaskPoly`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZkSumcheckProof {
    pub mask_sum: Gf128,
    pub masked_rounds: SumcheckProof,
    pub mask_eval: Gf128,
}

#[inline]
pub(crate) fn add_scaled_round_poly(f: &RoundPoly, g: &RoundPoly, rho: Gf128) -> RoundPoly {
    debug_assert_eq!(f.coeffs.len(), g.coeffs.len());
    let coeffs = f
        .coeffs
        .iter()
        .zip(&g.coeffs)
        .map(|(&cf, &cg)| cf + rho * cg)
        .collect();
    RoundPoly { coeffs }
}

/// Prove `sum_x f(x) * g(x) = claim` in zero-knowledge using `mask` (`mask.num_vars == num_rounds`, `mask.degree == 2`),
/// consuming `f` and `g` and returning `(proof, challenges, f(r), g(r))`.
pub fn prove_masked_product2(
    mut f: Vec<Gf128>,
    mut g: Vec<Gf128>,
    num_rounds: usize,
    mask: &Char2MaskPoly,
    transcript: &mut Transcript,
) -> (ZkSumcheckProof, Vec<Gf128>, Gf128, Gf128) {
    let (proof, challenges) =
        prove_masked_product2_rounds(&mut f, &mut g, num_rounds, mask, transcript);
    (proof, challenges, f[0], g[0])
}

/// Run one masked degree-2 sumcheck round given plain `(c0, c2)` and update `acc_mask` and `transcript`.
pub fn push_masked_product2_round(
    c0: Gf128,
    c2: Gf128,
    round_idx: usize,
    mask: &Char2MaskPoly,
    rho: Gf128,
    acc_mask: &mut Gf128,
    rounds_out: &mut Vec<RoundPoly>,
    challenges_out: &mut Vec<Gf128>,
    transcript: &mut Transcript,
) -> Gf128 {
    let plain_rp = RoundPoly {
        coeffs: vec![c0, c2],
    };
    let mask_rp = mask.round_poly(round_idx, *acc_mask);
    let masked_rp = add_scaled_round_poly(&plain_rp, &mask_rp, rho);
    transcript.absorb_gf128_slice(b"sc-round", &masked_rp.coeffs);
    let r = transcript.challenge_gf128();
    rounds_out.push(masked_rp);
    challenges_out.push(r);
    *acc_mask = mask.advance_acc(round_idx, *acc_mask, r);
    r
}

/// Continue running masked degree-2 product sumcheck rounds `start_round..end_round` on `f` and `g`.
pub fn prove_masked_product2_with_state(
    f: &mut Vec<Gf128>,
    g: &mut Vec<Gf128>,
    start_round: usize,
    end_round: usize,
    mask: &Char2MaskPoly,
    rho: Gf128,
    acc_mask: &mut Gf128,
    rounds_out: &mut Vec<RoundPoly>,
    challenges_out: &mut Vec<Gf128>,
    transcript: &mut Transcript,
) {
    use rayon::prelude::*;
    debug_assert_eq!(f.len(), g.len());
    debug_assert_eq!(mask.degree, 2);

    #[cfg(feature = "cuda")]
    if end_round > start_round && f.len() >= (1usize << 16) {
        let num_rounds = end_round - start_round;
        let init_state = (
            transcript.clone(),
            *acc_mask,
            Vec::with_capacity(num_rounds),
            Vec::with_capacity(num_rounds),
        );
        if let Some(((t_after, acc_after, gpu_rounds, gpu_chals), mut f_rem, mut g_rem, done)) =
            crate::gpu::prove_product2_rounds_with_cb_cuda(
                f,
                g,
                num_rounds,
                init_state,
                |(t_loc, acc_loc, r_vec, c_vec), rel_idx, c0, c2| {
                    push_masked_product2_round(
                        c0,
                        c2,
                        start_round + rel_idx,
                        mask,
                        rho,
                        acc_loc,
                        r_vec,
                        c_vec,
                        t_loc,
                    )
                },
            )
        {
            *transcript = t_after;
            *acc_mask = acc_after;
            rounds_out.extend(gpu_rounds);
            challenges_out.extend(gpu_chals);
            for k in (start_round + done)..end_round {
                let (c0, c2) = Gf128::product2_sum(&f_rem, &g_rem);
                let r = push_masked_product2_round(
                    c0,
                    c2,
                    k,
                    mask,
                    rho,
                    acc_mask,
                    rounds_out,
                    challenges_out,
                    transcript,
                );
                fold_lsb_in_place(&mut f_rem, r);
                fold_lsb_in_place(&mut g_rem, r);
            }
            *f = f_rem;
            *g = g_rem;
            return;
        }
    }

    for k in start_round..end_round {
        let half = f.len() / 2;
        let (c0, c2) = if half >= 8192 {
            f.par_chunks(8192)
                .zip(g.par_chunks(8192))
                .map(|(fc, gc)| Gf128::product2_sum(fc, gc))
                .reduce(
                    || (Gf128::ZERO, Gf128::ZERO),
                    |(a0, a2), (b0, b2)| (a0 + b0, a2 + b2),
                )
        } else {
            Gf128::product2_sum(f, g)
        };
        let r = push_masked_product2_round(
            c0,
            c2,
            k,
            mask,
            rho,
            acc_mask,
            rounds_out,
            challenges_out,
            transcript,
        );
        fold_lsb_in_place(f, r);
        fold_lsb_in_place(g, r);
    }
}

/// Run `num_rounds` partial degree-2 masked product sumcheck rounds on `f` and `g` (mutating both).
pub fn prove_masked_product2_rounds(
    f: &mut Vec<Gf128>,
    g: &mut Vec<Gf128>,
    num_rounds: usize,
    mask: &Char2MaskPoly,
    transcript: &mut Transcript,
) -> (ZkSumcheckProof, Vec<Gf128>) {
    debug_assert_eq!(f.len(), g.len());
    debug_assert_eq!(mask.num_vars, num_rounds);
    debug_assert_eq!(mask.degree, 2);

    let mask_sum = mask.total_sum();
    transcript.absorb_gf128(b"zk-sc-mask-sum", mask_sum);
    let rho = transcript.challenge_nonzero();

    let mut rounds = Vec::with_capacity(num_rounds);
    let mut challenges = Vec::with_capacity(num_rounds);
    let mut acc_mask = Gf128::ZERO;

    prove_masked_product2_with_state(
        f,
        g,
        0,
        num_rounds,
        mask,
        rho,
        &mut acc_mask,
        &mut rounds,
        &mut challenges,
        transcript,
    );

    let mask_eval = acc_mask;
    transcript.absorb_gf128(b"zk-sc-mask-eval", mask_eval);

    (
        ZkSumcheckProof {
            mask_sum,
            masked_rounds: SumcheckProof { rounds },
            mask_eval,
        },
        challenges,
    )
}

/// Continue degree-2 product sumcheck rounds `start_round..end_round` on `f` and `g`,
/// optionally masking each round polynomial with `masker`.
pub fn prove_product2_with_opt_masker(
    f: &mut Vec<Gf128>,
    g: &mut Vec<Gf128>,
    start_round: usize,
    end_round: usize,
    mut masker: Option<&mut ZkRoundMasker>,
    rounds_out: &mut Vec<RoundPoly>,
    challenges_out: &mut Vec<Gf128>,
    transcript: &mut Transcript,
) {
    use rayon::prelude::*;
    debug_assert_eq!(f.len(), g.len());

    #[cfg(feature = "cuda")]
    if end_round > start_round && f.len() >= (1usize << 16) {
        let num_rounds = end_round - start_round;
        let init_state = (
            transcript.clone(),
            masker.as_deref().cloned(),
            Vec::with_capacity(num_rounds),
            Vec::with_capacity(num_rounds),
        );
        if let Some(((t_after, m_after, gpu_rounds, gpu_chals), mut f_rem, mut g_rem, done)) =
            crate::gpu::prove_product2_rounds_with_cb_cuda(
                f,
                g,
                num_rounds,
                init_state,
                |(t_loc, m_loc, r_vec, c_vec), rel_idx, c0, c2| {
                    let plain_rp = RoundPoly {
                        coeffs: vec![c0, c2],
                    };
                    let (sent_rp, r) = ZkRoundMasker::opt_mask_round(
                        m_loc.as_mut(),
                        start_round + rel_idx,
                        plain_rp,
                        t_loc,
                    );
                    r_vec.push(sent_rp);
                    c_vec.push(r);
                    r
                },
            )
        {
            *transcript = t_after;
            if let (Some(dst_m), Some(src_m)) = (masker.as_deref_mut(), m_after) {
                *dst_m = src_m;
            }
            rounds_out.extend(gpu_rounds);
            challenges_out.extend(gpu_chals);
            for k in (start_round + done)..end_round {
                let (c0, c2) = Gf128::product2_sum(&f_rem, &g_rem);
                let plain_rp = RoundPoly {
                    coeffs: vec![c0, c2],
                };
                let (sent_rp, r) =
                    ZkRoundMasker::opt_mask_round(masker.as_deref_mut(), k, plain_rp, transcript);
                rounds_out.push(sent_rp);
                challenges_out.push(r);
                fold_lsb_in_place(&mut f_rem, r);
                fold_lsb_in_place(&mut g_rem, r);
            }
            *f = f_rem;
            *g = g_rem;
            return;
        }
    }

    for k in start_round..end_round {
        let half = f.len() / 2;
        let (c0, c2) = if half >= 8192 {
            f.par_chunks(8192)
                .zip(g.par_chunks(8192))
                .map(|(fc, gc)| Gf128::product2_sum(fc, gc))
                .reduce(
                    || (Gf128::ZERO, Gf128::ZERO),
                    |(a0, a2), (b0, b2)| (a0 + b0, a2 + b2),
                )
        } else {
            Gf128::product2_sum(f, g)
        };
        let plain_rp = RoundPoly {
            coeffs: vec![c0, c2],
        };
        let (sent_rp, r) =
            ZkRoundMasker::opt_mask_round(masker.as_deref_mut(), k, plain_rp, transcript);
        rounds_out.push(sent_rp);
        challenges_out.push(r);
        fold_lsb_in_place(f, r);
        fold_lsb_in_place(g, r);
    }
}

/// Run `num_rounds` degree-2 product sumcheck rounds on `f` and `g`, optionally masked
/// via `zk` (`plain_init` and `init_lin` must be `Some` iff `zk` is `Some`).
pub fn prove_product2_rounds_opt(
    f: &mut Vec<Gf128>,
    g: &mut Vec<Gf128>,
    num_rounds: usize,
    plain_init: Option<Gf128>,
    init_lin: Option<&ZkLinear>,
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (Vec<RoundPoly>, Vec<Gf128>, Option<ZkVal>) {
    let mut masker = zk.as_deref_mut().map(|z| {
        z.begin_sumcheck(
            num_rounds,
            2,
            plain_init.unwrap(),
            init_lin.unwrap(),
            transcript,
        )
    });
    let mut rounds = Vec::with_capacity(num_rounds);
    let mut challenges = Vec::with_capacity(num_rounds);
    prove_product2_with_opt_masker(
        f,
        g,
        0,
        num_rounds,
        masker.as_mut(),
        &mut rounds,
        &mut challenges,
        transcript,
    );
    let final_zv = masker.map(|m| zk.unwrap().finish_sumcheck(m, &challenges, f[0] * g[0]));
    (rounds, challenges, final_zv)
}

/// Run 5-array Dual-R1CS Gruen Split-Eq degree-3 sumcheck rounds `start_round..tau_cyc.len()` on:
///   `sum_x eq(tau_cyc[start_round..], x) * (a1[x]*b1[x] + gamma*(a2[x]*b2[x]) + cc[x])`
/// optionally masked via `ZkRoundMasker`, accelerating large instances (`>= 32,768` cycles/rows)
/// on CUDA while keeping exact bit-for-bit transcript & `ZkProverCtx` parity with CPU!
#[allow(clippy::too_many_arguments)]
pub fn prove_dual_r1cs_gruen_with_opt_masker(
    a1: &mut Vec<Gf128>,
    b1: &mut Vec<Gf128>,
    a2: &mut Vec<Gf128>,
    b2: &mut Vec<Gf128>,
    cc: &mut Vec<Gf128>,
    gamma: Gf128,
    tau_cyc: &[Gf128],
    start_round: usize,
    claim: &mut Gf128,
    eq_prefix: &mut Gf128,
    mut masker: Option<&mut ZkRoundMasker>,
    rounds_out: &mut Vec<RoundPoly>,
    challenges_out: &mut Vec<Gf128>,
    transcript: &mut Transcript,
) {
    use rayon::prelude::*;
    let end_round = tau_cyc.len();
    debug_assert!(start_round <= end_round);
    debug_assert_eq!(a1.len(), 1usize << (end_round - start_round));
    debug_assert_eq!(b1.len(), a1.len());
    debug_assert_eq!(a2.len(), a1.len());
    debug_assert_eq!(b2.len(), a1.len());
    debug_assert_eq!(cc.len(), a1.len());

    #[allow(unused_mut)]
    let mut cur_round = start_round;

    #[cfg(feature = "cuda")]
    if end_round > start_round && a1.len() >= (1usize << 15) {
        let rem_rounds = end_round - start_round;
        let init_state = (
            transcript.clone(),
            masker.as_deref().cloned(),
            *claim,
            *eq_prefix,
            Vec::with_capacity(rem_rounds),
            Vec::with_capacity(rem_rounds),
        );
        if let Some((
            (t_after, m_after, claim_after, eq_after, gpu_rounds, gpu_chals),
            [r_a1, r_b1, r_a2, r_b2, r_cc],
            done,
        )) = crate::gpu::prove_eq_dual_r1cs_gruen_with_cb_cuda(
            a1,
            b1,
            a2,
            b2,
            cc,
            gamma,
            &tau_cyc[start_round..end_round],
            init_state,
            |(t_loc, m_loc, cl_loc, eq_loc, r_vec, c_vec), rel_idx, q0_raw, q1_raw, q2_raw| {
                let round = start_round + rel_idx;
                let tau_i = tau_cyc[round];
                let rp = crate::sumcheck::gruen_deg3_round(
                    tau_i, *cl_loc, *eq_loc, q0_raw, q2_raw, q1_raw,
                );
                let (sent_rp, r) =
                    ZkRoundMasker::opt_mask_round(m_loc.as_mut(), round, rp.clone(), t_loc);
                *cl_loc = rp.eval_at(*cl_loc, r);
                *eq_loc *= Gf128::ONE + tau_i + r;
                r_vec.push(sent_rp);
                c_vec.push(r);
                r
            },
        ) {
            *transcript = t_after;
            if let (Some(dst_m), Some(src_m)) = (masker.as_deref_mut(), m_after) {
                *dst_m = src_m;
            }
            *claim = claim_after;
            *eq_prefix = eq_after;
            rounds_out.extend(gpu_rounds);
            challenges_out.extend(gpu_chals);
            *a1 = r_a1;
            *b1 = r_b1;
            *a2 = r_a2;
            *b2 = r_b2;
            *cc = r_cc;
            cur_round = start_round + done;
        }
    }

    let fx_gamma = crate::field::FixedGf128::new(gamma);
    for round in cur_round..end_round {
        let half = a1.len() / 2;
        let tau_i = tau_cyc[round];
        let need_q1 = tau_i.is_zero();
        let rem = &tau_cyc[round + 1..];
        let lo_bits = rem.len() / 2;
        let eq_lo = eq_table(&rem[..lo_bits]);
        let eq_hi = eq_table(&rem[lo_bits..]);

        let (q0, q1, q2) = if half >= 4096 {
            let nc = half.div_ceil(1024);
            (0..nc)
                .into_par_iter()
                .map(|ci| {
                    dual_r1cs_gruen_range(
                        a1,
                        b1,
                        a2,
                        b2,
                        cc,
                        &eq_lo,
                        &eq_hi,
                        lo_bits,
                        fx_gamma,
                        need_q1,
                        ci * 1024,
                        ((ci + 1) * 1024).min(half),
                    )
                })
                .reduce(
                    || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                    |(p0, p1, p2), (r0, r1, r2)| (p0 + r0, p1 + r1, p2 + r2),
                )
        } else {
            dual_r1cs_gruen_range(
                a1, b1, a2, b2, cc, &eq_lo, &eq_hi, lo_bits, fx_gamma, need_q1, 0, half,
            )
        };

        let rp = crate::sumcheck::gruen_deg3_round(tau_i, *claim, *eq_prefix, q0, q2, q1);
        let (sent_rp, r) =
            ZkRoundMasker::opt_mask_round(masker.as_deref_mut(), round, rp.clone(), transcript);
        *claim = rp.eval_at(*claim, r);
        *eq_prefix *= Gf128::ONE + tau_i + r;
        rounds_out.push(sent_rp);
        challenges_out.push(r);

        fold_lsb_many_in_place(&mut [a1, b1, a2, b2, cc], r);
    }
}

/// Verify a masked sumcheck proof given `initial_claim`.
/// Returns `(challenges, unmasked_final_claim, rho)`.
///
/// NOTE: The caller MUST also verify (e.g., via `ZkSmallVectorPcs`) that `proof.mask_sum`
/// and `proof.mask_eval` match the committed mask polynomial `mask` at `challenges`!
pub fn verify_masked_sumcheck(
    proof: &ZkSumcheckProof,
    initial_claim: Gf128,
    num_rounds: usize,
    max_degree: usize,
    transcript: &mut Transcript,
) -> Option<(Vec<Gf128>, Gf128, Gf128)> {
    transcript.absorb_gf128(b"zk-sc-mask-sum", proof.mask_sum);
    let rho = transcript.challenge_nonzero();
    let masked_init = initial_claim + rho * proof.mask_sum;
    let (challenges, masked_final) = crate::sumcheck::verify_sumcheck(
        &proof.masked_rounds,
        masked_init,
        num_rounds,
        max_degree,
        transcript,
    )?;
    transcript.absorb_gf128(b"zk-sc-mask-eval", proof.mask_eval);
    let unmasked_final = masked_final + rho * proof.mask_eval;
    Some((challenges, unmasked_final, rho))
}

// ============================================================================
// 2. Standalone 1-Level ZK Linear-Opening PCS (`ZkSmallVectorPcs`)
// ============================================================================

/// A linear inner-product claim `<vals[offset..offset+weights.len()], weights> == value`
/// against a committed secret vector `vals` inside [`ZkSmallVectorPcs`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZkSmallLinearClaim {
    pub offset: usize,
    pub weights: Vec<Gf128>,
    pub value: Gf128,
}

/// A sparse linear inner-product claim `sum_{(slot, w) in terms} w * vals[slot] == value`
/// against a committed secret vector `vals` inside [`ZkSmallVectorPcs`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZkSparseLinearClaim {
    pub terms: Vec<(usize, Gf128)>,
    pub value: Gf128,
}

/// Deterministic 2D matrix dimensions `(log_r, log_data, log_k)` for `ZkSmallVectorPcs`
/// from `log_m in 9..=22`:
/// - `R = 1 << log_r` (`512` for `log_m <= 11`, `1024` for `12..=13`, `2048` for `>= 14`)
/// - `D = 1 << log_data` payload slots per column (`256`, `512`, or `1024`, placed at rows `256..256+D`)
/// - `K = 1 << log_k` interleaved columns (`1` when `log_m == 9`, `D * K >= (1 << log_m) - 256`)
///
/// Every column starts with `ZK_SMALL_BLIND_LEN = 256 > Q = 145` independent uniform random
/// low-degree basis elements, preserving exact 120-bit HVZK while keeping proof size optimal
/// (notably avoiding NTT/Merkle blowup at `log_m = 10..=11`).
#[inline]
pub const fn zk_small_dims(log_m: usize) -> (usize, usize, usize) {
    if log_m <= 11 {
        (9, 8, log_m - 8)
    } else if log_m <= 13 {
        (10, 9, log_m - 9)
    } else {
        (11, 10, log_m - 10)
    }
}

/// Optional `log_k`-round masked column-folding sumcheck payload (present iff `log_k > 0`).
///
/// Note: `g_eval = g_sc(r_c)` is intentionally NOT sent in the proof (which would unmask the folded
/// inner product `<M(r_c), W(r_c)>` on the secret committed vector). Instead, `rho * g_sc(r_c)` is
/// combined directly with `<M(r_c), W(r_c)>` and `lambda_g * g_sum` under a single blinding scalar `s_u`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZkSmallColSumcheck {
    pub g_sum: Gf128,
    pub masked_rounds: SumcheckProof,
    pub z_g: Vec<Gf128>,
}

/// Prover commitment state for a vector of secret mask elements packed as a `K`-column × `R`-row
/// matrix with `ZK_SMALL_BLIND_LEN = 256` uniform random low-degree blinding rows per column,
/// co-committed in one unified Merkle tree alongside its one-time opening mask columns
/// (`[u_m]` for `log_k == 0`, or `[u_m, col_g, u_g]` for `log_k > 0`).
#[derive(Clone)]
pub struct ZkSmallVectorPcs {
    pub vals_len: usize,
    pub log_m: usize,
    pub rs: BinaryRsCode,
    /// Column-major payload matrix `cols[c][0..R]` (`K` columns of length `R`).
    cols: Vec<Vec<Gf128>>,
    /// Pre-committed one-time opening mask column `u_m[0..R]`.
    u_m: Vec<Gf128>,
    /// Pre-committed 2D column-folding sumcheck masks `(g_sc, col_g, u_g)` when `log_k > 0`.
    g_sc_cols: Option<(Char2MaskPoly, Vec<Gf128>, Vec<Gf128>)>,
    /// Row-major encoded matrix `cw_rows[q * total_cols .. (q + 1) * total_cols]`.
    cw_rows: Vec<Gf128>,
    tree: MerkleTree,
    /// Runtime guard ensuring the pre-committed one-time masks are never opened twice.
    opened: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ZkSmallVectorProof {
    pub col_sc: Option<ZkSmallColSumcheck>,
    pub s_u: Gf128,
    pub m_masked: Vec<Gf128>,
    pub m_openings: Vec<Gf128>,
    pub m_merkle: PrunedMerkleProof,
    pub u_openings: Vec<Gf128>,
    pub pow_nonce: u64,
}

fn commit_cols_rs(cols: &[Vec<Gf128>], rs: &BinaryRsCode) -> (Vec<Gf128>, MerkleTree) {
    let k = cols.len();
    let n = rs.block_len();
    let mut cw_rows: Vec<Gf128> = Vec::with_capacity(n * k);
    unsafe {
        cw_rows.set_len(n * k);
    }
    if k >= 4 {
        use rayon::prelude::*;
        let encoded_cols: Vec<Vec<Gf128>> = cols
            .par_iter()
            .map(|col| {
                let mut cw_col = vec![Gf128::ZERO; n];
                rs.encode_into(col, &mut cw_col);
                cw_col
            })
            .collect();
        cw_rows
            .par_chunks_mut(k * 256)
            .enumerate()
            .for_each(|(blk, dst_tile)| {
                let q0 = blk * 256;
                let rows = dst_tile.len() / k;
                for c in 0..k {
                    let src = &encoded_cols[c][q0..q0 + rows];
                    for (i, &v) in src.iter().enumerate() {
                        dst_tile[i * k + c] = v;
                    }
                }
            });
    } else {
        let mut cw_col = vec![Gf128::ZERO; n];
        for (c, col) in cols.iter().enumerate() {
            rs.encode_into(col, &mut cw_col);
            for q in 0..n {
                cw_rows[q * k + c] = cw_col[q];
            }
        }
    }
    let leaf_bytes = k * 16;
    let tree = MerkleTree::build_with(n, |start, out_hashes| {
        hash_leaf_batch(
            bytemuck::cast_slice(&cw_rows[start * k..(start + out_hashes.len()) * k]),
            leaf_bytes,
            out_hashes,
        );
    });
    (cw_rows, tree)
}

fn hash_gf128_row_leaf(row: &[Gf128]) -> Hash {
    #[cfg(target_endian = "little")]
    {
        hash_leaf_bytes(bytemuck::cast_slice(row))
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut buf = Vec::with_capacity(row.len() * 16);
        for v in row {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        hash_leaf_bytes(&buf)
    }
}

impl ZkSmallVectorPcs {
    /// Commit to `vals` with `ZK_SMALL_BLIND_LEN` uniform random low-degree blinding elements per column.
    pub fn commit(vals: &[Gf128], rng: &mut ZkRng) -> Self {
        let m = (ZK_SMALL_BLIND_LEN + vals.len())
            .max(512)
            .next_power_of_two();
        let log_m = m.trailing_zeros() as usize;
        let (log_r, log_data, log_k) = zk_small_dims(log_m);
        let r = 1usize << log_r;
        let d = 1usize << log_data;
        let k = 1usize << log_k;
        let rs = BinaryRsCode::new(log_r, log_r + ZK_SMALL_LOG_INV_RATE);

        let u_row_len = if log_k == 0 { 1 } else { 3 };
        let mut all_cols = Vec::with_capacity(k + u_row_len);
        let mut cols = Vec::with_capacity(k);
        for c in 0..k {
            let mut col = vec![Gf128::ZERO; r];
            let blind = rng.next_gf128_vec(ZK_SMALL_BLIND_LEN);
            col[..ZK_SMALL_BLIND_LEN].copy_from_slice(&blind);
            let start = c * d;
            if start < vals.len() {
                let take = (vals.len() - start).min(d);
                col[ZK_SMALL_BLIND_LEN..ZK_SMALL_BLIND_LEN + take]
                    .copy_from_slice(&vals[start..start + take]);
            }
            all_cols.push(col.clone());
            cols.push(col);
        }

        let u_m = rng.next_gf128_vec(r);
        all_cols.push(u_m.clone());
        let g_sc_cols = if log_k == 0 {
            None
        } else {
            let g_sc = Char2MaskPoly::random(log_k, 2, rng);
            let mut col_g = vec![Gf128::ZERO; r];
            let g_blind = rng.next_gf128_vec(ZK_SMALL_BLIND_LEN);
            col_g[..ZK_SMALL_BLIND_LEN].copy_from_slice(&g_blind);
            col_g[ZK_SMALL_BLIND_LEN..ZK_SMALL_BLIND_LEN + g_sc.coeffs.len()]
                .copy_from_slice(&g_sc.coeffs);
            let u_g = rng.next_gf128_vec(r);
            all_cols.push(col_g.clone());
            all_cols.push(u_g.clone());
            Some((g_sc, col_g, u_g))
        };

        let (cw_rows, tree) = commit_cols_rs(&all_cols, &rs);
        Self {
            vals_len: vals.len(),
            log_m,
            rs,
            cols,
            u_m,
            g_sc_cols,
            cw_rows,
            tree,
            opened: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }

    #[inline]
    pub fn commitment(&self) -> Hash {
        self.tree.root()
    }

    /// Batch-open arbitrary public linear claims `<vals[offset..], weights> == value` in zero-knowledge.
    pub fn open_linear_claims(
        &self,
        claims: &[ZkSmallLinearClaim],
        rng: &mut ZkRng,
        transcript: &mut Transcript,
    ) -> ZkSmallVectorProof {
        let (_, log_data, log_k) = zk_small_dims(self.log_m);
        let cap = 1usize << (log_data + log_k);
        let cm_m = self.commitment();

        transcript.absorb_hash(b"zk-small-cm", &cm_m);
        transcript.absorb_u64(b"zk-small-log-m", self.log_m as u64);
        transcript.absorb_u64(b"zk-small-inv-rate", ZK_SMALL_LOG_INV_RATE as u64);
        transcript.absorb_u64(b"zk-small-pow-bits", ZK_SMALL_POW_BITS as u64);
        transcript.absorb_u64(b"zk-small-queries", ZK_SMALL_QUERIES_120BIT as u64);
        transcript.absorb_u64(b"zk-small-nclaims", claims.len() as u64);
        for c in claims {
            assert!(
                c.offset + c.weights.len() <= self.vals_len,
                "linear claim out of committed vector bounds"
            );
            transcript.absorb_u64(b"zk-small-off", c.offset as u64);
            transcript.absorb_gf128_slice(b"zk-small-w", &c.weights);
            transcript.absorb_gf128(b"zk-small-val", c.value);
        }
        let lambdas = transcript.challenge_vec(claims.len());

        let mut w_data = vec![Gf128::ZERO; cap];
        for (c, &lam) in claims.iter().zip(&lambdas) {
            if lam.is_zero() {
                continue;
            }
            for (j, &wj) in c.weights.iter().enumerate() {
                w_data[c.offset + j] += lam * wj;
            }
        }
        self.open_weighted_data(&w_data, rng, transcript)
    }

    /// Batch-open arbitrary sparse public linear claims `sum (w_j * vals[slot_j]) == value` in zero-knowledge.
    pub fn open_sparse_linear_claims(
        &self,
        claims: &[ZkSparseLinearClaim],
        rng: &mut ZkRng,
        transcript: &mut Transcript,
    ) -> ZkSmallVectorProof {
        let (_, log_data, log_k) = zk_small_dims(self.log_m);
        let cap = 1usize << (log_data + log_k);
        let cm_m = self.commitment();

        transcript.absorb_hash(b"zk-small-cm", &cm_m);
        transcript.absorb_u64(b"zk-small-log-m", self.log_m as u64);
        transcript.absorb_u64(b"zk-small-inv-rate", ZK_SMALL_LOG_INV_RATE as u64);
        transcript.absorb_u64(b"zk-small-pow-bits", ZK_SMALL_POW_BITS as u64);
        transcript.absorb_u64(b"zk-small-queries", ZK_SMALL_QUERIES_120BIT as u64);
        transcript.absorb_u64(b"zk-small-nclaims", claims.len() as u64);
        let mut h = Sha256::new();
        h.update(b"zk-small-sparse-claims-v1");
        for c in claims {
            h.update((c.terms.len() as u64).to_le_bytes());
            for &(slot, w) in &c.terms {
                assert!(
                    slot < self.vals_len,
                    "sparse linear claim slot {} out of bounds {}",
                    slot,
                    self.vals_len
                );
                h.update((slot as u32).to_le_bytes());
                h.update(w.to_le_bytes());
            }
            h.update(c.value.to_le_bytes());
        }
        let claims_h: Hash = h.finalize().into();
        transcript.absorb_hash(b"zk-small-claims-h", &claims_h);
        let lambdas = transcript.challenge_vec(claims.len());

        let mut w_data = vec![Gf128::ZERO; cap];
        for (c, &lam) in claims.iter().zip(&lambdas) {
            if lam.is_zero() {
                continue;
            }
            for &(slot, w) in &c.terms {
                w_data[slot] += lam * w;
            }
        }
        self.open_weighted_data(&w_data, rng, transcript)
    }

    fn open_weighted_data(
        &self,
        w_data: &[Gf128],
        _rng: &mut ZkRng,
        transcript: &mut Transcript,
    ) -> ZkSmallVectorProof {
        assert!(
            !self.opened.swap(true, std::sync::atomic::Ordering::Relaxed),
            "ZkSmallVectorPcs one-time blinding columns must not be opened more than once"
        );
        let (log_r, log_data, log_k) = zk_small_dims(self.log_m);
        let r = 1usize << log_r;
        let d = 1usize << log_data;
        let k = 1usize << log_k;

        if log_k == 0 {
            let s_u = Gf128::dot(
                &self.u_m[ZK_SMALL_BLIND_LEN..ZK_SMALL_BLIND_LEN + d],
                &w_data[..d],
            );

            transcript.absorb_gf128(b"zk-small-su", s_u);
            let zeta = transcript.challenge_nonzero();

            let mut m_masked = self.cols[0].clone();
            Gf128::axpy_slice(&mut m_masked, &self.u_m, zeta);
            transcript.absorb_gf128_slice(b"zk-small-zm", &m_masked);

            let pow_nonce = transcript.grind_pow(ZK_SMALL_POW_BITS);
            let queries =
                transcript.challenge_distinct_queries(self.rs.block_len(), ZK_SMALL_QUERIES_120BIT);

            let mut m_openings = Vec::with_capacity(queries.len());
            let mut u_openings = Vec::with_capacity(queries.len());
            for &q in &queries {
                m_openings.push(self.cw_rows[q * 2]);
                u_openings.push(self.cw_rows[q * 2 + 1]);
            }
            let m_merkle = self.tree.prove(&queries);

            return ZkSmallVectorProof {
                col_sc: None,
                s_u,
                m_masked,
                m_openings,
                m_merkle,
                u_openings,
                pow_nonce,
            };
        }

        // 2D matrix mode (log_k > 0): `(u_m, col_g, u_g)` are co-committed as columns `k..k+3` of `self.tree`.
        let (ref g_sc, ref col_g, ref u_g) = *self
            .g_sc_cols
            .as_ref()
            .expect("g_sc_cols present for log_k > 0");
        let g_sum = g_sc.total_sum();

        transcript.absorb_gf128(b"zk-small-gsum", g_sum);
        let rho = transcript.challenge_nonzero();

        // Run `log_k`-round degree-2 masked sumcheck over columns `c in {0,1}^{log_k}`.
        let mut cur_m: Vec<Vec<Gf128>> = self
            .cols
            .iter()
            .map(|col| col[ZK_SMALL_BLIND_LEN..ZK_SMALL_BLIND_LEN + d].to_vec())
            .collect();
        let mut cur_w: Vec<Vec<Gf128>> = (0..k)
            .map(|c| w_data[c * d..(c + 1) * d].to_vec())
            .collect();

        let mut masked_rounds = Vec::with_capacity(log_k);
        let mut r_c = Vec::with_capacity(log_k);
        let mut acc_mask = Gf128::ZERO;
        for round in 0..log_k {
            let half = cur_m.len() >> 1;
            let mut c0 = Gf128::ZERO;
            let mut c2 = Gf128::ZERO;
            for p in 0..half {
                let (s0, s2) = Gf128::product2_sum_disjoint(
                    &cur_m[2 * p],
                    &cur_m[2 * p + 1],
                    &cur_w[2 * p],
                    &cur_w[2 * p + 1],
                );
                c0 += s0;
                c2 += s2;
            }
            let rj = push_masked_product2_round(
                c0,
                c2,
                round,
                g_sc,
                rho,
                &mut acc_mask,
                &mut masked_rounds,
                &mut r_c,
                transcript,
            );

            let fx_rj = crate::field::FixedGf128::new(rj);
            let mut next_m = Vec::with_capacity(half);
            let mut next_w = Vec::with_capacity(half);
            for p in 0..half {
                let mut nm = vec![Gf128::ZERO; d];
                let mut nw = vec![Gf128::ZERO; d];
                let m0 = &cur_m[2 * p];
                let m1 = &cur_m[2 * p + 1];
                let w0 = &cur_w[2 * p];
                let w1 = &cur_w[2 * p + 1];
                for j in 0..d {
                    nm[j] = m0[j] + fx_rj.mul(m0[j] + m1[j]);
                    nw[j] = w0[j] + fx_rj.mul(w0[j] + w1[j]);
                }
                next_m.push(nm);
                next_w.push(nw);
            }
            cur_m = next_m;
            cur_w = next_w;
        }
        let lambda_g = transcript.challenge_gf128();
        let w_fold = &cur_w[0];
        let w_gsum = Char2MaskPoly::linear_weights_for_sum(log_k, 2);
        let w_geval = Char2MaskPoly::linear_weights_for_eval(&r_c, 2);
        let w_g: Vec<Gf128> = w_gsum
            .iter()
            .zip(&w_geval)
            .map(|(&ws, &we)| lambda_g * ws + rho * we)
            .collect();
        let s_u = Gf128::dot(
            &self.u_m[ZK_SMALL_BLIND_LEN..ZK_SMALL_BLIND_LEN + d],
            w_fold,
        ) + Gf128::dot(
            &u_g[ZK_SMALL_BLIND_LEN..ZK_SMALL_BLIND_LEN + w_g.len()],
            &w_g,
        );

        transcript.absorb_gf128(b"zk-small-su", s_u);
        let zeta = transcript.challenge_nonzero();

        let eq_rc = eq_table(&r_c);
        let mut m_masked = vec![Gf128::ZERO; r];
        for (c, &ec) in eq_rc.iter().enumerate() {
            Gf128::axpy_slice(&mut m_masked, &self.cols[c], ec);
        }
        Gf128::axpy_slice(&mut m_masked, &self.u_m, zeta);

        let mut z_g = col_g.clone();
        Gf128::axpy_slice(&mut z_g, u_g, zeta);

        transcript.absorb_gf128_slice(b"zk-small-zm", &m_masked);
        transcript.absorb_gf128_slice(b"zk-small-zg", &z_g);
        let _eta = transcript.challenge_gf128();
        let pow_nonce = transcript.grind_pow(ZK_SMALL_POW_BITS);
        let queries =
            transcript.challenge_distinct_queries(self.rs.block_len(), ZK_SMALL_QUERIES_120BIT);

        let total_cols = k + 3;
        let mut m_openings = Vec::with_capacity(queries.len() * k);
        let mut u_openings = Vec::with_capacity(queries.len() * 3);
        for &q in &queries {
            let row = &self.cw_rows[q * total_cols..(q + 1) * total_cols];
            m_openings.extend_from_slice(&row[..k]);
            u_openings.extend_from_slice(&row[k..]);
        }
        let m_merkle = self.tree.prove(&queries);

        ZkSmallVectorProof {
            col_sc: Some(ZkSmallColSumcheck {
                g_sum,
                masked_rounds: SumcheckProof {
                    rounds: masked_rounds,
                },
                z_g,
            }),
            s_u,
            m_masked,
            m_openings,
            m_merkle,
            u_openings,
            pow_nonce,
        }
    }
}

/// Verify a batch of public linear claims against `(cm_m, log_m)` committed in `ZkSmallVectorPcs`.
pub fn verify_small_linear_claims(
    cm_m: &Hash,
    log_m: usize,
    claims: &[ZkSmallLinearClaim],
    proof: &ZkSmallVectorProof,
    transcript: &mut Transcript,
) -> Result<(), &'static str> {
    if log_m < 9 || log_m > 22 {
        return Err("ZkSmallVectorPcs log_m out of valid range");
    }
    let m = 1usize << log_m;
    let (log_r, log_data, log_k) = zk_small_dims(log_m);
    if proof.m_masked.len() != (1usize << log_r) {
        return Err("ZkSmallVectorPcs m_masked length mismatch");
    }

    transcript.absorb_hash(b"zk-small-cm", cm_m);
    transcript.absorb_u64(b"zk-small-log-m", log_m as u64);
    transcript.absorb_u64(b"zk-small-inv-rate", ZK_SMALL_LOG_INV_RATE as u64);
    transcript.absorb_u64(b"zk-small-pow-bits", ZK_SMALL_POW_BITS as u64);
    transcript.absorb_u64(b"zk-small-queries", ZK_SMALL_QUERIES_120BIT as u64);
    transcript.absorb_u64(b"zk-small-nclaims", claims.len() as u64);
    for c in claims {
        if c.offset
            .checked_add(c.weights.len())
            .and_then(|end| end.checked_add(ZK_SMALL_BLIND_LEN))
            .map_or(true, |tot| tot > m)
        {
            return Err("ZkSmallVectorPcs claim range exceeds m");
        }
        transcript.absorb_u64(b"zk-small-off", c.offset as u64);
        transcript.absorb_gf128_slice(b"zk-small-w", &c.weights);
        transcript.absorb_gf128(b"zk-small-val", c.value);
    }
    let lambdas = transcript.challenge_vec(claims.len());

    let d = 1usize << log_data;
    let d_mask = d - 1;
    let mut v_comb = Gf128::ZERO;
    for (c, &lam) in claims.iter().zip(&lambdas) {
        v_comb += lam * c.value;
    }

    verify_weighted_2d(
        cm_m,
        log_r,
        log_data,
        log_k,
        v_comb,
        proof,
        transcript,
        |eq_rc| {
            let mut w_fold = vec![Gf128::ZERO; d];
            for (c, &lam) in claims.iter().zip(&lambdas) {
                if lam.is_zero() {
                    continue;
                }
                for (j, &wj) in c.weights.iter().enumerate() {
                    let slot = c.offset + j;
                    let col = slot >> log_data;
                    let row = slot & d_mask;
                    w_fold[row] += lam * eq_rc[col] * wj;
                }
            }
            w_fold
        },
    )
}

/// Verify a batch of public sparse linear claims against `(cm_m, log_m)` committed in `ZkSmallVectorPcs`.
pub fn verify_sparse_linear_claims(
    cm_m: &Hash,
    log_m: usize,
    claims: &[ZkSparseLinearClaim],
    proof: &ZkSmallVectorProof,
    transcript: &mut Transcript,
) -> Result<(), &'static str> {
    if log_m < 9 || log_m > 22 {
        return Err("ZkSmallVectorPcs log_m out of valid range");
    }
    let m = 1usize << log_m;
    let (log_r, log_data, log_k) = zk_small_dims(log_m);
    if proof.m_masked.len() != (1usize << log_r) {
        return Err("ZkSmallVectorPcs m_masked length mismatch");
    }

    transcript.absorb_hash(b"zk-small-cm", cm_m);
    transcript.absorb_u64(b"zk-small-log-m", log_m as u64);
    transcript.absorb_u64(b"zk-small-inv-rate", ZK_SMALL_LOG_INV_RATE as u64);
    transcript.absorb_u64(b"zk-small-pow-bits", ZK_SMALL_POW_BITS as u64);
    transcript.absorb_u64(b"zk-small-queries", ZK_SMALL_QUERIES_120BIT as u64);
    transcript.absorb_u64(b"zk-small-nclaims", claims.len() as u64);
    let mut h = Sha256::new();
    h.update(b"zk-small-sparse-claims-v1");
    for c in claims {
        h.update((c.terms.len() as u64).to_le_bytes());
        for &(slot, w) in &c.terms {
            if slot
                .checked_add(ZK_SMALL_BLIND_LEN)
                .map_or(true, |idx| idx >= m)
            {
                return Err("ZkSmallVectorPcs sparse claim slot exceeds m");
            }
            h.update((slot as u32).to_le_bytes());
            h.update(w.to_le_bytes());
        }
        h.update(c.value.to_le_bytes());
    }
    let claims_h: Hash = h.finalize().into();
    transcript.absorb_hash(b"zk-small-claims-h", &claims_h);
    let lambdas = transcript.challenge_vec(claims.len());

    let d = 1usize << log_data;
    let d_mask = d - 1;
    let mut v_comb = Gf128::ZERO;
    for (c, &lam) in claims.iter().zip(&lambdas) {
        v_comb += lam * c.value;
    }

    verify_weighted_2d(
        cm_m,
        log_r,
        log_data,
        log_k,
        v_comb,
        proof,
        transcript,
        |eq_rc| {
            let mut w_fold = vec![Gf128::ZERO; d];
            for (c, &lam) in claims.iter().zip(&lambdas) {
                if lam.is_zero() {
                    continue;
                }
                for &(slot, w) in &c.terms {
                    let col = slot >> log_data;
                    let row = slot & d_mask;
                    w_fold[row] += lam * eq_rc[col] * w;
                }
            }
            w_fold
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn verify_weighted_2d<F>(
    cm_m: &Hash,
    log_r: usize,
    log_data: usize,
    log_k: usize,
    v_comb: Gf128,
    proof: &ZkSmallVectorProof,
    transcript: &mut Transcript,
    build_w_fold: F,
) -> Result<(), &'static str>
where
    F: FnOnce(&[Gf128]) -> Vec<Gf128>,
{
    let r = 1usize << log_r;
    let d = 1usize << log_data;
    let k = 1usize << log_k;
    let log_block = log_r + ZK_SMALL_LOG_INV_RATE;
    let rs = BinaryRsCode::new(log_r, log_block);

    if log_k == 0 {
        if proof.col_sc.is_some() {
            return Err("ZkSmallVectorPcs unexpected col_sc for log_k == 0");
        }
        transcript.absorb_gf128(b"zk-small-su", proof.s_u);
        let zeta = transcript.challenge_nonzero();
        transcript.absorb_gf128_slice(b"zk-small-zm", &proof.m_masked);

        if !transcript.verify_pow(proof.pow_nonce, ZK_SMALL_POW_BITS) {
            return Err("ZkSmallVectorPcs invalid PoW nonce");
        }
        let queries =
            transcript.challenge_distinct_queries(rs.block_len(), ZK_SMALL_QUERIES_120BIT);
        if proof.m_openings.len() != queries.len() || proof.u_openings.len() != queries.len() {
            return Err("ZkSmallVectorPcs query opening count mismatch");
        }
        let leaf_hashes: Vec<Hash> = proof
            .m_openings
            .iter()
            .zip(&proof.u_openings)
            .map(|(&mv, &uv)| hash_gf128_row_leaf(&[mv, uv]))
            .collect();
        if !verify_pruned(cm_m, log_block, &queries, &leaf_hashes, &proof.m_merkle) {
            return Err("ZkSmallVectorPcs m Merkle verification failed");
        }
        let w_fold = build_w_fold(&[Gf128::ONE]);
        let got_inner = Gf128::dot(
            &proof.m_masked[ZK_SMALL_BLIND_LEN..ZK_SMALL_BLIND_LEN + d],
            &w_fold,
        );
        if got_inner != v_comb + zeta * proof.s_u {
            return Err("ZkSmallVectorPcs inner product mismatch");
        }
        let mut cw_masked = vec![Gf128::ZERO; rs.block_len()];
        rs.encode_into(&proof.m_masked, &mut cw_masked);
        for ((&q, &mq), &uq) in queries.iter().zip(&proof.m_openings).zip(&proof.u_openings) {
            if cw_masked[q] != mq + zeta * uq {
                return Err("ZkSmallVectorPcs RS consistency check failed");
            }
        }
        return Ok(());
    }

    let sc = proof
        .col_sc
        .as_ref()
        .ok_or("ZkSmallVectorPcs missing col_sc for log_k > 0")?;
    if sc.z_g.len() != r {
        return Err("ZkSmallVectorPcs z_g length mismatch");
    }

    transcript.absorb_gf128(b"zk-small-gsum", sc.g_sum);
    let rho = transcript.challenge_nonzero();
    let (r_c, masked_final) = verify_sumcheck(
        &sc.masked_rounds,
        v_comb + rho * sc.g_sum,
        log_k,
        2,
        transcript,
    )
    .ok_or("ZkSmallVectorPcs col sumcheck failed")?;

    let lambda_g = transcript.challenge_gf128();
    transcript.absorb_gf128(b"zk-small-su", proof.s_u);
    let zeta = transcript.challenge_nonzero();
    transcript.absorb_gf128_slice(b"zk-small-zm", &proof.m_masked);
    transcript.absorb_gf128_slice(b"zk-small-zg", &sc.z_g);
    let eta = transcript.challenge_gf128();
    if !transcript.verify_pow(proof.pow_nonce, ZK_SMALL_POW_BITS) {
        return Err("ZkSmallVectorPcs invalid PoW nonce");
    }
    let queries = transcript.challenge_distinct_queries(rs.block_len(), ZK_SMALL_QUERIES_120BIT);

    if proof.m_openings.len() != queries.len() * k || proof.u_openings.len() != queries.len() * 3 {
        return Err("ZkSmallVectorPcs query opening count mismatch");
    }

    let mut row_buf = vec![Gf128::ZERO; k + 3];
    let leaf_hashes: Vec<Hash> = proof
        .m_openings
        .chunks_exact(k)
        .zip(proof.u_openings.chunks_exact(3))
        .map(|(mr, ur)| {
            row_buf[..k].copy_from_slice(mr);
            row_buf[k..].copy_from_slice(ur);
            hash_gf128_row_leaf(&row_buf)
        })
        .collect();
    if !verify_pruned(cm_m, log_block, &queries, &leaf_hashes, &proof.m_merkle) {
        return Err("ZkSmallVectorPcs m Merkle verification failed");
    }

    let eq_rc = eq_table(&r_c);
    let w_fold = build_w_fold(&eq_rc);
    let got_inner = Gf128::dot(
        &proof.m_masked[ZK_SMALL_BLIND_LEN..ZK_SMALL_BLIND_LEN + d],
        &w_fold,
    );

    let w_gsum = Char2MaskPoly::linear_weights_for_sum(log_k, 2);
    let w_geval = Char2MaskPoly::linear_weights_for_eval(&r_c, 2);
    let w_g: Vec<Gf128> = w_gsum
        .iter()
        .zip(&w_geval)
        .map(|(&ws, &we)| lambda_g * ws + rho * we)
        .collect();
    let got_g = Gf128::dot(
        &sc.z_g[ZK_SMALL_BLIND_LEN..ZK_SMALL_BLIND_LEN + w_g.len()],
        &w_g,
    );
    if got_inner + got_g != (masked_final + lambda_g * sc.g_sum) + zeta * proof.s_u {
        return Err("ZkSmallVectorPcs combined inner product mismatch");
    }

    let mut z_comb = proof.m_masked.clone();
    Gf128::axpy_slice(&mut z_comb, &sc.z_g, eta);
    let mut cw_comb = vec![Gf128::ZERO; rs.block_len()];
    rs.encode_into(&z_comb, &mut cw_comb);

    for (i, &q) in queries.iter().enumerate() {
        let m_row = &proof.m_openings[i * k..(i + 1) * k];
        let u_row = &proof.u_openings[i * 3..(i + 1) * 3];
        let m_fold_q = Gf128::dot(m_row, &eq_rc);
        let expected = (m_fold_q + zeta * u_row[0]) + eta * (u_row[1] + zeta * u_row[2]);
        if cw_comb[q] != expected {
            return Err("ZkSmallVectorPcs RS consistency check failed");
        }
    }

    Ok(())
}

// ============================================================================
// 3. Blinded Scalar Product Proof (`a * b + c == target`)
// ============================================================================

/// Zero-knowledge relation proof for `a * b + c == target` given blinded scalars:
/// `a_blind = a + m_a`, `b_blind = b + m_b`, `c_blind = c + m_c`, where
/// `[m_a, m_b, m_ab = m_a*m_b, s_a, s_ab = s_a*m_b, m_c]` occupy 6 consecutive slots
/// inside a shared [`ZkSmallVectorPcs`] commitment.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlindedProductProof {
    pub a_blind: Gf128,
    pub b_blind: Gf128,
    pub c_blind: Gf128,
    pub z: Gf128,
}

/// Sample the 6 secret mask elements `[m_a, m_b, m_ab, s_a, s_ab, m_c]` for [`BlindedProductProof`].
pub fn sample_blinded_product_masks(rng: &mut ZkRng) -> [Gf128; 6] {
    let m_a = rng.next_gf128();
    let m_b = rng.next_gf128();
    let s_a = rng.next_gf128();
    let m_c = rng.next_gf128();
    [m_a, m_b, m_a * m_b, s_a, s_a * m_b, m_c]
}

/// Build the `BlindedProductProof` and append the 3 linear checks onto `claims_out`
/// against `masks` stored at `offset` inside `ZkSmallVectorPcs`.
pub fn prove_blinded_product(
    a: Gf128,
    b: Gf128,
    c: Gf128,
    target: Gf128,
    masks: &[Gf128; 6],
    offset: usize,
    transcript: &mut Transcript,
    claims_out: &mut Vec<ZkSmallLinearClaim>,
) -> BlindedProductProof {
    debug_assert_eq!(a * b + c, target);
    let [m_a, m_b, _m_ab, s_a, _s_ab, m_c] = *masks;
    let a_blind = a + m_a;
    let b_blind = b + m_b;
    let c_blind = c + m_c;

    transcript.absorb_gf128_slice(b"zk-prod", &[a_blind, b_blind, c_blind]);
    let e = transcript.challenge_nonzero();

    let z = s_a + e * m_a;
    let proof = BlindedProductProof {
        a_blind,
        b_blind,
        c_blind,
        z,
    };
    append_blinded_product_claims(&proof, target, offset, e, claims_out);
    proof
}

/// Verify transcript binding of a `BlindedProductProof` and append its 3 linear claims
/// against `(cm_m, offset)` into `claims_out` for batched verification in `ZkSmallVectorPcs`.
pub fn verify_blinded_product_claims(
    proof: &BlindedProductProof,
    target: Gf128,
    offset: usize,
    transcript: &mut Transcript,
    claims_out: &mut Vec<ZkSmallLinearClaim>,
) {
    transcript.absorb_gf128_slice(b"zk-prod", &[proof.a_blind, proof.b_blind, proof.c_blind]);
    let e = transcript.challenge_nonzero();
    append_blinded_product_claims(proof, target, offset, e, claims_out);
}

fn append_blinded_product_claims(
    proof: &BlindedProductProof,
    target: Gf128,
    offset: usize,
    e: Gf128,
    claims_out: &mut Vec<ZkSmallLinearClaim>,
) {
    // Slot layout: [m_a, m_b, m_ab, s_a, s_ab, m_c]
    // 1. e * m_a + 1 * s_a == z
    claims_out.push(ZkSmallLinearClaim {
        offset,
        weights: vec![e, Gf128::ZERO, Gf128::ZERO, Gf128::ONE],
        value: proof.z,
    });
    // 2. z * m_b + e * m_ab + 1 * s_ab == 0  (checks m_ab == m_a * m_b when s_ab == s_a * m_b)
    claims_out.push(ZkSmallLinearClaim {
        offset,
        weights: vec![Gf128::ZERO, proof.z, e, Gf128::ZERO, Gf128::ONE],
        value: Gf128::ZERO,
    });
    // 3. b_blind * m_a + a_blind * m_b + m_ab + m_c == a_blind * b_blind + c_blind + target
    claims_out.push(ZkSmallLinearClaim {
        offset,
        weights: vec![
            proof.b_blind,
            proof.a_blind,
            Gf128::ONE,
            Gf128::ZERO,
            Gf128::ZERO,
            Gf128::ONE,
        ],
        value: proof.a_blind * proof.b_blind + proof.c_blind + target,
    });
}

fn append_blinded_product_sparse_claims(
    proof: &BlindedProductProof,
    target: Gf128,
    offset: usize,
    e: Gf128,
    claims_out: &mut Vec<ZkSparseLinearClaim>,
) {
    // Slot layout: [m_a, m_b, m_ab, s_a, s_ab, m_c]
    // 1. e * m_a + 1 * s_a == z
    claims_out.push(ZkSparseLinearClaim {
        terms: vec![(offset, e), (offset + 3, Gf128::ONE)],
        value: proof.z,
    });
    // 2. z * m_b + e * m_ab + 1 * s_ab == 0
    claims_out.push(ZkSparseLinearClaim {
        terms: vec![
            (offset + 1, proof.z),
            (offset + 2, e),
            (offset + 4, Gf128::ONE),
        ],
        value: Gf128::ZERO,
    });
    // 3. b_blind * m_a + a_blind * m_b + m_ab + m_c == a_blind * b_blind + c_blind + target
    claims_out.push(ZkSparseLinearClaim {
        terms: vec![
            (offset, proof.b_blind),
            (offset + 1, proof.a_blind),
            (offset + 2, Gf128::ONE),
            (offset + 5, Gf128::ONE),
        ],
        value: proof.a_blind * proof.b_blind + proof.c_blind + target,
    });
}

// ============================================================================
// 4. Shared Affine Mask Symbolic Algebra (`ZkLinear`, `ZkProverCtx`, `ZkVerifierCtx`)
// ============================================================================

/// Affine symbolic representation of an unblinded `GF(2^128)` wire over pre-committed slots:
/// `value = pub_offset + sum_{(slot, w) in terms} w * aux[slot]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZkLinear {
    pub pub_offset: Gf128,
    pub terms: Vec<(usize, Gf128)>,
}

impl ZkLinear {
    #[inline]
    pub fn zero() -> Self {
        Self {
            pub_offset: Gf128::ZERO,
            terms: Vec::new(),
        }
    }

    #[inline]
    pub fn public(v: Gf128) -> Self {
        Self {
            pub_offset: v,
            terms: Vec::new(),
        }
    }

    #[inline]
    pub fn blinded(v_blind: Gf128, slot: usize) -> Self {
        Self {
            pub_offset: v_blind,
            terms: vec![(slot, Gf128::ONE)],
        }
    }

    pub fn add(&self, other: &Self) -> Self {
        let mut terms = Vec::with_capacity(self.terms.len() + other.terms.len());
        terms.extend_from_slice(&self.terms);
        terms.extend_from_slice(&other.terms);
        let mut out = Self {
            pub_offset: self.pub_offset + other.pub_offset,
            terms,
        };
        out.simplify();
        out
    }

    pub fn add_in_place(&mut self, other: &Self) {
        self.pub_offset += other.pub_offset;
        self.terms.extend_from_slice(&other.terms);
    }

    #[inline]
    pub fn add_public(&self, v: Gf128) -> Self {
        let mut out = self.clone();
        out.pub_offset += v;
        out
    }

    pub fn scale(&self, c: Gf128) -> Self {
        if c.is_zero() {
            return Self::zero();
        }
        if c == Gf128::ONE {
            return self.clone();
        }
        Self {
            pub_offset: self.pub_offset * c,
            terms: self.terms.iter().map(|&(s, w)| (s, w * c)).collect(),
        }
    }

    pub fn add_scaled_in_place(&mut self, other: &Self, c: Gf128) {
        if c.is_zero() {
            return;
        }
        self.pub_offset += other.pub_offset * c;
        if c == Gf128::ONE {
            self.terms.extend_from_slice(&other.terms);
        } else {
            for &(s, w) in &other.terms {
                self.terms.push((s, w * c));
            }
        }
    }

    pub fn simplify(&mut self) {
        if self.terms.is_empty() {
            return;
        }
        self.terms.sort_unstable_by_key(|&(s, _)| s);
        let mut write = 0usize;
        let mut i = 0usize;
        while i < self.terms.len() {
            let slot = self.terms[i].0;
            let mut acc = self.terms[i].1;
            i += 1;
            while i < self.terms.len() && self.terms[i].0 == slot {
                acc += self.terms[i].1;
                i += 1;
            }
            if !acc.is_zero() {
                self.terms[write] = (slot, acc);
                write += 1;
            }
        }
        self.terms.truncate(write);
    }

    /// Convert `self == 0` into a sparse linear claim `sum w * aux[slot] == pub_offset`.
    pub fn into_zero_claim(mut self) -> ZkSparseLinearClaim {
        self.simplify();
        ZkSparseLinearClaim {
            terms: self.terms,
            value: self.pub_offset,
        }
    }
}

/// Prover-side value paired with its symbolic `ZkLinear` form.
#[derive(Clone, Debug)]
pub struct ZkVal {
    pub val: Gf128,
    pub lin: ZkLinear,
}

impl ZkVal {
    #[inline]
    pub fn zero() -> Self {
        Self {
            val: Gf128::ZERO,
            lin: ZkLinear::zero(),
        }
    }

    #[inline]
    pub fn public(v: Gf128) -> Self {
        Self {
            val: v,
            lin: ZkLinear::public(v),
        }
    }

    pub fn add(&self, other: &Self) -> Self {
        Self {
            val: self.val + other.val,
            lin: self.lin.add(&other.lin),
        }
    }

    pub fn add_public(&self, v: Gf128) -> Self {
        Self {
            val: self.val + v,
            lin: self.lin.add_public(v),
        }
    }

    pub fn scale(&self, c: Gf128) -> Self {
        Self {
            val: self.val * c,
            lin: self.lin.scale(c),
        }
    }
}

/// Per-sumcheck prover masker holding the active `Char2MaskPoly` and running accumulator.
#[derive(Clone)]
pub struct ZkRoundMasker {
    mask_slot: usize,
    mask: Char2MaskPoly,
    rho: Gf128,
    acc: Gf128,
}

impl ZkRoundMasker {
    /// Mask `plain_rp`, absorb the masked round polynomial into `transcript`, and sample the round challenge.
    pub fn mask_and_absorb_round(
        &mut self,
        round_idx: usize,
        plain_rp: &RoundPoly,
        transcript: &mut Transcript,
    ) -> (RoundPoly, Gf128) {
        let mask_rp = self.mask.round_poly(round_idx, self.acc);
        let sent_rp = add_scaled_round_poly(plain_rp, &mask_rp, self.rho);
        transcript.absorb_gf128_slice(b"sc-round", &sent_rp.coeffs);
        let r = transcript.challenge_gf128();
        self.acc = self.mask.advance_acc(round_idx, self.acc, r);
        (sent_rp, r)
    }

    #[inline]
    pub fn acc(&self) -> Gf128 {
        self.acc
    }

    #[inline]
    pub fn rho(&self) -> Gf128 {
        self.rho
    }

    /// Helper for optional ZK sumcheck rounds: masks `plain_rp` when `masker` is `Some`,
    /// otherwise absorbs `plain_rp` directly and challenges `transcript`.
    #[inline]
    pub fn opt_mask_round(
        masker: Option<&mut Self>,
        round_idx: usize,
        plain_rp: RoundPoly,
        transcript: &mut Transcript,
    ) -> (RoundPoly, Gf128) {
        match masker {
            Some(m) => m.mask_and_absorb_round(round_idx, &plain_rp, transcript),
            None => {
                transcript.absorb_gf128_slice(b"sc-round", &plain_rp.coeffs);
                let r = transcript.challenge_gf128();
                (plain_rp, r)
            }
        }
    }
}

/// Shared Magnetar-wide ZK prover context backed by one `ZkSmallVectorPcs` (`cm_zk_aux`).
pub struct ZkProverCtx {
    aux: Vec<Gf128>,
    pcs: ZkSmallVectorPcs,
    pub num_rand_slots: usize,
    pub num_prods: usize,
    next_rand: usize,
    next_prod: usize,
    sc_masked_inits: Vec<Gf128>,
    products: Vec<BlindedProductProof>,
    claims: Vec<ZkSparseLinearClaim>,
}

impl ZkProverCtx {
    /// Sample `Region 1` (`num_rand_slots`) and `Region 2` (`num_prods * 6` Beaver triples)
    /// and commit them into one shared `ZkSmallVectorPcs` before any Fiat–Shamir challenges.
    pub fn new(num_rand_slots: usize, num_prods: usize, rng: &mut ZkRng) -> Self {
        let total = num_rand_slots + 6 * num_prods;
        let mut aux = rng.next_gf128_vec(num_rand_slots);
        aux.reserve(6 * num_prods);
        for _ in 0..num_prods {
            aux.extend_from_slice(&sample_blinded_product_masks(rng));
        }
        debug_assert_eq!(aux.len(), total);
        let pcs = ZkSmallVectorPcs::commit(&aux, rng);
        Self {
            aux,
            pcs,
            num_rand_slots,
            num_prods,
            next_rand: 0,
            next_prod: 0,
            sc_masked_inits: Vec::with_capacity(64),
            products: Vec::with_capacity(num_prods),
            claims: Vec::with_capacity(num_prods * 5 + 64),
        }
    }

    #[inline]
    pub fn commitment(&self) -> Hash {
        self.pcs.commitment()
    }

    #[inline]
    pub fn log_m(&self) -> usize {
        self.pcs.log_m
    }

    #[inline]
    pub fn eval_lin(&self, lin: &ZkLinear) -> Gf128 {
        let mut acc = lin.pub_offset;
        for &(slot, w) in &lin.terms {
            acc += w * self.aux[slot];
        }
        acc
    }

    fn alloc_rand(&mut self, count: usize) -> usize {
        let start = self.next_rand;
        self.next_rand += count;
        assert!(
            self.next_rand <= self.num_rand_slots,
            "ZkProverCtx rand slot budget overflow: need {}, allocated {}",
            self.next_rand,
            self.num_rand_slots
        );
        start
    }

    pub fn alloc_rand_vals(&mut self, count: usize) -> (usize, Vec<Gf128>) {
        let start = self.alloc_rand(count);
        (start, self.aux[start..start + count].to_vec())
    }

    pub fn push_shifted_linear_claim(&mut self, base_slot: usize, claim: &ZkSmallLinearClaim) {
        let terms = claim
            .weights
            .iter()
            .enumerate()
            .filter_map(|(i, &w)| (!w.is_zero()).then_some((base_slot + claim.offset + i, w)))
            .collect();
        self.claims.push(ZkSparseLinearClaim {
            terms,
            value: claim.value,
        });
    }

    pub fn begin_sumcheck(
        &mut self,
        num_vars: usize,
        degree: usize,
        plain_init: Gf128,
        init_lin: &ZkLinear,
        transcript: &mut Transcript,
    ) -> ZkRoundMasker {
        assert!(num_vars >= 1, "ZK masked sumcheck requires num_vars >= 1");
        debug_assert_eq!(self.eval_lin(init_lin), plain_init);
        let len = num_vars * (degree + 1);
        let mask_slot = self.alloc_rand(len);
        let mask = Char2MaskPoly::from_coeffs(
            num_vars,
            degree,
            self.aux[mask_slot..mask_slot + len].to_vec(),
        );
        let rho = transcript.challenge_nonzero();
        let masked_init = plain_init + rho * mask.total_sum();
        self.sc_masked_inits.push(masked_init);
        transcript.absorb_gf128(b"zk-sc-init", masked_init);

        let mut sum_lin = init_lin.clone();
        if num_vars > 0 {
            for j in 1..=degree {
                sum_lin.terms.push((mask_slot + j, rho));
            }
        }
        self.assert_eq(&sum_lin, &ZkLinear::public(masked_init));

        ZkRoundMasker {
            mask_slot,
            mask,
            rho,
            acc: Gf128::ZERO,
        }
    }

    pub fn finish_sumcheck(
        &mut self,
        masker: ZkRoundMasker,
        challenges: &[Gf128],
        plain_final: Gf128,
    ) -> ZkVal {
        let masked_final = plain_final + masker.rho * masker.acc;
        let eval_w = Char2MaskPoly::linear_weights_for_eval(challenges, masker.mask.degree);
        let mut terms = Vec::with_capacity(eval_w.len());
        for (i, &w) in eval_w.iter().enumerate() {
            if !w.is_zero() {
                terms.push((masker.mask_slot + i, masker.rho * w));
            }
        }
        let lin = ZkLinear {
            pub_offset: masked_final,
            terms,
        };
        debug_assert_eq!(self.eval_lin(&lin), plain_final);
        ZkVal {
            val: plain_final,
            lin,
        }
    }

    pub fn blind_wire(
        &mut self,
        val: Gf128,
        label: &[u8],
        transcript: &mut Transcript,
    ) -> (Gf128, ZkVal) {
        let slot = self.alloc_rand(1);
        let v_blind = val + self.aux[slot];
        transcript.absorb_gf128(label, v_blind);
        (
            v_blind,
            ZkVal {
                val,
                lin: ZkLinear::blinded(v_blind, slot),
            },
        )
    }

    pub fn blind_wires(
        &mut self,
        vals: &[Gf128],
        label: &[u8],
        transcript: &mut Transcript,
    ) -> (Vec<Gf128>, Vec<ZkVal>) {
        let base = self.alloc_rand(vals.len());
        let mut blinded = Vec::with_capacity(vals.len());
        let mut zvs = Vec::with_capacity(vals.len());
        for (i, &v) in vals.iter().enumerate() {
            let vb = v + self.aux[base + i];
            blinded.push(vb);
            zvs.push(ZkVal {
                val: v,
                lin: ZkLinear::blinded(vb, base + i),
            });
        }
        transcript.absorb_gf128_slice(label, &blinded);
        (blinded, zvs)
    }

    /// Blind a Quotient Univariate-Skip round polynomial `h(t)` (`len = 2^skip_k - 1`),
    /// absorb `(b"uskip-h", &h_tilde)` into `transcript`, sample `r_uni`, and return
    /// `(RoundPoly { coeffs: h_tilde }, r_uni, q0_zv)` where `q0_zv = Z_{H_k}(r_uni) * h(r_uni)`.
    pub fn blind_univariate_skip_quotient(
        &mut self,
        skip_k: usize,
        h_coeffs: &[Gf128],
        transcript: &mut Transcript,
    ) -> (RoundPoly, Gf128, ZkVal) {
        let h_len = (1usize << skip_k) - 1;
        debug_assert_eq!(h_coeffs.len(), h_len);
        let base = self.alloc_rand(h_len);
        let mut h_tilde = Vec::with_capacity(h_len);
        for (i, &c) in h_coeffs.iter().enumerate() {
            h_tilde.push(c + self.aux[base + i]);
        }
        transcript.absorb_gf128_slice(b"uskip-h", &h_tilde);
        let r_uni = transcript.challenge_gf128();
        let z_r = univariate_skip_vanishing_eval(skip_k, r_uni);
        let q0_plain = z_r * eval_poly_monomial(h_coeffs, r_uni);
        let q0_pub = z_r * eval_poly_monomial(&h_tilde, r_uni);
        let mut terms = Vec::with_capacity(h_len);
        if !z_r.is_zero() {
            let mut pow = z_r;
            for i in 0..h_len {
                if !pow.is_zero() {
                    terms.push((base + i, pow));
                }
                pow *= r_uni;
            }
        }
        let q0_lin = ZkLinear {
            pub_offset: q0_pub,
            terms,
        };
        debug_assert_eq!(self.eval_lin(&q0_lin), q0_plain);
        (
            RoundPoly { coeffs: h_tilde },
            r_uni,
            ZkVal {
                val: q0_plain,
                lin: q0_lin,
            },
        )
    }

    pub fn assert_eq(&mut self, lhs: &ZkLinear, rhs: &ZkLinear) {
        debug_assert_eq!(
            self.eval_lin(lhs),
            self.eval_lin(rhs),
            "ZkProverCtx::assert_eq failed!"
        );
        self.claims.push(lhs.add(rhs).into_zero_claim());
    }

    pub fn prove_product(&mut self, a: &ZkVal, b: &ZkVal, transcript: &mut Transcript) -> ZkVal {
        debug_assert_eq!(self.eval_lin(&a.lin), a.val);
        debug_assert_eq!(self.eval_lin(&b.lin), b.val);
        let pidx = self.next_prod;
        self.next_prod += 1;
        assert!(
            self.next_prod <= self.num_prods,
            "ZkProverCtx prod budget overflow: need {}, allocated {}",
            self.next_prod,
            self.num_prods
        );
        let off = self.num_rand_slots + 6 * pidx;
        let m_a = self.aux[off];
        let m_b = self.aux[off + 1];
        let s_a = self.aux[off + 3];
        let m_c = self.aux[off + 5];

        let p_val = a.val * b.val;
        let a_blind = a.val + m_a;
        let b_blind = b.val + m_b;
        let c_blind = p_val + m_c;

        transcript.absorb_gf128_slice(b"zk-prod", &[a_blind, b_blind, c_blind]);
        let e = transcript.challenge_nonzero();
        let z = s_a + e * m_a;

        let prod_proof = BlindedProductProof {
            a_blind,
            b_blind,
            c_blind,
            z,
        };
        self.assert_eq(&a.lin, &ZkLinear::blinded(a_blind, off));
        self.assert_eq(&b.lin, &ZkLinear::blinded(b_blind, off + 1));
        append_blinded_product_sparse_claims(&prod_proof, Gf128::ZERO, off, e, &mut self.claims);
        self.products.push(prod_proof);

        ZkVal {
            val: p_val,
            lin: ZkLinear::blinded(c_blind, off + 5),
        }
    }

    /// Prove that `a.val != 0` in `GF(2^128)` by proving `a.val * a_inv == 1` via one
    /// blinded Beaver product slot (`0` extra `rand_slots`, `1` `prod` slot).
    pub fn prove_nonzero(&mut self, a: &ZkVal, transcript: &mut Transcript) {
        debug_assert_eq!(self.eval_lin(&a.lin), a.val);
        let inv_val = a
            .val
            .inv()
            .expect("ZkProverCtx::prove_nonzero called on zero field element");
        let pidx = self.next_prod;
        self.next_prod += 1;
        assert!(
            self.next_prod <= self.num_prods,
            "ZkProverCtx prod budget overflow: need {}, allocated {}",
            self.next_prod,
            self.num_prods
        );
        let off = self.num_rand_slots + 6 * pidx;
        let m_a = self.aux[off];
        let m_b = self.aux[off + 1];
        let s_a = self.aux[off + 3];
        let m_c = self.aux[off + 5];

        let a_blind = a.val + m_a;
        let b_blind = inv_val + m_b;
        let c_blind = Gf128::ONE + m_c;

        transcript.absorb_gf128_slice(b"zk-prod", &[a_blind, b_blind, c_blind]);
        let e = transcript.challenge_nonzero();
        let z = s_a + e * m_a;

        let prod_proof = BlindedProductProof {
            a_blind,
            b_blind,
            c_blind,
            z,
        };
        self.assert_eq(&a.lin, &ZkLinear::blinded(a_blind, off));
        append_blinded_product_sparse_claims(&prod_proof, Gf128::ZERO, off, e, &mut self.claims);
        self.assert_eq(
            &ZkLinear::blinded(c_blind, off + 5),
            &ZkLinear::public(Gf128::ONE),
        );
        self.products.push(prod_proof);
    }

    pub fn finish(
        self,
        rng: &mut ZkRng,
        transcript: &mut Transcript,
    ) -> (Vec<Gf128>, Vec<BlindedProductProof>, ZkSmallVectorProof) {
        let aux_proof = self
            .pcs
            .open_sparse_linear_claims(&self.claims, rng, transcript);
        (self.sc_masked_inits, self.products, aux_proof)
    }
}

/// Shared Magnetar-wide ZK verifier context checking linear & Beaver constraints over `cm_zk_aux`.
pub struct ZkVerifierCtx<'a> {
    cm_zk_aux: Hash,
    log_m: usize,
    num_rand_slots: usize,
    num_prods: usize,
    next_rand: usize,
    next_prod: usize,
    next_sc: usize,
    sc_masked_inits: &'a [Gf128],
    products: &'a [BlindedProductProof],
    claims: Vec<ZkSparseLinearClaim>,
}

impl<'a> ZkVerifierCtx<'a> {
    pub fn new(
        cm_zk_aux: Hash,
        log_m: usize,
        num_rand_slots: usize,
        num_prods: usize,
        sc_masked_inits: &'a [Gf128],
        products: &'a [BlindedProductProof],
    ) -> Result<Self, &'static str> {
        if log_m < 9 || log_m > 22 {
            return Err("zk_aux log_m out of valid range");
        }
        let m = 1usize << log_m;
        let prods_slots = num_prods
            .checked_mul(6)
            .ok_or("zk_aux num_prods overflow")?;
        let needed = ZK_SMALL_BLIND_LEN
            .checked_add(num_rand_slots)
            .and_then(|x| x.checked_add(prods_slots))
            .ok_or("zk_aux capacity overflow")?;
        let expected_m = needed.max(512).next_power_of_two();
        if needed > m || m != expected_m || products.len() > num_prods {
            return Err("zk_aux vector capacity, log_m, or product count mismatch");
        }
        Ok(Self {
            cm_zk_aux,
            log_m,
            num_rand_slots,
            num_prods,
            next_rand: 0,
            next_prod: 0,
            next_sc: 0,
            sc_masked_inits,
            products,
            claims: Vec::with_capacity(products.len().saturating_mul(5).saturating_add(64)),
        })
    }

    fn alloc_rand(&mut self, count: usize) -> Result<usize, &'static str> {
        let start = self.next_rand;
        self.next_rand = self
            .next_rand
            .checked_add(count)
            .ok_or("zk_aux rand slot overflow")?;
        if self.next_rand > self.num_rand_slots {
            return Err("zk_aux rand slot budget exceeded");
        }
        Ok(start)
    }

    pub fn alloc_rand_slots(&mut self, count: usize) -> Result<usize, &'static str> {
        self.alloc_rand(count)
    }

    pub fn push_shifted_linear_claim(&mut self, base_slot: usize, claim: &ZkSmallLinearClaim) {
        let terms = claim
            .weights
            .iter()
            .enumerate()
            .filter_map(|(i, &w)| (!w.is_zero()).then_some((base_slot + claim.offset + i, w)))
            .collect();
        self.claims.push(ZkSparseLinearClaim {
            terms,
            value: claim.value,
        });
    }

    pub fn verify_sumcheck(
        &mut self,
        proof: &SumcheckProof,
        init_lin: &ZkLinear,
        num_vars: usize,
        degree: usize,
        transcript: &mut Transcript,
    ) -> Result<(Vec<Gf128>, ZkLinear), &'static str> {
        if num_vars == 0 {
            return Err("ZK sumcheck num_vars must be >= 1");
        }
        if self.next_sc >= self.sc_masked_inits.len() {
            return Err("missing sc_masked_init entry");
        }
        let masked_init = self.sc_masked_inits[self.next_sc];
        self.next_sc += 1;

        let len = num_vars * (degree + 1);
        let mask_slot = self.alloc_rand(len)?;
        let rho = transcript.challenge_nonzero();
        transcript.absorb_gf128(b"zk-sc-init", masked_init);

        let mut sum_lin = init_lin.clone();
        if num_vars > 0 {
            for j in 1..=degree {
                sum_lin.terms.push((mask_slot + j, rho));
            }
        }
        self.assert_eq(&sum_lin, &ZkLinear::public(masked_init));

        let (challenges, masked_final) =
            crate::sumcheck::verify_sumcheck(proof, masked_init, num_vars, degree, transcript)
                .ok_or("masked sumcheck round verification failed")?;

        let eval_w = Char2MaskPoly::linear_weights_for_eval(&challenges, degree);
        let mut terms = Vec::with_capacity(eval_w.len());
        for (i, &w) in eval_w.iter().enumerate() {
            if !w.is_zero() {
                terms.push((mask_slot + i, rho * w));
            }
        }
        Ok((
            challenges,
            ZkLinear {
                pub_offset: masked_final,
                terms,
            },
        ))
    }

    /// Verify a 120-bit ZK Quotient Univariate-Skip sum-check proof (`1` blinded degree-`(2^skip_k - 2)`
    /// quotient round followed by `rem_vars` masked degree-`degree` multilinear rounds).
    pub fn verify_univariate_skip_sumcheck(
        &mut self,
        proof: &SumcheckProof,
        skip_k: usize,
        rem_vars: usize,
        degree: usize,
        transcript: &mut Transcript,
    ) -> Result<(Gf128, Vec<Gf128>, ZkLinear), &'static str> {
        if !(1..=8).contains(&skip_k) || rem_vars == 0 || proof.rounds.len() != 1 + rem_vars {
            return Err("invalid ZK univariate-skip sumcheck parameters");
        }
        let h_len = (1usize << skip_k) - 1;
        let h_tilde = &proof.rounds[0].coeffs;
        if h_tilde.len() != h_len {
            return Err("ZK univariate-skip quotient degree mismatch");
        }
        let base = self.alloc_rand(h_len)?;
        transcript.absorb_gf128_slice(b"uskip-h", h_tilde);
        let r_uni = transcript.challenge_gf128();
        let z_r = univariate_skip_vanishing_eval(skip_k, r_uni);
        let q0_pub = z_r * eval_poly_monomial(h_tilde, r_uni);
        let mut q0_terms = Vec::with_capacity(h_len);
        if !z_r.is_zero() {
            let mut pow = z_r;
            for i in 0..h_len {
                if !pow.is_zero() {
                    q0_terms.push((base + i, pow));
                }
                pow *= r_uni;
            }
        }
        let q0_lin = ZkLinear {
            pub_offset: q0_pub,
            terms: q0_terms,
        };

        if self.next_sc >= self.sc_masked_inits.len() {
            return Err("missing sc_masked_init entry");
        }
        let masked_init = self.sc_masked_inits[self.next_sc];
        self.next_sc += 1;

        let mask_len = rem_vars * (degree + 1);
        let mask_slot = self.alloc_rand(mask_len)?;
        let rho = transcript.challenge_nonzero();
        transcript.absorb_gf128(b"zk-sc-init", masked_init);

        let mut sum_lin = q0_lin;
        for j in 1..=degree {
            sum_lin.terms.push((mask_slot + j, rho));
        }
        self.assert_eq(&sum_lin, &ZkLinear::public(masked_init));

        let (r_hi, masked_final) =
            verify_sumcheck_rounds(&proof.rounds[1..], masked_init, rem_vars, degree, transcript)
                .ok_or("masked univariate-skip tail sumcheck failed")?;

        let eval_w = Char2MaskPoly::linear_weights_for_eval(&r_hi, degree);
        let mut terms = Vec::with_capacity(eval_w.len());
        for (i, &w) in eval_w.iter().enumerate() {
            if !w.is_zero() {
                terms.push((mask_slot + i, rho * w));
            }
        }
        Ok((
            r_uni,
            r_hi,
            ZkLinear {
                pub_offset: masked_final,
                terms,
            },
        ))
    }

    pub fn unblind_wire(
        &mut self,
        v_blind: Gf128,
        label: &[u8],
        transcript: &mut Transcript,
    ) -> Result<ZkLinear, &'static str> {
        let slot = self.alloc_rand(1)?;
        transcript.absorb_gf128(label, v_blind);
        Ok(ZkLinear::blinded(v_blind, slot))
    }

    pub fn unblind_wires(
        &mut self,
        v_blinds: &[Gf128],
        label: &[u8],
        transcript: &mut Transcript,
    ) -> Result<Vec<ZkLinear>, &'static str> {
        let base = self.alloc_rand(v_blinds.len())?;
        transcript.absorb_gf128_slice(label, v_blinds);
        Ok((0..v_blinds.len())
            .map(|i| ZkLinear::blinded(v_blinds[i], base + i))
            .collect())
    }

    pub fn assert_eq(&mut self, lhs: &ZkLinear, rhs: &ZkLinear) {
        self.claims.push(lhs.add(rhs).into_zero_claim());
    }

    pub fn verify_product(
        &mut self,
        a_lin: &ZkLinear,
        b_lin: &ZkLinear,
        transcript: &mut Transcript,
    ) -> Result<ZkLinear, &'static str> {
        if self.next_prod >= self.num_prods || self.next_prod >= self.products.len() {
            return Err("missing zk_product entry");
        }
        let pidx = self.next_prod;
        self.next_prod += 1;
        let off = self.num_rand_slots + 6 * pidx;
        let p = &self.products[pidx];

        transcript.absorb_gf128_slice(b"zk-prod", &[p.a_blind, p.b_blind, p.c_blind]);
        let e = transcript.challenge_nonzero();

        self.assert_eq(a_lin, &ZkLinear::blinded(p.a_blind, off));
        self.assert_eq(b_lin, &ZkLinear::blinded(p.b_blind, off + 1));
        append_blinded_product_sparse_claims(p, Gf128::ZERO, off, e, &mut self.claims);

        Ok(ZkLinear::blinded(p.c_blind, off + 5))
    }

    /// Verify that the secret wire represented by `a_lin` is non-zero in `GF(2^128)` (`a * a_inv == 1`).
    pub fn verify_nonzero(
        &mut self,
        a_lin: &ZkLinear,
        transcript: &mut Transcript,
    ) -> Result<(), &'static str> {
        if self.next_prod >= self.num_prods || self.next_prod >= self.products.len() {
            return Err("missing zk_product entry");
        }
        let pidx = self.next_prod;
        self.next_prod += 1;
        let off = self.num_rand_slots + 6 * pidx;
        let p = &self.products[pidx];

        transcript.absorb_gf128_slice(b"zk-prod", &[p.a_blind, p.b_blind, p.c_blind]);
        let e = transcript.challenge_nonzero();

        self.assert_eq(a_lin, &ZkLinear::blinded(p.a_blind, off));
        append_blinded_product_sparse_claims(p, Gf128::ZERO, off, e, &mut self.claims);
        self.assert_eq(
            &ZkLinear::blinded(p.c_blind, off + 5),
            &ZkLinear::public(Gf128::ONE),
        );
        Ok(())
    }

    pub fn finish(
        self,
        aux_proof: &ZkSmallVectorProof,
        transcript: &mut Transcript,
    ) -> Result<(), &'static str> {
        if self.next_sc != self.sc_masked_inits.len() {
            return Err("unused sc_masked_inits entries");
        }
        if self.next_prod != self.products.len() {
            return Err("unused zk_products entries");
        }
        verify_sparse_linear_claims(
            &self.cm_zk_aux,
            self.log_m,
            &self.claims,
            aux_proof,
            transcript,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{eq_table, mle_eval};

    #[test]
    fn char2_mask_poly_matches_exhaustive_hypercube_sumcheck() {
        let mut rng = ZkRng::from_seed([0x11u8; 32]);
        for n in 1usize..=6 {
            for d in [2usize, 3, 4] {
                let mask = Char2MaskPoly::random(n, d, &mut rng);
                let challenges = rng.next_gf128_vec(n);

                // Check exhaustive hypercube sum
                let mut sum = Gf128::ZERO;
                for x in 0usize..(1usize << n) {
                    let pt: Vec<Gf128> = (0..n)
                        .map(|bit| Gf128::from_bool(((x >> bit) & 1) != 0))
                        .collect();
                    sum += mask.eval_at(&pt);
                }
                assert_eq!(sum, mask.total_sum(), "hypercube sum mismatch n={n}, d={d}");

                // Check every sumcheck round matches partial hypercube sum
                let mut claim = mask.total_sum();
                let mut acc = Gf128::ZERO;
                for k in 0..n {
                    let rp = mask.round_poly(k, acc);
                    // Check p(0) + p(1) == claim and p(t) matches explicit partial sum
                    let mut p0 = Gf128::ZERO;
                    let mut p1 = Gf128::ZERO;
                    let rem = n - k - 1;
                    for tail in 0usize..(1usize << rem) {
                        let mut pt0 = challenges[..k].to_vec();
                        pt0.push(Gf128::ZERO);
                        let mut pt1 = challenges[..k].to_vec();
                        pt1.push(Gf128::ONE);
                        for bit in 0..rem {
                            let b = Gf128::from_bool(((tail >> bit) & 1) != 0);
                            pt0.push(b);
                            pt1.push(b);
                        }
                        p0 += mask.eval_at(&pt0);
                        p1 += mask.eval_at(&pt1);
                    }
                    assert_eq!(p0 + p1, claim, "round claim mismatch k={k}");
                    let rk = challenges[k];
                    claim = rp.eval_at(claim, rk);
                    acc = mask.advance_acc(k, acc, rk);
                }
                assert_eq!(claim, mask.eval_at(&challenges));

                // Check linear functional weights match exact sum and eval!
                let w_sum = Char2MaskPoly::linear_weights_for_sum(n, d);
                assert_eq!(Gf128::dot(&mask.coeffs, &w_sum), mask.total_sum());
                let w_eval = Char2MaskPoly::linear_weights_for_eval(&challenges, d);
                assert_eq!(Gf128::dot(&mask.coeffs, &w_eval), mask.eval_at(&challenges));
            }
        }
    }

    #[test]
    fn zk_masked_sumcheck_and_small_vector_pcs_roundtrip_and_tamper() {
        let mut rng = ZkRng::from_seed([0x22u8; 32]);
        let n = 10usize;
        let f: Vec<Gf128> = (0..(1 << n)).map(|i| Gf128(i as u128 * 3 + 7)).collect();
        let r_pt = rng.next_gf128_vec(n);
        let g = eq_table(&r_pt);
        let target = Gf128::dot(&f, &g);

        let mask = Char2MaskPoly::random(n, 2, &mut rng);
        let prod_masks = sample_blinded_product_masks(&mut rng);
        let mut all_vals = mask.coeffs.clone();
        let prod_off = all_vals.len();
        all_vals.extend_from_slice(&prod_masks);

        let pcs = ZkSmallVectorPcs::commit(&all_vals, &mut rng);
        let cm_m = pcs.commitment();

        let mut pt = Transcript::new(b"test-zk-sc");
        let (sc_proof, chals, f_r, g_r) =
            prove_masked_product2(f.clone(), g.clone(), n, &mask, &mut pt);
        assert_eq!(f_r, mle_eval(&f, &chals));
        assert_eq!(g_r, mle_eval(&g, &chals));

        let mut claims = vec![
            ZkSmallLinearClaim {
                offset: 0,
                weights: Char2MaskPoly::linear_weights_for_sum(n, 2),
                value: sc_proof.mask_sum,
            },
            ZkSmallLinearClaim {
                offset: 0,
                weights: Char2MaskPoly::linear_weights_for_eval(&chals, 2),
                value: sc_proof.mask_eval,
            },
        ];
        let prod_proof = prove_blinded_product(
            f_r,
            g_r,
            Gf128::ZERO,
            f_r * g_r,
            &prod_masks,
            prod_off,
            &mut pt,
            &mut claims,
        );
        let pcs_proof = pcs.open_linear_claims(&claims, &mut rng, &mut pt);

        // Verify
        let mut vt = Transcript::new(b"test-zk-sc");
        let (v_chals, unmasked_final, _rho) =
            verify_masked_sumcheck(&sc_proof, target, n, 2, &mut vt).unwrap();
        assert_eq!(v_chals, chals);
        let mut v_claims = vec![
            ZkSmallLinearClaim {
                offset: 0,
                weights: Char2MaskPoly::linear_weights_for_sum(n, 2),
                value: sc_proof.mask_sum,
            },
            ZkSmallLinearClaim {
                offset: 0,
                weights: Char2MaskPoly::linear_weights_for_eval(&v_chals, 2),
                value: sc_proof.mask_eval,
            },
        ];
        verify_blinded_product_claims(
            &prod_proof,
            unmasked_final,
            prod_off,
            &mut vt,
            &mut v_claims,
        );
        verify_small_linear_claims(&cm_m, pcs.log_m, &v_claims, &pcs_proof, &mut vt).unwrap();

        // Tamper 1: wrong target
        let mut vt_bad = Transcript::new(b"test-zk-sc");
        let (bc, bu, _) =
            verify_masked_sumcheck(&sc_proof, target + Gf128::ONE, n, 2, &mut vt_bad).unwrap();
        let mut bad_claims = vec![
            ZkSmallLinearClaim {
                offset: 0,
                weights: Char2MaskPoly::linear_weights_for_sum(n, 2),
                value: sc_proof.mask_sum,
            },
            ZkSmallLinearClaim {
                offset: 0,
                weights: Char2MaskPoly::linear_weights_for_eval(&bc, 2),
                value: sc_proof.mask_eval,
            },
        ];
        verify_blinded_product_claims(&prod_proof, bu, prod_off, &mut vt_bad, &mut bad_claims);
        assert!(
            verify_small_linear_claims(&cm_m, pcs.log_m, &bad_claims, &pcs_proof, &mut vt_bad)
                .is_err()
        );

        // Tamper 2: corrupt prod_proof.z
        let mut bad_prod = prod_proof.clone();
        bad_prod.z += Gf128::ONE;
        let mut vt_bad2 = Transcript::new(b"test-zk-sc");
        let (bc2, bu2, _) = verify_masked_sumcheck(&sc_proof, target, n, 2, &mut vt_bad2).unwrap();
        let mut bad_claims2 = vec![
            ZkSmallLinearClaim {
                offset: 0,
                weights: Char2MaskPoly::linear_weights_for_sum(n, 2),
                value: sc_proof.mask_sum,
            },
            ZkSmallLinearClaim {
                offset: 0,
                weights: Char2MaskPoly::linear_weights_for_eval(&bc2, 2),
                value: sc_proof.mask_eval,
            },
        ];
        verify_blinded_product_claims(&bad_prod, bu2, prod_off, &mut vt_bad2, &mut bad_claims2);
        assert!(verify_small_linear_claims(
            &cm_m,
            pcs.log_m,
            &bad_claims2,
            &pcs_proof,
            &mut vt_bad2
        )
        .is_err());

        // Tamper 3: forge m_ab != m_a * m_b and prove wrong product a * b + 1 == target!
        let mut bad_masks = prod_masks;
        bad_masks[2] += Gf128::ONE; // m_ab corrupted
        let mut forged_vals = mask.coeffs.clone();
        forged_vals.extend_from_slice(&bad_masks);
        let forged_pcs = ZkSmallVectorPcs::commit(&forged_vals, &mut rng);
        let mut pt_f = Transcript::new(b"test-zk-sc");
        let (sc_f, chals_f, _, _) =
            prove_masked_product2(f.clone(), g.clone(), n, &mask, &mut pt_f);
        let mut f_claims = vec![
            ZkSmallLinearClaim {
                offset: 0,
                weights: Char2MaskPoly::linear_weights_for_sum(n, 2),
                value: sc_f.mask_sum,
            },
            ZkSmallLinearClaim {
                offset: 0,
                weights: Char2MaskPoly::linear_weights_for_eval(&chals_f, 2),
                value: sc_f.mask_eval,
            },
        ];
        let [m_a_b, m_b_b, _, s_a_b, _, m_c_b] = bad_masks;
        let a_bl = f_r + m_a_b;
        let b_bl = g_r + m_b_b;
        let c_bl = m_c_b;
        pt_f.absorb_gf128_slice(b"zk-prod", &[a_bl, b_bl, c_bl]);
        let e_f = pt_f.challenge_nonzero();
        let p_f = BlindedProductProof {
            a_blind: a_bl,
            b_blind: b_bl,
            c_blind: c_bl,
            z: s_a_b + e_f * m_a_b,
        };
        append_blinded_product_claims(&p_f, f_r * g_r + Gf128::ONE, prod_off, e_f, &mut f_claims);
        let fpcs_proof = forged_pcs.open_linear_claims(&f_claims, &mut rng, &mut pt_f);
        let mut vt_f = Transcript::new(b"test-zk-sc");
        let (vc_f, vu_f, _) = verify_masked_sumcheck(&sc_f, target, n, 2, &mut vt_f).unwrap();
        let mut vf_claims = vec![
            ZkSmallLinearClaim {
                offset: 0,
                weights: Char2MaskPoly::linear_weights_for_sum(n, 2),
                value: sc_f.mask_sum,
            },
            ZkSmallLinearClaim {
                offset: 0,
                weights: Char2MaskPoly::linear_weights_for_eval(&vc_f, 2),
                value: sc_f.mask_eval,
            },
        ];
        verify_blinded_product_claims(&p_f, vu_f, prod_off, &mut vt_f, &mut vf_claims);
        assert!(verify_small_linear_claims(
            &forged_pcs.commitment(),
            forged_pcs.log_m,
            &vf_claims,
            &fpcs_proof,
            &mut vt_f
        )
        .is_err());
    }

    #[test]
    fn zk_shared_ctx_sumcheck_and_product_roundtrip_and_tamper() {
        let mut rng = ZkRng::from_seed([0x44u8; 32]);
        let n = 6usize;
        let f: Vec<Gf128> = (0..(1 << n)).map(|i| Gf128(i as u128 * 17 + 5)).collect();
        let g: Vec<Gf128> = (0..(1 << n)).map(|i| Gf128(i as u128 * 29 + 11)).collect();
        let target = Gf128::dot(&f, &g);

        let num_rand_slots = 64usize;
        let num_prods = 2usize;
        let mut p_ctx = ZkProverCtx::new(num_rand_slots, num_prods, &mut rng);
        let cm = p_ctx.commitment();
        let log_m = p_ctx.log_m();

        let mut pt = Transcript::new(b"test-shared-ctx");
        let (target_blind, target_zv) = p_ctx.blind_wire(target, b"target", &mut pt);

        let mut masker = p_ctx.begin_sumcheck(n, 2, target_zv.val, &target_zv.lin, &mut pt);
        let mut fc = f.clone();
        let mut gc = g.clone();
        let mut rounds = Vec::with_capacity(n);
        let mut chals = Vec::with_capacity(n);
        for round in 0..n {
            let (c0, c2) = Gf128::product2_sum(&fc, &gc);
            let rp_plain = RoundPoly {
                coeffs: vec![c0, c2],
            };
            let (sent_rp, r) = masker.mask_and_absorb_round(round, &rp_plain, &mut pt);
            rounds.push(sent_rp);
            chals.push(r);
            fold_lsb_in_place(&mut fc, r);
            fold_lsb_in_place(&mut gc, r);
        }
        let sc_proof = SumcheckProof { rounds };
        let f_r = fc[0];
        let g_r = gc[0];
        let final_zv = p_ctx.finish_sumcheck(masker, &chals, f_r * g_r);
        let (fr_blind, fr_zv) = p_ctx.blind_wire(f_r, b"fr", &mut pt);
        let (gr_blind, gr_zv) = p_ctx.blind_wire(g_r, b"gr", &mut pt);
        let prod_zv = p_ctx.prove_product(&fr_zv, &gr_zv, &mut pt);
        p_ctx.assert_eq(&final_zv.lin, &prod_zv.lin);
        let (sc_inits, prods, aux_proof) = p_ctx.finish(&mut rng, &mut pt);

        let verify_once = |mut b_target: Gf128,
                           mut b_fr: Gf128,
                           b_gr: Gf128,
                           sc_inits_in: &[Gf128],
                           prods_in: &[BlindedProductProof]| {
            let mut vt = Transcript::new(b"test-shared-ctx");
            let mut v_ctx =
                ZkVerifierCtx::new(cm, log_m, num_rand_slots, num_prods, sc_inits_in, prods_in)
                    .unwrap();
            let t_lin = v_ctx.unblind_wire(b_target, b"target", &mut vt).unwrap();
            let (_vchals, final_lin) = v_ctx
                .verify_sumcheck(&sc_proof, &t_lin, n, 2, &mut vt)
                .unwrap();
            let fr_lin = v_ctx.unblind_wire(b_fr, b"fr", &mut vt).unwrap();
            let gr_lin = v_ctx.unblind_wire(b_gr, b"gr", &mut vt).unwrap();
            let p_lin = v_ctx.verify_product(&fr_lin, &gr_lin, &mut vt).unwrap();
            v_ctx.assert_eq(&final_lin, &p_lin);
            let _ = (&mut b_target, &mut b_fr);
            v_ctx.finish(&aux_proof, &mut vt)
        };

        verify_once(target_blind, fr_blind, gr_blind, &sc_inits, &prods).unwrap();
        assert!(verify_once(
            target_blind + Gf128::ONE,
            fr_blind,
            gr_blind,
            &sc_inits,
            &prods
        )
        .is_err());
        assert!(verify_once(
            target_blind,
            fr_blind + Gf128::ONE,
            gr_blind,
            &sc_inits,
            &prods
        )
        .is_err());
        let mut bad_inits = sc_inits.clone();
        bad_inits[0] += Gf128::ONE;
        assert!(verify_once(target_blind, fr_blind, gr_blind, &bad_inits, &prods).is_err());
        let mut bad_prods = prods.clone();
        bad_prods[0].z += Gf128::ONE;
        assert!(verify_once(target_blind, fr_blind, gr_blind, &sc_inits, &bad_prods).is_err());
    }

    #[test]
    fn zk_small_vector_2d_matrix_roundtrip_and_tamper() {
        let mut rng = ZkRng::from_seed([0x9Du8; 32]);
        // Exercises 2D matrix mode (log_m = 13 -> log_r = 10, log_data = 9, log_k = 4, K = 16).
        let vals: Vec<Gf128> = (0..5000)
            .map(|i| Gf128((i as u128 + 1) * 0x10001 + 7))
            .collect();
        let pcs = ZkSmallVectorPcs::commit(&vals, &mut rng);
        assert_eq!(pcs.log_m, 13);
        let cm = pcs.commitment();

        let claims: Vec<ZkSparseLinearClaim> = (0..12)
            .map(|c| {
                let terms: Vec<(usize, Gf128)> = (0..10)
                    .map(|j| {
                        let slot = (c * 389 + j * 53) % vals.len();
                        let w = Gf128(((c * 13 + j + 1) as u128) * 37);
                        (slot, w)
                    })
                    .collect();
                let value = terms
                    .iter()
                    .fold(Gf128::ZERO, |acc, &(s, w)| acc + w * vals[s]);
                ZkSparseLinearClaim { terms, value }
            })
            .collect();

        let mut pt = Transcript::new(b"test-2d-small-pcs");
        let proof = pcs.open_sparse_linear_claims(&claims, &mut rng, &mut pt);
        assert!(proof.col_sc.is_some());

        let mut vt = Transcript::new(b"test-2d-small-pcs");
        verify_sparse_linear_claims(&cm, pcs.log_m, &claims, &proof, &mut vt).unwrap();

        // Tamper every 2D column-sumcheck field and ensure rejection.
        let cases: Vec<Box<dyn Fn(&mut ZkSmallVectorProof)>> = vec![
            Box::new(|p| p.col_sc.as_mut().unwrap().g_sum += Gf128::ONE),
            Box::new(|p| p.col_sc.as_mut().unwrap().z_g[0] += Gf128::ONE),
            Box::new(|p| {
                p.col_sc.as_mut().unwrap().masked_rounds.rounds[0].coeffs[0] += Gf128::ONE
            }),
            Box::new(|p| p.s_u += Gf128::ONE),
            Box::new(|p| p.m_masked[0] += Gf128::ONE),
            Box::new(|p| p.m_openings[0] += Gf128::ONE),
            Box::new(|p| p.u_openings[0] += Gf128::ONE),
        ];
        for mutate in cases {
            let mut bad = proof.clone();
            mutate(&mut bad);
            let mut tv = Transcript::new(b"test-2d-small-pcs");
            assert!(verify_sparse_linear_claims(&cm, pcs.log_m, &claims, &bad, &mut tv).is_err());
        }

        // Regression test (ZK-1): 2-column claim `vals[0] + vals[256] == target` (`vals.len() = 257`)
        // must verify cleanly without revealing `g_eval` or `v_fold`!
        let mut vals257 = vec![Gf128::ZERO; 257];
        vals257[0] = Gf128(0xdead_beef_cafe_babe_1234_5678_9abc_def0);
        vals257[256] = Gf128(0x1111_2222_3333_4444_5555_6666_7777_8888);
        let sum257 = vals257[0] + vals257[256];
        let pcs257 = ZkSmallVectorPcs::commit(&vals257, &mut rng);
        let claims257 = vec![ZkSparseLinearClaim {
            terms: vec![(0, Gf128::ONE), (256, Gf128::ONE)],
            value: sum257,
        }];
        let mut pt257 = Transcript::new(b"zk1-reg");
        let pr257 = pcs257.open_sparse_linear_claims(&claims257, &mut rng, &mut pt257);
        assert!(pr257.col_sc.is_some());
        let mut vt257 = Transcript::new(b"zk1-reg");
        verify_sparse_linear_claims(
            &pcs257.commitment(),
            pcs257.log_m,
            &claims257,
            &pr257,
            &mut vt257,
        )
        .unwrap();
    }
}
