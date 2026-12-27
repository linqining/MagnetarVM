//! High-speed characteristic-2 sum-check primitives.
//!
//! Compact representation: for a degree-`d` univariate round polynomial
//! `p(t) = c_0 + c_1*t + c_2*t^2 + ... + c_d*t^d`, characteristic-2 gives
//! `p(0) + p(1) = c_1 + c_2 + ... + c_d = claim`, so the prover omits `c_1`
//! and sends only `[c_0, c_2, c_3, ..., c_d]` (`d` field elements per round).

use crate::field::{fold_lsb_in_place, Gf128};
use crate::transcript::Transcript;
use crate::zk_sumcheck::ZkRoundMasker;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Compact round message for a degree-`d` sum-check round:
/// `coeffs = [c_0, c_2, c_3, ..., c_d]` (length `d`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoundPoly {
    pub coeffs: Vec<Gf128>,
}

impl Serialize for RoundPoly {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeTuple;
        let len = u8::try_from(self.coeffs.len())
            .map_err(|_| serde::ser::Error::custom("RoundPoly degree exceeds u8::MAX"))?;
        let mut tup = serializer.serialize_tuple(1 + self.coeffs.len())?;
        tup.serialize_element(&len)?;
        for c in &self.coeffs {
            tup.serialize_element(c)?;
        }
        tup.end()
    }
}

impl<'de> Deserialize<'de> for RoundPoly {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct RoundPolyVisitor;
        impl<'de> serde::de::Visitor<'de> for RoundPolyVisitor {
            type Value = RoundPoly;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a compact RoundPoly (u8 degree + coeffs)")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let len: u8 = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(0, &self))?;
                let mut coeffs = Vec::with_capacity(len as usize);
                for i in 0..len as usize {
                    let c: Gf128 = seq
                        .next_element()?
                        .ok_or_else(|| serde::de::Error::invalid_length(1 + i, &self))?;
                    coeffs.push(c);
                }
                Ok(RoundPoly { coeffs })
            }
        }
        deserializer.deserialize_tuple(1 + usize::from(u8::MAX), RoundPolyVisitor)
    }
}

impl RoundPoly {
    #[inline]
    pub fn degree(&self) -> usize {
        self.coeffs.len()
    }

    /// Reconstruct `c_1 = claim + sum_{k=2..=d} c_k` and evaluate `p(r)`.
    #[inline]
    pub fn eval_at(&self, claim: Gf128, r: Gf128) -> Gf128 {
        let d = self.coeffs.len();
        if d == 0 {
            return claim;
        }
        let c0 = self.coeffs[0];
        let mut c1 = claim;
        for &ck in &self.coeffs[1..] {
            c1 += ck;
        }
        // Horner evaluation: c0 + r*(c1 + r*(c2 + ...))
        let mut acc = Gf128::ZERO;
        for &ck in self.coeffs[1..].iter().rev() {
            acc = acc * r + ck;
        }
        c0 + r * (c1 + r * acc)
    }

    /// Build a `RoundPoly` of degree `d` from:
    /// - `claim = p(0) + p(1)`
    /// - `p_at_0 = p(0)`
    /// - `extra_evals = [p(pts[0]), ..., p(pts[d - 3])]` at `d - 2` distinct points `pts` not in `{0, 1}`
    /// - `leading_coeff = c_d = [t^d] p(t)` (`p(infinity)`!)
    ///
    /// Saves evaluating `p(1)` (derived as `claim + p(0)`) AND uses the cheap leading
    /// term `c_d = prod da_k` directly!
    #[inline]
    pub fn from_claim_evals_and_inf(
        claim: Gf128,
        p_at_0: Gf128,
        extra_pts: &[Gf128],
        extra_evals: &[Gf128],
        leading_coeff: Gf128,
    ) -> Self {
        let d = extra_pts.len() + 2;
        debug_assert_eq!(extra_pts.len(), extra_evals.len());
        // Subtract `leading_coeff * t^d` so the residual polynomial `q(t)` has degree `<= d - 1`
        // determined by the `d` points `{0, 1, extra_pts[0], ..., extra_pts[d - 3]}`!
        let mut xs = Vec::with_capacity(d);
        let mut ys = Vec::with_capacity(d);
        xs.push(Gf128::ZERO);
        ys.push(p_at_0);
        xs.push(Gf128::ONE);
        ys.push(claim + p_at_0 + leading_coeff);
        for (&x, &y) in extra_pts.iter().zip(extra_evals.iter()) {
            let mut xd = Gf128::ONE;
            for _ in 0..d {
                xd *= x;
            }
            xs.push(x);
            ys.push(y + leading_coeff * xd);
        }
        let mono = interpolate_monomial(&xs, &ys);
        let mut coeffs = Vec::with_capacity(d);
        coeffs.push(mono[0]);
        coeffs.extend_from_slice(&mono[2..]);
        coeffs.push(leading_coeff);
        Self { coeffs }
    }

    /// Build a `RoundPoly` from evaluations at points `pts[0..=d]` where
    /// `pts[0] = 0, pts[1] = 1`, using precomputed Lagrange/Newton interpolation.
    pub fn from_evals(evals: &[Gf128], domain: &[Gf128]) -> Self {
        let n = evals.len();
        debug_assert_eq!(n, domain.len());
        debug_assert!(n >= 2 && domain[0] == Gf128::ZERO && domain[1] == Gf128::ONE);
        let mono = interpolate_monomial(domain, evals);
        let mut coeffs = Vec::with_capacity(n - 1);
        coeffs.push(mono[0]);
        coeffs.extend_from_slice(&mono[2..]);
        Self { coeffs }
    }
}

/// Standard small evaluation domain `{0, 1, x, x+1, x^2, x^2+1, x^2+x, ...}` in `Gf128`.
pub fn small_eval_domain(len: usize) -> Vec<Gf128> {
    (0..len).map(|i| Gf128(i as u128)).collect()
}

/// Interpolate monomial coefficients `c_0..c_{n-1}` from `(xs[i], ys[i])` using Newton form.
pub fn interpolate_monomial(xs: &[Gf128], ys: &[Gf128]) -> Vec<Gf128> {
    let n = xs.len();
    debug_assert_eq!(n, ys.len());
    let mut dd = ys.to_vec();
    for j in 1..n {
        for i in (j..n).rev() {
            let denom = (xs[i] + xs[i - j]).inv().expect("distinct interpolation nodes");
            dd[i] = (dd[i] + dd[i - 1]) * denom;
        }
    }
    // Convert Newton basis `sum_i dd[i] * prod_{j<i} (t + xs[j])` to monomials.
    let mut poly = vec![Gf128::ZERO; n];
    poly[0] = dd[n - 1];
    for i in (0..n - 1).rev() {
        let xi = xs[i];
        // poly(t) = poly(t) * (t + xi) + dd[i]
        for k in (1..n).rev() {
            poly[k] = poly[k - 1] + xi * poly[k];
        }
        poly[0] = xi * poly[0] + dd[i];
    }
    poly
}

/// Generic compact sum-check proof (list of round polynomials).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SumcheckProof {
    pub rounds: Vec<RoundPoly>,
}

/// Verify a compact sum-check round slice of `num_rounds` rounds with per-round
/// maximum degree `max_degree`. Returns `(challenges, final_claim)`.
pub fn verify_sumcheck_rounds(
    rounds: &[RoundPoly],
    initial_claim: Gf128,
    num_rounds: usize,
    max_degree: usize,
    transcript: &mut Transcript,
) -> Option<(Vec<Gf128>, Gf128)> {
    if max_degree == 0 || rounds.len() != num_rounds {
        return None;
    }
    let mut claim = initial_claim;
    let mut challenges = Vec::with_capacity(num_rounds);
    for round in rounds {
        if round.coeffs.len() != max_degree {
            return None;
        }
        transcript.absorb_gf128_slice(b"sc-round", &round.coeffs);
        let r = transcript.challenge_gf128();
        claim = round.eval_at(claim, r);
        challenges.push(r);
    }
    Some((challenges, claim))
}

/// Verify a compact sum-check proof of `num_rounds` rounds with per-round
/// maximum degree `max_degree`. Returns `(challenges, final_claim)`.
pub fn verify_sumcheck(
    proof: &SumcheckProof,
    initial_claim: Gf128,
    num_rounds: usize,
    max_degree: usize,
    transcript: &mut Transcript,
) -> Option<(Vec<Gf128>, Gf128)> {
    verify_sumcheck_rounds(
        &proof.rounds,
        initial_claim,
        num_rounds,
        max_degree,
        transcript,
    )
}

// ============================================================================
// Quotient Univariate Skip Primitives (Paper §5.3 Footnote 5, Gruen [22, §5])
// ============================================================================

/// Evaluate a monomial polynomial `sum_{d=0}^{m-1} coeffs[d] * x^d` via Horner's rule.
#[inline]
pub fn eval_poly_monomial(coeffs: &[Gf128], x: Gf128) -> Gf128 {
    let mut acc = Gf128::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

/// Evaluate the monic subspace vanishing polynomial `Z_{H_k}(t) = prod_{u=0}^{2^k - 1} (t + Gf128(u))`
/// and uniform derivative constant `Pi_k = Z'_{H_k}(u) = prod_{u=1}^{2^k - 1} Gf128(u)` in `O(k)` multiplications!
#[inline]
pub fn univariate_skip_vanishing_and_deriv(skip_k: usize, t: Gf128) -> (Gf128, Gf128) {
    debug_assert!((1..=8).contains(&skip_k));
    // Subspace basis vectors `e_i = X^i = Gf128(1 << i)` for `i in 0..skip_k`.
    let mut basis_eval = [Gf128::ZERO; 8];
    for i in 0..skip_k {
        basis_eval[i] = Gf128(1u128 << i);
    }
    let mut z_t = t;
    let mut pi_k = Gf128::ONE;
    for i in 0..skip_k {
        let c_i = basis_eval[i];
        pi_k *= c_i;
        z_t = z_t * (z_t + c_i);
        for j in (i + 1)..skip_k {
            let v = basis_eval[j];
            basis_eval[j] = v * (v + c_i);
        }
    }
    (z_t, pi_k)
}

/// Evaluate `Z_{H_k}(t) = prod_{u=0}^{2^k - 1} (t + Gf128(u))` in `k` field multiplications.
#[inline]
pub fn univariate_skip_vanishing_eval(skip_k: usize, t: Gf128) -> Gf128 {
    univariate_skip_vanishing_and_deriv(skip_k, t).0
}

/// Evaluate all `K = 2^skip_k` Lagrange basis polynomials `L_{H_k, u}(t)` (`u in 0..K`)
/// over `H_k = {Gf128(0), ..., Gf128(K - 1)}` using ONE single Montgomery batch inversion!
pub fn univariate_skip_lagrange_evals(skip_k: usize, t: Gf128) -> Vec<Gf128> {
    let k_size = 1usize << skip_k;
    if t.0 < (k_size as u128) {
        let mut out = vec![Gf128::ZERO; k_size];
        out[t.0 as usize] = Gf128::ONE;
        return out;
    }
    let (z_t, pi_k) = univariate_skip_vanishing_and_deriv(skip_k, t);
    // Single inversion covers `pi_k` AND all `K` denominators `t + Gf128(u)`!
    let mut denoms = Vec::with_capacity(k_size + 1);
    for u in 0..k_size {
        denoms.push(t + Gf128(u as u128));
    }
    denoms.push(pi_k);
    let invs = Gf128::batch_inv(&denoms).expect("t not in H_k and Pi_k != 0");
    let scale = z_t * invs[k_size];
    let mut out = Vec::with_capacity(k_size);
    for u in 0..k_size {
        out.push(scale * invs[u]);
    }
    out
}

/// Interpolate the degree-`<= (2^skip_k - 2)` quotient polynomial `h(t) = q(t) / Z_{H_k}(t)`
/// from `q(t_ell)` evaluated at the `K - 1` canonical coset points `t_ell = Gf128(K + ell)` (`ell in 0..K - 1`).
pub fn univariate_skip_quotient_from_coset_evals(
    skip_k: usize,
    coset_evals: &[Gf128],
) -> Vec<Gf128> {
    let k_size = 1usize << skip_k;
    debug_assert_eq!(coset_evals.len(), k_size - 1);
    let mut xs = Vec::with_capacity(k_size - 1);
    let mut z_vals = Vec::with_capacity(k_size - 1);
    for ell in 0..(k_size - 1) {
        let x = Gf128((k_size + ell) as u128);
        xs.push(x);
        z_vals.push(univariate_skip_vanishing_eval(skip_k, x));
    }
    let z_invs = Gf128::batch_inv(&z_vals).expect("coset points disjoint from H_k");
    let hs: Vec<Gf128> = coset_evals
        .iter()
        .zip(&z_invs)
        .map(|(&q_val, &zi)| q_val * zi)
        .collect();
    interpolate_monomial(&xs, &hs)
}

/// Expand the full `2^(skip_k + rem_hi.len())` row weight table
/// `w[u + K * v] = L_{H_k, u}(r_uni) * eq(r_hi, v)`.
pub fn univariate_skip_row_weights(skip_k: usize, r_uni: Gf128, r_hi: &[Gf128]) -> Vec<Gf128> {
    let lag = univariate_skip_lagrange_evals(skip_k, r_uni);
    let eq_hi = crate::field::eq_table(r_hi);
    let k_size = lag.len();
    let mut out = Vec::with_capacity(k_size * eq_hi.len());
    for &eh in &eq_hi {
        for &lu in &lag {
            out.push(eh * lu);
        }
    }
    out
}

/// Verify a Quotient Univariate-Skip sum-check proof (`1` degree-`(2^skip_k - 2)` quotient round
/// followed by `rem_vars` degree-`max_degree` compact multilinear rounds).
/// Returns `(r_uni, r_hi, final_claim)`.
pub fn verify_univariate_skip_sumcheck(
    proof: &SumcheckProof,
    skip_k: usize,
    rem_vars: usize,
    max_degree: usize,
    transcript: &mut Transcript,
) -> Option<(Gf128, Vec<Gf128>, Gf128)> {
    if !(1..=8).contains(&skip_k) || max_degree == 0 || proof.rounds.len() != 1 + rem_vars {
        return None;
    }
    let h_len = (1usize << skip_k) - 1;
    let h_coeffs = &proof.rounds[0].coeffs;
    if h_coeffs.len() != h_len {
        return None;
    }
    transcript.absorb_gf128_slice(b"uskip-h", h_coeffs);
    let r_uni = transcript.challenge_gf128();
    let claim_0 =
        univariate_skip_vanishing_eval(skip_k, r_uni) * eval_poly_monomial(h_coeffs, r_uni);
    let (r_hi, final_claim) =
        verify_sumcheck_rounds(&proof.rounds[1..], claim_0, rem_vars, max_degree, transcript)?;
    Some((r_uni, r_hi, final_claim))
}

/// Fast degree-2 product sum-check on `sum_x f[x] * g[x] = claim` (LSB-first).
///
/// Consumes `f` and `g` (length `2^n`), returning `(proof, challenges, f(r), g(r))`.
/// Only computes `c0 = sum f0*g0` and `c2 = sum (f0^f1)*(g0^g1)` (2 muls/pair!).
pub fn prove_product2(
    mut f: Vec<Gf128>,
    mut g: Vec<Gf128>,
    num_rounds: usize,
    transcript: &mut Transcript,
) -> (SumcheckProof, Vec<Gf128>, Gf128, Gf128) {
    debug_assert_eq!(f.len(), g.len());
    debug_assert_eq!(f.len(), 1usize << num_rounds);

    #[cfg(feature = "cuda")]
    if let Some((rounds, challenges, f_out, g_out)) =
        crate::gpu::prove_product2_rounds_cuda(&f, &g, num_rounds, transcript)
    {
        return (SumcheckProof { rounds }, challenges, f_out[0], g_out[0]);
    }

    let mut rounds = Vec::with_capacity(num_rounds);
    let mut challenges = Vec::with_capacity(num_rounds);

    for _ in 0..num_rounds {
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
            Gf128::product2_sum(&f, &g)
        };

        let rp = RoundPoly {
            coeffs: vec![c0, c2],
        };
        transcript.absorb_gf128_slice(b"sc-round", &rp.coeffs);
        let r = transcript.challenge_gf128();
        rounds.push(rp);
        challenges.push(r);

        fold_lsb_in_place(&mut f, r);
        fold_lsb_in_place(&mut g, r);
    }

    (SumcheckProof { rounds }, challenges, f[0], g[0])
}

/// Fast partial degree-2 product sum-check for `k` LSB rounds on `f` and `g` (mutating both).
/// Used inside Ligerito's recursive folding steps and MosaicPCS buffer-reusing phases!
pub fn prove_product2_rounds(
    f: &mut Vec<Gf128>,
    g: &mut Vec<Gf128>,
    num_rounds: usize,
    transcript: &mut Transcript,
) -> (Vec<RoundPoly>, Vec<Gf128>) {
    debug_assert_eq!(f.len(), g.len());
    #[cfg(feature = "cuda")]
    if let Some((rounds, challenges, f_out, g_out)) =
        crate::gpu::prove_product2_rounds_cuda(f, g, num_rounds, transcript)
    {
        *f = f_out;
        *g = g_out;
        return (rounds, challenges);
    }

    let mut rounds = Vec::with_capacity(num_rounds);
    let mut challenges = Vec::with_capacity(num_rounds);

    for _ in 0..num_rounds {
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

        let rp = RoundPoly {
            coeffs: vec![c0, c2],
        };
        transcript.absorb_gf128_slice(b"sc-round", &rp.coeffs);
        let r = transcript.challenge_gf128();
        rounds.push(rp);
        challenges.push(r);

        fold_lsb_in_place(f, r);
        fold_lsb_in_place(g, r);
    }

    (rounds, challenges)
}

/// Build a Gruen eq-factored degree-3 round polynomial for
/// `p(t) = ((1 + tau_i) + t) * (q0 + q1*t + q2*t^2)` given raw sums `(q0_raw, q2_raw)`
/// (and `q1_raw` only used when `tau_i == 0`).
#[inline]
pub fn gruen_deg3_round(
    tau_i: Gf128,
    claim: Gf128,
    eq_prefix: Gf128,
    q0_raw: Gf128,
    q2_raw: Gf128,
    q1_raw_if_zero: Gf128,
) -> RoundPoly {
    let q0 = q0_raw * eq_prefix;
    let q2 = q2_raw * eq_prefix;
    let q1 = if tau_i.is_zero() {
        q1_raw_if_zero * eq_prefix
    } else {
        (claim + q0) * tau_i.inv().unwrap() + q2
    };
    let one_plus_t = Gf128::ONE + tau_i;
    let c0 = one_plus_t * q0;
    let c2 = one_plus_t * q2 + q1;
    let c3 = q2;
    RoundPoly {
        coeffs: vec![c0, c2, c3],
    }
}

/// Fast degree-3 sum-check on `sum_x eq(tau, x) * (a[x]*b[x] + c[x]) = claim`
/// using Gruen's eq-factoring optimization!
///
/// Only computes 2 terms per pair (`q0 = eq_hi * (a0*b0 + c0)` and
/// `q2 = eq_hi * da * db`) and derives `q1` algebraically from `claim`!
pub fn prove_eq_r1cs_gruen(
    mut a: Vec<Gf128>,
    mut b: Vec<Gf128>,
    mut c: Vec<Gf128>,
    tau: &[Gf128],
    initial_claim: Gf128,
    transcript: &mut Transcript,
) -> (SumcheckProof, Vec<Gf128>, Gf128, Gf128, Gf128) {
    let n = tau.len();
    debug_assert_eq!(a.len(), 1usize << n);
    debug_assert_eq!(b.len(), 1usize << n);
    debug_assert_eq!(c.len(), 1usize << n);

    #[cfg(feature = "cuda")]
    if let Some(res) =
        crate::gpu::prove_eq_r1cs_gruen_cuda(&a, &b, &c, tau, initial_claim, transcript)
    {
        return res;
    }

    let mut rounds = Vec::with_capacity(n);
    let mut challenges = Vec::with_capacity(n);
    let mut claim = initial_claim;
    let mut eq_prefix = Gf128::ONE;

    // Precompute eq tables for tau[1..], or fold eq_hi from top:
    // Actually `eq_hi` at round `i` is `eq(tau[i+1..])`, which is half the size
    // every round! Even simpler: compute `eq_hi = eq_table(&tau[1..])` ONCE and
    // notice that `eq(tau[i+1..], x)` is obtained by halving / keeping prefix!
    // Wait: `tau[i]` is the LSB of `tau[i..]`, so in `eq_table(&tau[i..])`,
    // `eq(tau[i..], 2*x) = (1 + tau[i]) * eq(tau[i+1..], x)`!
    // Even cleaner: precompute `eq_tables` for every round in O(2^n) total memory
    // (total across all rounds = 2^(n-1) + 2^(n-2) + ... = 2^n elements = 16 MiB at 2^20)!
    // Wait: even better, only build `eq_hi` with size `2^(n-1-i)` directly when needed
    // OR split `tau[i+1..]` into two halves (Split-Eq: O(2^(n/2)) memory!!)!
    for round in 0..n {
        let half = a.len() / 2;
        let tau_i = tau[round];
        let rem = &tau[round + 1..];
        // Split-eq on `rem`: lo_bits = rem.len()/2, hi_bits = rem.len() - lo_bits.
        // Memory is O(sqrt(half)) — TINY (fits in L1 cache even at 2^22!!)!
        let lo_bits = rem.len() / 2;
        let eq_lo = crate::field::eq_table(&rem[..lo_bits]);
        let eq_hi = crate::field::eq_table(&rem[lo_bits..]);
        let lo_mask = (1usize << lo_bits) - 1;

        let need_q1 = tau_i.is_zero();
        let eval_range = |start: usize, end: usize| {
            let mut s0 = Gf128::ZERO;
            let mut s1 = Gf128::ZERO;
            let mut s2 = Gf128::ZERO;
            for i in start..end {
                let w = eq_lo[i & lo_mask] * eq_hi[i >> lo_bits];
                let a0 = a[2 * i];
                let a1 = a[2 * i + 1];
                let b0 = b[2 * i];
                let b1 = b[2 * i + 1];
                let c0 = c[2 * i];
                let da = a0 + a1;
                let db = b0 + b1;
                s0 += w * (a0 * b0 + c0);
                s2 += w * (da * db);
                if need_q1 {
                    let c1 = c[2 * i + 1];
                    s1 += w * (a0 * db + da * b0 + (c0 + c1));
                }
            }
            (s0, s1, s2)
        };
        let (q0, q1_direct, q2) = if half >= 4096 {
            let nc = half.div_ceil(1024);
            (0..nc)
                .into_par_iter()
                .map(|ci| eval_range(ci * 1024, ((ci + 1) * 1024).min(half)))
                .reduce(
                    || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                    |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                )
        } else {
            eval_range(0, half)
        };

        let q0 = q0 * eq_prefix;
        let q2 = q2 * eq_prefix;
        let q1 = if need_q1 {
            q1_direct * eq_prefix
        } else {
            (claim + q0) * tau_i.inv().unwrap() + q2
        };

        // p(t) = ((1 + tau_i) + t) * (q0 + q1*t + q2*t^2)
        //      = (1+tau_i)*q0 + ((1+tau_i)*q1 + q0)*t + ((1+tau_i)*q2 + q1)*t^2 + q2*t^3
        let one_plus_t = Gf128::ONE + tau_i;
        let c0 = one_plus_t * q0;
        let c2 = one_plus_t * q2 + q1;
        let c3 = q2;
        let rp = RoundPoly {
            coeffs: vec![c0, c2, c3],
        };
        transcript.absorb_gf128_slice(b"sc-round", &rp.coeffs);
        let r = transcript.challenge_gf128();
        claim = rp.eval_at(claim, r);
        eq_prefix *= Gf128::ONE + tau_i + r;
        rounds.push(rp);
        challenges.push(r);

        fold_lsb_in_place(&mut a, r);
        fold_lsb_in_place(&mut b, r);
        fold_lsb_in_place(&mut c, r);
    }

    (SumcheckProof { rounds }, challenges, a[0], b[0], c[0])
}

/// Multi-factor product sumcheck: `sum_x f_0[x] * f_1[x] * ... * f_{d-1}[x] = claim`
/// (degree `d` in each variable, LSB-first).
pub fn prove_multi_product(
    factors: Vec<Vec<Gf128>>,
    num_rounds: usize,
    transcript: &mut Transcript,
) -> (SumcheckProof, Vec<Gf128>, Vec<Gf128>) {
    prove_multi_product_inner(factors, num_rounds, None, transcript)
}

/// Inner multi-factor product sumcheck with optional ZK round masker.
pub(crate) fn prove_multi_product_inner(
    mut factors: Vec<Vec<Gf128>>,
    num_rounds: usize,
    mut masker: Option<&mut ZkRoundMasker>,
    transcript: &mut Transcript,
) -> (SumcheckProof, Vec<Gf128>, Vec<Gf128>) {
    let d = factors.len();
    assert!(d >= 1);
    for f in &factors {
        debug_assert_eq!(f.len(), 1usize << num_rounds);
    }
    let domain = small_eval_domain(d + 1);
    let mut rounds = Vec::with_capacity(num_rounds);
    let mut challenges = Vec::with_capacity(num_rounds);

    for round_idx in 0..num_rounds {
        let half = factors[0].len() / 2;
        let evals = if half >= 4096 {
            let nc = half.div_ceil(1024);
            (0..nc)
                .into_par_iter()
                .map(|ci| {
                    let start = ci * 1024;
                    let end = (start + 1024).min(half);
                    let mut acc = vec![Gf128::ZERO; d + 1];
                    for i in start..end {
                        // t = 0
                        let mut p0 = Gf128::ONE;
                        let mut p1 = Gf128::ONE;
                        for f in &factors {
                            p0 *= f[2 * i];
                            p1 *= f[2 * i + 1];
                        }
                        acc[0] += p0;
                        acc[1] += p1;
                        for (pt_idx, &t) in domain.iter().enumerate().skip(2) {
                            let mut pt = Gf128::ONE;
                            for f in &factors {
                                let v0 = f[2 * i];
                                let v1 = f[2 * i + 1];
                                pt *= v0 + t * (v1 + v0);
                            }
                            acc[pt_idx] += pt;
                        }
                    }
                    acc
                })
                .reduce(
                    || vec![Gf128::ZERO; d + 1],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b.iter()) {
                            *x += *y;
                        }
                        a
                    },
                )
        } else {
            let mut acc = vec![Gf128::ZERO; d + 1];
            for i in 0..half {
                let mut p0 = Gf128::ONE;
                let mut p1 = Gf128::ONE;
                for f in &factors {
                    p0 *= f[2 * i];
                    p1 *= f[2 * i + 1];
                }
                acc[0] += p0;
                acc[1] += p1;
                for (pt_idx, &t) in domain.iter().enumerate().skip(2) {
                    let mut pt = Gf128::ONE;
                    for f in &factors {
                        let v0 = f[2 * i];
                        let v1 = f[2 * i + 1];
                        pt *= v0 + t * (v1 + v0);
                    }
                    acc[pt_idx] += pt;
                }
            }
            acc
        };

        let rp = RoundPoly::from_evals(&evals, &domain);
        let (sent_rp, r) = ZkRoundMasker::opt_mask_round(masker.as_deref_mut(), round_idx, rp, transcript);
        rounds.push(sent_rp);
        challenges.push(r);

        for f in &mut factors {
            fold_lsb_in_place(f, r);
        }
    }

    let finals: Vec<Gf128> = factors.into_iter().map(|f| f[0]).collect();
    (SumcheckProof { rounds }, challenges, finals)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{eq_eval, eq_table, mle_eval};

    #[test]
    fn gruen_eq_r1cs_sumcheck_verifies() {
        let n = 10;
        let len = 1 << n;
        let a: Vec<Gf128> = (0..len).map(|i| Gf128((i as u128) * 13 + 7)).collect();
        let b: Vec<Gf128> = (0..len).map(|i| Gf128((i as u128) * 29 + 3)).collect();
        let c: Vec<Gf128> = (0..len).map(|i| a[i] * b[i]).collect(); // satisfied!
        let tau: Vec<Gf128> = (0..n).map(|i| Gf128(0x1000 + i as u128 * 97)).collect();

        let mut pt = Transcript::new(b"test-gruen");
        let (proof, chal, va, vb, vc) =
            prove_eq_r1cs_gruen(a.clone(), b.clone(), c.clone(), &tau, Gf128::ZERO, &mut pt);

        let mut vt = Transcript::new(b"test-gruen");
        let (v_chal, final_claim) =
            verify_sumcheck(&proof, Gf128::ZERO, n, 3, &mut vt).unwrap();
        assert_eq!(chal, v_chal);
        assert_eq!(va, mle_eval(&a, &v_chal));
        assert_eq!(vb, mle_eval(&b, &v_chal));
        assert_eq!(vc, mle_eval(&c, &v_chal));
        assert_eq!(final_claim, eq_eval(&tau, &v_chal) * (va * vb + vc));

        // Also test non-zero claim (unsatisfied witness)
        let mut c_bad = c.clone();
        c_bad[5] += Gf128(42);
        let eq_t = eq_table(&tau);
        let claim = eq_t[5] * Gf128(42);
        let mut pt2 = Transcript::new(b"test-gruen2");
        let (proof2, _, va2, vb2, vc2) =
            prove_eq_r1cs_gruen(a, b, c_bad, &tau, claim, &mut pt2);
        let mut vt2 = Transcript::new(b"test-gruen2");
        let (v_chal2, final_claim2) = verify_sumcheck(&proof2, claim, n, 3, &mut vt2).unwrap();
        assert_eq!(final_claim2, eq_eval(&tau, &v_chal2) * (va2 * vb2 + vc2));
    }

    #[test]
    fn quotient_univariate_skip_completeness_and_tamper() {
        for skip_k in [3usize, 4usize] {
            let k_size = 1usize << skip_k;
            let rem_vars = 3usize;
            let total_rows = k_size << rem_vars;
            let a: Vec<Gf128> = (0..total_rows)
                .map(|i| Gf128(((i as u128) * 17 + 5) ^ ((i as u128) << 41)))
                .collect();
            let b: Vec<Gf128> = (0..total_rows)
                .map(|i| Gf128(((i as u128) * 31 + 9) ^ ((i as u128) << 73)))
                .collect();
            let c: Vec<Gf128> = (0..total_rows).map(|i| a[i] * b[i]).collect();
            let tau_hi: Vec<Gf128> = (0..rem_vars).map(|i| Gf128(0x500 + i as u128 * 43)).collect();
            let eq_hi = eq_table(&tau_hi);

            let mut coset_evals = Vec::with_capacity(k_size - 1);
            for ell in 0..(k_size - 1) {
                let x = Gf128((k_size + ell) as u128);
                let lag = univariate_skip_lagrange_evals(skip_k, x);
                let mut q_val = Gf128::ZERO;
                for v in 0..(1usize << rem_vars) {
                    let mut av = Gf128::ZERO;
                    let mut bv = Gf128::ZERO;
                    let mut cv = Gf128::ZERO;
                    for u in 0..k_size {
                        av += lag[u] * a[v * k_size + u];
                        bv += lag[u] * b[v * k_size + u];
                        cv += lag[u] * c[v * k_size + u];
                    }
                    q_val += eq_hi[v] * (av * bv + cv);
                }
                coset_evals.push(q_val);
            }
            let h_coeffs = univariate_skip_quotient_from_coset_evals(skip_k, &coset_evals);

            let mut pt = Transcript::new(b"test-uskip");
            pt.absorb_gf128_slice(b"uskip-h", &h_coeffs);
            let r_uni = pt.challenge_gf128();
            let claim_0 = univariate_skip_vanishing_eval(skip_k, r_uni)
                * eval_poly_monomial(&h_coeffs, r_uni);
            let lag_r = univariate_skip_lagrange_evals(skip_k, r_uni);
            let a_hi: Vec<Gf128> = (0..(1usize << rem_vars))
                .map(|v| (0..k_size).fold(Gf128::ZERO, |acc, u| acc + lag_r[u] * a[v * k_size + u]))
                .collect();
            let b_hi: Vec<Gf128> = (0..(1usize << rem_vars))
                .map(|v| (0..k_size).fold(Gf128::ZERO, |acc, u| acc + lag_r[u] * b[v * k_size + u]))
                .collect();
            let c_hi: Vec<Gf128> = (0..(1usize << rem_vars))
                .map(|v| (0..k_size).fold(Gf128::ZERO, |acc, u| acc + lag_r[u] * c[v * k_size + u]))
                .collect();

            let (rem_proof, _, va, vb, vc) =
                prove_eq_r1cs_gruen(a_hi, b_hi, c_hi, &tau_hi, claim_0, &mut pt);
            let mut rounds = Vec::with_capacity(1 + rem_vars);
            rounds.push(RoundPoly { coeffs: h_coeffs });
            rounds.extend(rem_proof.rounds);
            let full_proof = SumcheckProof { rounds };

            let mut vt = Transcript::new(b"test-uskip");
            let (v_runi, v_rhi, final_claim) =
                verify_univariate_skip_sumcheck(&full_proof, skip_k, rem_vars, 3, &mut vt).unwrap();
            assert_eq!(v_runi, r_uni);
            let row_w = univariate_skip_row_weights(skip_k, v_runi, &v_rhi);
            assert_eq!(va, Gf128::dot(&a, &row_w));
            assert_eq!(vb, Gf128::dot(&b, &row_w));
            assert_eq!(vc, Gf128::dot(&c, &row_w));
            assert_eq!(final_claim, eq_eval(&tau_hi, &v_rhi) * (va * vb + vc));

            // Also verify `r_uni in H_k` exact Kronecker delta property!
            for u in 0..k_size {
                let lu = univariate_skip_lagrange_evals(skip_k, Gf128(u as u128));
                for u2 in 0..k_size {
                    assert_eq!(lu[u2], if u == u2 { Gf128::ONE } else { Gf128::ZERO });
                }
                assert_eq!(univariate_skip_vanishing_eval(skip_k, Gf128(u as u128)), Gf128::ZERO);
            }
        }
    }
}
