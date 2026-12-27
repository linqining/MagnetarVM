//! `#![no_std]` Fiat-Shamir extensions and generic variable-degree sum-check verifier.

use alloc::vec::Vec;

use crate::{GuestGf128, GuestTranscript};

impl GuestTranscript {
    #[inline(never)]
    pub fn challenge_fill(&mut self, dst: &mut [GuestGf128]) {
        let mut i = 0;
        while i < dst.len() {
            let block = self.squeeze_block();
            dst[i] = GuestGf128::from_le_bytes(block[0..16].try_into().unwrap());
            i += 1;
            if i < dst.len() {
                dst[i] = GuestGf128::from_le_bytes(block[16..32].try_into().unwrap());
                i += 1;
            }
        }
    }

    #[inline(never)]
    pub fn challenge_vec(&mut self, len: usize) -> Vec<GuestGf128> {
        let mut out = alloc::vec![GuestGf128::ZERO; len];
        self.challenge_fill(&mut out);
        out
    }

    pub fn challenge_nonzero(&mut self) -> GuestGf128 {
        loop {
            let c = self.challenge_gf128();
            if !c.is_zero() {
                return c;
            }
        }
    }

    /// Rejection-sample `r` such that `1 + r + r^2 != 0` (`r not in F_4 \ F_2`).
    pub fn challenge_frobenius_safe(&mut self) -> GuestGf128 {
        loop {
            let r = self.challenge_gf128();
            if !(GuestGf128::ONE + r + r.square()).is_zero() {
                return r;
            }
        }
    }

    /// Deterministically derive `count.min(bound)` distinct sorted indices in `0..bound`,
    /// matching `magnetar_fast::transcript::Transcript::challenge_distinct_queries`.
    pub fn challenge_distinct_queries(&mut self, bound: usize, count: usize) -> Vec<usize> {
        assert!(bound.is_power_of_two() && bound > 0);
        let target = count.min(bound);
        if target == bound {
            return (0..bound).collect();
        }
        let mask = (bound - 1) as u64;
        let mut seen: Vec<usize> = Vec::with_capacity(target);
        while seen.len() < target {
            let block = self.squeeze_block();
            for chunk in block.chunks_exact(8) {
                let raw = u64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                let idx = (raw & mask) as usize;
                if let Err(pos) = seen.binary_search(&idx) {
                    seen.insert(pos, idx);
                    if seen.len() == target {
                        break;
                    }
                }
            }
        }
        seen
    }

    /// Verify a `pow_bits`-bit Fiat-Shamir PoW nonce (`SHA-256(state || 0x03 || pow_bits_le || nonce_le)`)
    /// and absorb it into the transcript, matching `magnetar_fast::transcript::Transcript::verify_pow`.
    pub fn verify_pow(&mut self, nonce: u64, pow_bits: u32) -> bool {
        if pow_bits > 32 {
            return false;
        }
        if pow_bits > 0 {
            let mut h = crate::GuestSha256::new();
            h.update(&self.state);
            h.update(&[0x03]);
            h.update(&pow_bits.to_le_bytes());
            h.update(&nonce.to_le_bytes());
            let out = h.finalize();
            let word = u32::from_be_bytes([out[0], out[1], out[2], out[3]]);
            if word.leading_zeros() < pow_bits {
                return false;
            }
        }
        self.absorb_u64(b"pow-nonce", nonce);
        true
    }
}

/// Compact sum-check round polynomial storing `[c_0, c_2, ..., c_d]` (`c_1 = claim + sum c_{>=2}`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestSumcheckRound {
    pub coeffs: Vec<GuestGf128>,
}

impl GuestSumcheckRound {
    #[inline]
    pub fn eval_at(&self, claim: GuestGf128, r: GuestGf128) -> GuestGf128 {
        let c0 = self.coeffs[0];
        let mut c1 = claim;
        for &ck in &self.coeffs[1..] {
            c1 += ck;
        }
        let mut acc = GuestGf128::ZERO;
        for &ck in self.coeffs[1..].iter().rev() {
            crate::sys_gf128_mul(&mut acc.0, &r.0);
            acc += ck;
        }
        crate::sys_gf128_mul(&mut acc.0, &r.0);
        let mut linear = c1 + acc;
        crate::sys_gf128_mul(&mut linear.0, &r.0);
        c0 + linear
    }
}

/// Generic compact sum-check proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestSumcheckProof {
    pub rounds: Vec<GuestSumcheckRound>,
}

/// Quotient Univariate-Skip parameters for Virtual Spartan Dual SIMD R1CS (`s1` and `s2`).
pub const S1_SKIP_K: usize = 4;
pub const S1_REM_LOG_ROWS: usize = 3;
pub const S2_SKIP_K: usize = 3;
pub const S2_REM_LOG_ROWS: usize = 3;

/// Verify `challenges_out.len()` rounds from a slice of `GuestSumcheckRound`s.
#[inline(never)]
pub fn verify_sumcheck_rounds_into_slice(
    rounds: &[GuestSumcheckRound],
    initial_claim: GuestGf128,
    max_degree: usize,
    challenges_out: &mut [GuestGf128],
    transcript: &mut GuestTranscript,
) -> Option<GuestGf128> {
    if max_degree == 0 || rounds.len() != challenges_out.len() {
        return None;
    }
    let mut claim = initial_claim;
    for (round, dst) in rounds.iter().zip(challenges_out.iter_mut()) {
        if round.coeffs.len() != max_degree {
            return None;
        }
        transcript.absorb_gf128_slice(b"sc-round", &round.coeffs);
        let r = transcript.challenge_gf128();
        claim = round.eval_at(claim, r);
        *dst = r;
    }
    Some(claim)
}

/// Verify `challenges_out.len()` rounds of compact sum-check directly into a caller slice.
#[inline(never)]
pub fn verify_sumcheck_into_slice(
    proof: &GuestSumcheckProof,
    initial_claim: GuestGf128,
    max_degree: usize,
    challenges_out: &mut [GuestGf128],
    transcript: &mut GuestTranscript,
) -> Option<GuestGf128> {
    verify_sumcheck_rounds_into_slice(
        &proof.rounds,
        initial_claim,
        max_degree,
        challenges_out,
        transcript,
    )
}

/// Verify `num_rounds` of compact sum-check with per-round degree `max_degree`.
#[inline(never)]
pub fn verify_sumcheck(
    proof: &GuestSumcheckProof,
    initial_claim: GuestGf128,
    num_rounds: usize,
    max_degree: usize,
    transcript: &mut GuestTranscript,
) -> Option<(Vec<GuestGf128>, GuestGf128)> {
    let mut challenges = alloc::vec![GuestGf128::ZERO; num_rounds];
    let claim = verify_sumcheck_into_slice(
        proof,
        initial_claim,
        max_degree,
        &mut challenges,
        transcript,
    )?;
    Some((challenges, claim))
}

/// Evaluate monomial-basis polynomial `sum_d coeffs[d] * x^d` via Horner's rule.
#[inline(never)]
pub fn eval_poly_monomial(coeffs: &[GuestGf128], x: GuestGf128) -> GuestGf128 {
    let mut acc = GuestGf128::ZERO;
    for &c in coeffs.iter().rev() {
        crate::sys_gf128_mul(&mut acc.0, &x.0);
        acc += c;
    }
    acc
}

/// Evaluate the `F_2`-linear subspace vanishing polynomial `Z_{H_k}(t) = prod_{u=0}^{2^k - 1} (t + u)`
/// AND its uniform formal derivative `Pi_k = Z'_{H_k}(u)` in `O(k)` operations!
#[inline(never)]
pub fn univariate_skip_vanishing_and_deriv(
    k: usize,
    t: GuestGf128,
) -> (GuestGf128, GuestGf128) {
    let mut basis = [GuestGf128::ZERO; 8];
    for b in 0..k {
        basis[b] = GuestGf128([1u64 << b, 0]);
    }
    let mut cur = t;
    let mut pi = GuestGf128::ONE;
    for i in 0..k {
        let d_i = basis[i];
        crate::sys_gf128_mul(&mut pi.0, &d_i.0);
        let mut cur_sq = cur;
        let cs = cur_sq.0;
        crate::sys_gf128_mul(&mut cur_sq.0, &cs);
        let mut lin_cur = d_i;
        crate::sys_gf128_mul(&mut lin_cur.0, &cur.0);
        cur = cur_sq + lin_cur;
        for j in (i + 1)..k {
            let bj = basis[j];
            let mut bj_sq = bj;
            let bs = bj_sq.0;
            crate::sys_gf128_mul(&mut bj_sq.0, &bs);
            let mut lin_b = d_i;
            crate::sys_gf128_mul(&mut lin_b.0, &bj.0);
            basis[j] = bj_sq + lin_b;
        }
    }
    (cur, pi)
}

/// Build the `2^(k + r_hi.len())` row-evaluation weights `W[(v << k) | u] = eq(r_hi, v) * L_{H_k, u}(r_uni)`
/// using a single `GuestGf128::inv()` via Montgomery's batch-inversion prefix trick!
#[inline(never)]
pub fn univariate_skip_row_weights(
    k: usize,
    r_uni: GuestGf128,
    r_hi: &[GuestGf128],
) -> Vec<GuestGf128> {
    let k_size = 1usize << k;
    let mut lag = alloc::vec![GuestGf128::ZERO; k_size];
    if r_uni.0[1] == 0 && (r_uni.0[0] as usize) < k_size {
        lag[r_uni.0[0] as usize] = GuestGf128::ONE;
    } else {
        let (z_eval, pi_k) = univariate_skip_vanishing_and_deriv(k, r_uni);
        let mut prefix = alloc::vec![GuestGf128::ZERO; k_size];
        let mut prod = GuestGf128::ONE;
        for u in 0..k_size {
            let diff = r_uni + GuestGf128([u as u64, 0]);
            crate::sys_gf128_mul(&mut prod.0, &diff.0);
            prefix[u] = prod;
        }
        // `denom = pi_k * prod_{u=0}^{2^k-1} (r_uni + u)`; `inv_acc = z_eval / denom`.
        let mut denom = prod;
        crate::sys_gf128_mul(&mut denom.0, &pi_k.0);
        let mut inv_acc = denom.inv().unwrap();
        crate::sys_gf128_mul(&mut inv_acc.0, &z_eval.0);
        for u in (1..k_size).rev() {
            let mut lu = inv_acc;
            crate::sys_gf128_mul(&mut lu.0, &prefix[u - 1].0);
            lag[u] = lu;
            let diff = r_uni + GuestGf128([u as u64, 0]);
            crate::sys_gf128_mul(&mut inv_acc.0, &diff.0);
        }
        lag[0] = inv_acc;
    }

    let eq_hi = crate::field::eq_table(r_hi);
    let mut out = alloc::vec![GuestGf128::ZERO; k_size * eq_hi.len()];
    for (v, &eh) in eq_hi.iter().enumerate() {
        let base = v * k_size;
        for u in 0..k_size {
            let mut prod = eh;
            crate::sys_gf128_mul(&mut prod.0, &lag[u].0);
            out[base + u] = prod;
        }
    }
    out
}

/// Verify a Quotient Univariate-Skip zero-sumcheck proof (`1` quotient round of degree `2^skip_k - 2`
/// followed by `rem_rounds` standard multilinear rounds of degree `max_degree`).
#[inline(never)]
pub fn verify_univariate_skip_sumcheck(
    proof: &GuestSumcheckProof,
    skip_k: usize,
    rem_rounds: usize,
    max_degree: usize,
    transcript: &mut GuestTranscript,
) -> Option<(GuestGf128, Vec<GuestGf128>, GuestGf128)> {
    let h_len = (1usize << skip_k) - 1;
    if proof.rounds.len() != 1 + rem_rounds || proof.rounds[0].coeffs.len() != h_len {
        return None;
    }
    let h_coeffs = &proof.rounds[0].coeffs;
    transcript.absorb_gf128_slice(b"uskip-h", h_coeffs);
    let r_uni = transcript.challenge_gf128();
    let (z_eval, _) = univariate_skip_vanishing_and_deriv(skip_k, r_uni);
    let h_eval = eval_poly_monomial(h_coeffs, r_uni);
    let q0 = z_eval * h_eval;
    let mut r_hi = alloc::vec![GuestGf128::ZERO; rem_rounds];
    let final_claim = verify_sumcheck_rounds_into_slice(
        &proof.rounds[1..],
        q0,
        max_degree,
        &mut r_hi,
        transcript,
    )?;
    Some((r_uni, r_hi, final_claim))
}
