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

/// Verify `challenges_out.len()` rounds of compact sum-check directly into a caller slice.
#[inline(never)]
pub fn verify_sumcheck_into_slice(
    proof: &GuestSumcheckProof,
    initial_claim: GuestGf128,
    max_degree: usize,
    challenges_out: &mut [GuestGf128],
    transcript: &mut GuestTranscript,
) -> Option<GuestGf128> {
    if max_degree == 0 || proof.rounds.len() != challenges_out.len() {
        return None;
    }
    let mut claim = initial_claim;
    for (round, dst) in proof.rounds.iter().zip(challenges_out.iter_mut()) {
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
