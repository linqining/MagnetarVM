//! `#![no_std]` Fiat-Shamir extensions and generic variable-degree sum-check verifier.

use alloc::vec::Vec;

use crate::{GuestGf128, GuestTranscript};

impl GuestTranscript {
    #[inline(never)]
    pub fn challenge_vec(&mut self, len: usize) -> Vec<GuestGf128> {
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let block = self.squeeze_block();
            out.push(GuestGf128::from_le_bytes([
                block[0], block[1], block[2], block[3], block[4], block[5], block[6], block[7],
                block[8], block[9], block[10], block[11], block[12], block[13], block[14],
                block[15],
            ]));
            if out.len() < len {
                out.push(GuestGf128::from_le_bytes([
                    block[16], block[17], block[18], block[19], block[20], block[21], block[22],
                    block[23], block[24], block[25], block[26], block[27], block[28], block[29],
                    block[30], block[31],
                ]));
            }
        }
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

/// Verify `num_rounds` of compact sum-check with per-round degree `max_degree`.
#[inline(never)]
pub fn verify_sumcheck(
    proof: &GuestSumcheckProof,
    initial_claim: GuestGf128,
    num_rounds: usize,
    max_degree: usize,
    transcript: &mut GuestTranscript,
) -> Option<(Vec<GuestGf128>, GuestGf128)> {
    if max_degree == 0 || proof.rounds.len() != num_rounds {
        return None;
    }
    let mut claim = initial_claim;
    let mut challenges = Vec::with_capacity(num_rounds);
    for round in &proof.rounds {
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
