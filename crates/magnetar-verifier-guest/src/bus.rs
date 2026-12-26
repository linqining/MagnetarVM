//! `#![no_std]` Characteristic-2 GKR Binary-Tree Grand-Product Bus verifier.

use alloc::vec;
use alloc::vec::Vec;

use crate::field::eq_eval;
use crate::transcript::{verify_sumcheck, GuestSumcheckProof};
use crate::{GuestGf128, GuestTranscript};

pub const TAG_MULDIV: u64 = 1;
pub const TAG_SHA256: u64 = 2;
pub const TAG_KECCAK: u64 = 3;
pub const TAG_GF128: u64 = 4;
pub const TAG_MEM_CONT: u64 = 5;
pub const TAG_HINT: u64 = 6;
pub const TAG_GF128_DOT: u64 = 7;
pub const TAG_MUL32_8: u64 = 8;
pub const TAG_NTT_BFLY8: u64 = 9;
pub const TAG_GF128_MUL16: u64 = 10;
pub const TAG_BLAKE3: u64 = 11;
pub const TAG_UINT256: u64 = 12;
pub const TAG_M31_MUL8: u64 = 13;
pub const TAG_GFB254_MUL: u64 = 14;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestGkrLayerProof {
    pub sumcheck: GuestSumcheckProof,
    pub u0: GuestGf128,
    pub u1: GuestGf128,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestGrandProductProof {
    pub log_len: usize,
    pub root_prod: GuestGf128,
    pub l1_0: GuestGf128,
    pub l1_1: GuestGf128,
    pub layers: Vec<GuestGkrLayerProof>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestBusLeafProof {
    pub sumcheck: GuestSumcheckProof,
    pub en_eval: GuestGf128,
    pub h_eval: GuestGf128,
}

pub fn verify_grand_product(
    expected_log_len: usize,
    proof: &GuestGrandProductProof,
    transcript: &mut GuestTranscript,
) -> Result<(Vec<GuestGf128>, GuestGf128), &'static str> {
    let n = proof.log_len;
    if n == 0 || n != expected_log_len || proof.layers.len() != n - 1 {
        return Err("grand product log_len/layers mismatch");
    }
    if proof.root_prod.is_zero() {
        return Err("grand product root must be non-zero");
    }
    if proof.root_prod != proof.l1_0 * proof.l1_1 {
        return Err("grand product root != l1_0 * l1_1");
    }
    transcript.absorb_gf128(b"gkr-root", proof.root_prod);
    transcript.absorb_gf128_slice(b"gkr-l1", &[proof.l1_0, proof.l1_1]);
    let alpha0 = transcript.challenge_gf128();
    let mut r_k = vec![alpha0];
    let mut v_k = proof.l1_0 + alpha0 * (proof.l1_0 + proof.l1_1);

    for (idx, lp) in proof.layers.iter().enumerate() {
        let k = idx + 1;
        let (r_prime, final_val) = verify_sumcheck(&lp.sumcheck, v_k, k, 3, transcript)
            .ok_or("grand product layer sumcheck failed")?;
        let expected = eq_eval(&r_k, &r_prime) * lp.u0 * lp.u1;
        if final_val != expected {
            return Err("grand product layer final check failed");
        }
        transcript.absorb_gf128_slice(b"gkr-u", &[lp.u0, lp.u1]);
        let alpha_k = transcript.challenge_gf128();
        let mut next_r = Vec::with_capacity(k + 1);
        next_r.push(alpha_k);
        next_r.extend_from_slice(&r_prime);
        r_k = next_r;
        v_k = lp.u0 + alpha_k * (lp.u0 + lp.u1);
    }

    Ok((r_k, v_k))
}

pub fn verify_bus_leaf(
    r_leaf: &[GuestGf128],
    v_leaf: GuestGf128,
    proof: &GuestBusLeafProof,
    transcript: &mut GuestTranscript,
) -> Result<Vec<GuestGf128>, &'static str> {
    let n = r_leaf.len();
    let (r_prime, final_val) =
        verify_sumcheck(&proof.sumcheck, v_leaf + GuestGf128::ONE, n, 3, transcript)
            .ok_or("bus leaf sumcheck failed")?;
    let expected = eq_eval(r_leaf, &r_prime) * proof.en_eval * (proof.h_eval + GuestGf128::ONE);
    if final_val != expected {
        return Err("bus leaf final check failed");
    }
    transcript.absorb_gf128_slice(b"bus-leaf-evals", &[proof.en_eval, proof.h_eval]);
    Ok(r_prime)
}
