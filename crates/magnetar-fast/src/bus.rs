//! Characteristic-2 GKR Binary-Tree Grand-Product Bus over `GF(2^128)`.
//!
//! Unlike LogUp (`sum 1/(alpha + h_i)`), which suffers from even-multiplicity
//! cancellation in characteristic 2 (`1/x + 1/x = 0`), a binary-tree GKR
//! grand product verifies exact multiset equality over `GF(2^128)` with zero
//! auxiliary committed bit columns and Schwartz–Zippel soundness `O(N / 2^128)`.

use crate::field::{eq_eval, eq_table, fold_lsb_in_place, Gf128};
use crate::sumcheck::{gruen_deg3_round, verify_sumcheck, SumcheckProof};
use crate::transcript::Transcript;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const TAG_MULDIV: u64 = 1;
pub const TAG_SHA256: u64 = 2;
pub const TAG_KECCAK: u64 = 3;
pub const TAG_GF128: u64 = 4;
pub const TAG_MEM_CONT: u64 = 5;
pub const TAG_HINT: u64 = 6;
pub const TAG_GF128_DOT: u64 = 7;

#[derive(Debug, Error)]
pub enum BusError {
    #[error("Grand-Product Bus verification failed: {0}")]
    Verify(&'static str),
}

/// Proof for one intermediate GKR layer reduction:
/// `L_k(r_k) = sum_x eq(r_k, x) * L_{k+1}(2x) * L_{k+1}(2x+1)`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GkrLayerProof {
    pub sumcheck: SumcheckProof,
    pub u0: Gf128,
    pub u1: Gf128,
}

/// Complete binary-tree GKR Grand-Product proof for `N = 2^log_len` leaves (`log_len >= 1`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GrandProductProof {
    pub log_len: usize,
    pub root_prod: Gf128,
    /// `L_1[0]` and `L_1[1]` at layer 1 (`root_prod = l1_0 * l1_1`).
    pub l1_0: Gf128,
    pub l1_1: Gf128,
    /// Layer proofs for `k = 1 .. log_len` (`k`-round Gruen deg-3 sumcheck each).
    pub layers: Vec<GkrLayerProof>,
}

/// Prove `root_prod = prod_{j=0}^{2^n - 1} leaves[j]` and reduce to a single leaf evaluation
/// claim `leaves(r_leaf) = v_leaf` (`n = log_len >= 1`).
pub fn prove_grand_product(
    leaves: Vec<Gf128>,
    transcript: &mut Transcript,
) -> (GrandProductProof, Vec<Gf128>, Gf128) {
    let len = leaves.len();
    assert!(len.is_power_of_two() && len >= 2, "leaves must be 2^n >= 2");
    let n = len.trailing_zeros() as usize;

    // Build all GKR tree layers `[layer_0 (len 1), layer_1 (len 2), ..., layer_n (leaves)]`.
    let mut tree: Vec<Vec<Gf128>> = Vec::with_capacity(n + 1);
    tree.resize_with(n + 1, Vec::new);
    tree[n] = leaves;
    for k in (0..n).rev() {
        let child = &tree[k + 1];
        let half = child.len() / 2;
        let parent = if half >= 4096 {
            (0..half)
                .into_par_iter()
                .map(|i| child[2 * i] * child[2 * i + 1])
                .collect()
        } else {
            (0..half)
                .map(|i| child[2 * i] * child[2 * i + 1])
                .collect()
        };
        tree[k] = parent;
    }

    let root_prod = tree[0][0];
    let l1_0 = tree[1][0];
    let l1_1 = tree[1][1];
    transcript.absorb_gf128(b"gkr-root", root_prod);
    transcript.absorb_gf128_slice(b"gkr-l1", &[l1_0, l1_1]);
    let alpha0 = transcript.challenge_gf128();
    let mut r_k = vec![alpha0];
    let mut v_k = l1_0 + alpha0 * (l1_0 + l1_1);

    let mut layers = Vec::with_capacity(n.saturating_sub(1));

    for k in 1..n {
        let child = &tree[k + 1];
        let num_pairs = 1usize << k;
        let mut left = Vec::with_capacity(num_pairs);
        let mut right = Vec::with_capacity(num_pairs);
        for i in 0..num_pairs {
            left.push(child[2 * i]);
            right.push(child[2 * i + 1]);
        }

        let mut claim = v_k;
        let mut eq_prefix = Gf128::ONE;
        let mut rounds = Vec::with_capacity(k);
        let mut r_prime = Vec::with_capacity(k);

        // Build suffix `eq(r_k[1..], x)` via split tables for O(1) lookup without huge alloc
        for round in 0..k {
            let tau_i = r_k[round];
            let rem = &r_k[round + 1..];
            let half = left.len() / 2;
            let need_q1 = tau_i.is_zero();

            let lo_bits = rem.len() / 2;
            let eq_lo = eq_table(&rem[..lo_bits]);
            let eq_hi = eq_table(&rem[lo_bits..]);
            let lo_mask = (1usize << lo_bits) - 1;

            let eval_range = |range: std::ops::Range<usize>| {
                let mut s0 = Gf128::ZERO;
                let mut s1 = Gf128::ZERO;
                let mut s2 = Gf128::ZERO;
                for p in range {
                    let w = eq_lo[p & lo_mask] * eq_hi[p >> lo_bits];
                    let a0 = left[2 * p];
                    let a1 = left[2 * p + 1];
                    let b0 = right[2 * p];
                    let b1 = right[2 * p + 1];
                    let da = a0 + a1;
                    let db = b0 + b1;
                    s0 += w * (a0 * b0);
                    s2 += w * (da * db);
                    if need_q1 {
                        s1 += w * (a0 * db + da * b0);
                    }
                }
                (s0, s1, s2)
            };

            let (q0, q1, q2) = if half >= 4096 {
                (0..half)
                    .into_par_iter()
                    .chunks(1024)
                    .map(|c| eval_range(c[0]..c[c.len() - 1] + 1))
                    .reduce(
                        || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                        |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                    )
            } else {
                eval_range(0..half)
            };

            let rp = gruen_deg3_round(tau_i, claim, eq_prefix, q0, q2, q1);
            transcript.absorb_gf128_slice(b"sc-round", &rp.coeffs);
            let rc = transcript.challenge_gf128();
            claim = rp.eval_at(claim, rc);
            eq_prefix *= Gf128::ONE + tau_i + rc;
            rounds.push(rp);
            r_prime.push(rc);

            fold_lsb_in_place(&mut left, rc);
            fold_lsb_in_place(&mut right, rc);
        }

        let u0 = left[0];
        let u1 = right[0];
        transcript.absorb_gf128_slice(b"gkr-u", &[u0, u1]);
        let alpha_k = transcript.challenge_gf128();

        let mut next_r = Vec::with_capacity(k + 1);
        next_r.push(alpha_k);
        next_r.extend_from_slice(&r_prime);
        r_k = next_r;
        v_k = u0 + alpha_k * (u0 + u1);

        layers.push(GkrLayerProof {
            sumcheck: SumcheckProof { rounds },
            u0,
            u1,
        });
    }

    let proof = GrandProductProof {
        log_len: n,
        root_prod,
        l1_0,
        l1_1,
        layers,
    };
    (proof, r_k, v_k)
}

/// Statement-only verifier for `GrandProductProof`. Returns `(r_leaf, v_leaf)` claim.
pub fn verify_grand_product(
    expected_log_len: usize,
    proof: &GrandProductProof,
    transcript: &mut Transcript,
) -> Result<(Vec<Gf128>, Gf128), BusError> {
    let n = proof.log_len;
    if n == 0 || n != expected_log_len || proof.layers.len() != n - 1 {
        return Err(BusError::Verify("grand product log_len/layers mismatch"));
    }
    if proof.root_prod != proof.l1_0 * proof.l1_1 {
        return Err(BusError::Verify("grand product root != l1_0 * l1_1"));
    }
    transcript.absorb_gf128(b"gkr-root", proof.root_prod);
    transcript.absorb_gf128_slice(b"gkr-l1", &[proof.l1_0, proof.l1_1]);
    let alpha0 = transcript.challenge_gf128();
    let mut r_k = vec![alpha0];
    let mut v_k = proof.l1_0 + alpha0 * (proof.l1_0 + proof.l1_1);

    for (idx, lp) in proof.layers.iter().enumerate() {
        let k = idx + 1;
        let (r_prime, final_val) = verify_sumcheck(&lp.sumcheck, v_k, k, 3, transcript)
            .ok_or(BusError::Verify("grand product layer sumcheck failed"))?;
        let expected = eq_eval(&r_k, &r_prime) * lp.u0 * lp.u1;
        if final_val != expected {
            return Err(BusError::Verify("grand product layer final check failed"));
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

/// Leaf reduction proof linking `L(r_leaf) = v_leaf` (where `L[j] = 1 + en[j] * (h[j] + 1)`)
/// to single-point evaluations `en(r_prime)` and `h(r_prime)`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BusLeafProof {
    pub sumcheck: SumcheckProof,
    pub en_eval: Gf128,
    pub h_eval: Gf128,
}

/// Prove `v_leaf + 1 = sum_j eq(r_leaf, j) * en[j] * (h[j] + 1)` via `n`-round Gruen deg-3 sumcheck.
pub fn prove_bus_leaf(
    en_bits: &[u8],
    h_vals: &[Gf128],
    r_leaf: &[Gf128],
    v_leaf: Gf128,
    transcript: &mut Transcript,
) -> (BusLeafProof, Vec<Gf128>) {
    let n = r_leaf.len();
    let t = 1usize << n;
    debug_assert_eq!(en_bits.len(), t);
    debug_assert_eq!(h_vals.len(), t);

    let mut claim = v_leaf + Gf128::ONE;
    let mut eq_prefix = Gf128::ONE;
    let half0 = t / 2;

    let mut rounds = Vec::with_capacity(n);
    let mut r_prime = Vec::with_capacity(n);

    // Round 0 fused on the fly skipping `en == 0` pairs!
    let tau_0 = r_leaf[0];
    let need_q1_0 = tau_0.is_zero();
    let rem0 = &r_leaf[1..];
    let lo_bits0 = rem0.len() / 2;
    let eq_lo0 = eq_table(&rem0[..lo_bits0]);
    let eq_hi0 = eq_table(&rem0[lo_bits0..]);
    let lo_mask0 = (1usize << lo_bits0) - 1;

    let (q0_0, q1_0, q2_0) = (0..half0)
        .into_par_iter()
        .chunks(1024)
        .map(|chunk| {
            let mut s0 = Gf128::ZERO;
            let mut s1 = Gf128::ZERO;
            let mut s2 = Gf128::ZERO;
            for i in chunk {
                let e0 = en_bits[2 * i];
                let e1 = en_bits[2 * i + 1];
                if e0 == 0 && e1 == 0 {
                    continue;
                }
                let w = eq_lo0[i & lo_mask0] * eq_hi0[i >> lo_bits0];
                let a0 = if e0 != 0 { Gf128::ONE } else { Gf128::ZERO };
                let a1 = if e1 != 0 { Gf128::ONE } else { Gf128::ZERO };
                let b0 = h_vals[2 * i] + Gf128::ONE;
                let b1 = h_vals[2 * i + 1] + Gf128::ONE;
                let da = a0 + a1;
                let db = b0 + b1;
                s0 += w * (a0 * b0);
                s2 += w * (da * db);
                if need_q1_0 {
                    s1 += w * (a0 * db + da * b0);
                }
            }
            (s0, s1, s2)
        })
        .reduce(
            || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
            |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
        );

    let rp0 = gruen_deg3_round(tau_0, claim, eq_prefix, q0_0, q2_0, q1_0);
    transcript.absorb_gf128_slice(b"sc-round", &rp0.coeffs);
    let r0 = transcript.challenge_gf128();
    let r0_1 = Gf128::ONE + r0;
    claim = rp0.eval_at(claim, r0);
    eq_prefix *= Gf128::ONE + tau_0 + r0;
    rounds.push(rp0);
    r_prime.push(r0);

    let mut en_arr = vec![Gf128::ZERO; half0];
    let mut h1_arr = vec![Gf128::ZERO; half0];
    (en_arr.par_chunks_mut(1024), h1_arr.par_chunks_mut(1024))
        .into_par_iter()
        .enumerate()
        .for_each(|(blk, (ec, hc))| {
            let base = blk * 1024;
            for k in 0..ec.len() {
                let i = base + k;
                let e0 = en_bits[2 * i];
                let e1 = en_bits[2 * i + 1];
                ec[k] = match (e0, e1) {
                    (0, 0) => Gf128::ZERO,
                    (1, 0) => r0_1,
                    (0, 1) => r0,
                    _ => Gf128::ONE,
                };
                let b0 = h_vals[2 * i] + Gf128::ONE;
                let b1 = h_vals[2 * i + 1] + Gf128::ONE;
                hc[k] = if b0 == b1 { b0 } else { b0 + r0 * (b0 + b1) };
            }
        });

    for round in 1..n {
        let tau_i = r_leaf[round];
        let rem = &r_leaf[round + 1..];
        let half = en_arr.len() / 2;
        let need_q1 = tau_i.is_zero();
        let lo_bits = rem.len() / 2;
        let eq_lo = eq_table(&rem[..lo_bits]);
        let eq_hi = eq_table(&rem[lo_bits..]);
        let lo_mask = (1usize << lo_bits) - 1;

        let eval_c = |range: std::ops::Range<usize>| {
            let mut s0 = Gf128::ZERO;
            let mut s1 = Gf128::ZERO;
            let mut s2 = Gf128::ZERO;
            for p in range {
                let a0 = en_arr[2 * p];
                let a1 = en_arr[2 * p + 1];
                if a0.is_zero() && a1.is_zero() {
                    continue;
                }
                let w = eq_lo[p & lo_mask] * eq_hi[p >> lo_bits];
                let b0 = h1_arr[2 * p];
                let b1 = h1_arr[2 * p + 1];
                let da = a0 + a1;
                let db = b0 + b1;
                s0 += w * (a0 * b0);
                s2 += w * (da * db);
                if need_q1 {
                    s1 += w * (a0 * db + da * b0);
                }
            }
            (s0, s1, s2)
        };

        let (q0, q1, q2) = if half >= 4096 {
            (0..half)
                .into_par_iter()
                .chunks(1024)
                .map(|c| eval_c(c[0]..c[c.len() - 1] + 1))
                .reduce(
                    || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                    |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                )
        } else {
            eval_c(0..half)
        };

        let rp = gruen_deg3_round(tau_i, claim, eq_prefix, q0, q2, q1);
        transcript.absorb_gf128_slice(b"sc-round", &rp.coeffs);
        let rc = transcript.challenge_gf128();
        claim = rp.eval_at(claim, rc);
        eq_prefix *= Gf128::ONE + tau_i + rc;
        rounds.push(rp);
        r_prime.push(rc);

        fold_lsb_in_place(&mut en_arr, rc);
        fold_lsb_in_place(&mut h1_arr, rc);
    }

    let en_eval = en_arr[0];
    let h_eval = h1_arr[0] + Gf128::ONE;
    transcript.absorb_gf128_slice(b"bus-leaf-evals", &[en_eval, h_eval]);

    (
        BusLeafProof {
            sumcheck: SumcheckProof { rounds },
            en_eval,
            h_eval,
        },
        r_prime,
    )
}

/// Statement-only verifier for `BusLeafProof`. Returns `r_prime` at which caller must
/// verify `en(r_prime) == proof.en_eval` and `h(r_prime) == proof.h_eval`.
pub fn verify_bus_leaf(
    r_leaf: &[Gf128],
    v_leaf: Gf128,
    proof: &BusLeafProof,
    transcript: &mut Transcript,
) -> Result<Vec<Gf128>, BusError> {
    let n = r_leaf.len();
    let (r_prime, final_val) =
        verify_sumcheck(&proof.sumcheck, v_leaf + Gf128::ONE, n, 3, transcript)
            .ok_or(BusError::Verify("bus leaf sumcheck failed"))?;
    let expected = eq_eval(r_leaf, &r_prime) * proof.en_eval * (proof.h_eval + Gf128::ONE);
    if final_val != expected {
        return Err(BusError::Verify("bus leaf final check failed"));
    }
    transcript.absorb_gf128_slice(b"bus-leaf-evals", &[proof.en_eval, proof.h_eval]);
    Ok(r_prime)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::mle_eval;

    #[test]
    fn gkr_grand_product_char2_soundness_and_leaf() {
        let a = Gf128(0x1122_3344_5566_7788);
        let b = Gf128(0x99aa_bbcc_ddee_ff01);
        let c = Gf128(0xdead_beef_cafe_babe);

        // Sender: [a, 1, a, b, 1, 1, c, 1] (en = [1, 0, 1, 1, 0, 0, 1, 0])
        // Receiver: [1, c, b, a, 1, a, 1, 1] (Notice duplicate `a` MUST equal `a*a*b*c`, NOT `b*c`!)
        let en_s = [1u8, 0, 1, 1, 0, 0, 1, 0];
        let h_s = [a, c, a, b, b, a, c, a];
        let l_s: Vec<Gf128> = (0..8)
            .map(|j| {
                if en_s[j] != 0 {
                    h_s[j]
                } else {
                    Gf128::ONE
                }
            })
            .collect();

        let en_r = [0u8, 1, 1, 1, 0, 1, 0, 0];
        let h_r = [b, c, b, a, c, a, b, a];
        let l_r: Vec<Gf128> = (0..8)
            .map(|j| {
                if en_r[j] != 0 {
                    h_r[j]
                } else {
                    Gf128::ONE
                }
            })
            .collect();

        let mut pt1 = Transcript::new(b"bus-s");
        let (gp_s, rs, vs) = prove_grand_product(l_s.clone(), &mut pt1);
        let (lp_s, rs_p) = prove_bus_leaf(&en_s, &h_s, &rs, vs, &mut pt1);

        let mut pt2 = Transcript::new(b"bus-r");
        let (gp_r, rr, vr) = prove_grand_product(l_r.clone(), &mut pt2);
        let (lp_r, rr_p) = prove_bus_leaf(&en_r, &h_r, &rr, vr, &mut pt2);

        // Multisets match -> roots equal AND non-trivial (a*a != 1)!
        assert_eq!(gp_s.root_prod, gp_r.root_prod);
        assert_ne!(gp_s.root_prod, b * c);

        let mut vt1 = Transcript::new(b"bus-s");
        let (vrs, vvs) = verify_grand_product(3, &gp_s, &mut vt1).unwrap();
        let vrs_p = verify_bus_leaf(&vrs, vvs, &lp_s, &mut vt1).unwrap();
        assert_eq!(vrs_p, rs_p);
        let en_s_gf: Vec<Gf128> = en_s.iter().map(|&e| Gf128(e as u128)).collect();
        assert_eq!(lp_s.en_eval, mle_eval(&en_s_gf, &vrs_p));
        assert_eq!(lp_s.h_eval, mle_eval(&h_s, &vrs_p));

        let mut vt2 = Transcript::new(b"bus-r");
        let (vrr, vvr) = verify_grand_product(3, &gp_r, &mut vt2).unwrap();
        let vrr_p = verify_bus_leaf(&vrr, vvr, &lp_r, &mut vt2).unwrap();
        assert_eq!(vrr_p, rr_p);
        let en_r_gf: Vec<Gf128> = en_r.iter().map(|&e| Gf128(e as u128)).collect();
        assert_eq!(lp_r.en_eval, mle_eval(&en_r_gf, &vrr_p));
        assert_eq!(lp_r.h_eval, mle_eval(&h_r, &vrr_p));

        // Adversarial: cancelling duplicate `a` on receiver (`en_r_bad = [0,1,1,0,0,0,0,0]`) -> MUST differ!
        let l_bad: Vec<Gf128> = vec![Gf128::ONE, c, b, Gf128::ONE, Gf128::ONE, Gf128::ONE, Gf128::ONE, Gf128::ONE];
        let mut pt_bad = Transcript::new(b"bus-bad");
        let (gp_bad, _, _) = prove_grand_product(l_bad, &mut pt_bad);
        assert_ne!(gp_bad.root_prod, gp_s.root_prod);

        // Tampering leaf proof fails verify_bus_leaf
        let mut bad_lp = lp_s.clone();
        bad_lp.h_eval += Gf128::ONE;
        let mut vt_bad = Transcript::new(b"bus-s");
        let (vrs2, vvs2) = verify_grand_product(3, &gp_s, &mut vt_bad).unwrap();
        assert!(verify_bus_leaf(&vrs2, vvs2, &bad_lp, &mut vt_bad).is_err());
    }
}
