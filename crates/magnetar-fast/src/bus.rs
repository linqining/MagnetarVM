//! Characteristic-2 GKR Binary-Tree Grand-Product Bus over `GF(2^128)`.
//!
//! Unlike LogUp (`sum 1/(alpha + h_i)`), which suffers from even-multiplicity
//! cancellation in characteristic 2 (`1/x + 1/x = 0`), a binary-tree GKR
//! grand product verifies exact multiset equality over `GF(2^128)` with zero
//! auxiliary committed bit columns and Schwartz–Zippel soundness `O(N / 2^128)`.

use crate::field::{eq_eval, eq_table, fold_lsb_in_place, Gf128};
use crate::sumcheck::{gruen_deg3_round, verify_sumcheck, SumcheckProof};
use crate::transcript::Transcript;
use crate::zk_sumcheck::{ZkLinear, ZkProverCtx, ZkRoundMasker, ZkVal, ZkVerifierCtx};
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
pub const TAG_MUL32_8: u64 = 8;
pub const TAG_NTT_BFLY8: u64 = 9;
pub const TAG_GF128_MUL16: u64 = 10;
pub const TAG_BLAKE3: u64 = 11;
pub const TAG_UINT256: u64 = 12;
pub const TAG_M31_MUL8: u64 = 13;
pub const TAG_GFB254_MUL: u64 = 14;
/// Pluggable custom Structured CCS coprocessor DMA tags (`16..=31`, fits in 5-bit ROM encoding).
pub const TAG_CUSTOM_CCS_BASE: u64 = 16;
pub const MAX_CUSTOM_CCS_SLOTS: usize = 16;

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
    let (proof, r_leaf, v_leaf, _) = prove_grand_product_inner(leaves, None, transcript);
    (proof, r_leaf, v_leaf)
}

/// Inner GKR Grand-Product prover with optional shared ZK prover context.
/// In ZK mode returns `Some((v_leaf_zv, root_prod_zv))`.
pub(crate) fn prove_grand_product_inner(
    leaves: Vec<Gf128>,
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (GrandProductProof, Vec<Gf128>, Gf128, Option<(ZkVal, ZkVal)>) {
    let len = leaves.len();
    assert!(len.is_power_of_two() && len >= 2, "leaves must be 2^n >= 2");
    let n = len.trailing_zeros() as usize;

    // Build all GKR tree layers `[layer_0 (len 1), layer_1 (len 2), ..., layer_n (leaves)]`.
    let mut tree: Vec<Vec<Gf128>> = Vec::with_capacity(n + 1);
    if let Some(mut upper) = crate::gpu::gkr_build_upper_tree_cuda(&leaves) {
        upper.push(leaves);
        tree = upper;
    } else {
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
                (0..half).map(|i| child[2 * i] * child[2 * i + 1]).collect()
            };
            tree[k] = parent;
        }
    }

    let root_prod = tree[0][0];
    let l1_0 = tree[1][0];
    let l1_1 = tree[1][1];

    let (sent_root, root_zv, sent_l1_0, sent_l1_1, alpha0, mut v_k_lin) =
        if let Some(z) = zk.as_deref_mut() {
            let (s_root, r_zv) = z.blind_wire(root_prod, b"gkr-root", transcript);
            z.prove_nonzero(&r_zv, transcript);
            let (s_l1, l1_zvs) = z.blind_wires(&[l1_0, l1_1], b"gkr-l1", transcript);
            let prod_l1 = z.prove_product(&l1_zvs[0], &l1_zvs[1], transcript);
            z.assert_eq(&r_zv.lin, &prod_l1.lin);
            let a0 = transcript.challenge_gf128();
            let mut lin0 = l1_zvs[0].lin.scale(Gf128::ONE + a0);
            lin0.add_scaled_in_place(&l1_zvs[1].lin, a0);
            (s_root, Some(r_zv), s_l1[0], s_l1[1], a0, Some(lin0))
        } else {
            transcript.absorb_gf128(b"gkr-root", root_prod);
            transcript.absorb_gf128_slice(b"gkr-l1", &[l1_0, l1_1]);
            let a0 = transcript.challenge_gf128();
            (root_prod, None, l1_0, l1_1, a0, None)
        };

    let mut r_k = vec![alpha0];
    let mut v_k = l1_0 + alpha0 * (l1_0 + l1_1);

    let mut layers = Vec::with_capacity(n.saturating_sub(1));

    for k in 1..n {
        // Drop previous layer immediately and take ownership of `tree[k + 1]` so we never
        // retain the full `2 * N` GKR tree alongside `left` and `right` at the leaf layer!
        tree[k] = Vec::new();
        let child = std::mem::take(&mut tree[k + 1]);
        let num_pairs = 1usize << k;
        let (mut left, mut right) = if num_pairs >= 8192 {
            let mut l: Vec<Gf128> = Vec::with_capacity(num_pairs);
            let mut r: Vec<Gf128> = Vec::with_capacity(num_pairs);
            unsafe {
                l.set_len(num_pairs);
                r.set_len(num_pairs);
            }
            l.par_chunks_mut(4096)
                .zip(r.par_chunks_mut(4096))
                .zip(child.par_chunks(8192))
                .for_each(|((lc, rc), cc)| {
                    for i in 0..lc.len() {
                        lc[i] = cc[2 * i];
                        rc[i] = cc[2 * i + 1];
                    }
                });
            (l, r)
        } else {
            let mut l = Vec::with_capacity(num_pairs);
            let mut r = Vec::with_capacity(num_pairs);
            for i in 0..num_pairs {
                l.push(child[2 * i]);
                r.push(child[2 * i + 1]);
            }
            (l, r)
        };
        drop(child);

        let mut claim = v_k;
        let mut eq_prefix = Gf128::ONE;
        let mut rounds = Vec::with_capacity(k);
        let mut r_prime = Vec::with_capacity(k);
        let mut masker = zk
            .as_deref_mut()
            .map(|z| z.begin_sumcheck(k, 3, claim, v_k_lin.as_ref().unwrap(), transcript));

        let mut start_round = 0usize;
        if num_pairs >= (1usize << 15) {
            let init_state = (
                transcript.clone(),
                masker.clone(),
                claim,
                eq_prefix,
                Vec::with_capacity(k),
                Vec::with_capacity(k),
            );
            if let Some(((t_after, m_after, c_after, eq_after, r_vec, c_vec), l_rem, r_rem, done)) =
                crate::gpu::prove_eq_prod2_gruen_with_cb_cuda(
                    &left,
                    &right,
                    &r_k,
                    init_state,
                    |(t_loc, m_loc, c_loc, eq_loc, rv, cv), round_idx, q0, q1, q2| {
                        let tau_i = r_k[round_idx];
                        let rp = gruen_deg3_round(tau_i, *c_loc, *eq_loc, q0, q2, q1);
                        let (sent_rp, rc) = ZkRoundMasker::opt_mask_round(
                            m_loc.as_mut(),
                            round_idx,
                            rp.clone(),
                            t_loc,
                        );
                        *c_loc = rp.eval_at(*c_loc, rc);
                        *eq_loc *= Gf128::ONE + tau_i + rc;
                        rv.push(sent_rp);
                        cv.push(rc);
                        rc
                    },
                )
            {
                *transcript = t_after;
                masker = m_after;
                claim = c_after;
                eq_prefix = eq_after;
                rounds = r_vec;
                r_prime = c_vec;
                left = l_rem;
                right = r_rem;
                start_round = done;
            }
        }

        // Build suffix `eq(r_k[1..], x)` via split tables for O(1) lookup without huge alloc
        for round in start_round..k {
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
                let nc = half.div_ceil(1024);
                (0..nc)
                    .into_par_iter()
                    .map(|ci| eval_range(ci * 1024..((ci + 1) * 1024).min(half)))
                    .reduce(
                        || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                        |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                    )
            } else {
                eval_range(0..half)
            };

            let rp = gruen_deg3_round(tau_i, claim, eq_prefix, q0, q2, q1);
            let (sent_rp, rc) =
                ZkRoundMasker::opt_mask_round(masker.as_mut(), round, rp.clone(), transcript);
            claim = rp.eval_at(claim, rc);
            eq_prefix *= Gf128::ONE + tau_i + rc;
            rounds.push(sent_rp);
            r_prime.push(rc);

            fold_lsb_in_place(&mut left, rc);
            fold_lsb_in_place(&mut right, rc);
        }

        let u0 = left[0];
        let u1 = right[0];
        let eq_rk_rp = eq_eval(&r_k, &r_prime);
        let final_zv = masker.map(|m_sk| {
            zk.as_deref_mut()
                .unwrap()
                .finish_sumcheck(m_sk, &r_prime, eq_rk_rp * u0 * u1)
        });

        let (sent_u0, sent_u1, alpha_k) = if let Some(z) = zk.as_deref_mut() {
            let (s_u, u_zvs) = z.blind_wires(&[u0, u1], b"gkr-u", transcript);
            let prod_u = z.prove_product(&u_zvs[0], &u_zvs[1], transcript);
            z.assert_eq(&final_zv.unwrap().lin, &prod_u.lin.scale(eq_rk_rp));
            let ak = transcript.challenge_gf128();
            let mut next_lin = u_zvs[0].lin.scale(Gf128::ONE + ak);
            next_lin.add_scaled_in_place(&u_zvs[1].lin, ak);
            v_k_lin = Some(next_lin);
            (s_u[0], s_u[1], ak)
        } else {
            transcript.absorb_gf128_slice(b"gkr-u", &[u0, u1]);
            (u0, u1, transcript.challenge_gf128())
        };

        let mut next_r = Vec::with_capacity(k + 1);
        next_r.push(alpha_k);
        next_r.extend_from_slice(&r_prime);
        r_k = next_r;
        v_k = u0 + alpha_k * (u0 + u1);

        layers.push(GkrLayerProof {
            sumcheck: SumcheckProof { rounds },
            u0: sent_u0,
            u1: sent_u1,
        });
    }

    let proof = GrandProductProof {
        log_len: n,
        root_prod: sent_root,
        l1_0: sent_l1_0,
        l1_1: sent_l1_1,
        layers,
    };
    let zk_out = root_zv.map(|rz| {
        (
            ZkVal {
                val: v_k,
                lin: v_k_lin.unwrap(),
            },
            rz,
        )
    });
    (proof, r_k, v_k, zk_out)
}

/// Statement-only verifier for `GrandProductProof`. Returns `(r_leaf, v_leaf)` claim.
pub fn verify_grand_product(
    expected_log_len: usize,
    proof: &GrandProductProof,
    transcript: &mut Transcript,
) -> Result<(Vec<Gf128>, Gf128), BusError> {
    let (r_leaf, v_leaf, _) =
        verify_grand_product_inner(expected_log_len, proof, None, transcript)?;
    Ok((r_leaf, v_leaf))
}

/// Inner GKR Grand-Product verifier with optional shared ZK verifier context.
/// In ZK mode returns `Some((v_leaf_lin, root_prod_lin))`.
pub(crate) fn verify_grand_product_inner(
    expected_log_len: usize,
    proof: &GrandProductProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    transcript: &mut Transcript,
) -> Result<(Vec<Gf128>, Gf128, Option<(ZkLinear, ZkLinear)>), BusError> {
    let n = proof.log_len;
    if n == 0 || n != expected_log_len || proof.layers.len() != n - 1 {
        return Err(BusError::Verify("grand product log_len/layers mismatch"));
    }

    if let Some(z) = zk.as_deref_mut() {
        let root_lin = z
            .unblind_wire(proof.root_prod, b"gkr-root", transcript)
            .map_err(BusError::Verify)?;
        z.verify_nonzero(&root_lin, transcript)
            .map_err(BusError::Verify)?;
        let l1_lins = z
            .unblind_wires(&[proof.l1_0, proof.l1_1], b"gkr-l1", transcript)
            .map_err(BusError::Verify)?;
        let prod_l1 = z
            .verify_product(&l1_lins[0], &l1_lins[1], transcript)
            .map_err(BusError::Verify)?;
        z.assert_eq(&root_lin, &prod_l1);

        let alpha0 = transcript.challenge_gf128();
        let mut r_k = vec![alpha0];
        let mut v_k_lin = l1_lins[0].scale(Gf128::ONE + alpha0);
        v_k_lin.add_scaled_in_place(&l1_lins[1], alpha0);

        for (idx, lp) in proof.layers.iter().enumerate() {
            let k = idx + 1;
            let (r_prime, final_lin) = z
                .verify_sumcheck(&lp.sumcheck, &v_k_lin, k, 3, transcript)
                .map_err(BusError::Verify)?;
            let u_lins = z
                .unblind_wires(&[lp.u0, lp.u1], b"gkr-u", transcript)
                .map_err(BusError::Verify)?;
            let prod_u = z
                .verify_product(&u_lins[0], &u_lins[1], transcript)
                .map_err(BusError::Verify)?;
            z.assert_eq(&final_lin, &prod_u.scale(eq_eval(&r_k, &r_prime)));

            let alpha_k = transcript.challenge_gf128();
            let mut next_r = Vec::with_capacity(k + 1);
            next_r.push(alpha_k);
            next_r.extend_from_slice(&r_prime);
            r_k = next_r;
            let mut next_lin = u_lins[0].scale(Gf128::ONE + alpha_k);
            next_lin.add_scaled_in_place(&u_lins[1], alpha_k);
            v_k_lin = next_lin;
        }

        return Ok((r_k, Gf128::ZERO, Some((v_k_lin, root_lin))));
    }

    if proof.root_prod.is_zero() {
        return Err(BusError::Verify("grand product root must be non-zero"));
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

    Ok((r_k, v_k, None))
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
    let (proof, r_prime, _) =
        prove_bus_leaf_inner(en_bits, h_vals, r_leaf, v_leaf, None, None, transcript);
    (proof, r_prime)
}

/// Inner BusLeaf prover with optional shared ZK prover context.
/// In ZK mode returns `Some((en_zv, h_zv))`.
pub(crate) fn prove_bus_leaf_inner(
    en_bits: &[u8],
    h_vals: &[Gf128],
    r_leaf: &[Gf128],
    v_leaf: Gf128,
    v_leaf_lin: Option<&ZkLinear>,
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (BusLeafProof, Vec<Gf128>, Option<(ZkVal, ZkVal)>) {
    let n = r_leaf.len();
    let t = 1usize << n;
    debug_assert_eq!(en_bits.len(), t);
    debug_assert_eq!(h_vals.len(), t);
    debug_assert_eq!(zk.is_some(), v_leaf_lin.is_some());

    let mut claim = v_leaf + Gf128::ONE;
    let mut eq_prefix = Gf128::ONE;
    let half0 = t / 2;

    let mut masker = zk.as_deref_mut().map(|z| {
        let init_lin = v_leaf_lin.unwrap().add(&ZkLinear::public(Gf128::ONE));
        z.begin_sumcheck(n, 3, claim, &init_lin, transcript)
    });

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

    let nc0 = half0.div_ceil(1024);
    let (q0_0, q1_0, q2_0) = (0..nc0)
        .into_par_iter()
        .map(|ci| {
            let start = ci * 1024;
            let end = (start + 1024).min(half0);
            let mut s0 = Gf128::ZERO;
            let mut s1 = Gf128::ZERO;
            let mut s2 = Gf128::ZERO;
            for i in start..end {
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
    let (sent_rp0, r0) = ZkRoundMasker::opt_mask_round(masker.as_mut(), 0, rp0.clone(), transcript);
    let r0_1 = Gf128::ONE + r0;
    claim = rp0.eval_at(claim, r0);
    eq_prefix *= Gf128::ONE + tau_0 + r0;
    rounds.push(sent_rp0);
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

    let mut start_leaf_round = 1usize;
    if half0 >= (1usize << 15) && n > 1 {
        let init_state = (
            transcript.clone(),
            masker.clone(),
            claim,
            eq_prefix,
            rounds.clone(),
            r_prime.clone(),
        );
        if let Some(((t_after, m_after, c_after, eq_after, r_vec, c_vec), e_rem, h_rem, done)) =
            crate::gpu::prove_eq_prod2_gruen_with_cb_cuda(
                &en_arr,
                &h1_arr,
                &r_leaf[1..],
                init_state,
                |(t_loc, m_loc, c_loc, eq_loc, rv, cv), rel_idx, q0, q1, q2| {
                    let round_idx = 1 + rel_idx;
                    let tau_i = r_leaf[round_idx];
                    let rp = gruen_deg3_round(tau_i, *c_loc, *eq_loc, q0, q2, q1);
                    let (sent_rp, rc) =
                        ZkRoundMasker::opt_mask_round(m_loc.as_mut(), round_idx, rp.clone(), t_loc);
                    *c_loc = rp.eval_at(*c_loc, rc);
                    *eq_loc *= Gf128::ONE + tau_i + rc;
                    rv.push(sent_rp);
                    cv.push(rc);
                    rc
                },
            )
        {
            *transcript = t_after;
            masker = m_after;
            claim = c_after;
            eq_prefix = eq_after;
            rounds = r_vec;
            r_prime = c_vec;
            en_arr = e_rem;
            h1_arr = h_rem;
            start_leaf_round = 1 + done;
        }
    }

    for round in start_leaf_round..n {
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

        let rp = gruen_deg3_round(tau_i, claim, eq_prefix, q0, q2, q1);
        let (sent_rp, rc) =
            ZkRoundMasker::opt_mask_round(masker.as_mut(), round, rp.clone(), transcript);
        claim = rp.eval_at(claim, rc);
        eq_prefix *= Gf128::ONE + tau_i + rc;
        rounds.push(sent_rp);
        r_prime.push(rc);

        fold_lsb_in_place(&mut en_arr, rc);
        fold_lsb_in_place(&mut h1_arr, rc);
    }

    let en_eval = en_arr[0];
    let h_eval = h1_arr[0] + Gf128::ONE;
    let eq_rl_rp = eq_eval(r_leaf, &r_prime);
    let final_zv = masker.map(|m_sk| {
        zk.as_deref_mut().unwrap().finish_sumcheck(
            m_sk,
            &r_prime,
            eq_rl_rp * en_eval * (h_eval + Gf128::ONE),
        )
    });

    let (sent_en, sent_h, zk_out) = if let Some(z) = zk.as_deref_mut() {
        let (sent_evals, eval_zvs) =
            z.blind_wires(&[en_eval, h_eval], b"bus-leaf-evals", transcript);
        let h_plus_1_zv = ZkVal {
            val: h_eval + Gf128::ONE,
            lin: eval_zvs[1].lin.add(&ZkLinear::public(Gf128::ONE)),
        };
        let prod = z.prove_product(&eval_zvs[0], &h_plus_1_zv, transcript);
        z.assert_eq(&final_zv.unwrap().lin, &prod.lin.scale(eq_rl_rp));
        (
            sent_evals[0],
            sent_evals[1],
            Some((eval_zvs[0].clone(), eval_zvs[1].clone())),
        )
    } else {
        transcript.absorb_gf128_slice(b"bus-leaf-evals", &[en_eval, h_eval]);
        (en_eval, h_eval, None)
    };

    (
        BusLeafProof {
            sumcheck: SumcheckProof { rounds },
            en_eval: sent_en,
            h_eval: sent_h,
        },
        r_prime,
        zk_out,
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
    let (r_prime, _) = verify_bus_leaf_inner(r_leaf, v_leaf, None, proof, None, transcript)?;
    Ok(r_prime)
}

/// Inner BusLeaf verifier with optional shared ZK verifier context.
/// In ZK mode returns `Some((en_lin, h_lin))`.
pub(crate) fn verify_bus_leaf_inner(
    r_leaf: &[Gf128],
    v_leaf: Gf128,
    v_leaf_lin: Option<&ZkLinear>,
    proof: &BusLeafProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    transcript: &mut Transcript,
) -> Result<(Vec<Gf128>, Option<(ZkLinear, ZkLinear)>), BusError> {
    if zk.is_some() != v_leaf_lin.is_some() {
        return Err(BusError::Verify("bus leaf zk context/lin mismatch"));
    }
    let n = r_leaf.len();
    if let Some(z) = zk.as_deref_mut() {
        let init_lin = v_leaf_lin.unwrap().add(&ZkLinear::public(Gf128::ONE));
        let (r_prime, final_lin) = z
            .verify_sumcheck(&proof.sumcheck, &init_lin, n, 3, transcript)
            .map_err(BusError::Verify)?;
        let eval_lins = z
            .unblind_wires(
                &[proof.en_eval, proof.h_eval],
                b"bus-leaf-evals",
                transcript,
            )
            .map_err(BusError::Verify)?;
        let h1_lin = eval_lins[1].add(&ZkLinear::public(Gf128::ONE));
        let prod_lin = z
            .verify_product(&eval_lins[0], &h1_lin, transcript)
            .map_err(BusError::Verify)?;
        z.assert_eq(&final_lin, &prod_lin.scale(eq_eval(r_leaf, &r_prime)));
        return Ok((r_prime, Some((eval_lins[0].clone(), eval_lins[1].clone()))));
    }

    let (r_prime, final_val) =
        verify_sumcheck(&proof.sumcheck, v_leaf + Gf128::ONE, n, 3, transcript)
            .ok_or(BusError::Verify("bus leaf sumcheck failed"))?;
    let expected = eq_eval(r_leaf, &r_prime) * proof.en_eval * (proof.h_eval + Gf128::ONE);
    if final_val != expected {
        return Err(BusError::Verify("bus leaf final check failed"));
    }
    transcript.absorb_gf128_slice(b"bus-leaf-evals", &[proof.en_eval, proof.h_eval]);
    Ok((r_prime, None))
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
            .map(|j| if en_s[j] != 0 { h_s[j] } else { Gf128::ONE })
            .collect();

        let en_r = [0u8, 1, 1, 1, 0, 1, 0, 0];
        let h_r = [b, c, b, a, c, a, b, a];
        let l_r: Vec<Gf128> = (0..8)
            .map(|j| if en_r[j] != 0 { h_r[j] } else { Gf128::ONE })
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
        let l_bad: Vec<Gf128> = vec![
            Gf128::ONE,
            c,
            b,
            Gf128::ONE,
            Gf128::ONE,
            Gf128::ONE,
            Gf128::ONE,
            Gf128::ONE,
        ];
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

    #[test]
    fn bus_zk_roundtrip_and_tamper() {
        use crate::rng::ZkRng;
        let mut rng = ZkRng::from_seed([0x77u8; 32]);
        let a = Gf128(0x1122_3344_5566_7788);
        let b = Gf128(0x99aa_bbcc_ddee_ff01);
        let c = Gf128(0xdead_beef_cafe_babe);
        let en_s = [1u8, 0, 1, 1, 0, 0, 1, 0];
        let h_s = [a, c, a, b, b, a, c, a];
        let l_s: Vec<Gf128> = (0..8)
            .map(|j| if en_s[j] != 0 { h_s[j] } else { Gf128::ONE })
            .collect();
        let en_r = [0u8, 1, 1, 1, 0, 1, 0, 0];
        let h_r = [b, c, b, a, c, a, b, a];
        let l_r: Vec<Gf128> = (0..8)
            .map(|j| if en_r[j] != 0 { h_r[j] } else { Gf128::ONE })
            .collect();

        let mut ctx = ZkProverCtx::new(512, 32, &mut rng);
        let cm_zk = ctx.commitment();
        let log_m = ctx.log_m();
        let num_rand = ctx.num_rand_slots;
        let num_prod = ctx.num_prods;

        let mut pt = Transcript::new(b"bus-zk");
        pt.absorb_hash(b"zk-aux-cm", &cm_zk);
        let (gp_s, rs, vs, zk_s) = prove_grand_product_inner(l_s, Some(&mut ctx), &mut pt);
        let (v_leaf_s_zv, root_s_zv) = zk_s.unwrap();
        let (lp_s, rp_s, leaf_s_zv) = prove_bus_leaf_inner(
            &en_s,
            &h_s,
            &rs,
            vs,
            Some(&v_leaf_s_zv.lin),
            Some(&mut ctx),
            &mut pt,
        );
        let (en_s_zv, h_s_zv) = leaf_s_zv.unwrap();

        let (gp_r, rr, vr, zk_r) = prove_grand_product_inner(l_r, Some(&mut ctx), &mut pt);
        let (v_leaf_r_zv, root_r_zv) = zk_r.unwrap();
        let (lp_r, rp_r, leaf_r_zv) = prove_bus_leaf_inner(
            &en_r,
            &h_r,
            &rr,
            vr,
            Some(&v_leaf_r_zv.lin),
            Some(&mut ctx),
            &mut pt,
        );
        let (en_r_zv, h_r_zv) = leaf_r_zv.unwrap();

        // Bind root equality in ZK without revealing the root!
        ctx.assert_eq(&root_s_zv.lin, &root_r_zv.lin);

        let en_s_gf: Vec<Gf128> = en_s.iter().map(|&e| Gf128(e as u128)).collect();
        let en_r_gf: Vec<Gf128> = en_r.iter().map(|&e| Gf128(e as u128)).collect();
        let exp_ens = mle_eval(&en_s_gf, &rp_s);
        let exp_hs = mle_eval(&h_s, &rp_s);
        let exp_enr = mle_eval(&en_r_gf, &rp_r);
        let exp_hr = mle_eval(&h_r, &rp_r);
        ctx.assert_eq(&en_s_zv.lin, &ZkLinear::public(exp_ens));
        ctx.assert_eq(&h_s_zv.lin, &ZkLinear::public(exp_hs));
        ctx.assert_eq(&en_r_zv.lin, &ZkLinear::public(exp_enr));
        ctx.assert_eq(&h_r_zv.lin, &ZkLinear::public(exp_hr));

        let (sc_masked_inits, zk_products, aux_proof) = ctx.finish(&mut rng, &mut pt);

        let run_verify = |flip_l1: bool| -> Result<(), String> {
            let mut vt = Transcript::new(b"bus-zk");
            vt.absorb_hash(b"zk-aux-cm", &cm_zk);
            let mut vctx = ZkVerifierCtx::new(
                cm_zk,
                log_m,
                num_rand,
                num_prod,
                &sc_masked_inits,
                &zk_products,
            )
            .map_err(|e| e.to_string())?;
            let mut bad_gps = gp_s.clone();
            if flip_l1 {
                bad_gps.l1_0 += Gf128::ONE;
            }
            let (vrs, _, v_zks) = verify_grand_product_inner(3, &bad_gps, Some(&mut vctx), &mut vt)
                .map_err(|e| e.to_string())?;
            let (vleaf_s_lin, vroot_s_lin) = v_zks.unwrap();
            let (vrp_s, vl_s) = verify_bus_leaf_inner(
                &vrs,
                Gf128::ZERO,
                Some(&vleaf_s_lin),
                &lp_s,
                Some(&mut vctx),
                &mut vt,
            )
            .map_err(|e| e.to_string())?;
            let (ven_s_lin, vh_s_lin) = vl_s.unwrap();

            let (vrr, _, v_zkr) = verify_grand_product_inner(3, &gp_r, Some(&mut vctx), &mut vt)
                .map_err(|e| e.to_string())?;
            let (vleaf_r_lin, vroot_r_lin) = v_zkr.unwrap();
            let (vrp_r, vl_r) = verify_bus_leaf_inner(
                &vrr,
                Gf128::ZERO,
                Some(&vleaf_r_lin),
                &lp_r,
                Some(&mut vctx),
                &mut vt,
            )
            .map_err(|e| e.to_string())?;
            let (ven_r_lin, vh_r_lin) = vl_r.unwrap();

            vctx.assert_eq(&vroot_s_lin, &vroot_r_lin);
            vctx.assert_eq(&ven_s_lin, &ZkLinear::public(mle_eval(&en_s_gf, &vrp_s)));
            vctx.assert_eq(&vh_s_lin, &ZkLinear::public(mle_eval(&h_s, &vrp_s)));
            vctx.assert_eq(&ven_r_lin, &ZkLinear::public(mle_eval(&en_r_gf, &vrp_r)));
            vctx.assert_eq(&vh_r_lin, &ZkLinear::public(mle_eval(&h_r, &vrp_r)));

            vctx.finish(&aux_proof, &mut vt).map_err(|e| e.to_string())
        };

        run_verify(false).expect("ZK Bus must verify");
        assert!(run_verify(true).is_err(), "tampered L1 must fail");
    }
}
