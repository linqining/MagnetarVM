//! BinaryRouter for 64-bit Shifts (Paper §5.4 Eq. 5) and Sub-Word Stores (Paper §5.4 Eq. 6).
//!
//! Both protocols eliminate all 64-bit barrel shifters and byte-lane store multiplexers
//! from the CPU R1CS with ZERO additional committed witness polynomials:
//! - **Shift BinaryRouter**: authenticates `shift_out(r_bit, r_cyc)` via a 15-round
//!   routing-table sum-check over `(u, h_lo, h_hi) in {0,1}^6 x {0,1}^4 x {0,1}^5`,
//!   followed by an `n`-round degree-4 cycle sum-check reducing to ONE committed claim
//!   on `alu_a` (`Seg 0`) + TWO virtual bytecode claims (`Q_lo, Q_hi`) for Bytecode Shout!
//! - **Store BinaryRouter**: authenticates `Inc_ram(r_st_bit, r_st_cyc)` via a 12-round
//!   routing-table sum-check over `(u, sel, h_st, off) in {0,1}^6 x {0,1} x {0,1}^2 x {0,1}^3`
//!   (`StoreKind::None` maps to `Q_st = 0`, forcing `Inc_ram = 0` on non-stores),
//!   followed by an `n`-round degree-6 cycle sum-check reducing to committed claims on
//!   `Inc_ram`, `mem_old_copy` (`Seg 4`), `rs2_copy` (`Seg 5`), `low_addr[0..3]` (`Seg 6[56..59]`)
//!   + ONE virtual bytecode claim (`Q_st`) for Bytecode Shout!

use crate::field::{eq_eval, eq_table, fold_lsb_in_place, ByteBitLut, Gf128};
use crate::rv64i::{PreprocessedRom, ShiftOp, StoreKind};
use crate::sumcheck::{prove_product2, verify_sumcheck, RoundPoly, SumcheckProof};
use crate::transcript::Transcript;
use crate::zk_sumcheck::{
    prove_product2_rounds_opt, ZkLinear, ZkProverCtx, ZkRoundMasker, ZkVal, ZkVerifierCtx,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RouterError {
    #[error("BinaryRouter verification failed: {0}")]
    Verify(&'static str),
}

// ============================================================================
// 1. Shift BinaryRouter (Paper Eq. 5)
// ============================================================================

/// Virtual `Q_lo` table value for one ROM entry (`0` when `ShiftOp::None`!).
#[inline(always)]
pub fn rom_q_lo_val(op: ShiftOp, shamt: u8, eq_hlo: &[Gf128]) -> Gf128 {
    match op.to_routing_pair(shamt) {
        Some((lo, _)) => eq_hlo[lo as usize],
        None => Gf128::ZERO,
    }
}

/// Virtual `Q_hi` table value for one ROM entry (`0` when `ShiftOp::None`!).
#[inline(always)]
pub fn rom_q_hi_val(op: ShiftOp, shamt: u8, eq_hhi: &[Gf128]) -> Gf128 {
    match op.to_routing_pair(shamt) {
        Some((_, hi)) => eq_hhi[hi as usize],
        None => Gf128::ZERO,
    }
}

/// Proof for Shift BinaryRouter authenticating `shift_out(r_bit, r_cyc)`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShiftRouterProof {
    /// 15-round degree-2 sumcheck over `(u[0..6], h_lo[0..4], h_hi[0..5])`.
    pub stage1_proof: SumcheckProof,
    /// `A_fold(r_u, r_hlo, r_hhi)` (target for Stage 2).
    pub stage1_a_eval: Gf128,
    /// `n`-round degree-4 cycle sumcheck over `j in {0,1}^n`.
    pub stage2_proof: SumcheckProof,
    /// `[alu_a(r_u, r_shift_cyc), Q_lo(r_hlo, r_shift_cyc), Q_hi(r_hhi, r_shift_cyc)]`.
    pub stage2_evals: [Gf128; 3],
}

/// Output claims emitted by Shift BinaryRouter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShiftRouterClaims {
    pub r_u: Vec<Gf128>,
    pub r_hlo: Vec<Gf128>,
    pub r_hhi: Vec<Gf128>,
    pub r_shift_cyc: Vec<Gf128>,
    /// Committed claim on `Seg_0(r_u, r_shift_cyc)` (`alu_a`) -> MosaicPCS.
    pub alu_a_claim: Gf128,
    /// Virtual bytecode claim `Q_lo(r_hlo, r_shift_cyc)` -> Bytecode Shout.
    pub q_lo_claim: Gf128,
    /// Virtual bytecode claim `Q_hi(r_hhi, r_shift_cyc)` -> Bytecode Shout.
    pub q_hi_claim: Gf128,
}

/// Prover-side ZK claims emitted by Shift BinaryRouter.
#[derive(Clone, Debug)]
pub struct ShiftRouterZkClaims {
    pub r_u: Vec<Gf128>,
    pub r_hlo: Vec<Gf128>,
    pub r_hhi: Vec<Gf128>,
    pub r_shift_cyc: Vec<Gf128>,
    pub alu_a_zv: ZkVal,
    pub q_lo_zv: ZkVal,
    pub q_hi_zv: ZkVal,
}

/// Verifier-side ZK claims emitted by Shift BinaryRouter.
#[derive(Clone, Debug)]
pub struct ShiftRouterVerifyZkClaims {
    pub r_u: Vec<Gf128>,
    pub r_hlo: Vec<Gf128>,
    pub r_hhi: Vec<Gf128>,
    pub r_shift_cyc: Vec<Gf128>,
    pub alu_a_lin: ZkLinear,
    pub q_lo_lin: ZkLinear,
    pub q_hi_lin: ZkLinear,
}

/// Build the public 32,768-entry routing table `M_rb[u | (h_lo << 6) | (h_hi << 10)]`
/// for fixed `r_bit` (length 6) in ~0.1 ms.
fn build_shift_table(r_bit: &[Gf128]) -> Vec<Gf128> {
    let eq_o = eq_table(r_bit);
    let mut tbl = vec![Gf128::ZERO; 64 * 16 * 32];
    for h_hi in 0..32u8 {
        for h_lo in 0..16u8 {
            if let Some((op, shamt)) = ShiftOp::from_routing_pair(h_lo, h_hi) {
                let mode_base = ((h_hi as usize) << 10) | ((h_lo as usize) << 6);
                for o in 0..64usize {
                    if let Some(u) = op.source_bit(shamt, o) {
                        tbl[mode_base | u] += eq_o[o];
                    }
                }
            }
        }
    }
    tbl
}

/// Verifier's `O(288 * 64)` direct evaluation of `M_rb(r_u, r_hlo, r_hhi)` (~25 us!).
pub fn eval_shift_table_at(
    r_bit: &[Gf128],
    r_u: &[Gf128],
    r_hlo: &[Gf128],
    r_hhi: &[Gf128],
) -> Gf128 {
    let eq_o = eq_table(r_bit);
    let eq_u = eq_table(r_u);
    let eq_hlo = eq_table(r_hlo);
    let eq_hhi = eq_table(r_hhi);
    let mut total = Gf128::ZERO;
    for h_hi in 0..32u8 {
        let w_hi = eq_hhi[h_hi as usize];
        for h_lo in 0..16u8 {
            if let Some((op, shamt)) = ShiftOp::from_routing_pair(h_lo, h_hi) {
                let mut mode_sum = Gf128::ZERO;
                for o in 0..64usize {
                    if let Some(u) = op.source_bit(shamt, o) {
                        mode_sum += eq_o[o] * eq_u[u];
                    }
                }
                total += (w_hi * eq_hlo[h_lo as usize]) * mode_sum;
            }
        }
    }
    total
}

/// Prove Shift BinaryRouter for Virtual Spartan's `shift_out(r_bit, r_cyc)` claim!
pub fn prove_shift_router(
    rom: &PreprocessedRom,
    mpc: &[u32],
    alu_a: &[u64],
    r_bit: &[Gf128],
    r_cyc: &[Gf128],
    transcript: &mut Transcript,
) -> (ShiftRouterProof, ShiftRouterClaims) {
    let (proof, claims, _) = prove_shift_router_inner(
        rom,
        mpc,
        alu_a,
        r_bit,
        r_cyc,
        Gf128::ZERO,
        None,
        None,
        transcript,
    );
    (proof, claims)
}

/// Inner Shift BinaryRouter prover with optional shared ZK prover context.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_shift_router_inner(
    rom: &PreprocessedRom,
    mpc: &[u32],
    alu_a: &[u64],
    r_bit: &[Gf128],
    r_cyc: &[Gf128],
    shift_out_claim: Gf128,
    shift_out_lin: Option<&ZkLinear>,
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (ShiftRouterProof, ShiftRouterClaims, Option<ShiftRouterZkClaims>) {
    let t = mpc.len();
    let n = r_cyc.len();
    debug_assert_eq!(alu_a.len(), t);
    debug_assert_eq!(r_bit.len(), 6);
    debug_assert_eq!(zk.is_some(), shift_out_lin.is_some());

    // Precompute per-ROM-entry routing pair `Option<(h_lo, h_hi)>` (`None` => `Q_lo = Q_hi = 0`!).
    let rom_modes: Vec<Option<(u8, u8)>> = rom
        .entries
        .iter()
        .map(|e| e.shift_op.to_routing_pair(e.shift_amt))
        .collect();

    // Map distinct active shift modes present in `rom` to dense indices `0..num_active`
    // so Stage 1 accumulation only allocates `num_active * 16 * 16` nibble buckets!
    let mut mode_to_dense = [u16::MAX; 512];
    let mut dense_to_mode: Vec<usize> = Vec::new();
    for &opt in &rom_modes {
        if let Some((h_lo, h_hi)) = opt {
            let m = ((h_hi as usize) << 4) | (h_lo as usize);
            if mode_to_dense[m] == u16::MAX {
                mode_to_dense[m] = dense_to_mode.len() as u16;
                dense_to_mode.push(m);
            }
        }
    }
    let rom_dense: Vec<u16> = rom_modes
        .iter()
        .map(|&opt| match opt {
            Some((h_lo, h_hi)) => mode_to_dense[((h_hi as usize) << 4) | (h_lo as usize)],
            None => u16::MAX,
        })
        .collect();
    let num_active = dense_to_mode.len();

    // Accumulate `A_fold[u | (mode << 6)] = sum_j eq(r_cyc, j) * alu_a(u, j) * [mode[j] == mode]`
    // using 16-nibble buckets per active mode (ZERO `Gf128` multiplies!).
    let mut eq_cyc = eq_table(r_cyc);
    let mut a_fold = vec![Gf128::ZERO; 64 * 16 * 32];
    if num_active > 0 {
        let buckets = (0..t)
            .into_par_iter()
            .fold(
                || vec![[Gf128::ZERO; 16]; num_active * 16],
                |mut acc, j| {
                    let dm = rom_dense[mpc[j] as usize];
                    if dm != u16::MAX {
                        let w = eq_cyc[j];
                        let word = alu_a[j];
                        let base = (dm as usize) * 16;
                        for nib_idx in 0..16 {
                            acc[base + nib_idx][((word >> (nib_idx * 4)) & 0xf) as usize] += w;
                        }
                    }
                    acc
                },
            )
            .reduce(
                || vec![[Gf128::ZERO; 16]; num_active * 16],
                |mut a, b| {
                    for i in 0..a.len() {
                        for k in 0..16 {
                            a[i][k] += b[i][k];
                        }
                    }
                    a
                },
            );
        for (dm, &mode) in dense_to_mode.iter().enumerate() {
            let mode_base = mode << 6;
            let b_base = dm * 16;
            for nib_idx in 0..16 {
                let b = &buckets[b_base + nib_idx];
                for bit in 0..4 {
                    let mask = 1usize << bit;
                    let mut sum = Gf128::ZERO;
                    for nib in 1..16 {
                        if (nib & mask) != 0 {
                            sum += b[nib];
                        }
                    }
                    a_fold[mode_base + nib_idx * 4 + bit] = sum;
                }
            }
        }
    }

    // --- Stage 1: 15-round degree-2 sumcheck on `(M_rb, A_fold)` ---
    let mut m_tbl = build_shift_table(r_bit);
    let (stage1_proof, stage1_r, stage1_a_eval, sent_s1_a, s1_a_zv) = if let Some(z) =
        zk.as_deref_mut()
    {
        let (s1_rounds, s1_r, s1_final_zv) = prove_product2_rounds_opt(
            &mut m_tbl,
            &mut a_fold,
            15,
            Some(shift_out_claim),
            shift_out_lin,
            Some(z),
            transcript,
        );
        let a_eval = a_fold[0];
        let (sent_a, a_zv) = z.blind_wire(a_eval, b"shift-s1-a", transcript);
        z.assert_eq(&s1_final_zv.unwrap().lin, &a_zv.lin.scale(m_tbl[0]));
        (SumcheckProof { rounds: s1_rounds }, s1_r, a_eval, sent_a, Some(a_zv))
    } else {
        let (p, s1_r, _m_eval, a_eval) = prove_product2(m_tbl, a_fold, 15, transcript);
        transcript.absorb_gf128(b"shift-s1-a", a_eval);
        (p, s1_r, a_eval, a_eval, None)
    };

    let r_u = stage1_r[0..6].to_vec();
    let r_hlo = stage1_r[6..10].to_vec();
    let r_hhi = stage1_r[10..15].to_vec();

    // --- Stage 2: `n`-round degree-4 cycle sumcheck ---
    // `stage1_a_eval = sum_j eq(r_cyc, j) * alu_a(r_u, j) * Q_lo(r_hlo, j) * Q_hi(r_hhi, j)`
    let eq_u = eq_table(&r_u);
    let u_lut = ByteBitLut::from_weights(&eq_u);
    let eq_hlo = eq_table(&r_hlo);
    let eq_hhi = eq_table(&r_hhi);
    let rom_qlo: Vec<Gf128> = rom
        .entries
        .iter()
        .map(|e| rom_q_lo_val(e.shift_op, e.shift_amt, &eq_hlo))
        .collect();
    let rom_qhi: Vec<Gf128> = rom
        .entries
        .iter()
        .map(|e| rom_q_hi_val(e.shift_op, e.shift_amt, &eq_hhi))
        .collect();

    let extra_pts4 = [Gf128(2), Gf128(3)]; // X, X + 1
    let half0 = t / 2;
    let mut s2_rounds = Vec::with_capacity(n);
    let mut r_shift_cyc = Vec::with_capacity(n);
    let mut s2_claim = stage1_a_eval;

    let mut s2_masker = zk.as_deref_mut().map(|z| {
        z.begin_sumcheck(n, 4, s2_claim, &s1_a_zv.as_ref().unwrap().lin, transcript)
    });

    // Round 0 fused on the fly (with zero-skip on non-shift pairs + mul_x evaluation!)
    let nc0 = half0.div_ceil(1024);
    let (p0_0, px_0, px1_0, pinf_0) = (0..nc0)
        .into_par_iter()
        .map(|ci| {
            let start = ci * 1024;
            let end = (start + 1024).min(half0);
            let mut s0 = Gf128::ZERO;
            let mut sx = Gf128::ZERO;
            let mut sx1 = Gf128::ZERO;
            let mut sinf = Gf128::ZERO;
            for i in start..end {
                let m0 = mpc[2 * i] as usize;
                let m1 = mpc[2 * i + 1] as usize;
                let l0 = rom_qlo[m0];
                let l1 = rom_qlo[m1];
                if l0.is_zero() && l1.is_zero() {
                    continue;
                }
                let h0 = rom_qhi[m0];
                let h1 = rom_qhi[m1];
                let dl = l0 + l1;
                let dh = h0 + h1;
                let e0 = eq_cyc[2 * i];
                let de = e0 + eq_cyc[2 * i + 1];
                let a0 = u_lut.eval_u64(alu_a[2 * i]);
                let da = a0 + u_lut.eval_u64(alu_a[2 * i + 1]);

                s0 += (e0 * a0) * (l0 * h0);
                sinf += (de * da) * (dl * dh);
                let ex = e0 + de.mul_x();
                let ax = a0 + da.mul_x();
                let lx = l0 + dl.mul_x();
                let hx = h0 + dh.mul_x();
                sx += (ex * ax) * (lx * hx);
                sx1 += ((ex + de) * (ax + da)) * ((lx + dl) * (hx + dh));
            }
            (s0, sx, sx1, sinf)
        })
        .reduce(
            || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
            |(a0, a1, a2, a3), (b0, b1, b2, b3)| (a0 + b0, a1 + b1, a2 + b2, a3 + b3),
        );
    let rp0 = RoundPoly::from_claim_evals_and_inf(s2_claim, p0_0, &extra_pts4, &[px_0, px1_0], pinf_0);
    let (sent_rp0, r0) =
        ZkRoundMasker::opt_mask_round(s2_masker.as_mut(), 0, rp0.clone(), transcript);
    s2_claim = rp0.eval_at(s2_claim, r0);
    s2_rounds.push(sent_rp0);
    r_shift_cyc.push(r0);

    fold_lsb_in_place(&mut eq_cyc, r0);
    let mut a_arr = vec![Gf128::ZERO; half0];
    let mut l_arr = vec![Gf128::ZERO; half0];
    let mut h_arr = vec![Gf128::ZERO; half0];
    (
        a_arr.par_chunks_mut(1024),
        l_arr.par_chunks_mut(1024),
        h_arr.par_chunks_mut(1024),
    )
        .into_par_iter()
        .enumerate()
        .for_each(|(blk, (ca, cl, ch))| {
            let base = blk * 1024;
            for k in 0..ca.len() {
                let i = base + k;
                let a0 = u_lut.eval_u64(alu_a[2 * i]);
                let a1 = u_lut.eval_u64(alu_a[2 * i + 1]);
                ca[k] = a0 + r0 * (a0 + a1);
                let m0 = mpc[2 * i] as usize;
                let m1 = mpc[2 * i + 1] as usize;
                let l0 = rom_qlo[m0];
                let l1 = rom_qlo[m1];
                if !l0.is_zero() || !l1.is_zero() {
                    cl[k] = l0 + r0 * (l0 + l1);
                }
                let h0 = rom_qhi[m0];
                let h1 = rom_qhi[m1];
                if !h0.is_zero() || !h1.is_zero() {
                    ch[k] = h0 + r0 * (h0 + h1);
                }
            }
        });

    for round_idx in 1..n {
        let half = eq_cyc.len() / 2;
        let eval_c = |range: std::ops::Range<usize>| {
            let mut s0 = Gf128::ZERO;
            let mut sx = Gf128::ZERO;
            let mut sx1 = Gf128::ZERO;
            let mut sinf = Gf128::ZERO;
            for i in range {
                let l0 = l_arr[2 * i];
                let l1 = l_arr[2 * i + 1];
                if l0.is_zero() && l1.is_zero() {
                    continue;
                }
                let dl = l0 + l1;
                let h0 = h_arr[2 * i];
                let dh = h0 + h_arr[2 * i + 1];
                let e0 = eq_cyc[2 * i];
                let de = e0 + eq_cyc[2 * i + 1];
                let a0 = a_arr[2 * i];
                let da = a0 + a_arr[2 * i + 1];

                s0 += (e0 * a0) * (l0 * h0);
                sinf += (de * da) * (dl * dh);
                let ex = e0 + de.mul_x();
                let ax = a0 + da.mul_x();
                let lx = l0 + dl.mul_x();
                let hx = h0 + dh.mul_x();
                sx += (ex * ax) * (lx * hx);
                sx1 += ((ex + de) * (ax + da)) * ((lx + dl) * (hx + dh));
            }
            (s0, sx, sx1, sinf)
        };
        let (p0, px, px1, pinf) = if half >= 4096 {
            let nc = half.div_ceil(1024);
            (0..nc)
                .into_par_iter()
                .map(|ci| eval_c(ci * 1024..((ci + 1) * 1024).min(half)))
                .reduce(
                    || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                    |(a0, a1, a2, a3), (b0, b1, b2, b3)| (a0 + b0, a1 + b1, a2 + b2, a3 + b3),
                )
        } else {
            eval_c(0..half)
        };
        let rp = RoundPoly::from_claim_evals_and_inf(s2_claim, p0, &extra_pts4, &[px, px1], pinf);
        let (sent_rp, rc) =
            ZkRoundMasker::opt_mask_round(s2_masker.as_mut(), round_idx, rp.clone(), transcript);
        s2_claim = rp.eval_at(s2_claim, rc);
        s2_rounds.push(sent_rp);
        r_shift_cyc.push(rc);
        fold_lsb_in_place(&mut eq_cyc, rc);
        fold_lsb_in_place(&mut a_arr, rc);
        fold_lsb_in_place(&mut l_arr, rc);
        fold_lsb_in_place(&mut h_arr, rc);
    }

    let stage2_evals = [a_arr[0], l_arr[0], h_arr[0]];
    let eq_c = eq_cyc[0];
    let s2_final_zv = s2_masker.map(|m_sk| {
        zk.as_deref_mut().unwrap().finish_sumcheck(
            m_sk,
            &r_shift_cyc,
            eq_c * stage2_evals[0] * stage2_evals[1] * stage2_evals[2],
        )
    });

    let (sent_stage2_evals, zk_claims) = if let Some(z) = zk.as_deref_mut() {
        let (sent_evals, eval_zvs) = z.blind_wires(&stage2_evals, b"shift-s2-evals", transcript);
        let prod_lohi = z.prove_product(&eval_zvs[1], &eval_zvs[2], transcript);
        let prod_all = z.prove_product(&eval_zvs[0], &prod_lohi, transcript);
        z.assert_eq(&s2_final_zv.unwrap().lin, &prod_all.lin.scale(eq_c));
        let zc = ShiftRouterZkClaims {
            r_u: r_u.clone(),
            r_hlo: r_hlo.clone(),
            r_hhi: r_hhi.clone(),
            r_shift_cyc: r_shift_cyc.clone(),
            alu_a_zv: eval_zvs[0].clone(),
            q_lo_zv: eval_zvs[1].clone(),
            q_hi_zv: eval_zvs[2].clone(),
        };
        ([sent_evals[0], sent_evals[1], sent_evals[2]], Some(zc))
    } else {
        transcript.absorb_gf128_slice(b"shift-s2-evals", &stage2_evals);
        (stage2_evals, None)
    };

    let claims = ShiftRouterClaims {
        r_u,
        r_hlo,
        r_hhi,
        r_shift_cyc,
        alu_a_claim: stage2_evals[0],
        q_lo_claim: stage2_evals[1],
        q_hi_claim: stage2_evals[2],
    };
    let proof = ShiftRouterProof {
        stage1_proof,
        stage1_a_eval: sent_s1_a,
        stage2_proof: SumcheckProof { rounds: s2_rounds },
        stage2_evals: sent_stage2_evals,
    };
    (proof, claims, zk_claims)
}

/// Statement-only verifier for `ShiftRouterProof`.
pub fn verify_shift_router(
    r_bit: &[Gf128],
    r_cyc: &[Gf128],
    shift_out_claim: Gf128,
    proof: &ShiftRouterProof,
    transcript: &mut Transcript,
) -> Result<ShiftRouterClaims, RouterError> {
    let (claims, _) = verify_shift_router_inner(
        r_bit,
        r_cyc,
        shift_out_claim,
        None,
        proof,
        None,
        transcript,
    )?;
    Ok(claims)
}

/// Inner Shift BinaryRouter verifier with optional shared ZK verifier context.
pub(crate) fn verify_shift_router_inner(
    r_bit: &[Gf128],
    r_cyc: &[Gf128],
    shift_out_claim: Gf128,
    shift_out_lin: Option<&ZkLinear>,
    proof: &ShiftRouterProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    transcript: &mut Transcript,
) -> Result<(ShiftRouterClaims, Option<ShiftRouterVerifyZkClaims>), RouterError> {
    if r_bit.len() != 6 {
        return Err(RouterError::Verify("shift r_bit length must be 6"));
    }
    if zk.is_some() != shift_out_lin.is_some() {
        return Err(RouterError::Verify("shift zk context/lin mismatch"));
    }
    let n = r_cyc.len();

    if let Some(z) = zk.as_deref_mut() {
        let (stage1_r, s1_final_lin) = z
            .verify_sumcheck(&proof.stage1_proof, shift_out_lin.unwrap(), 15, 2, transcript)
            .map_err(RouterError::Verify)?;
        let r_u = stage1_r[0..6].to_vec();
        let r_hlo = stage1_r[6..10].to_vec();
        let r_hhi = stage1_r[10..15].to_vec();

        let s1_a_lin = z
            .unblind_wire(proof.stage1_a_eval, b"shift-s1-a", transcript)
            .map_err(RouterError::Verify)?;
        let m_eval = eval_shift_table_at(r_bit, &r_u, &r_hlo, &r_hhi);
        z.assert_eq(&s1_final_lin, &s1_a_lin.scale(m_eval));

        let (r_shift_cyc, s2_final_lin) = z
            .verify_sumcheck(&proof.stage2_proof, &s1_a_lin, n, 4, transcript)
            .map_err(RouterError::Verify)?;
        let eval_lins = z
            .unblind_wires(&proof.stage2_evals, b"shift-s2-evals", transcript)
            .map_err(RouterError::Verify)?;
        let prod_lohi = z
            .verify_product(&eval_lins[1], &eval_lins[2], transcript)
            .map_err(RouterError::Verify)?;
        let prod_all = z
            .verify_product(&eval_lins[0], &prod_lohi, transcript)
            .map_err(RouterError::Verify)?;
        z.assert_eq(&s2_final_lin, &prod_all.scale(eq_eval(r_cyc, &r_shift_cyc)));

        let zc = ShiftRouterVerifyZkClaims {
            r_u: r_u.clone(),
            r_hlo: r_hlo.clone(),
            r_hhi: r_hhi.clone(),
            r_shift_cyc: r_shift_cyc.clone(),
            alu_a_lin: eval_lins[0].clone(),
            q_lo_lin: eval_lins[1].clone(),
            q_hi_lin: eval_lins[2].clone(),
        };
        let dummy = ShiftRouterClaims {
            r_u,
            r_hlo,
            r_hhi,
            r_shift_cyc,
            alu_a_claim: Gf128::ZERO,
            q_lo_claim: Gf128::ZERO,
            q_hi_claim: Gf128::ZERO,
        };
        return Ok((dummy, Some(zc)));
    }

    let (stage1_r, s1_final) =
        verify_sumcheck(&proof.stage1_proof, shift_out_claim, 15, 2, transcript)
            .ok_or(RouterError::Verify("shift stage1 sumcheck failed"))?;
    let r_u = stage1_r[0..6].to_vec();
    let r_hlo = stage1_r[6..10].to_vec();
    let r_hhi = stage1_r[10..15].to_vec();

    let m_eval = eval_shift_table_at(r_bit, &r_u, &r_hlo, &r_hhi);
    if s1_final != m_eval * proof.stage1_a_eval {
        return Err(RouterError::Verify("shift stage1 final mismatch"));
    }
    transcript.absorb_gf128(b"shift-s1-a", proof.stage1_a_eval);

    let (r_shift_cyc, s2_final) =
        verify_sumcheck(&proof.stage2_proof, proof.stage1_a_eval, n, 4, transcript)
            .ok_or(RouterError::Verify("shift stage2 sumcheck failed"))?;
    let [v_a, v_lo, v_hi] = proof.stage2_evals;
    if s2_final != eq_eval(r_cyc, &r_shift_cyc) * v_a * v_lo * v_hi {
        return Err(RouterError::Verify("shift stage2 final mismatch"));
    }
    transcript.absorb_gf128_slice(b"shift-s2-evals", &proof.stage2_evals);

    Ok((
        ShiftRouterClaims {
            r_u,
            r_hlo,
            r_hhi,
            r_shift_cyc,
            alu_a_claim: v_a,
            q_lo_claim: v_lo,
            q_hi_claim: v_hi,
        },
        None,
    ))
}

// ============================================================================
// 2. Sub-Word Store BinaryRouter (Paper Eq. 6)
// ============================================================================

/// Active store kind index `Some(0..4)` for `Sb, Sh, Sw, Sd`, or `None` for non-stores
/// (so `Q_st` is identically `0` on non-stores and only takes 2 bits!).
#[inline(always)]
pub fn active_store_kind(sk: StoreKind) -> Option<u8> {
    match sk {
        StoreKind::None => None,
        StoreKind::Sb => Some(0),
        StoreKind::Sh => Some(1),
        StoreKind::Sw => Some(2),
        StoreKind::Sd => Some(3),
    }
}

/// Virtual `Q_st` table value for one ROM entry (`0` when `StoreKind::None`!).
#[inline(always)]
pub fn rom_q_st_val(sk: StoreKind, eq_h: &[Gf128]) -> Gf128 {
    match active_store_kind(sk) {
        Some(h) => eq_h[h as usize],
        None => Gf128::ZERO,
    }
}

/// Exact store bit-routing predicate matching `rv64i::execute_compact`:
/// given active `store_kind h in 0..4` (`0=Sb, 1=Sh, 2=Sw, 3=Sd`), byte offset `off in 0..8`,
/// and output bit `o in 0..64`, returns `Some((u_old, u_rs2))` if
/// `Inc_ram[o] == mem_old[u_old] ^ rs2[u_rs2]`, or `None` if 0!
#[inline(always)]
pub fn store_source_bits(h: u8, off: u8, o: usize) -> Option<(usize, usize)> {
    let byte_idx = o >> 3;
    let off_u = off as usize;
    match h {
        0 => {
            // Sb: byte_idx == off
            if byte_idx == off_u {
                Some((o, o - (off_u << 3)))
            } else {
                None
            }
        }
        1 => {
            // Sh: off <= byte_idx < off + 2
            if byte_idx >= off_u && byte_idx < off_u + 2 {
                Some((o, o - (off_u << 3)))
            } else {
                None
            }
        }
        2 => {
            // Sw: off <= byte_idx < off + 4
            if byte_idx >= off_u && byte_idx < off_u + 4 {
                Some((o, o - (off_u << 3)))
            } else {
                None
            }
        }
        3 => {
            // Sd: all 64 bits (`old ^ r2`)
            Some((o, o))
        }
        _ => None,
    }
}

/// Build the public 4,096-entry store routing table
/// `T_rb[u | (sel << 6) | (h << 7) | (off << 9)]` (12 bits total).
fn build_store_table(r_bit: &[Gf128]) -> Vec<Gf128> {
    let eq_o = eq_table(r_bit);
    let mut tbl = vec![Gf128::ZERO; 64 * 2 * 4 * 8];
    for off in 0..8u8 {
        for h in 0..4u8 {
            let base = ((off as usize) << 9) | ((h as usize) << 7);
            for o in 0..64usize {
                if let Some((u_old, u_rs2)) = store_source_bits(h, off, o) {
                    tbl[base | u_old] += eq_o[o]; // sel = 0: mem_old_copy
                    tbl[base | 64 | u_rs2] += eq_o[o]; // sel = 1: rs2_copy
                }
            }
        }
    }
    tbl
}

/// Verifier's direct evaluation of `T_rb(r_u, r_sel, r_h, r_off)` (~5 us!).
pub fn eval_store_table_at(
    r_bit: &[Gf128],
    r_u: &[Gf128],
    r_sel: Gf128,
    r_h: &[Gf128],
    r_off: &[Gf128],
) -> Gf128 {
    let eq_o = eq_table(r_bit);
    let eq_u = eq_table(r_u);
    let eq_h = eq_table(r_h);
    let eq_off = eq_table(r_off);
    let w_sel0 = Gf128::ONE + r_sel;
    let w_sel1 = r_sel;

    let mut total = Gf128::ZERO;
    for off in 0..8u8 {
        let wo = eq_off[off as usize];
        for h in 0..4u8 {
            let mut s0 = Gf128::ZERO;
            let mut s1 = Gf128::ZERO;
            for o in 0..64usize {
                if let Some((u_old, u_rs2)) = store_source_bits(h, off, o) {
                    s0 += eq_o[o] * eq_u[u_old];
                    s1 += eq_o[o] * eq_u[u_rs2];
                }
            }
            total += (wo * eq_h[h as usize]) * (w_sel0 * s0 + w_sel1 * s1);
        }
    }
    total
}

/// Proof for Sub-Word Store BinaryRouter authenticating `Inc_ram` at a random point!
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StoreRouterProof {
    /// Claimed `Inc_ram(r_st_bit, r_st_cyc)` (authenticated by MosaicPCS!).
    pub inc_ram_eval: Gf128,
    /// 13-round degree-2 sumcheck over `(u[0..6], sel, h[0..3], off[0..3])`.
    pub stage1_proof: SumcheckProof,
    /// `A_st(r_u, r_sel, r_h, r_off)` (target for Stage 2).
    pub stage1_a_eval: Gf128,
    /// `n`-round degree-6 cycle sumcheck over `j in {0,1}^n`.
    pub stage2_proof: SumcheckProof,
    /// `[mem_old(r_u, r_st_cyc'), rs2(r_u, r_st_cyc'), Q_st(r_h, r_st_cyc'), b0, b1, b2]`.
    pub stage2_evals: [Gf128; 6],
}

/// Output claims emitted by Store BinaryRouter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoreRouterClaims {
    pub r_st_bit: Vec<Gf128>,
    pub r_st_cyc: Vec<Gf128>,
    /// Committed claim on `Inc_ram(r_st_bit, r_st_cyc)` -> MosaicPCS.
    pub inc_ram_claim: Gf128,
    pub r_u: Vec<Gf128>,
    pub r_h: Vec<Gf128>,
    pub r_st_cyc_out: Vec<Gf128>,
    /// Committed claim on `Seg_4(r_u, r_st_cyc_out)` (`mem_old_copy`) -> MosaicPCS.
    pub mem_old_claim: Gf128,
    /// Committed claim on `Seg_5(r_u, r_st_cyc_out)` (`rs2_copy`) -> MosaicPCS.
    pub rs2_claim: Gf128,
    /// Committed claims on `Seg_6(bits6(56 + k), r_st_cyc_out)` (`low_addr[0..3]`) -> MosaicPCS.
    pub low_addr_bit_claims: [Gf128; 3],
    /// Virtual bytecode claim on `Q_st(r_h, r_st_cyc_out)` -> Bytecode Shout.
    pub q_st_claim: Gf128,
}

/// Prover-side ZK claims emitted by Store BinaryRouter.
#[derive(Clone, Debug)]
pub struct StoreRouterZkClaims {
    pub r_st_bit: Vec<Gf128>,
    pub r_st_cyc: Vec<Gf128>,
    pub inc_ram_zv: ZkVal,
    pub r_u: Vec<Gf128>,
    pub r_h: Vec<Gf128>,
    pub r_st_cyc_out: Vec<Gf128>,
    pub mem_old_zv: ZkVal,
    pub rs2_zv: ZkVal,
    pub low_addr_bit_zvs: [ZkVal; 3],
    pub q_st_zv: ZkVal,
}

/// Verifier-side ZK claims emitted by Store BinaryRouter.
#[derive(Clone, Debug)]
pub struct StoreRouterVerifyZkClaims {
    pub r_st_bit: Vec<Gf128>,
    pub r_st_cyc: Vec<Gf128>,
    pub inc_ram_lin: ZkLinear,
    pub r_u: Vec<Gf128>,
    pub r_h: Vec<Gf128>,
    pub r_st_cyc_out: Vec<Gf128>,
    pub mem_old_lin: ZkLinear,
    pub rs2_lin: ZkLinear,
    pub low_addr_bit_lins: [ZkLinear; 3],
    pub q_st_lin: ZkLinear,
}

/// Prove Sub-Word Store BinaryRouter binding `Inc_ram` to `(mem_old_copy, rs2_copy, low_addr, Q_st)`!
pub fn prove_store_router(
    rom: &PreprocessedRom,
    mpc: &[u32],
    ram_inc: &[u64],
    mem_old_copy: &[u64],
    rs2_copy: &[u64],
    load_lanes_flags: &[u64], // Seg 6 (`low_addr` is bits `56..59`)
    transcript: &mut Transcript,
) -> (StoreRouterProof, StoreRouterClaims) {
    let (proof, claims, _) = prove_store_router_inner(
        rom,
        mpc,
        ram_inc,
        mem_old_copy,
        rs2_copy,
        load_lanes_flags,
        None,
        transcript,
    );
    (proof, claims)
}

/// Inner Store BinaryRouter prover with optional shared ZK prover context.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_store_router_inner(
    rom: &PreprocessedRom,
    mpc: &[u32],
    ram_inc: &[u64],
    mem_old_copy: &[u64],
    rs2_copy: &[u64],
    load_lanes_flags: &[u64], // Seg 6 (`low_addr` is bits `56..59`)
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (StoreRouterProof, StoreRouterClaims, Option<StoreRouterZkClaims>) {
    let t = mpc.len();
    let n = t.trailing_zeros() as usize;
    let r_st_bit = transcript.challenge_vec(6);
    let r_st_cyc = transcript.challenge_vec(n);

    let eq_bit = eq_table(&r_st_bit);
    let bit_lut = ByteBitLut::from_weights(&eq_bit);
    let mut eq_cyc = eq_table(&r_st_cyc);

    // Evaluate `Inc_ram(r_st_bit, r_st_cyc)`
    let nc_t = t.div_ceil(1024);
    let inc_ram_eval = (0..nc_t)
        .into_par_iter()
        .map(|ci| {
            let start = ci * 1024;
            let end = (start + 1024).min(t);
            let mut acc = Gf128::ZERO;
            for j in start..end {
                let w = ram_inc[j];
                if w != 0 {
                    acc += eq_cyc[j] * bit_lut.eval_u64(w);
                }
            }
            acc
        })
        .reduce(|| Gf128::ZERO, |a, b| a + b);

    let (sent_inc_ram_eval, inc_ram_zv) = if let Some(z) = zk.as_deref_mut() {
        let (sent_i, i_zv) = z.blind_wire(inc_ram_eval, b"store-inc-eval", transcript);
        (sent_i, Some(i_zv))
    } else {
        transcript.absorb_gf128(b"store-inc-eval", inc_ram_eval);
        (inc_ram_eval, None)
    };

    let rom_sk: Vec<Option<u8>> = rom
        .entries
        .iter()
        .map(|e| active_store_kind(e.store_kind))
        .collect();

    // Accumulate `A_st[u | (sel << 6) | (h << 7) | (off << 9)]` ONLY for active store cycles (`h in 0..4`)!
    let nc_st = t.div_ceil(16384);
    let mut a_st = (0..nc_st)
        .into_par_iter()
        .map(|ci| {
            let start = ci * 16384;
            let end = (start + 16384).min(t);
            let mut acc = vec![Gf128::ZERO; 64 * 2 * 4 * 8];
            for j in start..end {
                if let Some(h) = rom_sk[mpc[j] as usize] {
                    let off = ((load_lanes_flags[j] >> 56) & 7) as usize;
                    let slot = (off << 9) | ((h as usize) << 7);
                    let w = eq_cyc[j];
                    let mut m0 = mem_old_copy[j];
                    while m0 != 0 {
                        let b = m0.trailing_zeros() as usize;
                        m0 &= m0 - 1;
                        acc[slot + b] += w;
                    }
                    let mut m1 = rs2_copy[j];
                    while m1 != 0 {
                        let b = m1.trailing_zeros() as usize;
                        m1 &= m1 - 1;
                        acc[slot + 64 + b] += w;
                    }
                }
            }
            acc
        })
        .reduce(
            || vec![Gf128::ZERO; 64 * 2 * 4 * 8],
            |mut a, b| {
                Gf128::xor_assign_slice(&mut a, &b);
                a
            },
        );

    // --- Stage 1: 12-round degree-2 sumcheck on `(T_rb, A_st)` ---
    let mut t_tbl = build_store_table(&r_st_bit);
    let (stage1_proof, stage1_r, stage1_a_eval, sent_s1_a, s1_a_zv) = if let Some(z) =
        zk.as_deref_mut()
    {
        let (s1_rounds, s1_r, s1_final_zv) = prove_product2_rounds_opt(
            &mut t_tbl,
            &mut a_st,
            12,
            Some(inc_ram_eval),
            inc_ram_zv.as_ref().map(|v| &v.lin),
            Some(z),
            transcript,
        );
        let a_eval = a_st[0];
        let (sent_a, a_zv) = z.blind_wire(a_eval, b"store-s1-a", transcript);
        z.assert_eq(&s1_final_zv.unwrap().lin, &a_zv.lin.scale(t_tbl[0]));
        (SumcheckProof { rounds: s1_rounds }, s1_r, a_eval, sent_a, Some(a_zv))
    } else {
        let (p, s1_r, _t_eval, a_eval) = prove_product2(t_tbl, a_st, 12, transcript);
        transcript.absorb_gf128(b"store-s1-a", a_eval);
        (p, s1_r, a_eval, a_eval, None)
    };

    let r_u = stage1_r[0..6].to_vec();
    let r_sel = stage1_r[6];
    let r_h = stage1_r[7..9].to_vec();
    let r_off = stage1_r[9..12].to_vec();

    // --- Stage 2: `n`-round degree-6 cycle sumcheck ---
    // `sum_j eq(r_st_cyc, j) * S(r_sel, r_u, j) * Q_st(r_h, j) * prod_{k=0}^2 (1 + r_off[k] + b_k(j))`
    let eq_u = eq_table(&r_u);
    let u_lut = ByteBitLut::from_weights(&eq_u);
    let w_sel0 = Gf128::ONE + r_sel;
    let w_sel1 = r_sel;
    let eq_u0: Vec<Gf128> = eq_u.iter().map(|&v| v * w_sel0).collect();
    let eq_u1: Vec<Gf128> = eq_u.iter().map(|&v| v * w_sel1).collect();
    let u_lut_sel0 = ByteBitLut::from_weights(&eq_u0);
    let u_lut_sel1 = ByteBitLut::from_weights(&eq_u1);
    let eq_h = eq_table(&r_h);
    let rom_qst: Vec<Gf128> = rom
        .entries
        .iter()
        .map(|e| rom_q_st_val(e.store_kind, &eq_h))
        .collect();
    let f_val = |k: usize, bit: u64| -> Gf128 {
        if bit == 0 {
            Gf128::ONE + r_off[k]
        } else {
            r_off[k]
        }
    };

    // Degree 6: evaluate at `{0, inf, X, X+1, X^2, X^2+1}` using ZERO-pmull `mul_x`!
    let extra_pts6 = [Gf128(2), Gf128(3), Gf128(4), Gf128(5)];
    let half0 = t / 2;
    let mut s2_rounds = Vec::with_capacity(n);
    let mut r_st_cyc_out = Vec::with_capacity(n);
    let mut s2_claim = stage1_a_eval;

    let mut s2_masker = zk.as_deref_mut().map(|z| {
        z.begin_sumcheck(n, 6, s2_claim, &s1_a_zv.as_ref().unwrap().lin, transcript)
    });

    #[inline(always)]
    fn accum_deg6(
        acc: &mut [Gf128; 6],
        e0: Gf128,
        de: Gf128,
        s0: Gf128,
        ds: Gf128,
        q0: Gf128,
        dq: Gf128,
        b0: Gf128,
        db0: Gf128,
        b1: Gf128,
        db1: Gf128,
        b2: Gf128,
        db2: Gf128,
    ) {
        acc[0] += ((e0 * s0) * (q0 * b0)) * (b1 * b2);
        acc[5] += ((de * ds) * (dq * db0)) * (db1 * db2);
        let de_x = de.mul_x();
        let ds_x = ds.mul_x();
        let dq_x = dq.mul_x();
        let db0_x = db0.mul_x();
        let db1_x = db1.mul_x();
        let db2_x = db2.mul_x();
        let ex = e0 + de_x;
        let sx = s0 + ds_x;
        let qx = q0 + dq_x;
        let b0x = b0 + db0_x;
        let b1x = b1 + db1_x;
        let b2x = b2 + db2_x;
        acc[1] += ((ex * sx) * (qx * b0x)) * (b1x * b2x);
        acc[2] += (((ex + de) * (sx + ds)) * ((qx + dq) * (b0x + db0)))
            * ((b1x + db1) * (b2x + db2));
        let ex2 = e0 + de_x.mul_x();
        let sx2 = s0 + ds_x.mul_x();
        let qx2 = q0 + dq_x.mul_x();
        let b0x2 = b0 + db0_x.mul_x();
        let b1x2 = b1 + db1_x.mul_x();
        let b2x2 = b2 + db2_x.mul_x();
        acc[3] += ((ex2 * sx2) * (qx2 * b0x2)) * (b1x2 * b2x2);
        acc[4] += (((ex2 + de) * (sx2 + ds)) * ((qx2 + dq) * (b0x2 + db0)))
            * ((b1x2 + db1) * (b2x2 + db2));
    }

    // Round 0 fused on the fly (skips non-store pairs completely!)
    let nc_s2 = half0.div_ceil(1024);
    let acc0 = (0..nc_s2)
        .into_par_iter()
        .map(|ci| {
            let start = ci * 1024;
            let end = (start + 1024).min(half0);
            let mut acc = [Gf128::ZERO; 6];
            for i in start..end {
                let j0 = 2 * i;
                let j1 = j0 + 1;
                let q0 = rom_qst[mpc[j0] as usize];
                let q1 = rom_qst[mpc[j1] as usize];
                if q0.is_zero() && q1.is_zero() {
                    continue;
                }
                let dq = q0 + q1;
                let e0 = eq_cyc[j0];
                let de = e0 + eq_cyc[j1];
                let s0 = u_lut_sel0.eval_u64(mem_old_copy[j0]) + u_lut_sel1.eval_u64(rs2_copy[j0]);
                let s1 = u_lut_sel0.eval_u64(mem_old_copy[j1]) + u_lut_sel1.eval_u64(rs2_copy[j1]);
                let ds = s0 + s1;
                let lo0 = (load_lanes_flags[j0] >> 56) & 7;
                let lo1 = (load_lanes_flags[j1] >> 56) & 7;
                let b0_0 = f_val(0, lo0 & 1);
                let db0 = b0_0 + f_val(0, lo1 & 1);
                let b1_0 = f_val(1, (lo0 >> 1) & 1);
                let db1 = b1_0 + f_val(1, (lo1 >> 1) & 1);
                let b2_0 = f_val(2, (lo0 >> 2) & 1);
                let db2 = b2_0 + f_val(2, (lo1 >> 2) & 1);
                accum_deg6(
                    &mut acc, e0, de, s0, ds, q0, dq, b0_0, db0, b1_0, db1, b2_0, db2,
                );
            }
            acc
        })
        .reduce(
            || [Gf128::ZERO; 6],
            |mut a, b| {
                for k in 0..6 {
                    a[k] += b[k];
                }
                a
            },
        );
    let rp0 = RoundPoly::from_claim_evals_and_inf(s2_claim, acc0[0], &extra_pts6, &acc0[1..5], acc0[5]);
    let (sent_rp0, r0) =
        ZkRoundMasker::opt_mask_round(s2_masker.as_mut(), 0, rp0.clone(), transcript);
    s2_claim = rp0.eval_at(s2_claim, r0);
    s2_rounds.push(sent_rp0);
    r_st_cyc_out.push(r0);

    fold_lsb_in_place(&mut eq_cyc, r0);
    let mut s_arr = vec![Gf128::ZERO; half0];
    let mut q_arr = vec![Gf128::ZERO; half0];
    let mut f0_arr = vec![Gf128::ZERO; half0];
    let mut f1_arr = vec![Gf128::ZERO; half0];
    let mut f2_arr = vec![Gf128::ZERO; half0];
    (
        s_arr.par_chunks_mut(1024),
        q_arr.par_chunks_mut(1024),
        f0_arr.par_chunks_mut(1024),
        f1_arr.par_chunks_mut(1024),
        f2_arr.par_chunks_mut(1024),
    )
        .into_par_iter()
        .enumerate()
        .for_each(|(blk, (cs, cq, cf0, cf1, cf2))| {
            let base = blk * 1024;
            for k in 0..cs.len() {
                let i = base + k;
                let j0 = 2 * i;
                let j1 = j0 + 1;
                let s0 = u_lut_sel0.eval_u64(mem_old_copy[j0]) + u_lut_sel1.eval_u64(rs2_copy[j0]);
                let s1 = u_lut_sel0.eval_u64(mem_old_copy[j1]) + u_lut_sel1.eval_u64(rs2_copy[j1]);
                cs[k] = s0 + r0 * (s0 + s1);
                let q0 = rom_qst[mpc[j0] as usize];
                let q1 = rom_qst[mpc[j1] as usize];
                if !q0.is_zero() || !q1.is_zero() {
                    cq[k] = q0 + r0 * (q0 + q1);
                }
                let lo0 = (load_lanes_flags[j0] >> 56) & 7;
                let lo1 = (load_lanes_flags[j1] >> 56) & 7;
                let a0 = f_val(0, lo0 & 1);
                cf0[k] = a0 + r0 * (a0 + f_val(0, lo1 & 1));
                let a1 = f_val(1, (lo0 >> 1) & 1);
                cf1[k] = a1 + r0 * (a1 + f_val(1, (lo1 >> 1) & 1));
                let a2 = f_val(2, (lo0 >> 2) & 1);
                cf2[k] = a2 + r0 * (a2 + f_val(2, (lo1 >> 2) & 1));
            }
        });

    for round_idx in 1..n {
        let half = eq_cyc.len() / 2;
        let eval_c = |range: std::ops::Range<usize>| {
            let mut acc = [Gf128::ZERO; 6];
            for i in range {
                let q0 = q_arr[2 * i];
                let q1 = q_arr[2 * i + 1];
                if q0.is_zero() && q1.is_zero() {
                    continue;
                }
                let dq = q0 + q1;
                let e0 = eq_cyc[2 * i];
                let de = e0 + eq_cyc[2 * i + 1];
                let s0 = s_arr[2 * i];
                let ds = s0 + s_arr[2 * i + 1];
                let b0 = f0_arr[2 * i];
                let db0 = b0 + f0_arr[2 * i + 1];
                let b1 = f1_arr[2 * i];
                let db1 = b1 + f1_arr[2 * i + 1];
                let b2 = f2_arr[2 * i];
                let db2 = b2 + f2_arr[2 * i + 1];
                accum_deg6(&mut acc, e0, de, s0, ds, q0, dq, b0, db0, b1, db1, b2, db2);
            }
            acc
        };
        let acc = if half >= 4096 {
            let nc = half.div_ceil(1024);
            (0..nc)
                .into_par_iter()
                .map(|ci| eval_c(ci * 1024..((ci + 1) * 1024).min(half)))
                .reduce(
                    || [Gf128::ZERO; 6],
                    |mut a, b| {
                        for k in 0..6 {
                            a[k] += b[k];
                        }
                        a
                    },
                )
        } else {
            eval_c(0..half)
        };
        let rp = RoundPoly::from_claim_evals_and_inf(s2_claim, acc[0], &extra_pts6, &acc[1..5], acc[5]);
        let (sent_rp, rc) =
            ZkRoundMasker::opt_mask_round(s2_masker.as_mut(), round_idx, rp.clone(), transcript);
        s2_claim = rp.eval_at(s2_claim, rc);
        s2_rounds.push(sent_rp);
        r_st_cyc_out.push(rc);
        fold_lsb_in_place(&mut eq_cyc, rc);
        fold_lsb_in_place(&mut s_arr, rc);
        fold_lsb_in_place(&mut q_arr, rc);
        fold_lsb_in_place(&mut f0_arr, rc);
        fold_lsb_in_place(&mut f1_arr, rc);
        fold_lsb_in_place(&mut f2_arr, rc);
    }

    let v_q_st = q_arr[0];
    // Recover raw `b_k(r_st_cyc_out)` from `f_k = 1 + r_off[k] + b_k`!
    let v_b0 = f0_arr[0] + Gf128::ONE + r_off[0];
    let v_b1 = f1_arr[0] + Gf128::ONE + r_off[1];
    let v_b2 = f2_arr[0] + Gf128::ONE + r_off[2];
    let eq_c = eq_cyc[0];
    drop(eq_cyc);
    drop(s_arr);
    drop(q_arr);
    drop(f0_arr);
    drop(f1_arr);
    drop(f2_arr);

    // Compute `mem_old_copy(r_u, r_st_cyc_out)` and `rs2_copy(r_u, r_st_cyc_out)` directly!
    let eq_out = eq_table(&r_st_cyc_out);
    let nc_out = t.div_ceil(1024);
    let (v_mem_old, v_rs2) = (0..nc_out)
        .into_par_iter()
        .map(|ci| {
            let start = ci * 1024;
            let end = (start + 1024).min(t);
            let mut m = Gf128::ZERO;
            let mut r = Gf128::ZERO;
            for j in start..end {
                let ew = eq_out[j];
                m += ew * u_lut.eval_u64(mem_old_copy[j]);
                r += ew * u_lut.eval_u64(rs2_copy[j]);
            }
            (m, r)
        })
        .reduce(|| (Gf128::ZERO, Gf128::ZERO), |(a0, a1), (b0, b1)| (a0 + b0, a1 + b1));

    let stage2_evals = [v_mem_old, v_rs2, v_q_st, v_b0, v_b1, v_b2];
    let v_s = (Gf128::ONE + r_sel) * v_mem_old + r_sel * v_rs2;
    let v_off = (Gf128::ONE + r_off[0] + v_b0)
        * (Gf128::ONE + r_off[1] + v_b1)
        * (Gf128::ONE + r_off[2] + v_b2);
    let s2_final_zv = s2_masker.map(|m_sk| {
        zk.as_deref_mut()
            .unwrap()
            .finish_sumcheck(m_sk, &r_st_cyc_out, eq_c * v_s * v_q_st * v_off)
    });

    let (sent_stage2_evals, zk_claims) = if let Some(z) = zk.as_deref_mut() {
        let (sent_evals, eval_zvs) = z.blind_wires(&stage2_evals, b"store-s2-evals", transcript);
        let mut v_s_lin = eval_zvs[0].lin.scale(Gf128::ONE + r_sel);
        v_s_lin.add_scaled_in_place(&eval_zvs[1].lin, r_sel);
        let v_s_zv = ZkVal {
            val: v_s,
            lin: v_s_lin,
        };
        let f0_zv = ZkVal {
            val: Gf128::ONE + r_off[0] + v_b0,
            lin: eval_zvs[3].lin.add(&ZkLinear::public(Gf128::ONE + r_off[0])),
        };
        let f1_zv = ZkVal {
            val: Gf128::ONE + r_off[1] + v_b1,
            lin: eval_zvs[4].lin.add(&ZkLinear::public(Gf128::ONE + r_off[1])),
        };
        let f2_zv = ZkVal {
            val: Gf128::ONE + r_off[2] + v_b2,
            lin: eval_zvs[5].lin.add(&ZkLinear::public(Gf128::ONE + r_off[2])),
        };
        let p1 = z.prove_product(&v_s_zv, &eval_zvs[2], transcript);
        let p2 = z.prove_product(&f0_zv, &f1_zv, transcript);
        let p3 = z.prove_product(&p2, &f2_zv, transcript);
        let p4 = z.prove_product(&p1, &p3, transcript);
        z.assert_eq(&s2_final_zv.unwrap().lin, &p4.lin.scale(eq_c));
        let zc = StoreRouterZkClaims {
            r_st_bit: r_st_bit.clone(),
            r_st_cyc: r_st_cyc.clone(),
            inc_ram_zv: inc_ram_zv.unwrap(),
            r_u: r_u.clone(),
            r_h: r_h.clone(),
            r_st_cyc_out: r_st_cyc_out.clone(),
            mem_old_zv: eval_zvs[0].clone(),
            rs2_zv: eval_zvs[1].clone(),
            low_addr_bit_zvs: [
                eval_zvs[3].clone(),
                eval_zvs[4].clone(),
                eval_zvs[5].clone(),
            ],
            q_st_zv: eval_zvs[2].clone(),
        };
        (
            [
                sent_evals[0],
                sent_evals[1],
                sent_evals[2],
                sent_evals[3],
                sent_evals[4],
                sent_evals[5],
            ],
            Some(zc),
        )
    } else {
        transcript.absorb_gf128_slice(b"store-s2-evals", &stage2_evals);
        (stage2_evals, None)
    };

    let claims = StoreRouterClaims {
        r_st_bit,
        r_st_cyc,
        inc_ram_claim: inc_ram_eval,
        r_u,
        r_h,
        r_st_cyc_out,
        mem_old_claim: v_mem_old,
        rs2_claim: v_rs2,
        low_addr_bit_claims: [v_b0, v_b1, v_b2],
        q_st_claim: v_q_st,
    };
    let proof = StoreRouterProof {
        inc_ram_eval: sent_inc_ram_eval,
        stage1_proof,
        stage1_a_eval: sent_s1_a,
        stage2_proof: SumcheckProof { rounds: s2_rounds },
        stage2_evals: sent_stage2_evals,
    };
    (proof, claims, zk_claims)
}

/// Statement-only verifier for `StoreRouterProof`.
pub fn verify_store_router(
    log_cycles: usize,
    proof: &StoreRouterProof,
    transcript: &mut Transcript,
) -> Result<StoreRouterClaims, RouterError> {
    let (claims, _) = verify_store_router_inner(log_cycles, proof, None, transcript)?;
    Ok(claims)
}

/// Inner Store BinaryRouter verifier with optional shared ZK verifier context.
pub(crate) fn verify_store_router_inner(
    log_cycles: usize,
    proof: &StoreRouterProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    transcript: &mut Transcript,
) -> Result<(StoreRouterClaims, Option<StoreRouterVerifyZkClaims>), RouterError> {
    let r_st_bit = transcript.challenge_vec(6);
    let r_st_cyc = transcript.challenge_vec(log_cycles);

    if let Some(z) = zk.as_deref_mut() {
        let inc_lin = z
            .unblind_wire(proof.inc_ram_eval, b"store-inc-eval", transcript)
            .map_err(RouterError::Verify)?;
        let (stage1_r, s1_final_lin) = z
            .verify_sumcheck(&proof.stage1_proof, &inc_lin, 12, 2, transcript)
            .map_err(RouterError::Verify)?;
        let r_u = stage1_r[0..6].to_vec();
        let r_sel = stage1_r[6];
        let r_h = stage1_r[7..9].to_vec();
        let r_off = stage1_r[9..12].to_vec();

        let s1_a_lin = z
            .unblind_wire(proof.stage1_a_eval, b"store-s1-a", transcript)
            .map_err(RouterError::Verify)?;
        let t_eval = eval_store_table_at(&r_st_bit, &r_u, r_sel, &r_h, &r_off);
        z.assert_eq(&s1_final_lin, &s1_a_lin.scale(t_eval));

        let (r_st_cyc_out, s2_final_lin) = z
            .verify_sumcheck(&proof.stage2_proof, &s1_a_lin, log_cycles, 6, transcript)
            .map_err(RouterError::Verify)?;
        let eval_lins = z
            .unblind_wires(&proof.stage2_evals, b"store-s2-evals", transcript)
            .map_err(RouterError::Verify)?;
        let mut v_s_lin = eval_lins[0].scale(Gf128::ONE + r_sel);
        v_s_lin.add_scaled_in_place(&eval_lins[1], r_sel);
        let f0_lin = eval_lins[3].add(&ZkLinear::public(Gf128::ONE + r_off[0]));
        let f1_lin = eval_lins[4].add(&ZkLinear::public(Gf128::ONE + r_off[1]));
        let f2_lin = eval_lins[5].add(&ZkLinear::public(Gf128::ONE + r_off[2]));
        let p1 = z
            .verify_product(&v_s_lin, &eval_lins[2], transcript)
            .map_err(RouterError::Verify)?;
        let p2 = z
            .verify_product(&f0_lin, &f1_lin, transcript)
            .map_err(RouterError::Verify)?;
        let p3 = z
            .verify_product(&p2, &f2_lin, transcript)
            .map_err(RouterError::Verify)?;
        let p4 = z
            .verify_product(&p1, &p3, transcript)
            .map_err(RouterError::Verify)?;
        z.assert_eq(&s2_final_lin, &p4.scale(eq_eval(&r_st_cyc, &r_st_cyc_out)));

        let zc = StoreRouterVerifyZkClaims {
            r_st_bit: r_st_bit.clone(),
            r_st_cyc: r_st_cyc.clone(),
            inc_ram_lin: inc_lin,
            r_u: r_u.clone(),
            r_h: r_h.clone(),
            r_st_cyc_out: r_st_cyc_out.clone(),
            mem_old_lin: eval_lins[0].clone(),
            rs2_lin: eval_lins[1].clone(),
            low_addr_bit_lins: [
                eval_lins[3].clone(),
                eval_lins[4].clone(),
                eval_lins[5].clone(),
            ],
            q_st_lin: eval_lins[2].clone(),
        };
        let dummy = StoreRouterClaims {
            r_st_bit,
            r_st_cyc,
            inc_ram_claim: Gf128::ZERO,
            r_u,
            r_h,
            r_st_cyc_out,
            mem_old_claim: Gf128::ZERO,
            rs2_claim: Gf128::ZERO,
            low_addr_bit_claims: [Gf128::ZERO; 3],
            q_st_claim: Gf128::ZERO,
        };
        return Ok((dummy, Some(zc)));
    }

    transcript.absorb_gf128(b"store-inc-eval", proof.inc_ram_eval);

    let (stage1_r, s1_final) =
        verify_sumcheck(&proof.stage1_proof, proof.inc_ram_eval, 12, 2, transcript)
            .ok_or(RouterError::Verify("store stage1 sumcheck failed"))?;
    let r_u = stage1_r[0..6].to_vec();
    let r_sel = stage1_r[6];
    let r_h = stage1_r[7..9].to_vec();
    let r_off = stage1_r[9..12].to_vec();

    let t_eval = eval_store_table_at(&r_st_bit, &r_u, r_sel, &r_h, &r_off);
    if s1_final != t_eval * proof.stage1_a_eval {
        return Err(RouterError::Verify("store stage1 final mismatch"));
    }
    transcript.absorb_gf128(b"store-s1-a", proof.stage1_a_eval);

    let (r_st_cyc_out, s2_final) = verify_sumcheck(
        &proof.stage2_proof,
        proof.stage1_a_eval,
        log_cycles,
        6,
        transcript,
    )
    .ok_or(RouterError::Verify("store stage2 sumcheck failed"))?;
    let [v_mem_old, v_rs2, v_q_st, v_b0, v_b1, v_b2] = proof.stage2_evals;
    let v_s = (Gf128::ONE + r_sel) * v_mem_old + r_sel * v_rs2;
    let v_off = (Gf128::ONE + r_off[0] + v_b0)
        * (Gf128::ONE + r_off[1] + v_b1)
        * (Gf128::ONE + r_off[2] + v_b2);
    let expected = eq_eval(&r_st_cyc, &r_st_cyc_out) * v_s * v_q_st * v_off;
    if s2_final != expected {
        return Err(RouterError::Verify("store stage2 final mismatch"));
    }
    transcript.absorb_gf128_slice(b"store-s2-evals", &proof.stage2_evals);

    Ok((
        StoreRouterClaims {
            r_st_bit,
            r_st_cyc,
            inc_ram_claim: proof.inc_ram_eval,
            r_u,
            r_h,
            r_st_cyc_out,
            mem_old_claim: v_mem_old,
            rs2_claim: v_rs2,
            low_addr_bit_claims: [v_b0, v_b1, v_b2],
            q_st_claim: v_q_st,
        },
        None,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rv64i::{cycle_witness_words, execute_compact, preprocess_rv64i};
    use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

    fn enc(op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64, shamt: u8) -> u32 {
        Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt,
        }
        .encode()
    }

    fn eval_words(words: &[u64], r_bit: &[Gf128], r_j: &[Gf128]) -> Gf128 {
        let eq_b = eq_table(r_bit);
        let lut = ByteBitLut::from_weights(&eq_b);
        let eq_j = eq_table(r_j);
        (0..words.len()).fold(Gf128::ZERO, |acc, j| acc + eq_j[j] * lut.eval_u64(words[j]))
    }

    #[test]
    fn shift_and_store_routers_prove_verify_and_tamper() {
        let ram_base = 0x1000_0000u64;
        let rom_base = 0x1000u64;
        let prog = vec![
            enc(Op::Lui, 10, 0, 0, 0x1000_0000, 0),
            enc(Op::Addi, 1, 0, 0, -5, 0),
            enc(Op::Addi, 2, 0, 0, 0x123, 0),
            enc(Op::Slli, 3, 2, 0, 0, 7),
            enc(Op::Srli, 4, 1, 0, 0, 19),
            enc(Op::Srai, 5, 1, 0, 0, 35),
            enc(Op::Slliw, 6, 2, 0, 0, 29),
            enc(Op::Srliw, 7, 1, 0, 0, 0),
            enc(Op::Srliw, 8, 1, 0, 0, 5),
            enc(Op::Sraiw, 9, 1, 0, 0, 11),
            enc(Op::Sll, 11, 2, 3, 0, 0),
            enc(Op::Sraw, 12, 1, 3, 0, 0),
            // Stores across all widths and lanes!
            enc(Op::Sd, 0, 10, 1, 0, 0),
            enc(Op::Sb, 0, 10, 2, 3, 0),
            enc(Op::Sh, 0, 10, 3, 6, 0),
            enc(Op::Sw, 0, 10, 4, 12, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];
        let image = ProgramImage::new(rom_base, prog);
        let config = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1 << 19,
            stack_top: ram_base + (1 << 19),
            max_cycles: 256,
        };
        let rom = preprocess_rv64i(&image, &config, 16).unwrap();
        let trace = execute_compact(&rom, &[], 64).unwrap();
        let t = trace.num_cycles;

        let mut alu_a = vec![0u64; t];
        let mut shift_out = vec![0u64; t];
        let mut mem_old_copy = vec![0u64; t];
        let mut rs2_copy = vec![0u64; t];
        let mut llf = vec![0u64; t];
        for j in 0..t {
            let w = cycle_witness_words(&rom, &trace, j);
            alu_a[j] = w[0];
            mem_old_copy[j] = w[4];
            rs2_copy[j] = w[5];
            llf[j] = w[6];
            shift_out[j] = w[12];
        }

        // --- Shift BinaryRouter ---
        let r_bit: Vec<Gf128> = (0..6).map(|i| Gf128(0x300 + i * 23)).collect();
        let r_cyc: Vec<Gf128> = (0..trace.log_cycles)
            .map(|i| Gf128(0x400 + i as u128 * 29))
            .collect();
        let shift_claim = eval_words(&shift_out, &r_bit, &r_cyc);

        let mut pt = Transcript::new(b"shift-router");
        let (sproof, sp_claims) =
            prove_shift_router(&rom, &trace.mpc, &alu_a, &r_bit, &r_cyc, &mut pt);
        let mut vt = Transcript::new(b"shift-router");
        let sv_claims = verify_shift_router(&r_bit, &r_cyc, shift_claim, &sproof, &mut vt)
            .expect("honest shift router must verify");
        assert_eq!(sp_claims, sv_claims);
        assert_eq!(
            sv_claims.alu_a_claim,
            eval_words(&alu_a, &sv_claims.r_u, &sv_claims.r_shift_cyc)
        );

        // Tamper test on shift claim
        let mut vt_bad = Transcript::new(b"shift-router");
        assert!(
            verify_shift_router(&r_bit, &r_cyc, shift_claim + Gf128::ONE, &sproof, &mut vt_bad)
                .is_err()
        );

        // --- Store BinaryRouter ---
        let mut spt = Transcript::new(b"store-router");
        let (st_proof, stp_claims) = prove_store_router(
            &rom,
            &trace.mpc,
            &trace.ram_inc,
            &mem_old_copy,
            &rs2_copy,
            &llf,
            &mut spt,
        );
        let mut svt = Transcript::new(b"store-router");
        let stv_claims = verify_store_router(trace.log_cycles, &st_proof, &mut svt)
            .expect("honest store router must verify");
        assert_eq!(stp_claims, stv_claims);
        assert_eq!(
            stv_claims.inc_ram_claim,
            eval_words(&trace.ram_inc, &stv_claims.r_st_bit, &stv_claims.r_st_cyc)
        );
        assert_eq!(
            stv_claims.mem_old_claim,
            eval_words(&mem_old_copy, &stv_claims.r_u, &stv_claims.r_st_cyc_out)
        );
        assert_eq!(
            stv_claims.rs2_claim,
            eval_words(&rs2_copy, &stv_claims.r_u, &stv_claims.r_st_cyc_out)
        );
        for k in 0..3 {
            let bits6 = (0..6)
                .map(|b| Gf128::from_bool((((56 + k) >> b) & 1) != 0))
                .collect::<Vec<_>>();
            assert_eq!(
                stv_claims.low_addr_bit_claims[k],
                eval_words(&llf, &bits6, &stv_claims.r_st_cyc_out)
            );
        }

        // Tamper test on store router
        let mut bad_st = st_proof.clone();
        bad_st.inc_ram_eval += Gf128::ONE;
        let mut svt_bad = Transcript::new(b"store-router");
        assert!(verify_store_router(trace.log_cycles, &bad_st, &mut svt_bad).is_err());
    }

    #[test]
    fn router_zk_roundtrip_and_tamper() {
        use crate::rng::ZkRng;
        let mut rng = ZkRng::from_seed([0x88u8; 32]);
        let ram_base = 0x1000_0000u64;
        let rom_base = 0x1000u64;
        let prog = vec![
            enc(Op::Lui, 10, 0, 0, 0x1000_0000, 0),
            enc(Op::Addi, 1, 0, 0, -5, 0),
            enc(Op::Addi, 2, 0, 0, 0x123, 0),
            enc(Op::Slli, 3, 2, 0, 0, 7),
            enc(Op::Sd, 0, 10, 1, 0, 0),
            enc(Op::Sb, 0, 10, 2, 3, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];
        let image = ProgramImage::new(rom_base, prog);
        let config = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1 << 19,
            stack_top: ram_base + (1 << 19),
            max_cycles: 256,
        };
        let rom = preprocess_rv64i(&image, &config, 16).unwrap();
        let trace = execute_compact(&rom, &[], 64).unwrap();
        let t = trace.num_cycles;

        let mut alu_a = vec![0u64; t];
        let mut shift_out = vec![0u64; t];
        let mut mem_old_copy = vec![0u64; t];
        let mut rs2_copy = vec![0u64; t];
        let mut llf = vec![0u64; t];
        for j in 0..t {
            let w = cycle_witness_words(&rom, &trace, j);
            alu_a[j] = w[0];
            mem_old_copy[j] = w[4];
            rs2_copy[j] = w[5];
            llf[j] = w[6];
            shift_out[j] = w[12];
        }

        let r_bit: Vec<Gf128> = (0..6).map(|i| Gf128(0x300 + i * 23)).collect();
        let r_cyc: Vec<Gf128> = (0..trace.log_cycles)
            .map(|i| Gf128(0x400 + i as u128 * 29))
            .collect();
        let shift_claim = eval_words(&shift_out, &r_bit, &r_cyc);

        let mut ctx = ZkProverCtx::new(2048, 32, &mut rng);
        let cm_zk = ctx.commitment();
        let log_m = ctx.log_m();
        let num_rand = ctx.num_rand_slots;
        let num_prod = ctx.num_prods;

        let mut pt = Transcript::new(b"router-zk");
        pt.absorb_hash(b"zk-aux-cm", &cm_zk);
        let (sent_shift_claim, shift_zv) = ctx.blind_wire(shift_claim, b"shift-in", &mut pt);
        let (sproof, _, szc) = prove_shift_router_inner(
            &rom,
            &trace.mpc,
            &alu_a,
            &r_bit,
            &r_cyc,
            shift_claim,
            Some(&shift_zv.lin),
            Some(&mut ctx),
            &mut pt,
        );
        let szc = szc.unwrap();

        let (st_proof, _, stzc) = prove_store_router_inner(
            &rom,
            &trace.mpc,
            &trace.ram_inc,
            &mem_old_copy,
            &rs2_copy,
            &llf,
            Some(&mut ctx),
            &mut pt,
        );
        let stzc = stzc.unwrap();

        let exp_alu_a = eval_words(&alu_a, &szc.r_u, &szc.r_shift_cyc);
        let eq_sh = eq_table(&szc.r_shift_cyc);
        let eq_lo = eq_table(&szc.r_hlo);
        let eq_hi = eq_table(&szc.r_hhi);
        let exp_qlo: Gf128 = (0..t)
            .map(|j| {
                let e = &rom.entries[trace.mpc[j] as usize];
                eq_sh[j] * rom_q_lo_val(e.shift_op, e.shift_amt, &eq_lo)
            })
            .fold(Gf128::ZERO, |a, b| a + b);
        let exp_qhi: Gf128 = (0..t)
            .map(|j| {
                let e = &rom.entries[trace.mpc[j] as usize];
                eq_sh[j] * rom_q_hi_val(e.shift_op, e.shift_amt, &eq_hi)
            })
            .fold(Gf128::ZERO, |a, b| a + b);
        ctx.assert_eq(&szc.alu_a_zv.lin, &ZkLinear::public(exp_alu_a));
        ctx.assert_eq(&szc.q_lo_zv.lin, &ZkLinear::public(exp_qlo));
        ctx.assert_eq(&szc.q_hi_zv.lin, &ZkLinear::public(exp_qhi));

        let exp_inc = eval_words(&trace.ram_inc, &stzc.r_st_bit, &stzc.r_st_cyc);
        let exp_mem = eval_words(&mem_old_copy, &stzc.r_u, &stzc.r_st_cyc_out);
        let exp_rs2 = eval_words(&rs2_copy, &stzc.r_u, &stzc.r_st_cyc_out);
        ctx.assert_eq(&stzc.inc_ram_zv.lin, &ZkLinear::public(exp_inc));
        ctx.assert_eq(&stzc.mem_old_zv.lin, &ZkLinear::public(exp_mem));
        ctx.assert_eq(&stzc.rs2_zv.lin, &ZkLinear::public(exp_rs2));
        for k in 0..3 {
            let bits6: Vec<Gf128> = (0..6)
                .map(|b| Gf128::from_bool((((56 + k) >> b) & 1) != 0))
                .collect();
            ctx.assert_eq(
                &stzc.low_addr_bit_zvs[k].lin,
                &ZkLinear::public(eval_words(&llf, &bits6, &stzc.r_st_cyc_out)),
            );
        }
        let eq_st = eq_table(&stzc.r_st_cyc_out);
        let eq_h = eq_table(&stzc.r_h);
        let exp_qst: Gf128 = (0..t)
            .map(|j| {
                let e = &rom.entries[trace.mpc[j] as usize];
                eq_st[j] * rom_q_st_val(e.store_kind, &eq_h)
            })
            .fold(Gf128::ZERO, |a, b| a + b);
        ctx.assert_eq(&stzc.q_st_zv.lin, &ZkLinear::public(exp_qst));

        let (sc_masked_inits, zk_products, aux_proof) = ctx.finish(&mut rng, &mut pt);

        let run_verify = |bad_shift: Gf128| -> Result<(), String> {
            let mut vt = Transcript::new(b"router-zk");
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
            let sh_lin = vctx
                .unblind_wire(sent_shift_claim + bad_shift, b"shift-in", &mut vt)
                .map_err(|e| e.to_string())?;
            let (_, vszc) = verify_shift_router_inner(
                &r_bit,
                &r_cyc,
                Gf128::ZERO,
                Some(&sh_lin),
                &sproof,
                Some(&mut vctx),
                &mut vt,
            )
            .map_err(|e| e.to_string())?;
            let vszc = vszc.unwrap();

            let (_, vstzc) = verify_store_router_inner(
                trace.log_cycles,
                &st_proof,
                Some(&mut vctx),
                &mut vt,
            )
            .map_err(|e| e.to_string())?;
            let vstzc = vstzc.unwrap();

            vctx.assert_eq(&vszc.alu_a_lin, &ZkLinear::public(exp_alu_a));
            vctx.assert_eq(&vszc.q_lo_lin, &ZkLinear::public(exp_qlo));
            vctx.assert_eq(&vszc.q_hi_lin, &ZkLinear::public(exp_qhi));

            vctx.assert_eq(&vstzc.inc_ram_lin, &ZkLinear::public(exp_inc));
            vctx.assert_eq(&vstzc.mem_old_lin, &ZkLinear::public(exp_mem));
            vctx.assert_eq(&vstzc.rs2_lin, &ZkLinear::public(exp_rs2));
            for k in 0..3 {
                let bits6: Vec<Gf128> = (0..6)
                    .map(|b| Gf128::from_bool((((56 + k) >> b) & 1) != 0))
                    .collect();
                vctx.assert_eq(
                    &vstzc.low_addr_bit_lins[k],
                    &ZkLinear::public(eval_words(&llf, &bits6, &vstzc.r_st_cyc_out)),
                );
            }
            vctx.assert_eq(&vstzc.q_st_lin, &ZkLinear::public(exp_qst));

            vctx.finish(&aux_proof, &mut vt).map_err(|e| e.to_string())
        };

        run_verify(Gf128::ZERO).expect("ZK Shift + Store routers must verify");
        assert!(run_verify(Gf128::ONE).is_err(), "tampered claim must fail");
    }
}
