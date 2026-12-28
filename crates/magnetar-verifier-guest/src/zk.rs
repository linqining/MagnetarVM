//! `#![no_std]` Zero-Knowledge Magnetar RV64IM verifier parity module (Phase 8B).
//!
//! Feature-gated behind `zk` (enabled by default for host parity & differential tests;
//! disabled via `default-features = false` in `magnetar-recursion-guest` so the
//! bare-metal RV64I ELF stays minimal and within `131,072` B).

use alloc::vec;
use alloc::vec::Vec;

use crate::bus::{TAG_MULDIV};
use crate::field::{
    dot, eq_eval, eq_eval_bool, eq_table, eval_u64_with_eq6, fold_lsb_in_place,
    frobenius_r_prime_and_c, inc_eval, lt_eval, mle_u32_bits, pack32_point_and_scale,
};
use crate::ligerito::{
    GuestLigeritoCommitment,
    GuestLigeritoConfig, GuestLevelProof,
    LIGERITO_MAX_LOG_SIZE, LIGERITO_QUERIES_120BIT,
};
use crate::merkle::{verify_pruned_owned, GuestPrunedMerkleProof, Hash};
#[cfg(not(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk"))))]
use crate::mosaic::{verify_mosaic, GuestBitClaim};
use crate::mosaic::GuestMosaicLayout;
use crate::ntt::GuestBinaryRsCode;
use crate::r1cs::{
    eval_dual_cpu_matrices_with_weights, eval_muldiv_matrices_comb, eval_sha256_at,
    eval_shift_table_at, eval_store_table_at, CoprocMatrixEval, GuestCoprocKind, MULDIV_BIT_EN,
    MULDIV_ROW_LOG_BITS, MULDIV_S1_LOG_ROWS, MULDIV_S2_LOG_ROWS, REG_ADDR_BITS, W_COPROC_CID,
};
#[cfg(not(feature = "verifier_core_only"))]
use crate::r1cs::{eval_blake3_at, eval_keccak_at, eval_uint256_at};
use crate::proof_types::{
    GuestAddrBitsProof, GuestAddrVirtProof, GuestBinaryShoutProof, GuestBinaryTwistProof,
    GuestCommittedRomHeader, GuestCommittedZkProof, GuestCoprocBusHalfProof, GuestCoprocProof,
    GuestDeltaLinkProof, GuestMagnetarMulDivProof, GuestMagnetarPrecompilesProof,
    GuestMulDivProof, GuestOneHotProof, GuestPreprocessedRom, GuestRomOpeningProof,
    GuestShiftRouterProof, GuestSparseInitialRam, GuestStoreRouterProof,
    GuestVirtualSpartanProof,
};
use crate::transcript::{
    eval_poly_monomial, univariate_skip_row_weights, univariate_skip_vanishing_and_deriv,
    verify_sumcheck, verify_sumcheck_rounds_into_slice, GuestSumcheckProof, GuestSumcheckRound,
    S1_REM_LOG_ROWS, S1_SKIP_K, S2_REM_LOG_ROWS, S2_SKIP_K,
};
use crate::vm_verify::{
    committed_rom_digest, compute_coproc_comp_ids,
    eval_sparse_initial_ram_mle, init_magnetar_transcript,
    padded_bc_addr_bits, rom_digest, sparse_initial_ram_digest, GuestCoprocLayout,
    GuestRomOracle, GuestVirtualSpartanBoundaries, TwistConfig, MAX_AV_D, MAX_LOG_CYCLES,
    MEM_CONT_MIN_LOG_ROWS, MEM_CONT_ROW_LOG_BITS, ROM_ROW_LOG_BITS,
};
use crate::{GuestGf128, GuestSha256, GuestTranscript};

pub const LIGERITO_ZK_BLIND_ROWS: usize = 256;
pub const LIGERITO_ZK_MIN_LOG_SIZE: usize = 11;
pub const ZK_SMALL_BLIND_LEN: usize = 256;
pub const ZK_SMALL_LOG_INV_RATE: usize = 3;
pub const ZK_SMALL_POW_BITS: u32 = 22;
pub const ZK_SMALL_QUERIES_120BIT: usize = 145;

// ============================================================================
// Proof Types
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestZkSumcheckProof {
    pub mask_sum: GuestGf128,
    pub masked_rounds: GuestSumcheckProof,
    pub mask_eval: GuestGf128,
}

#[inline]
pub(crate) const fn zk_small_dims(log_m: usize) -> (usize, usize, usize) {
    if log_m <= 11 {
        (9, 8, log_m - 8)
    } else if log_m <= 13 {
        (10, 9, log_m - 9)
    } else {
        (11, 10, log_m - 10)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestZkSmallColSumcheck {
    pub g_sum: GuestGf128,
    pub masked_rounds: GuestSumcheckProof,
    pub z_g: Vec<GuestGf128>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestZkSmallVectorProof {
    pub col_sc: Option<GuestZkSmallColSumcheck>,
    pub s_u: GuestGf128,
    pub m_masked: Vec<GuestGf128>,
    pub m_openings: Vec<GuestGf128>,
    pub m_merkle: GuestPrunedMerkleProof,
    pub u_openings: Vec<GuestGf128>,
    pub pow_nonce: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestBlindedProductProof {
    pub a_blind: GuestGf128,
    pub b_blind: GuestGf128,
    pub c_blind: GuestGf128,
    pub z: GuestGf128,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestLigeritoZkProof {
    pub config: GuestLigeritoConfig,
    pub cm_sc_mask: Hash,
    pub sc_mask_log_m: usize,
    pub col_eval_sc: GuestZkSumcheckProof,
    pub step_sumchecks: Vec<GuestZkSumcheckProof>,
    pub sc_mask_proof: Option<GuestZkSmallVectorProof>,
    pub initial_proof: GuestLevelProof,
    pub initial_s: GuestGf128,
    pub recursive_commitments: Vec<Hash>,
    pub recursive_proofs: Vec<GuestLevelProof>,
    pub recursive_s: Vec<GuestGf128>,
    pub cm_yr_u: Hash,
    pub yr_s_u: GuestGf128,
    pub yr_masked: Vec<GuestGf128>,
    pub final_proof: GuestLevelProof,
    pub yr_u_openings: Vec<GuestGf128>,
    pub yr_u_merkle: GuestPrunedMerkleProof,
}

#[derive(Clone, Debug)]
pub struct GuestMosaicZkSharedProof {
    pub batch_sumcheck: GuestSumcheckProof,
    pub v_g: GuestGf128,
    pub rs_partials: Vec<GuestGf128>,
    pub rs_sumcheck: GuestSumcheckProof,
    pub v_star: GuestGf128,
    pub ligerito_proof: GuestLigeritoZkProof,
}

#[derive(Clone, Debug)]
pub struct GuestMagnetarZkProof {
    pub log_cycles: usize,
    pub commitment: GuestLigeritoCommitment,
    pub cm_zk_aux: Hash,
    pub zk_aux_log_m: usize,
    pub zk_num_rand_slots: usize,
    pub zk_num_prods: usize,
    pub sc_masked_inits: Vec<GuestGf128>,
    pub zk_products: Vec<GuestBlindedProductProof>,
    pub virtual_spartan: GuestVirtualSpartanProof,
    pub reg_twist: GuestBinaryTwistProof,
    pub reg_idx_evals: [GuestGf128; 3],
    pub reg_idx_bits_proof: GuestAddrBitsProof,
    pub ram_twist: GuestBinaryTwistProof,
    pub ram_addr_bits_proof: GuestAddrBitsProof,
    pub shift_router: GuestShiftRouterProof,
    pub store_router: GuestStoreRouterProof,
    pub muldiv: Option<GuestMagnetarMulDivProof>,
    pub precompiles: Option<GuestMagnetarPrecompilesProof>,
    pub bytecode_shout: GuestBinaryShoutProof,
    pub rom_opening: Option<GuestRomOpeningProof>,
    pub mosaic_zk_proof: GuestMosaicZkSharedProof,
    pub zk_aux_proof: GuestZkSmallVectorProof,
}

// ============================================================================
// Mask Polynomials & Shared SmallVectorPCS / Beaver Verifier
// ============================================================================

pub(crate) fn mask_linear_weights_for_sum(num_vars: usize, degree: usize) -> Vec<GuestGf128> {
    let mut w = vec![GuestGf128::ZERO; num_vars * (degree + 1)];
    if num_vars > 0 {
        for j in 1..=degree {
            w[j] = GuestGf128::ONE;
        }
    }
    w
}

pub(crate) fn mask_linear_weights_for_eval(r: &[GuestGf128], degree: usize) -> Vec<GuestGf128> {
    let n = r.len();
    let stride = degree + 1;
    let mut w = vec![GuestGf128::ZERO; n * stride];
    if n == 0 {
        return w;
    }
    let mut suf = GuestGf128::ONE;
    for k in (0..n).rev() {
        let mut pow = suf;
        for j in 0..=degree {
            w[k * stride + j] = pow;
            pow *= r[k];
        }
        suf *= GuestGf128::ONE + r[k];
    }
    w
}

#[derive(Clone, Debug)]
pub(crate) struct GuestZkSmallLinearClaim {
    pub(crate) offset: usize,
    pub(crate) weights: Vec<GuestGf128>,
    pub(crate) value: GuestGf128,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ZkLin {
    pub_offset: GuestGf128,
    start: u32,
    len: u32,
}

impl Default for ZkLin {
    fn default() -> Self {
        Self::ZERO
    }
}

impl ZkLin {
    pub(crate) const ZERO: Self = Self {
        pub_offset: GuestGf128::ZERO,
        start: 0,
        len: 0,
    };

    #[inline(always)]
    pub(crate) const fn public(v: GuestGf128) -> Self {
        Self {
            pub_offset: v,
            start: 0,
            len: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn add_pub(self, delta: GuestGf128) -> Self {
        Self {
            pub_offset: self.pub_offset + delta,
            ..self
        }
    }
}

#[inline(never)]
fn simplify_arena_tail(
    arena_slots: &mut Vec<u32>,
    arena_weights: &mut Vec<GuestGf128>,
    start: usize,
) -> u32 {
    let slots = &mut arena_slots[start..];
    let weights = &mut arena_weights[start..];
    let n = slots.len();
    if n > 1 {
        // Small insertion sort by slot avoids pulling in 3+ KiB of `core::slice::sort`
        // (quicksort/heapsort/ipnsort) in bare-metal RV64I verifier builds.
        for i in 1..n {
            if slots[i - 1] > slots[i] {
                let cur_s = slots[i];
                let cur_w = weights[i];
                let mut j = i;
                while j > 0 && slots[j - 1] > cur_s {
                    slots[j] = slots[j - 1];
                    weights[j] = weights[j - 1];
                    j -= 1;
                }
                slots[j] = cur_s;
                weights[j] = cur_w;
            }
        }
    }
    let mut write = 0usize;
    for read in 0..n {
        let s = slots[read];
        let w = weights[read];
        if w.is_zero() {
            continue;
        }
        if write > 0 && slots[write - 1] == s {
            weights[write - 1] += w;
            if weights[write - 1].is_zero() {
                write -= 1;
            }
        } else {
            slots[write] = s;
            weights[write] = w;
            write += 1;
        }
    }
    arena_slots.truncate(start + write);
    arena_weights.truncate(start + write);
    write as u32
}

pub(crate) fn verify_masked_sumcheck(
    proof: &GuestZkSumcheckProof,
    initial_claim: GuestGf128,
    num_rounds: usize,
    max_degree: usize,
    transcript: &mut GuestTranscript,
) -> Option<(Vec<GuestGf128>, GuestGf128, GuestGf128)> {
    transcript.absorb_gf128(b"zk-sc-mask-sum", proof.mask_sum);
    let rho = transcript.challenge_nonzero();
    let masked_init = initial_claim + rho * proof.mask_sum;
    let (challenges, masked_final) = verify_sumcheck(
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

fn verify_small_vec_prefix(
    cm_m: &Hash,
    log_m: usize,
    nclaims: usize,
    proof: &GuestZkSmallVectorProof,
    transcript: &mut GuestTranscript,
) -> Result<(usize, usize, usize, usize), &'static str> {
    if !(9..=22).contains(&log_m) {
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
    transcript.absorb_u64(b"zk-small-nclaims", nclaims as u64);
    Ok((m, log_r, log_data, log_k))
}

#[inline(never)]
fn verify_pruned_gf128_joint_rows(
    cm: &Hash,
    log_block: usize,
    queries: &[usize],
    m_openings: &[GuestGf128],
    m_row_len: usize,
    u_openings: &[GuestGf128],
    u_row_len: usize,
    merkle: &GuestPrunedMerkleProof,
) -> bool {
    let mut hashes = Vec::with_capacity(queries.len());
    let mut row_buf = vec![GuestGf128::ZERO; m_row_len + u_row_len];
    let mut m_off = 0usize;
    let mut u_off = 0usize;
    for _ in 0..queries.len() {
        row_buf[..m_row_len].copy_from_slice(&m_openings[m_off..m_off + m_row_len]);
        row_buf[m_row_len..].copy_from_slice(&u_openings[u_off..u_off + u_row_len]);
        let mut h = [0u8; 32];
        crate::ligerito::hash_gf128_row_leaf_into(&row_buf, &mut h);
        hashes.push(h);
        m_off += m_row_len;
        u_off += u_row_len;
    }
    verify_pruned_owned(cm, log_block, queries, hashes, merkle)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verify_weighted_2d(
    cm_m: &Hash,
    log_r: usize,
    log_data: usize,
    log_k: usize,
    v_comb: GuestGf128,
    proof: &GuestZkSmallVectorProof,
    transcript: &mut GuestTranscript,
    build_w_fold: &mut dyn FnMut(&[GuestGf128]) -> Vec<GuestGf128>,
) -> Result<(), &'static str> {
    let r = 1usize << log_r;
    let d = 1usize << log_data;
    let k = 1usize << log_k;
    let log_block = log_r + ZK_SMALL_LOG_INV_RATE;
    let rs = GuestBinaryRsCode::new(log_r, log_block);

    let u_row_len = if log_k == 0 { 1 } else { 3 };
    let (target_inner, zeta, eta, r_c, sc_opt) = if log_k == 0 {
        if proof.col_sc.is_some() {
            return Err("ZkSmallVectorPcs unexpected col_sc for log_k == 0");
        }
        transcript.absorb_gf128(b"zk-small-su", proof.s_u);
        let zeta = transcript.challenge_nonzero();
        transcript.absorb_gf128_slice(b"zk-small-zm", &proof.m_masked);
        (v_comb, zeta, GuestGf128::ZERO, Vec::new(), None)
    } else {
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
        (masked_final + lambda_g * sc.g_sum, zeta, eta, r_c, Some((sc, rho, lambda_g)))
    };

    if !transcript.verify_pow(proof.pow_nonce, ZK_SMALL_POW_BITS) {
        return Err("ZkSmallVectorPcs invalid PoW nonce");
    }
    let queries = transcript.challenge_distinct_queries(rs.block_len(), ZK_SMALL_QUERIES_120BIT);
    if proof.m_openings.len() != queries.len() * k || proof.u_openings.len() != queries.len() * u_row_len {
        return Err("ZkSmallVectorPcs query opening count mismatch");
    }
    if !verify_pruned_gf128_joint_rows(
        cm_m,
        log_block,
        &queries,
        &proof.m_openings,
        k,
        &proof.u_openings,
        u_row_len,
        &proof.m_merkle,
    ) {
        return Err("ZkSmallVectorPcs m Merkle verification failed");
    }

    let eq_rc = eq_table(&r_c);
    let w_fold = build_w_fold(&eq_rc);
    let got_inner = dot(&proof.m_masked[ZK_SMALL_BLIND_LEN..ZK_SMALL_BLIND_LEN + d], &w_fold);

    let z_comb_buf: Vec<GuestGf128>;
    let z_slice: &[GuestGf128] = if let Some((sc, rho, lambda_g)) = sc_opt {
        let w_gsum = mask_linear_weights_for_sum(log_k, 2);
        let w_geval = mask_linear_weights_for_eval(&r_c, 2);
        let mut w_g = Vec::with_capacity(w_gsum.len());
        for (&ws, &we) in w_gsum.iter().zip(&w_geval) {
            let mut ls = ws;
            crate::sys_gf128_mul(&mut ls.0, &lambda_g.0);
            let mut re = we;
            crate::sys_gf128_mul(&mut re.0, &rho.0);
            w_g.push(ls + re);
        }
        let got_g = dot(&sc.z_g[ZK_SMALL_BLIND_LEN..ZK_SMALL_BLIND_LEN + w_g.len()], &w_g);
        if got_inner + got_g != target_inner + zeta * proof.s_u {
            return Err("ZkSmallVectorPcs combined inner product mismatch");
        }
        let mut zc = vec![GuestGf128::ZERO; r];
        let eta16 = [eta.0; 16];
        let mut prod16 = [[0u64; 2]; 16];
        let mut i = 0usize;
        while i + 16 <= r {
            unsafe {
                crate::sys_gf128_mul16_ptr(
                    prod16.as_mut_ptr(),
                    sc.z_g.as_ptr().add(i) as *const [u64; 2],
                    eta16.as_ptr(),
                );
            }
            for j in 0..16 {
                zc[i + j] = proof.m_masked[i + j] + GuestGf128(prod16[j]);
            }
            i += 16;
        }
        while i < r {
            let mut ez = sc.z_g[i];
            crate::sys_gf128_mul(&mut ez.0, &eta.0);
            zc[i] = proof.m_masked[i] + ez;
            i += 1;
        }
        z_comb_buf = zc;
        &z_comb_buf
    } else {
        if got_inner != target_inner + zeta * proof.s_u {
            return Err("ZkSmallVectorPcs inner product mismatch");
        }
        &proof.m_masked
    };

    let cw_vals = rs.eval_at_queries(z_slice, &queries);
    let nq = cw_vals.len();
    let mut m_folds = vec![GuestGf128::ZERO; nq];
    if k == 1 {
        m_folds.copy_from_slice(&proof.m_openings[..nq]);
    } else if k == 8 {
        let mut eq2 = [[0u64; 2]; 16];
        for j in 0..8 {
            eq2[j] = eq_rc[j].0;
            eq2[8 + j] = eq_rc[j].0;
        }
        let mut prod16 = [[0u64; 2]; 16];
        let mut i = 0usize;
        while i + 2 <= nq {
            unsafe {
                crate::sys_gf128_mul16_ptr(
                    prod16.as_mut_ptr(),
                    proof.m_openings.as_ptr().add(i * 8) as *const [u64; 2],
                    eq2.as_ptr(),
                );
            }
            let mut s0 = [0u64; 2];
            let mut s1 = [0u64; 2];
            for j in 0..8 {
                s0[0] ^= prod16[j][0];
                s0[1] ^= prod16[j][1];
                s1[0] ^= prod16[8 + j][0];
                s1[1] ^= prod16[8 + j][1];
            }
            m_folds[i] = GuestGf128(s0);
            m_folds[i + 1] = GuestGf128(s1);
            i += 2;
        }
        while i < nq {
            m_folds[i] = dot(&proof.m_openings[i * 8..(i + 1) * 8], &eq_rc);
            i += 1;
        }
    } else {
        for (i, dst) in m_folds.iter_mut().enumerate() {
            *dst = dot(&proof.m_openings[i * k..(i + 1) * k], &eq_rc);
        }
    }

    let zeta16 = [zeta.0; 16];
    let eta16 = [eta.0; 16];
    let mut in_a = [[0u64; 2]; 16];
    let mut prod_a = [[0u64; 2]; 16];
    let mut in_b = [[0u64; 2]; 16];
    let mut prod_b = [[0u64; 2]; 16];
    let mut base = 0usize;
    while base < nq {
        let cnt = (nq - base).min(16);
        for j in 0..cnt {
            in_a[j] = proof.u_openings[(base + j) * u_row_len].0;
        }
        for j in cnt..16 {
            in_a[j] = [0, 0];
        }
        unsafe {
            crate::sys_gf128_mul16_ptr(prod_a.as_mut_ptr(), in_a.as_ptr(), zeta16.as_ptr());
        }
        if sc_opt.is_some() {
            for j in 0..cnt {
                in_b[j] = proof.u_openings[(base + j) * u_row_len + 2].0;
            }
            for j in cnt..16 {
                in_b[j] = [0, 0];
            }
            unsafe {
                crate::sys_gf128_mul16_ptr(prod_b.as_mut_ptr(), in_b.as_ptr(), zeta16.as_ptr());
            }
            for j in 0..cnt {
                let u1 = proof.u_openings[(base + j) * u_row_len + 1].0;
                in_b[j] = [u1[0] ^ prod_b[j][0], u1[1] ^ prod_b[j][1]];
            }
            unsafe {
                crate::sys_gf128_mul16_ptr(prod_b.as_mut_ptr(), in_b.as_ptr(), eta16.as_ptr());
            }
            for j in 0..cnt {
                let rhs = (m_folds[base + j] + GuestGf128(prod_a[j])) + GuestGf128(prod_b[j]);
                if cw_vals[base + j] != rhs {
                    return Err("ZkSmallVectorPcs RS consistency check failed");
                }
            }
        } else {
            for j in 0..cnt {
                let rhs = m_folds[base + j] + GuestGf128(prod_a[j]);
                if cw_vals[base + j] != rhs {
                    return Err("ZkSmallVectorPcs RS consistency check failed");
                }
            }
        }
        base += cnt;
    }
    Ok(())
}

pub(crate) fn verify_small_linear_claims(
    cm_m: &Hash,
    log_m: usize,
    claims: &[GuestZkSmallLinearClaim],
    proof: &GuestZkSmallVectorProof,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    let (m, log_r, log_data, log_k) =
        verify_small_vec_prefix(cm_m, log_m, claims.len(), proof, transcript)?;
    for c in claims {
        if c.offset
            .checked_add(c.weights.len())
            .and_then(|e| e.checked_add(ZK_SMALL_BLIND_LEN))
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
    let mut v_comb = GuestGf128::ZERO;
    for (c, &lam) in claims.iter().zip(&lambdas) {
        let mut prod = c.value;
        crate::sys_gf128_mul(&mut prod.0, &lam.0);
        v_comb += prod;
    }

    verify_weighted_2d(
        cm_m,
        log_r,
        log_data,
        log_k,
        v_comb,
        proof,
        transcript,
        &mut |eq_rc| {
            let mut w_fold = vec![GuestGf128::ZERO; d];
            for (c, &lam) in claims.iter().zip(&lambdas) {
                if lam.is_zero() {
                    continue;
                }
                for (j, &wj) in c.weights.iter().enumerate() {
                    let slot = c.offset + j;
                    let col = slot >> log_data;
                    let row = slot & d_mask;
                    let mut p = lam;
                    crate::sys_gf128_mul(&mut p.0, &eq_rc[col].0);
                    crate::sys_gf128_mul(&mut p.0, &wj.0);
                    w_fold[row] += p;
                }
            }
            w_fold
        },
    )
}

fn verify_sparse_arena_claims(
    cm_m: &Hash,
    log_m: usize,
    claims: &[ZkLin],
    arena_slots: &[u32],
    arena_weights: &[GuestGf128],
    proof: &GuestZkSmallVectorProof,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    let (m, log_r, log_data, log_k) =
        verify_small_vec_prefix(cm_m, log_m, claims.len(), proof, transcript)?;
    let mut h = GuestSha256::new();
    h.update(b"zk-small-sparse-claims-v1");
    #[repr(C, align(8))]
    struct HashBuf([u8; 256]);
    let mut hbuf = HashBuf([0u8; 256]);
    let mut hpos = 0usize;
    let max_slot = m - ZK_SMALL_BLIND_LEN;
    for c in claims {
        let s0 = c.start as usize;
        let s1 = s0 + c.len as usize;
        let t_slots = &arena_slots[s0..s1];
        let t_weights = &arena_weights[s0..s1];
        if hpos + 8 > 256 {
            h.update(&hbuf.0[..hpos]);
            hpos = 0;
        }
        hbuf.0[hpos..hpos + 8].copy_from_slice(&(t_slots.len() as u64).to_le_bytes());
        hpos += 8;
        for (&slot, &w) in t_slots.iter().zip(t_weights) {
            if (slot as usize) >= max_slot {
                return Err("ZkSmallVectorPcs sparse claim slot exceeds m");
            }
            if hpos + 20 > 256 {
                h.update(&hbuf.0[..hpos]);
                hpos = 0;
            }
            hbuf.0[hpos..hpos + 4].copy_from_slice(&slot.to_le_bytes());
            hbuf.0[hpos + 4..hpos + 12].copy_from_slice(&w.0[0].to_le_bytes());
            hbuf.0[hpos + 12..hpos + 20].copy_from_slice(&w.0[1].to_le_bytes());
            hpos += 20;
        }
        if hpos + 16 > 256 {
            h.update(&hbuf.0[..hpos]);
            hpos = 0;
        }
        hbuf.0[hpos..hpos + 8].copy_from_slice(&c.pub_offset.0[0].to_le_bytes());
        hbuf.0[hpos + 8..hpos + 16].copy_from_slice(&c.pub_offset.0[1].to_le_bytes());
        hpos += 16;
    }
    if hpos > 0 {
        h.update(&hbuf.0[..hpos]);
    }
    let claims_h = h.finalize();
    transcript.absorb_hash(b"zk-small-claims-h", &claims_h);
    let lambdas = transcript.challenge_vec(claims.len());

    let d = 1usize << log_data;
    let d_mask = d - 1;
    let mut v_comb = GuestGf128::ZERO;
    for (c, &lam) in claims.iter().zip(&lambdas) {
        if !c.pub_offset.is_zero() {
            let mut prod = c.pub_offset;
            crate::sys_gf128_mul(&mut prod.0, &lam.0);
            v_comb += prod;
        }
    }

    verify_weighted_2d(
        cm_m,
        log_r,
        log_data,
        log_k,
        v_comb,
        proof,
        transcript,
        &mut |eq_rc| {
            let mut w_fold = vec![GuestGf128::ZERO; d];
            let mut b_rows = [0usize; 16];
            let mut b_lhs = [[0u64; 2]; 16];
            let mut b_rhs = [[0u64; 2]; 16];
            let mut b_prod = [[0u64; 2]; 16];
            let mut b_cnt = 0usize;
            for (c, &lam) in claims.iter().zip(&lambdas) {
                if lam.is_zero() {
                    continue;
                }
                let s0 = c.start as usize;
                let s1 = s0 + c.len as usize;
                let t_slots = &arena_slots[s0..s1];
                let t_weights = &arena_weights[s0..s1];
                let mut last_col = usize::MAX;
                let mut lam_eq = GuestGf128::ZERO;
                for (&slot, &w) in t_slots.iter().zip(t_weights) {
                    let su = slot as usize;
                    let col = su >> log_data;
                    let row = su & d_mask;
                    if col != last_col {
                        last_col = col;
                        lam_eq = lam;
                        crate::sys_gf128_mul(&mut lam_eq.0, &eq_rc[col].0);
                    }
                    if w == GuestGf128::ONE {
                        w_fold[row] += lam_eq;
                    } else {
                        b_rows[b_cnt] = row;
                        b_lhs[b_cnt] = lam_eq.0;
                        b_rhs[b_cnt] = w.0;
                        b_cnt += 1;
                        if b_cnt == 16 {
                            unsafe {
                                crate::sys_gf128_mul16_ptr(
                                    b_prod.as_mut_ptr(),
                                    b_lhs.as_ptr(),
                                    b_rhs.as_ptr(),
                                );
                            }
                            for j in 0..16 {
                                w_fold[b_rows[j]] += GuestGf128(b_prod[j]);
                            }
                            b_cnt = 0;
                        }
                    }
                }
            }
            if b_cnt > 0 {
                for j in b_cnt..16 {
                    b_lhs[j] = [0, 0];
                    b_rhs[j] = [0, 0];
                }
                unsafe {
                    crate::sys_gf128_mul16_ptr(
                        b_prod.as_mut_ptr(),
                        b_lhs.as_ptr(),
                        b_rhs.as_ptr(),
                    );
                }
                for j in 0..b_cnt {
                    w_fold[b_rows[j]] += GuestGf128(b_prod[j]);
                }
            }
            w_fold
        },
    )
}

// ============================================================================
// GuestZkVerifierCtx (SoA bump-arena linear handles, zero Drop glue)
// ============================================================================

pub(crate) struct GuestZkVerifierCtx<'a> {
    cm_zk_aux: Hash,
    log_m: usize,
    num_rand_slots: usize,
    next_rand: usize,
    num_prods: usize,
    next_prod: usize,
    sc_masked_inits: &'a [GuestGf128],
    next_sc: usize,
    products: &'a [GuestBlindedProductProof],
    arena_slots: Vec<u32>,
    arena_weights: Vec<GuestGf128>,
    claims: Vec<ZkLin>,
}

impl<'a> GuestZkVerifierCtx<'a> {
    #[inline(never)]
    pub(crate) fn new(
        cm_zk_aux: Hash,
        log_m: usize,
        num_rand_slots: usize,
        num_prods: usize,
        sc_masked_inits: &'a [GuestGf128],
        products: &'a [GuestBlindedProductProof],
    ) -> Result<Self, &'static str> {
        let prods_slots = num_prods.checked_mul(6).ok_or("zk_aux num_prods overflow")?;
        let needed = ZK_SMALL_BLIND_LEN
            .checked_add(num_rand_slots)
            .and_then(|x| x.checked_add(prods_slots))
            .ok_or("zk_aux size overflow")?;
        let expected_m = needed.max(512).next_power_of_two();
        if !(9..=22).contains(&log_m)
            || (1usize << log_m) != expected_m
            || products.len() > num_prods
        {
            return Err("invalid zk_aux log_m or capacity");
        }
        let arena_cap = num_rand_slots
            .saturating_mul(3)
            .saturating_add(products.len().saturating_mul(16))
            .max(512)
            .min(65535);
        let claims_cap = sc_masked_inits
            .len()
            .saturating_add(products.len().saturating_mul(5))
            .saturating_add(256)
            .min(8192);
        Ok(Self {
            cm_zk_aux,
            log_m,
            num_rand_slots,
            next_rand: 0,
            num_prods,
            next_prod: 0,
            sc_masked_inits,
            next_sc: 0,
            products,
            arena_slots: Vec::with_capacity(arena_cap),
            arena_weights: Vec::with_capacity(arena_cap),
            claims: Vec::with_capacity(claims_cap),
        })
    }

    #[inline(never)]
    fn alloc_rand(&mut self, len: usize) -> Result<usize, &'static str> {
        let start = self.next_rand;
        let end = start
            .checked_add(len)
            .ok_or("zk_aux rand allocation overflow")?;
        if end > self.num_rand_slots {
            return Err("zk_aux random budget exceeded");
        }
        self.next_rand = end;
        Ok(start)
    }

    #[inline(always)]
    fn push_term(&mut self, slot: u32, weight: GuestGf128) {
        self.arena_slots.push(slot);
        self.arena_weights.push(weight);
    }

    #[inline(never)]
    fn push_blinded(&mut self, v_blind: GuestGf128, mask_slot: u32) -> ZkLin {
        let start = self.arena_slots.len() as u32;
        self.push_term(mask_slot, GuestGf128::ONE);
        ZkLin {
            pub_offset: v_blind,
            start,
            len: 1,
        }
    }

    #[inline(never)]
    pub(crate) fn lin_scale(&mut self, lin: ZkLin, k: GuestGf128) -> ZkLin {
        if k.is_zero() {
            return ZkLin::ZERO;
        }
        if k == GuestGf128::ONE {
            return lin;
        }
        self.lin_comb(GuestGf128::ZERO, &[(lin, k)])
    }

    #[inline(never)]
    pub(crate) fn lin_comb(&mut self, mut pub_offset: GuestGf128, pairs: &[(ZkLin, GuestGf128)]) -> ZkLin {
        let start = self.arena_slots.len();
        let mut non_empty = 0usize;
        for &(lin, k) in pairs {
            if k.is_zero() {
                continue;
            }
            if k == GuestGf128::ONE {
                pub_offset += lin.pub_offset;
                if lin.len > 0 {
                    non_empty += 1;
                    let lstart = lin.start as usize;
                    let lend = lstart + lin.len as usize;
                    self.arena_slots.extend_from_within(lstart..lend);
                    self.arena_weights.extend_from_within(lstart..lend);
                }
            } else {
                let mut po = lin.pub_offset;
                crate::sys_gf128_mul(&mut po.0, &k.0);
                pub_offset += po;
                if lin.len > 0 {
                    non_empty += 1;
                    let lstart = lin.start as usize;
                    for idx in lstart..lstart + lin.len as usize {
                        let s = self.arena_slots[idx];
                        let mut w = self.arena_weights[idx];
                        crate::sys_gf128_mul(&mut w.0, &k.0);
                        self.push_term(s, w);
                    }
                }
            }
        }
        let len = if non_empty <= 1 {
            (self.arena_slots.len() - start) as u32
        } else {
            simplify_arena_tail(&mut self.arena_slots, &mut self.arena_weights, start)
        };
        ZkLin {
            pub_offset,
            start: start as u32,
            len,
        }
    }

    #[inline(never)]
    pub(crate) fn lin_sum(&mut self, pub_offset: GuestGf128, lins: &[ZkLin]) -> ZkLin {
        let mut pairs = [(ZkLin::ZERO, GuestGf128::ZERO); 6];
        for (i, &lin) in lins.iter().enumerate() {
            pairs[i] = (lin, GuestGf128::ONE);
        }
        self.lin_comb(pub_offset, &pairs[..lins.len()])
    }

    #[inline(never)]
    pub(crate) fn assert_eq(&mut self, lhs: ZkLin, rhs: ZkLin) {
        self.assert_eq_scaled(lhs, rhs, GuestGf128::ONE);
    }

    #[inline(never)]
    pub(crate) fn assert_eq_scaled(&mut self, lhs: ZkLin, rhs: ZkLin, scale: GuestGf128) {
        let c = self.lin_comb(GuestGf128::ZERO, &[(lhs, GuestGf128::ONE), (rhs, scale)]);
        self.claims.push(c);
    }

    #[inline(never)]
    pub(crate) fn verify_sumcheck_rounds_slice(
        &mut self,
        rounds: &[GuestSumcheckRound],
        init_lin: ZkLin,
        degree: usize,
        r_out: &mut [GuestGf128],
        transcript: &mut GuestTranscript,
    ) -> Result<ZkLin, &'static str> {
        let num_vars = r_out.len();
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

        let start = self.arena_slots.len();
        if init_lin.len > 0 {
            let lstart = init_lin.start as usize;
            let lend = lstart + init_lin.len as usize;
            self.arena_slots.extend_from_within(lstart..lend);
            self.arena_weights.extend_from_within(lstart..lend);
        }
        for j in 1..=degree {
            self.push_term((mask_slot + j) as u32, rho);
        }
        let slen = simplify_arena_tail(&mut self.arena_slots, &mut self.arena_weights, start);
        self.claims.push(ZkLin {
            pub_offset: init_lin.pub_offset + masked_init,
            start: start as u32,
            len: slen,
        });

        let masked_final = verify_sumcheck_rounds_into_slice(
            rounds,
            masked_init,
            degree,
            r_out,
            transcript,
        )
        .ok_or("masked sumcheck round verification failed")?;

        let eval_w = mask_linear_weights_for_eval(r_out, degree);
        let rstart = self.arena_slots.len();
        for (i, &w) in eval_w.iter().enumerate() {
            let rw = rho * w;
            if !rw.is_zero() {
                self.push_term((mask_slot + i) as u32, rw);
            }
        }
        let rlen = (self.arena_slots.len() - rstart) as u32;
        Ok(ZkLin {
            pub_offset: masked_final,
            start: rstart as u32,
            len: rlen,
        })
    }

    #[inline(never)]
    pub(crate) fn verify_sumcheck_slice(
        &mut self,
        proof: &GuestSumcheckProof,
        init_lin: ZkLin,
        degree: usize,
        r_out: &mut [GuestGf128],
        transcript: &mut GuestTranscript,
    ) -> Result<ZkLin, &'static str> {
        self.verify_sumcheck_rounds_slice(&proof.rounds, init_lin, degree, r_out, transcript)
    }

    /// Verify a Quotient Univariate-Skip zero-sumcheck in ZK mode (`1` blinded quotient round
    /// of degree `2^skip_k - 2` followed by `rem_rounds` standard masked multilinear rounds).
    #[inline(never)]
    pub(crate) fn verify_univariate_skip_sumcheck(
        &mut self,
        proof: &GuestSumcheckProof,
        skip_k: usize,
        rem_rounds: usize,
        degree: usize,
        r_hi_out: &mut Vec<GuestGf128>,
        transcript: &mut GuestTranscript,
    ) -> Result<(GuestGf128, ZkLin), &'static str> {
        let h_len = (1usize << skip_k) - 1;
        if proof.rounds.len() != 1 + rem_rounds || proof.rounds[0].coeffs.len() != h_len {
            return Err("invalid univariate-skip proof shape");
        }
        let h_slot = self.alloc_rand(h_len)?;
        let h_sent = &proof.rounds[0].coeffs;
        transcript.absorb_gf128_slice(b"uskip-h", h_sent);
        let r_uni = transcript.challenge_gf128();
        let (z_eval, _) = univariate_skip_vanishing_and_deriv(skip_k, r_uni);
        let h_sent_eval = eval_poly_monomial(h_sent, r_uni);
        let pub_offset = z_eval * h_sent_eval;

        let q0_start = self.arena_slots.len();
        let mut r_pow = GuestGf128::ONE;
        for d in 0..h_len {
            let w = z_eval * r_pow;
            if !w.is_zero() {
                self.push_term((h_slot + d) as u32, w);
            }
            crate::sys_gf128_mul(&mut r_pow.0, &r_uni.0);
        }
        let q0_len = (self.arena_slots.len() - q0_start) as u32;
        let q0_lin = ZkLin {
            pub_offset,
            start: q0_start as u32,
            len: q0_len,
        };

        r_hi_out.resize(rem_rounds, GuestGf128::ZERO);
        let final_lin = self.verify_sumcheck_rounds_slice(
            &proof.rounds[1..],
            q0_lin,
            degree,
            r_hi_out,
            transcript,
        )?;
        Ok((r_uni, final_lin))
    }

    #[inline(never)]
    pub(crate) fn verify_sumcheck_into(
        &mut self,
        proof: &GuestSumcheckProof,
        init_lin: ZkLin,
        num_vars: usize,
        degree: usize,
        r_out: &mut Vec<GuestGf128>,
        transcript: &mut GuestTranscript,
    ) -> Result<ZkLin, &'static str> {
        r_out.resize(num_vars, GuestGf128::ZERO);
        self.verify_sumcheck_slice(proof, init_lin, degree, r_out, transcript)
    }

    #[inline(never)]
    pub(crate) fn unblind_wire(
        &mut self,
        v_blind: GuestGf128,
        label: &[u8],
        transcript: &mut GuestTranscript,
    ) -> Result<ZkLin, &'static str> {
        let slot = self.alloc_rand(1)? as u32;
        transcript.absorb_gf128(label, v_blind);
        Ok(self.push_blinded(v_blind, slot))
    }

    #[inline(never)]
    pub(crate) fn unblind_into(
        &mut self,
        dst: &mut [ZkLin],
        v_blinds: &[GuestGf128],
        label: &[u8],
        transcript: &mut GuestTranscript,
    ) -> Result<(), &'static str> {
        if dst.len() != v_blinds.len() {
            return Err("unblind_array length mismatch");
        }
        let base = self.alloc_rand(v_blinds.len())? as u32;
        transcript.absorb_gf128_slice(label, v_blinds);
        for (i, d) in dst.iter_mut().enumerate() {
            *d = self.push_blinded(v_blinds[i], base + i as u32);
        }
        Ok(())
    }

    #[inline(always)]
    fn unblind_array<const K: usize>(
        &mut self,
        v_blinds: &[GuestGf128],
        label: &[u8],
        transcript: &mut GuestTranscript,
    ) -> Result<[ZkLin; K], &'static str> {
        let mut out = [ZkLin::ZERO; K];
        self.unblind_into(&mut out, v_blinds, label, transcript)?;
        Ok(out)
    }

    #[inline(never)]
    fn verify_product_core(
        &mut self,
        a_lin: ZkLin,
        b_lin_opt: Option<ZkLin>,
        transcript: &mut GuestTranscript,
    ) -> Result<ZkLin, &'static str> {
        if self.next_prod >= self.num_prods || self.next_prod >= self.products.len() {
            return Err("missing zk_product entry");
        }
        let pidx = self.next_prod;
        self.next_prod += 1;
        let off = (self.num_rand_slots + 6 * pidx) as u32;
        let p = &self.products[pidx];

        transcript.absorb_gf128_slice(b"zk-prod", &[p.a_blind, p.b_blind, p.c_blind]);
        let e = transcript.challenge_nonzero();

        let a_handle = self.push_blinded(p.a_blind, off);
        self.assert_eq(a_lin, a_handle);
        if let Some(b_lin) = b_lin_opt {
            let b_handle = self.push_blinded(p.b_blind, off + 1);
            self.assert_eq(b_lin, b_handle);
        }

        let s1 = self.arena_slots.len() as u32;
        self.arena_slots.extend_from_slice(&[off, off + 3]);
        self.arena_weights
            .extend_from_slice(&[e, GuestGf128::ONE]);
        self.claims.push(ZkLin {
            pub_offset: p.z,
            start: s1,
            len: 2,
        });

        let s2 = self.arena_slots.len() as u32;
        self.arena_slots
            .extend_from_slice(&[off + 1, off + 2, off + 4]);
        self.arena_weights
            .extend_from_slice(&[p.z, e, GuestGf128::ONE]);
        self.claims.push(ZkLin {
            pub_offset: GuestGf128::ZERO,
            start: s2,
            len: 3,
        });

        let s3 = self.arena_slots.len() as u32;
        self.arena_slots
            .extend_from_slice(&[off, off + 1, off + 2, off + 5]);
        self.arena_weights.extend_from_slice(&[
            p.b_blind,
            p.a_blind,
            GuestGf128::ONE,
            GuestGf128::ONE,
        ]);
        self.claims.push(ZkLin {
            pub_offset: p.a_blind * p.b_blind + p.c_blind,
            start: s3,
            len: 4,
        });

        Ok(self.push_blinded(p.c_blind, off + 5))
    }

    #[inline(always)]
    pub(crate) fn verify_product(
        &mut self,
        a_lin: ZkLin,
        b_lin: ZkLin,
        transcript: &mut GuestTranscript,
    ) -> Result<ZkLin, &'static str> {
        self.verify_product_core(a_lin, Some(b_lin), transcript)
    }

    #[inline(never)]
    pub(crate) fn verify_nonzero(
        &mut self,
        a_lin: ZkLin,
        transcript: &mut GuestTranscript,
    ) -> Result<(), &'static str> {
        let c_handle = self.verify_product_core(a_lin, None, transcript)?;
        self.assert_eq(c_handle, ZkLin::public(GuestGf128::ONE));
        Ok(())
    }

    pub(crate) fn alloc_rand_slots(&mut self, count: usize) -> Result<usize, &'static str> {
        self.alloc_rand(count)
    }

    pub(crate) fn push_shifted_linear_claim(
        &mut self,
        base_slot: usize,
        claim: &GuestZkSmallLinearClaim,
    ) {
        let start = self.arena_slots.len() as u32;
        let mut len = 0u32;
        for (i, &w) in claim.weights.iter().enumerate() {
            if !w.is_zero() {
                self.arena_slots.push((base_slot + claim.offset + i) as u32);
                self.arena_weights.push(w);
                len += 1;
            }
        }
        self.claims.push(ZkLin {
            pub_offset: claim.value,
            start,
            len,
        });
    }

    #[inline(never)]
    pub(crate) fn finish(
        &self,
        aux_proof: &GuestZkSmallVectorProof,
        transcript: &mut GuestTranscript,
    ) -> Result<(), &'static str> {
        if self.next_sc != self.sc_masked_inits.len() {
            return Err("unused sc_masked_inits entries");
        }
        if self.next_prod != self.products.len() {
            return Err("unused zk_products entries");
        }
        verify_sparse_arena_claims(
            &self.cm_zk_aux,
            self.log_m,
            &self.claims,
            &self.arena_slots,
            &self.arena_weights,
            aux_proof,
            transcript,
        )
    }
}

// ============================================================================
// ZK-Ligerito & ZK-MosaicPCS
// ============================================================================

pub fn ligerito_config_for_log_size_zk(log_size: usize) -> Result<GuestLigeritoConfig, &'static str> {
    if !(LIGERITO_ZK_MIN_LOG_SIZE..=LIGERITO_MAX_LOG_SIZE).contains(&log_size) {
        return Err("ZK-Ligerito log_size out of range");
    }
    let initial_k = if log_size >= 24 {
        6
    } else if log_size >= 22 {
        5
    } else if log_size >= 18 || log_size == 15 || log_size == 16 {
        4
    } else if log_size == 17 || log_size == 14 || log_size == 13 {
        3
    } else {
        2
    };
    let initial_log_m = log_size - initial_k;
    let target_last = if log_size <= 23 { 8 } else { 10 };

    let rem = initial_log_m - target_last;
    let steps = (rem + 3) / 4;
    let base = rem / steps;
    let extra = rem % steps;
    let mut log_dims = Vec::with_capacity(steps);
    let mut ks = Vec::with_capacity(steps);
    let mut cur = initial_log_m;
    for s in 0..steps {
        let k = base + usize::from(s < extra);
        let next_m = cur - k;
        log_dims.push(next_m);
        ks.push(k);
        cur = next_m;
    }

    Ok(GuestLigeritoConfig {
        log_size,
        initial_log_m,
        initial_k,
        log_dims,
        ks,
        num_queries: LIGERITO_QUERIES_120BIT,
    })
}

#[inline(never)]
pub(crate) fn push_sc_mask_claims(
    sc_claims: &mut Vec<GuestZkSmallLinearClaim>,
    mask_off: &mut usize,
    chal: &[GuestGf128],
    sc: &GuestZkSumcheckProof,
) {
    let k = chal.len();
    sc_claims.push(GuestZkSmallLinearClaim {
        offset: *mask_off,
        weights: mask_linear_weights_for_sum(k, 2),
        value: sc.mask_sum,
    });
    sc_claims.push(GuestZkSmallLinearClaim {
        offset: *mask_off,
        weights: mask_linear_weights_for_eval(chal, 2),
        value: sc.mask_eval,
    });
    *mask_off += k * 3;
}

#[inline(never)]
pub fn verify_multilinear_zk(
    commitment: &GuestLigeritoCommitment,
    point: &[GuestGf128],
    value: GuestGf128,
    proof: &GuestLigeritoZkProof,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    verify_multilinear_zk_with_ctx(commitment, point, value, proof, None, transcript)
}

#[inline(never)]
pub(crate) fn verify_multilinear_zk_with_ctx(
    commitment: &GuestLigeritoCommitment,
    point: &[GuestGf128],
    value: GuestGf128,
    proof: &GuestLigeritoZkProof,
    zk: Option<&mut GuestZkVerifierCtx<'_>>,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    if !(LIGERITO_ZK_MIN_LOG_SIZE..=LIGERITO_MAX_LOG_SIZE).contains(&commitment.log_size) {
        return Err("ZK commitment log_size out of range");
    }
    let expected_cfg = ligerito_config_for_log_size_zk(commitment.log_size)?;
    if &proof.config != &expected_cfg {
        return Err("invalid ZK-Ligerito config or point");
    }
    crate::ligerito::verify_multilinear_impl(
        &proof.config,
        commitment,
        point,
        value,
        crate::ligerito::AnyLigeritoProof::Zk { proof, zk },
        transcript,
    )
}

pub fn mosaic_layout_from_log_bits_zk(
    log_bits_list: &[usize],
) -> Result<GuestMosaicLayout, &'static str> {
    let max_packed_log = LIGERITO_MAX_LOG_SIZE.min((usize::BITS as usize) - 2);
    let base = GuestMosaicLayout::from_log_bits(log_bits_list)?;
    let cursor_words: usize = base
        .components
        .iter()
        .map(|c| c.word_offset + (1usize << (c.log_bits - 7)))
        .max()
        .unwrap_or(0);
    let mut packed_log = base.packed_log_len.max(LIGERITO_ZK_MIN_LOG_SIZE);
    loop {
        if packed_log > max_packed_log {
            return Err("ZK Mosaic layout exceeds max_packed_log");
        }
        let cfg = ligerito_config_for_log_size_zk(packed_log)?;
        let packed_words = 1usize << packed_log;
        let blind_words = LIGERITO_ZK_BLIND_ROWS * (1usize << cfg.initial_k);
        if cursor_words.saturating_add(blind_words) <= packed_words {
            return Ok(GuestMosaicLayout {
                components: base.components,
                total_log_bits: packed_log + 7,
                packed_log_len: packed_log,
            });
        }
        packed_log += 1;
    }
}

fn guest_zk_aux_budget(
    log_cycles: usize,
    ram_addr_bits: usize,
    bc_addr_bits: usize,
    coproc: GuestCoprocLayout,
    ccs_specs: &[crate::ccs::GuestDualCcsSpec],
    layout: &GuestMosaicLayout,
) -> (usize, usize) {
    let n = log_cycles;
    let ram_d = ram_addr_bits / 4;
    let bc_d = bc_addr_bits / 4;
    let mut rand = 448
        + (69 + ram_d + bc_d) * n
        + 3 * (ram_addr_bits + bc_addr_bits)
        + 3 * (layout.total_log_bits + 2 * layout.packed_log_len);
    let mut prods = 32 + 4 * ram_d + 4 * bc_d;
    let gp_cost = |l: usize| -> (usize, usize) { (2 * l * l + 4 * l + 24, l + 4) };
    if let Some(ml) = coproc.muldiv_log_rows {
        let (r0, p0) = gp_cost(n);
        let (r1, p1) = gp_cost(ml);
        rand += r0 + r1 + 4 * ml + 160;
        prods += p0 + p1 + 4;
    }
    let mut any_coproc = false;
    for (opt_l, in_b, out_b) in [
        (coproc.sha256_log_rows, 4usize, 2usize),
        (coproc.keccak_log_rows, 5usize, 5usize),
        (coproc.gf128_log_rows, 2usize, 1usize),
        (coproc.gf128_dot_log_rows, 7usize, 1usize),
        (coproc.gf128_mul16_log_rows, 6usize, 5usize),
        (coproc.mul32_8_log_rows, 3usize, 3usize),
        (coproc.ntt_bfly8_log_rows, 4usize, 3usize),
        (coproc.blake3_log_rows, 4usize, 3usize),
        (coproc.uint256_log_rows, 4usize, 2usize),
        (coproc.m31_mul8_log_rows, 3usize, 2usize),
        (coproc.gfb254_mul_log_rows, 3usize, 2usize),
    ] {
        if let Some(pl) = opt_l {
            any_coproc = true;
            let (ri, pi) = gp_cost(pl + in_b);
            let (ro, po) = gp_cost(pl + out_b);
            rand += ri + ro + 4 * pl + 192;
            prods += pi + po + 6;
        }
    }
    for (slot, entry) in coproc.custom_ccs.iter().enumerate() {
        if let Some((pl, _)) = entry {
            any_coproc = true;
            let tag = crate::ccs::TAG_CUSTOM_CCS_BASE + slot as u64;
            if let Some(sp) = ccs_specs.iter().find(|s| s.tag == tag) {
                let (r, p) = crate::ccs::ccs_coproc_zk_budget(sp, *pl);
                rand += r;
                prods += p + 2;
            }
        }
    }
    if any_coproc {
        let (r, p) = gp_cost(n);
        rand += 2 * r;
        prods += 2 * p + 20;
    }
    if let Some(mc_l) = coproc.mem_cont_log_rows {
        let (r, p) = gp_cost(mc_l);
        rand += 2 * r + (3 * ram_d + 24) * mc_l + (2 * ram_d + 6) * n + 16 * ram_d + 384;
        prods += 2 * p + 8 * ram_d + 24;
    }
    (rand, prods)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ZkBitClaim {
    pub(crate) comp_id: u16,
    pt_start: u32,
    pub(crate) pt_len: u16,
    pub(crate) value_lin: ZkLin,
}

pub(crate) struct ZkMosaicClaims {
    pts: Vec<GuestGf128>,
    pub(crate) claims: Vec<ZkBitClaim>,
}

impl ZkMosaicClaims {
    pub(crate) fn new() -> Self {
        Self {
            pts: Vec::with_capacity(2048),
            claims: Vec::with_capacity(192),
        }
    }

    #[inline(never)]
    pub(crate) fn push_pair(
        &mut self,
        comp_id: usize,
        pt_a: &[GuestGf128],
        pt_b: &[GuestGf128],
        value_lin: ZkLin,
    ) {
        let pt_start = self.pts.len() as u32;
        self.pts.extend_from_slice(pt_a);
        self.pts.extend_from_slice(pt_b);
        self.claims.push(ZkBitClaim {
            comp_id: comp_id as u16,
            pt_start,
            pt_len: (pt_a.len() + pt_b.len()) as u16,
            value_lin,
        });
    }

    #[inline(always)]
    pub(crate) fn pt_slice(&self, c: &ZkBitClaim) -> &[GuestGf128] {
        let s = c.pt_start as usize;
        &self.pts[s..s + c.pt_len as usize]
    }
}

#[inline(never)]
pub(crate) fn verify_mosaic_zk_with_ctx(
    layout: &GuestMosaicLayout,
    commitment: &GuestLigeritoCommitment,
    mc: &ZkMosaicClaims,
    proof: &GuestMosaicZkSharedProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    crate::mosaic::verify_mosaic_impl(
        layout,
        commitment,
        crate::mosaic::AnyMosaic::Zk { mc, proof, zk },
        transcript,
    )
}

#[inline(never)]
pub fn magnetar_mosaic_layout_zk(
    log_cycles: usize,
    ram_addr_bits: usize,
    bc_addr_bits: usize,
    coproc: GuestCoprocLayout,
) -> Result<GuestMosaicLayout, &'static str> {
    if log_cycles < 4 || log_cycles > MAX_LOG_CYCLES {
        return Err("log_cycles must be in 4..=28");
    }
    if ram_addr_bits == 0 || ram_addr_bits > 28 || ram_addr_bits % 4 != 0 {
        return Err("ram_addr_bits must be a multiple of 4 in 4..=28");
    }
    if bc_addr_bits == 0 || bc_addr_bits > 24 || bc_addr_bits % 4 != 0 {
        return Err("bc_addr_bits must be a multiple of 4 in 4..=24");
    }
    let coproc_specs = [
        (coproc.muldiv_log_rows, MULDIV_ROW_LOG_BITS),
        (coproc.sha256_log_rows, GuestCoprocKind::Sha256.row_log_bits()),
        (coproc.keccak_log_rows, GuestCoprocKind::Keccak.row_log_bits()),
        (coproc.gf128_log_rows, GuestCoprocKind::Gf128.row_log_bits()),
        (coproc.gf128_dot_log_rows, GuestCoprocKind::Gf128Dot.row_log_bits()),
        (coproc.gf128_mul16_log_rows, GuestCoprocKind::Gf128Mul16.row_log_bits()),
        (coproc.mul32_8_log_rows, GuestCoprocKind::Mul32x8.row_log_bits()),
        (coproc.ntt_bfly8_log_rows, GuestCoprocKind::NttBfly8.row_log_bits()),
        (coproc.blake3_log_rows, GuestCoprocKind::Blake3.row_log_bits()),
        (coproc.uint256_log_rows, GuestCoprocKind::Uint256.row_log_bits()),
        (coproc.m31_mul8_log_rows, GuestCoprocKind::M31Mul8.row_log_bits()),
        (coproc.gfb254_mul_log_rows, GuestCoprocKind::Gfb254Mul.row_log_bits()),
    ];
    for &(opt, row_bits) in &coproc_specs {
        if let Some(l) = opt {
            if l < 4 || l > MAX_LOG_CYCLES {
                return Err("coprocessor log_rows must be in 4..=28");
            }
            let _ = row_bits;
        }
    }
    if let Some(l) = coproc.mem_cont_log_rows {
        if l < MEM_CONT_MIN_LOG_ROWS || l > MAX_LOG_CYCLES {
            return Err("mem_cont_log_rows must be in 3..=28");
        }
    }
    let ram_d = ram_addr_bits / 4;
    let bc_d = bc_addr_bits / 4;
    let mut log_bits = Vec::with_capacity(24 + 2 * ram_d + bc_d);
    for (cnt, bits) in [(10, log_cycles + 6), (6, log_cycles + 3), (ram_d, log_cycles + 4), (bc_d, log_cycles + 4)] {
        for _ in 0..cnt {
            log_bits.push(bits);
        }
    }
    if coproc.has_bus_aux {
        log_bits.push(log_cycles + 6);
    }
    for &(opt, row_bits) in &coproc_specs {
        if let Some(l) = opt {
            log_bits.push(l + row_bits);
        }
    }
    for entry in coproc.custom_ccs.iter().flatten() {
        log_bits.push(entry.0 + entry.1);
    }
    if let Some(l) = coproc.mem_cont_log_rows {
        log_bits.push(l + MEM_CONT_ROW_LOG_BITS);
        for _ in 0..ram_d {
            log_bits.push(l + 4);
        }
    }
    mosaic_layout_from_log_bits_zk(&log_bits)
}

// ============================================================================
// Sub-Protocol ZK Verifiers
// ============================================================================

#[derive(Default)]
struct VirtualSpartanZkClaims {
    r_bit: [GuestGf128; 6],
    r_cyc: Vec<GuestGf128>,
    direct_seg_lins: [ZkLin; 8],
    reg_rs1: ZkLin,
    reg_rs2: ZkLin,
    reg_rd: ZkLin,
    ram_old: ZkLin,
    shift_out: ZkLin,
    bc_imm: ZkLin,
    bc_meta_lo: ZkLin,
    bc_meta_hi: ZkLin,
    bc_flags: ZkLin,
    ram_addr: ZkLin,
    bus_aux: Option<ZkLin>,
    r_pc: Vec<GuestGf128>,
    ctrl_next_mpc_claim: ZkLin,
    ctrl_jalr_tgt_claim: ZkLin,
    pc_is_jalr_claim: ZkLin,
    r_sh: Vec<GuestGf128>,
    sh_micro_pc_claim: ZkLin,
    sh_arch_first_claim: ZkLin,
    r_boundary_bit: [GuestGf128; 5],
    init_mpc_claim: GuestGf128,
    final_mpc_cycle: usize,
    final_mpc_claim: GuestGf128,
    pad_mpc_claim: Option<(usize, GuestGf128)>,
}

#[derive(Default)]
pub(crate) struct SpartanOuterZkResult {
    pub r_row_1: Vec<GuestGf128>,
    pub r_row_2: Vec<GuestGf128>,
    pub gamma_sc: GuestGf128,
    pub r_cyc: Vec<GuestGf128>,
    pub cyc_lins: [ZkLin; 5],
    pub alpha: [GuestGf128; 5],
}

#[inline(never)]
fn spartan_row_sc_zk(
    proof: &GuestSumcheckProof,
    log_rows: usize,
    tau_row: &[GuestGf128],
    zk: &mut GuestZkVerifierCtx<'_>,
    r_row: &mut Vec<GuestGf128>,
    transcript: &mut GuestTranscript,
) -> Result<ZkLin, &'static str> {
    let flin = zk.verify_sumcheck_into(proof, ZkLin::ZERO, log_rows, 3, r_row, transcript)?;
    let eq_inv = eq_eval(tau_row, r_row)
        .inv()
        .ok_or("zero eq(tau_row, r_row)")?;
    Ok(zk.lin_scale(flin, eq_inv))
}

#[inline(never)]
fn spartan_opt_row_sc_zk(
    opt: Option<(&GuestSumcheckProof, usize)>,
    pre_tau: Option<&[GuestGf128]>,
    zk: &mut GuestZkVerifierCtx<'_>,
    r_row: &mut Vec<GuestGf128>,
    transcript: &mut GuestTranscript,
) -> Result<ZkLin, &'static str> {
    let Some((p, l)) = opt else {
        r_row.clear();
        return Ok(ZkLin::ZERO);
    };
    if let Some(t) = pre_tau {
        spartan_row_sc_zk(p, l, t, zk, r_row, transcript)
    } else {
        let t = transcript.challenge_vec(l);
        spartan_row_sc_zk(p, l, &t, zk, r_row, transcript)
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_spartan_outer_zk(
    log_rows: usize,
    s1: Option<(&GuestSumcheckProof, usize)>,
    s2: Option<(&GuestSumcheckProof, usize)>,
    row_taus_together: bool,
    cyc_proof: &GuestSumcheckProof,
    cyc_evals: &[GuestGf128],
    cyc_label: &[u8],
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
    out: &mut SpartanOuterZkResult,
) -> Result<(), &'static str> {
    let tau_cyc = transcript.challenge_vec(log_rows);
    let tau1 = if row_taus_together { s1.map(|(_, l)| transcript.challenge_vec(l)) } else { None };
    let tau2 = if row_taus_together { s2.map(|(_, l)| transcript.challenge_vec(l)) } else { None };
    let c1_lin = spartan_opt_row_sc_zk(s1, tau1.as_deref(), zk, &mut out.r_row_1, transcript)?;
    let c2_lin = spartan_opt_row_sc_zk(s2, tau2.as_deref(), zk, &mut out.r_row_2, transcript)?;

    let gamma_sc = transcript.challenge_gf128();
    out.gamma_sc = gamma_sc;
    let comb_lin = zk.lin_comb(
        GuestGf128::ZERO,
        &[(c1_lin, GuestGf128::ONE), (c2_lin, gamma_sc)],
    );
    let cyc_flin = zk.verify_sumcheck_into(
        cyc_proof,
        comb_lin,
        log_rows,
        3,
        &mut out.r_cyc,
        transcript,
    )?;
    out.cyc_lins = zk.unblind_array(cyc_evals, cyc_label, transcript)?;
    let p1 = zk.verify_product(out.cyc_lins[0], out.cyc_lins[1], transcript)?;
    let p2 = zk.verify_product(out.cyc_lins[2], out.cyc_lins[3], transcript)?;
    let sum_cyc = zk.lin_comb(
        GuestGf128::ZERO,
        &[
            (p1, GuestGf128::ONE),
            (p2, gamma_sc),
            (out.cyc_lins[4], GuestGf128::ONE),
        ],
    );
    zk.assert_eq_scaled(cyc_flin, sum_cyc, eq_eval(&tau_cyc, &out.r_cyc));

    transcript.challenge_fill(&mut out.alpha);
    Ok(())
}

#[inline(never)]
pub(crate) fn spartan_inner_sumcheck_zk(
    inner_proof: &GuestSumcheckProof,
    num_vars: usize,
    c_const: GuestGf128,
    cyc_lins: &[ZkLin; 5],
    alpha: &[GuestGf128; 5],
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
) -> Result<(Vec<GuestGf128>, ZkLin), &'static str> {
    let pairs: [(ZkLin, GuestGf128); 5] = core::array::from_fn(|i| (cyc_lins[i], alpha[i]));
    let inner_lin = zk.lin_comb(c_const, &pairs);
    let mut r_out = Vec::new();
    let flin = zk.verify_sumcheck_into(inner_proof, inner_lin, num_vars, 2, &mut r_out, transcript)?;
    Ok((r_out, flin))
}

#[inline(never)]
fn verify_vs_pc_zk(
    n: usize,
    t: usize,
    boundaries: GuestVirtualSpartanBoundaries,
    c32_inv: GuestGf128,
    proof: &GuestVirtualSpartanProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
    out: &mut VirtualSpartanZkClaims,
) -> Result<(), &'static str> {
    let tau_pc = transcript.challenge_vec(n);
    let pc_final_lin = zk.verify_sumcheck_into(
        &proof.pc_cont_proof,
        ZkLin::ZERO,
        n,
        3,
        &mut out.r_pc,
        transcript,
    )?;
    let pc_lins: [ZkLin; 5] = zk.unblind_array(&proof.pc_cont_evals, b"pc-cont-evals", transcript)?;
    let (w_pc_eval, end_sm_term, end_sa_term) =
        if let Some((end_sm, end_sa)) = boundaries.next_after_end {
            let eq_last = eq_eval_bool(&out.r_pc, t - 1);
            if let Some((a, halt_mpc)) = boundaries.active_pad {
                let eq_cut = eq_eval_bool(&out.r_pc, a - 1);
                (
                    eq_eval(&tau_pc, &out.r_pc),
                    eq_cut.mul_u64((end_sm ^ halt_mpc) as u64) + eq_last.mul_u64(halt_mpc as u64),
                    eq_cut.mul_u64(end_sa as u64),
                )
            } else {
                (
                    eq_eval(&tau_pc, &out.r_pc),
                    eq_last.mul_u64(end_sm as u64),
                    eq_last.mul_u64(end_sa as u64),
                )
            }
        } else {
            (
                eq_eval(&tau_pc, &out.r_pc)
                    + eq_eval_bool(&tau_pc, t - 1) * eq_eval_bool(&out.r_pc, t - 1),
                GuestGf128::ZERO,
                GuestGf128::ZERO,
            )
        };
    let d_sum_lin = zk.lin_sum(
        end_sm_term + end_sa_term + GuestGf128::from_u128(1u128 << 31),
        &[pc_lins[1], pc_lins[3], pc_lins[2], pc_lins[4]],
    );
    let mux_prod = zk.verify_product(pc_lins[0], d_sum_lin, transcript)?;
    let rhs_pc = zk.lin_sum(end_sm_term, &[pc_lins[1], pc_lins[3], mux_prod]);
    zk.assert_eq_scaled(pc_final_lin, rhs_pc, w_pc_eval);

    let beta_sh = transcript.challenge_gf128();
    let sh_init_lin = zk.lin_comb(
        GuestGf128::ZERO,
        &[(pc_lins[3], GuestGf128::ONE), (pc_lins[4], beta_sh)],
    );
    let shift_final_lin = zk.verify_sumcheck_into(
        &proof.pc_shift_proof,
        sh_init_lin,
        n,
        2,
        &mut out.r_sh,
        transcript,
    )?;
    let sh_lins: [ZkLin; 2] =
        zk.unblind_array(&proof.pc_shift_evals, b"pc-shift-evals", transcript)?;
    let rhs_sh = zk.lin_comb(
        GuestGf128::ZERO,
        &[(sh_lins[0], GuestGf128::ONE), (sh_lins[1], beta_sh)],
    );
    zk.assert_eq_scaled(shift_final_lin, rhs_sh, inc_eval(&out.r_pc, &out.r_sh));

    out.ctrl_next_mpc_claim = zk.lin_scale(pc_lins[1], c32_inv);
    out.ctrl_jalr_tgt_claim = zk.lin_scale(pc_lins[2], c32_inv);
    out.pc_is_jalr_claim = pc_lins[0];
    out.sh_micro_pc_claim = zk.lin_scale(sh_lins[0], c32_inv);
    out.sh_arch_first_claim = zk.lin_scale(sh_lins[1], c32_inv);
    Ok(())
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verify_virtual_spartan_with_boundaries_zk(
    rom_base: u64,
    ram_base: u64,
    boundaries: GuestVirtualSpartanBoundaries,
    log_cycles: usize,
    expect_bus_aux: bool,
    proof: &GuestVirtualSpartanProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
    out: &mut VirtualSpartanZkClaims,
) -> Result<(), &'static str> {
    if log_cycles == 0 || log_cycles > 30 {
        return Err("log_cycles out of valid range");
    }
    if proof.bus_aux_eval.is_some() != expect_bus_aux {
        return Err("bus_aux presence mismatch with public ROM");
    }
    let n = log_cycles;
    let t = 1usize << n;
    if let Some((a, _)) = boundaries.active_pad {
        if a == 0 || a >= t || boundaries.next_after_end.is_none() {
            return Err("invalid active_pad boundary parameters");
        }
    }
    // Virtual Spartan outer reduction with Quotient Univariate Skip (`s1`: `k=4, m=3`, `s2`: `k=3, m=3`)!
    let tau_cyc = transcript.challenge_vec(n);
    let tau_hi_1 = transcript.challenge_vec(S1_REM_LOG_ROWS);
    let tau_hi_2 = transcript.challenge_vec(S2_REM_LOG_ROWS);

    let mut r_hi_1 = Vec::new();
    let (r_uni_1, s1_flin) = zk.verify_univariate_skip_sumcheck(
        &proof.s1_row_proof,
        S1_SKIP_K,
        S1_REM_LOG_ROWS,
        3,
        &mut r_hi_1,
        transcript,
    )?;
    let eq1_inv = eq_eval(&tau_hi_1, &r_hi_1)
        .inv()
        .ok_or("zero eq(tau_hi_1, r_hi_1)")?;
    let c1_lin = zk.lin_scale(s1_flin, eq1_inv);

    let mut r_hi_2 = Vec::new();
    let (r_uni_2, s2_flin) = zk.verify_univariate_skip_sumcheck(
        &proof.s2_row_proof,
        S2_SKIP_K,
        S2_REM_LOG_ROWS,
        3,
        &mut r_hi_2,
        transcript,
    )?;
    let eq2_inv = eq_eval(&tau_hi_2, &r_hi_2)
        .inv()
        .ok_or("zero eq(tau_hi_2, r_hi_2)")?;
    let c2_lin = zk.lin_scale(s2_flin, eq2_inv);

    let gamma_sc = transcript.challenge_gf128();
    let comb_lin = zk.lin_comb(
        GuestGf128::ZERO,
        &[(c1_lin, GuestGf128::ONE), (c2_lin, gamma_sc)],
    );
    let mut r_cyc_vec = Vec::new();
    let cyc_flin =
        zk.verify_sumcheck_into(&proof.cyc_proof, comb_lin, n, 3, &mut r_cyc_vec, transcript)?;
    let cyc_lins: [ZkLin; 5] = zk.unblind_array(&proof.cyc_evals, b"vs-cyc-evals", transcript)?;
    let p1 = zk.verify_product(cyc_lins[0], cyc_lins[1], transcript)?;
    let p2 = zk.verify_product(cyc_lins[2], cyc_lins[3], transcript)?;
    let sum_cyc = zk.lin_comb(
        GuestGf128::ZERO,
        &[
            (p1, GuestGf128::ONE),
            (p2, gamma_sc),
            (cyc_lins[4], GuestGf128::ONE),
        ],
    );
    zk.assert_eq_scaled(cyc_flin, sum_cyc, eq_eval(&tau_cyc, &r_cyc_vec));

    let mut alpha = [GuestGf128::ZERO; 5];
    transcript.challenge_fill(&mut alpha);

    let s1_weights = univariate_skip_row_weights(S1_SKIP_K, r_uni_1, &r_hi_1);
    let s2_weights = univariate_skip_row_weights(S2_SKIP_K, r_uni_2, &r_hi_2);
    let (mut m_comb, c_const) = eval_dual_cpu_matrices_with_weights(
        rom_base,
        ram_base,
        s1_weights,
        s2_weights,
        &alpha,
        gamma_sc,
        expect_bus_aux,
    );

    let (r_bit_vec, inner_final_lin) = spartan_inner_sumcheck_zk(
        &proof.inner_bit_proof,
        6,
        c_const,
        &cyc_lins,
        &alpha,
        zk,
        transcript,
    )?;
    out.r_bit.copy_from_slice(&r_bit_vec);

    for &r in &out.r_bit {
        fold_lsb_in_place(&mut m_comb, r);
    }

    let seg_lins: [ZkLin; 15] = zk.unblind_array(&proof.seg_evals, b"vs-seg-evals", transcript)?;
    let bc_flags_lin = zk.unblind_wire(proof.bc_flags_eval, b"vs-bc-flags", transcript)?;
    let ram_addr_lin = zk.unblind_wire(proof.ram_addr_eval, b"vs-ram-addr", transcript)?;
    let bus_aux_lin = proof
        .bus_aux_eval
        .map(|v| zk.unblind_wire(v, b"vs-bus-aux", transcript))
        .transpose()?;
    let bc_meta_hi_lin = zk.unblind_wire(proof.bc_meta_hi_eval, b"vs-bc-meta-hi", transcript)?;

    let mut rhs_pairs = [(ZkLin::ZERO, GuestGf128::ZERO); 19];
    for s in 0..15 {
        rhs_pairs[s] = (seg_lins[s], m_comb[s]);
    }
    rhs_pairs[15] = (bc_flags_lin, m_comb[15] * (GuestGf128::ONE + out.r_bit[5]));
    rhs_pairs[16] = (ram_addr_lin, m_comb[15] * out.r_bit[5]);
    let mut nrhs = 17usize;
    if let Some(ba_lin) = bus_aux_lin {
        rhs_pairs[nrhs] = (ba_lin, m_comb[16]);
        nrhs += 1;
    }
    rhs_pairs[nrhs] = (bc_meta_hi_lin, m_comb[17]);
    nrhs += 1;
    let rhs_lin = zk.lin_comb(GuestGf128::ZERO, &rhs_pairs[..nrhs]);
    zk.assert_eq(inner_final_lin, rhs_lin);

    let (_, c32) = pack32_point_and_scale();
    let c32_inv = c32.inv().unwrap();
    verify_vs_pc_zk(n, t, boundaries, c32_inv, proof, zk, transcript, out)?;

    transcript.challenge_fill(&mut out.r_boundary_bit);
    out.r_cyc = r_cyc_vec;
    out.direct_seg_lins = core::array::from_fn(|i| seg_lins[i]);
    out.reg_rs1 = seg_lins[8];
    out.reg_rs2 = seg_lins[9];
    out.reg_rd = seg_lins[10];
    out.ram_old = seg_lins[11];
    out.shift_out = seg_lins[12];
    out.bc_imm = seg_lins[13];
    out.bc_meta_lo = seg_lins[14];
    out.bc_meta_hi = bc_meta_hi_lin;
    out.bc_flags = bc_flags_lin;
    out.ram_addr = ram_addr_lin;
    out.bus_aux = bus_aux_lin;
    out.init_mpc_claim = mle_u32_bits(boundaries.init_mpc, &out.r_boundary_bit);
    out.final_mpc_cycle = boundaries.active_pad.map_or(t - 1, |(a, _)| a - 1);
    out.final_mpc_claim = mle_u32_bits(boundaries.final_mpc, &out.r_boundary_bit);
    out.pad_mpc_claim = boundaries
        .active_pad
        .map(|(a, hm)| (a, mle_u32_bits(hm, &out.r_boundary_bit)));
    Ok(())
}

#[inline(never)]
fn mul_chain_verifier_zk(
    factors: &[ZkLin],
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
) -> Result<ZkLin, &'static str> {
    let mut acc = factors[0];
    for &x in &factors[1..] {
        acc = zk.verify_product(acc, x, transcript)?;
    }
    Ok(acc)
}

#[inline(never)]
fn verify_onehot_batch_zk(
    num_components: usize,
    c_bits: usize,
    log_cycles: usize,
    base_comp: usize,
    proof: &GuestOneHotProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    let m = num_components;
    if c_bits > 8
        || m > 16
        || proof.evals_at_r.len() != m
        || proof.evals_at_r_prime.len() != m
        || proof.evals_at_rho.len() != m
    {
        return Err("onehot eval count mismatch");
    }
    let mut r = [GuestGf128::ZERO; 8];
    for slot in &mut r[..c_bits] {
        *slot = transcript.challenge_frobenius_safe();
    }
    let (r_prime, c_r) = frobenius_r_prime_and_c(&r[..c_bits]).ok_or("invalid frobenius challenge")?;
    let mut lam = [GuestGf128::ZERO; 16];
    transcript.challenge_fill(&mut lam[..m]);
    let tau = transcript.challenge_vec(log_cycles);

    let mut r_coll = Vec::new();
    let coll_final_lin = zk.verify_sumcheck_into(
        &proof.collision_proof,
        ZkLin::ZERO,
        log_cycles,
        4,
        &mut r_coll,
        transcript,
    )?;
    let mut r_lins = [ZkLin::ZERO; 16];
    let mut rp_lins = [ZkLin::ZERO; 16];
    zk.unblind_into(&mut r_lins[..m], &proof.evals_at_r, b"oh-evals-r", transcript)?;
    zk.unblind_into(&mut rp_lins[..m], &proof.evals_at_r_prime, b"oh-evals-rp", transcript)?;
    let mut rhs_pairs = [(ZkLin::ZERO, GuestGf128::ZERO); 32];
    for comp in 0..m {
        let sq = zk.verify_product(r_lins[comp], r_lins[comp], transcript)?;
        let cube = zk.verify_product(sq, r_lins[comp], transcript)?;
        rhs_pairs[2 * comp] = (cube, lam[comp]);
        rhs_pairs[2 * comp + 1] = (rp_lins[comp], lam[comp] * c_r);
    }
    let rhs = zk.lin_comb(GuestGf128::ZERO, &rhs_pairs[..2 * m]);
    zk.assert_eq_scaled(coll_final_lin, rhs, eq_eval(&tau, &r_coll));

    let rho = transcript.challenge_vec(log_cycles);
    let mut mu = [GuestGf128::ZERO; 16];
    transcript.challenge_fill(&mut mu[..m]);
    let mut init_sum = GuestGf128::ZERO;
    for &x in &mu[..m] {
        init_sum += x;
    }
    let mut r_u = [GuestGf128::ZERO; 8];
    let rs_final_lin = zk.verify_sumcheck_slice(
        &proof.row_sum_proof,
        ZkLin::public(init_sum),
        1,
        &mut r_u[..c_bits],
        transcript,
    )?;
    let mut rho_lins = [ZkLin::ZERO; 16];
    zk.unblind_into(&mut rho_lins[..m], &proof.evals_at_rho, b"oh-evals-rho", transcript)?;
    for comp in 0..m {
        rhs_pairs[comp] = (rho_lins[comp], mu[comp]);
    }
    let rs_rhs = zk.lin_comb(GuestGf128::ZERO, &rhs_pairs[..m]);
    zk.assert_eq(rs_final_lin, rs_rhs);

    for comp in 0..m {
        claims.push_pair(base_comp + comp, &r[..c_bits], &r_coll, r_lins[comp]);
        claims.push_pair(base_comp + comp, &r_prime, &r_coll, rp_lins[comp]);
        claims.push_pair(base_comp + comp, &r_u[..c_bits], &rho, rho_lins[comp]);
    }
    Ok(())
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verify_multi_port_virt_zk(
    p_cnt: usize,
    d: usize,
    c_bits: usize,
    base_comp: usize,
    r_k: &[GuestGf128],
    r_j: &[GuestGf128],
    r_jp: &[GuestGf128],
    port_lams: &[GuestGf128],
    mu_wa: GuestGf128,
    init_lin: ZkLin,
    proof: &GuestAddrVirtProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    let total_comps = p_cnt * d;
    let wa_port = p_cnt - 1;
    if p_cnt > 4 || total_comps > 16 || proof.comp_evals.len() != total_comps {
        return Err("mpv comp_evals len mismatch");
    }
    let n = r_j.len();
    if n > 28 {
        return Err("mpv log_cycles out of range");
    }
    let mut r_out = [GuestGf128::ZERO; 28];
    let final_lin = zk.verify_sumcheck_slice(
        &proof.sumcheck,
        init_lin,
        d + 1,
        &mut r_out[..n],
        transcript,
    )?;
    let r_out = &r_out[..n];
    let mut clins = [ZkLin::ZERO; 16];
    zk.unblind_into(&mut clins[..total_comps], &proof.comp_evals, b"mpv-comp-evals", transcript)?;
    let w_rj = eq_eval(r_j, r_out);
    let w_wa = port_lams[wa_port] * w_rj + mu_wa * eq_eval(r_jp, r_out);
    let mut rhs_pairs = [(ZkLin::ZERO, GuestGf128::ZERO); 4];
    for p in 0..p_cnt {
        let w_p = if p == wa_port {
            w_wa
        } else {
            port_lams[p] * w_rj
        };
        let prod_p = mul_chain_verifier_zk(&clins[p * d..(p + 1) * d], zk, transcript)?;
        rhs_pairs[p] = (prod_p, w_p);
    }
    let rhs = zk.lin_comb(GuestGf128::ZERO, &rhs_pairs[..p_cnt]);
    zk.assert_eq(final_lin, rhs);
    for idx in 0..total_comps {
        let c = idx % d;
        claims.push_pair(base_comp + idx, &r_k[c * c_bits..(c + 1) * c_bits], r_out, clins[idx]);
    }
    Ok(())
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_addr_virtualization_zk(
    d: usize,
    c_bits: usize,
    base_comp: usize,
    r_k: &[GuestGf128],
    r_js: &[&[GuestGf128]],
    mus: &[GuestGf128],
    init_lin: ZkLin,
    proof: &GuestAddrVirtProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    if d == 0
        || c_bits == 0
        || r_js.is_empty()
        || r_js.len() != mus.len()
        || r_k.len() != d * c_bits
    {
        return Err("invalid addr virt parameters");
    }
    let n = r_js[0].len();
    if r_js.iter().any(|rj| rj.len() != n) {
        return Err("addr virt r_j length mismatch");
    }
    if d == 1 && r_js.len() == 1 {
        if !proof.sumcheck.rounds.is_empty() || !proof.comp_evals.is_empty() {
            return Err("unexpected rounds for d=1");
        }
        let mu_inv = mus[0].inv().ok_or("zero mu")?;
        let val = zk.lin_scale(init_lin, mu_inv);
        claims.push_pair(base_comp, r_k, r_js[0], val);
        return Ok(());
    }
    if n > 28 || d > MAX_AV_D || proof.comp_evals.len() != d {
        return Err("addr virt comp_evals len mismatch");
    }
    let mut r_jp = [GuestGf128::ZERO; 28];
    let final_lin = zk.verify_sumcheck_slice(
        &proof.sumcheck,
        init_lin,
        d + 1,
        &mut r_jp[..n],
        transcript,
    )?;
    let r_jp = &r_jp[..n];
    let mut clins = [ZkLin::ZERO; MAX_AV_D];
    zk.unblind_into(&mut clins[..d], &proof.comp_evals, b"av-comp-evals", transcript)?;
    let mut w_eval = GuestGf128::ZERO;
    for (rj, &mu) in r_js.iter().zip(mus.iter()) {
        w_eval += mu * eq_eval(rj, r_jp);
    }
    let prod = mul_chain_verifier_zk(&clins[..d], zk, transcript)?;
    zk.assert_eq_scaled(final_lin, prod, w_eval);
    for c in 0..d {
        claims.push_pair(base_comp + c, &r_k[c * c_bits..(c + 1) * c_bits], r_jp, clins[c]);
    }
    Ok(())
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verify_addr_bits_consistency_zk(
    num_ports: usize,
    d: usize,
    c_bits: usize,
    active_addr_bits: usize,
    base_comp: usize,
    r_bit: &[GuestGf128],
    r_cyc: &[GuestGf128],
    port_etas: &[GuestGf128],
    init_lin: ZkLin,
    proof: &GuestAddrBitsProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    if num_ports == 0
        || d == 0
        || c_bits == 0
        || port_etas.len() != num_ports
        || r_bit.len() >= usize::BITS as usize
        || d * c_bits > active_addr_bits
        || d * c_bits > (1usize << r_bit.len())
    {
        return Err("invalid addr bits parameters");
    }
    let total_comps = num_ports * d;
    if c_bits > 8 || d > MAX_AV_D || total_comps > 16 || proof.comp_evals.len() != total_comps {
        return Err("addr bits comp_evals len mismatch");
    }
    let mut r_u = [GuestGf128::ZERO; 8];
    let final_lin =
        zk.verify_sumcheck_slice(&proof.sumcheck, init_lin, 2, &mut r_u[..c_bits], transcript)?;
    let r_u = &r_u[..c_bits];
    let mut clins = [ZkLin::ZERO; 16];
    zk.unblind_into(&mut clins[..total_comps], &proof.comp_evals, b"ab-comp-evals", transcript)?;

    let eq_b = eq_table(r_bit);
    let mut wm_ru = [GuestGf128::ZERO; MAX_AV_D];
    for m in 0..d {
        let mut acc = GuestGf128::ZERO;
        for t in 0..c_bits {
            let bit_pos = m * c_bits + t;
            if bit_pos < active_addr_bits && bit_pos < eq_b.len() {
                acc += eq_b[bit_pos] * r_u[t];
            }
        }
        wm_ru[m] = acc;
    }
    let mut rhs_pairs = [(ZkLin::ZERO, GuestGf128::ZERO); 16];
    for p in 0..num_ports {
        let eta = port_etas[p];
        for m in 0..d {
            rhs_pairs[p * d + m] = (clins[p * d + m], eta * wm_ru[m]);
        }
    }
    let rhs = zk.lin_comb(GuestGf128::ZERO, &rhs_pairs[..total_comps]);
    zk.assert_eq(final_lin, rhs);
    for c in 0..total_comps {
        claims.push_pair(base_comp + c, r_u, r_cyc, clins[c]);
    }
    Ok(())
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verify_binary_twist_with_m0_eval_zk(
    cfg: TwistConfig,
    initial_mem: Option<&GuestSparseInitialRam>,
    m0_override: Option<GuestGf128>,
    out_m0_lin: Option<&mut Option<ZkLin>>,
    mut out_rk: Option<&mut Vec<GuestGf128>>,
    base_oh_comp: usize,
    inc_comp: usize,
    r_bit: &[GuestGf128],
    r_cyc: &[GuestGf128],
    port_lins: &[ZkLin],
    proof: &GuestBinaryTwistProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    if cfg.num_addr_ports == 0
        || cfg.d == 0
        || cfg.c_bits == 0
        || cfg.d > MAX_AV_D
        || cfg.addr_bits != cfg.d * cfg.c_bits
        || cfg.addr_bits >= usize::BITS as usize
        || r_bit.len() != 6
    {
        return Err("invalid twist config or input lengths");
    }
    if m0_override.is_none() {
        let mem = initial_mem.ok_or("missing initial_mem")?;
        mem.validate(cfg.addr_bits)?;
    }

    let n = r_cyc.len();
    let p_cnt = cfg.num_addr_ports;
    let wa_port = p_cnt - 1;
    if p_cnt > 4 || port_lins.len() != p_cnt || proof.rw_port_evals.len() != p_cnt {
        return Err("twist port count mismatch");
    }

    let mut adj_port_lins = [ZkLin::ZERO; 4];
    adj_port_lins[..p_cnt].copy_from_slice(port_lins);

    let mut inc_rcyc_lin: Option<ZkLin> = None;

    if cfg.has_write_val_claim {
        let v_inc = proof.inc_at_rcyc.ok_or("missing inc_at_rcyc")?;
        let inc_lin = zk.unblind_wire(v_inc, b"twist-inc-rcyc", transcript)?;
        adj_port_lins[wa_port] = zk.lin_comb(
            GuestGf128::ZERO,
            &[(adj_port_lins[wa_port], GuestGf128::ONE), (inc_lin, GuestGf128::ONE)],
        );
        inc_rcyc_lin = Some(inc_lin);
    } else if proof.inc_at_rcyc.is_some() {
        return Err("unexpected inc_at_rcyc");
    }

    let beta = if p_cnt > 1 {
        transcript.challenge_gf128()
    } else {
        GuestGf128::ONE
    };
    let rw_init_lin = comb_pow_lins(zk, &adj_port_lins[..p_cnt], beta);
    let mut r_j = Vec::new();
    let rw_final_lin =
        zk.verify_sumcheck_into(&proof.rw_cyc_proof, rw_init_lin, n, 3, &mut r_j, transcript)?;
    let eq_inv = eq_eval(r_cyc, &r_j).inv().ok_or("zero eq(r_cyc, r_j)")?;
    let addr_init_lin = zk.lin_scale(rw_final_lin, eq_inv);

    let mut r_k = Vec::new();
    let addr_final_lin = zk.verify_sumcheck_into(
        &proof.rw_addr_proof,
        addr_init_lin,
        cfg.addr_bits,
        2,
        &mut r_k,
        transcript,
    )?;
    let mut port_eval_lins = [ZkLin::ZERO; 4];
    zk.unblind_into(&mut port_eval_lins[..p_cnt], &proof.rw_port_evals, b"twist-rw-ports", transcript)?;
    let rw_val_lin = zk.unblind_wire(proof.rw_val_eval, b"twist-rw-val", transcript)?;
    let r_comb_lin = comb_pow_lins(zk, &port_eval_lins[..p_cnt], beta);
    let rw_prod_lin = zk.verify_product(r_comb_lin, rw_val_lin, transcript)?;
    zk.assert_eq(addr_final_lin, rw_prod_lin);

    if let Some(dst) = out_rk.as_deref_mut() {
        dst.clear();
        dst.extend_from_slice(&r_k);
    }
    let val_init_lin = if let Some(sent_m0) = m0_override {
        let m0_lin = zk.unblind_wire(sent_m0, b"twist-m0-blind", transcript)?;
        if let Some(dst) = out_m0_lin {
            *dst = Some(m0_lin);
        }
        zk.lin_sum(GuestGf128::ZERO, &[rw_val_lin, m0_lin])
    } else {
        let m0_eval = eval_sparse_initial_ram_mle(initial_mem.unwrap(), r_bit, &r_k);
        rw_val_lin.add_pub(m0_eval)
    };

    let mut r_jp = Vec::new();
    let val_final_lin =
        zk.verify_sumcheck_into(&proof.val_eval_proof, val_init_lin, n, 3, &mut r_jp, transcript)?;
    let wa_lin = zk.unblind_wire(proof.val_wa_eval, b"twist-val-wa", transcript)?;
    let inc_lin = zk.unblind_wire(proof.val_inc_eval, b"twist-val-inc", transcript)?;
    let val_prod_lin = zk.verify_product(wa_lin, inc_lin, transcript)?;
    zk.assert_eq_scaled(val_final_lin, val_prod_lin, lt_eval(&r_jp, &r_j));

    if p_cnt == 1 {
        let mu_wa = transcript.challenge_gf128();
        let wa_comb_lin = zk.lin_comb(
            GuestGf128::ZERO,
            &[(port_eval_lins[0], GuestGf128::ONE), (wa_lin, mu_wa)],
        );
        verify_addr_virtualization_zk(
            cfg.d,
            cfg.c_bits,
            base_oh_comp,
            &r_k,
            &[&r_j, &r_jp],
            &[GuestGf128::ONE, mu_wa],
            wa_comb_lin,
            &proof.port_virt_proof,
            zk,
            claims,
            transcript,
        )?;
    } else {
        let mut port_lams = [GuestGf128::ZERO; 4];
        transcript.challenge_fill(&mut port_lams[..p_cnt]);
        let mu_wa = transcript.challenge_gf128();
        let mut mpv_pairs = [(ZkLin::ZERO, GuestGf128::ZERO); 5];
        mpv_pairs[0] = (wa_lin, mu_wa);
        for p in 0..p_cnt {
            mpv_pairs[1 + p] = (port_eval_lins[p], port_lams[p]);
        }
        let mpv_init_lin = zk.lin_comb(GuestGf128::ZERO, &mpv_pairs[..p_cnt + 1]);
        verify_multi_port_virt_zk(
            p_cnt,
            cfg.d,
            cfg.c_bits,
            base_oh_comp,
            &r_k,
            &r_j,
            &r_jp,
            &port_lams[..p_cnt],
            mu_wa,
            mpv_init_lin,
            &proof.port_virt_proof,
            zk,
            claims,
            transcript,
        )?;
    }

    verify_onehot_batch_zk(
        p_cnt * cfg.d,
        cfg.c_bits,
        n,
        base_oh_comp,
        &proof.onehot_proof,
        zk,
        claims,
        transcript,
    )?;
    if let Some(inc0) = inc_rcyc_lin {
        claims.push_pair(inc_comp, r_bit, r_cyc, inc0);
    }
    claims.push_pair(inc_comp, r_bit, &r_jp, inc_lin);
    Ok(())
}

#[derive(Default)]
struct ShiftRouterZkClaims {
    r_u: [GuestGf128; 6],
    r_hlo: [GuestGf128; 4],
    r_hhi: [GuestGf128; 5],
    r_shift_cyc: Vec<GuestGf128>,
    alu_a_lin: ZkLin,
    q_lo_lin: ZkLin,
    q_hi_lin: ZkLin,
}

#[inline(never)]
fn verify_shift_router_zk(
    r_bit: &[GuestGf128],
    r_cyc: &[GuestGf128],
    shift_out_lin: ZkLin,
    proof: &GuestShiftRouterProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
    out: &mut ShiftRouterZkClaims,
) -> Result<(), &'static str> {
    if r_bit.len() != 6 {
        return Err("shift r_bit length must be 6");
    }
    let n = r_cyc.len();
    let mut stage1_r = Vec::new();
    let s1_flin =
        zk.verify_sumcheck_into(&proof.stage1_proof, shift_out_lin, 15, 2, &mut stage1_r, transcript)?;
    out.r_u.copy_from_slice(&stage1_r[0..6]);
    out.r_hlo.copy_from_slice(&stage1_r[6..10]);
    out.r_hhi.copy_from_slice(&stage1_r[10..15]);
    let s1_a_lin = zk.unblind_wire(proof.stage1_a_eval, b"shift-s1-a", transcript)?;
    let m_eval = eval_shift_table_at(r_bit, &out.r_u, &out.r_hlo, &out.r_hhi);
    zk.assert_eq_scaled(s1_flin, s1_a_lin, m_eval);

    let s2_flin = zk.verify_sumcheck_into(
        &proof.stage2_proof,
        s1_a_lin,
        n,
        4,
        &mut out.r_shift_cyc,
        transcript,
    )?;
    let eval_lins: [ZkLin; 3] =
        zk.unblind_array(&proof.stage2_evals, b"shift-s2-evals", transcript)?;
    let prod_lohi = zk.verify_product(eval_lins[1], eval_lins[2], transcript)?;
    let prod_all = zk.verify_product(eval_lins[0], prod_lohi, transcript)?;
    zk.assert_eq_scaled(s2_flin, prod_all, eq_eval(r_cyc, &out.r_shift_cyc));

    out.alu_a_lin = eval_lins[0];
    out.q_lo_lin = eval_lins[1];
    out.q_hi_lin = eval_lins[2];
    Ok(())
}

#[derive(Default)]
struct StoreRouterZkClaims {
    r_st_bit: [GuestGf128; 6],
    r_st_cyc: Vec<GuestGf128>,
    inc_ram_lin: ZkLin,
    r_u: [GuestGf128; 6],
    r_h: [GuestGf128; 2],
    r_st_cyc_out: Vec<GuestGf128>,
    mem_old_lin: ZkLin,
    rs2_lin: ZkLin,
    low_addr_bit_lins: [ZkLin; 3],
    q_st_lin: ZkLin,
}

#[inline(never)]
fn verify_store_router_zk(
    log_cycles: usize,
    proof: &GuestStoreRouterProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
    out: &mut StoreRouterZkClaims,
) -> Result<(), &'static str> {
    transcript.challenge_fill(&mut out.r_st_bit);
    out.r_st_cyc = transcript.challenge_vec(log_cycles);
    out.inc_ram_lin = zk.unblind_wire(proof.inc_ram_eval, b"store-inc-eval", transcript)?;
    let mut stage1_r = [GuestGf128::ZERO; 12];
    let s1_flin = zk.verify_sumcheck_slice(
        &proof.stage1_proof,
        out.inc_ram_lin,
        2,
        &mut stage1_r,
        transcript,
    )?;
    out.r_u.copy_from_slice(&stage1_r[0..6]);
    let r_sel = stage1_r[6];
    out.r_h.copy_from_slice(&stage1_r[7..9]);
    let r_off = &stage1_r[9..12];

    let s1_a_lin = zk.unblind_wire(proof.stage1_a_eval, b"store-s1-a", transcript)?;
    let t_eval = eval_store_table_at(&out.r_st_bit, &out.r_u, r_sel, &out.r_h, r_off);
    zk.assert_eq_scaled(s1_flin, s1_a_lin, t_eval);

    let s2_flin = zk.verify_sumcheck_into(
        &proof.stage2_proof,
        s1_a_lin,
        log_cycles,
        6,
        &mut out.r_st_cyc_out,
        transcript,
    )?;
    let eval_lins: [ZkLin; 6] =
        zk.unblind_array(&proof.stage2_evals, b"store-s2-evals", transcript)?;
    let v_s_lin = zk.lin_comb(
        GuestGf128::ZERO,
        &[
            (eval_lins[0], GuestGf128::ONE + r_sel),
            (eval_lins[1], r_sel),
        ],
    );
    let p1 = zk.verify_product(v_s_lin, eval_lins[2], transcript)?;
    let p2 = zk.verify_product(
        eval_lins[3].add_pub(GuestGf128::ONE + r_off[0]),
        eval_lins[4].add_pub(GuestGf128::ONE + r_off[1]),
        transcript,
    )?;
    let p3 = zk.verify_product(p2, eval_lins[5].add_pub(GuestGf128::ONE + r_off[2]), transcript)?;
    let p4 = zk.verify_product(p1, p3, transcript)?;
    zk.assert_eq_scaled(s2_flin, p4, eq_eval(&out.r_st_cyc, &out.r_st_cyc_out));

    out.mem_old_lin = eval_lins[0];
    out.rs2_lin = eval_lins[1];
    out.low_addr_bit_lins = [eval_lins[3], eval_lins[4], eval_lins[5]];
    out.q_st_lin = eval_lins[2];
    Ok(())
}

#[inline(never)]
pub(crate) fn verify_grand_product_zk(
    expected_log_len: usize,
    proof: &crate::bus::GuestGrandProductProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    r_out: &mut [GuestGf128],
    transcript: &mut GuestTranscript,
) -> Result<(ZkLin, ZkLin), &'static str> {
    let n = proof.log_len;
    if n == 0 || n > 35 || n != expected_log_len || r_out.len() != n || proof.layers.len() != n - 1 {
        return Err("grand product log_len/layers mismatch");
    }
    let root_lin = zk.unblind_wire(proof.root_prod, b"gkr-root", transcript)?;
    zk.verify_nonzero(root_lin, transcript)?;
    let l1_lins: [ZkLin; 2] = zk.unblind_array(&[proof.l1_0, proof.l1_1], b"gkr-l1", transcript)?;
    let prod1 = zk.verify_product(l1_lins[0], l1_lins[1], transcript)?;
    zk.assert_eq(root_lin, prod1);

    let alpha0 = transcript.challenge_gf128();
    r_out[0] = alpha0;
    let mut v_k_lin = zk.lin_comb(
        GuestGf128::ZERO,
        &[
            (l1_lins[0], GuestGf128::ONE + alpha0),
            (l1_lins[1], alpha0),
        ],
    );

    let mut r_prime = [GuestGf128::ZERO; 35];
    for (idx, lp) in proof.layers.iter().enumerate() {
        let k = idx + 1;
        let flin =
            zk.verify_sumcheck_slice(&lp.sumcheck, v_k_lin, 3, &mut r_prime[..k], transcript)?;
        let u_lins: [ZkLin; 2] = zk.unblind_array(&[lp.u0, lp.u1], b"gkr-u", transcript)?;
        let prod_u = zk.verify_product(u_lins[0], u_lins[1], transcript)?;
        zk.assert_eq_scaled(flin, prod_u, eq_eval(&r_out[..k], &r_prime[..k]));

        let alpha_k = transcript.challenge_gf128();
        r_out[0] = alpha_k;
        r_out[1..k + 1].copy_from_slice(&r_prime[..k]);

        v_k_lin = zk.lin_comb(
            GuestGf128::ZERO,
            &[(u_lins[0], GuestGf128::ONE + alpha_k), (u_lins[1], alpha_k)],
        );
    }
    Ok((v_k_lin, root_lin))
}

#[inline(never)]
pub(crate) fn verify_bus_leaf_zk(
    r_leaf: &[GuestGf128],
    v_leaf_lin: ZkLin,
    proof: &crate::bus::GuestBusLeafProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    r_prime: &mut [GuestGf128],
    transcript: &mut GuestTranscript,
) -> Result<(ZkLin, ZkLin), &'static str> {
    let init_lin = v_leaf_lin.add_pub(GuestGf128::ONE);
    let flin = zk.verify_sumcheck_slice(&proof.sumcheck, init_lin, 3, r_prime, transcript)?;
    let eval_lins: [ZkLin; 2] =
        zk.unblind_array(&[proof.en_eval, proof.h_eval], b"bus-leaf-evals", transcript)?;
    let prod_lin = zk.verify_product(eval_lins[0], eval_lins[1].add_pub(GuestGf128::ONE), transcript)?;
    zk.assert_eq_scaled(flin, prod_lin, eq_eval(r_leaf, r_prime));
    Ok((eval_lins[0], eval_lins[1]))
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verify_muldiv_zk(
    comp_id: usize,
    r_bus_bit: &[GuestGf128],
    beta_bus: &[GuestGf128; 5],
    gamma_bus: GuestGf128,
    proof: &GuestMulDivProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
) -> Result<ZkLin, &'static str> {
    let log_rows = proof.log_rows;
    if !(4..=27).contains(&log_rows) || r_bus_bit.len() != 6 {
        return Err("invalid MulDiv log_rows or r_bus_bit");
    }
    let mut outer = SpartanOuterZkResult::default();
    verify_spartan_outer_zk(
        log_rows,
        Some((&proof.s1_row_proof, MULDIV_S1_LOG_ROWS)),
        Some((&proof.s2_row_proof, MULDIV_S2_LOG_ROWS)),
        true,
        &proof.cyc_proof,
        &proof.cyc_evals,
        b"md-cyc-evals",
        zk,
        transcript,
        &mut outer,
    )?;

    let comb = eval_muldiv_matrices_comb(
        &outer.r_row_1,
        &outer.r_row_2,
        &outer.alpha,
        outer.gamma_sc,
    );
    let (r_col, inner_flin) = spartan_inner_sumcheck_zk(
        &proof.inner_col_proof,
        MULDIV_ROW_LOG_BITS,
        comb.c_const,
        &outer.cyc_lins,
        &outer.alpha,
        zk,
        transcript,
    )?;
    let row_w_lin = zk.unblind_wire(proof.row_w_eval, b"md-row-w", transcript)?;
    zk.assert_eq_scaled(inner_flin, row_w_lin, comb.eval_at(&r_col));

    let mut r_gp_leaf = [GuestGf128::ZERO; 28];
    let (v_gp_leaf_lin, gp_root_lin) = verify_grand_product_zk(
        log_rows,
        &proof.gp_proof,
        zk,
        &mut r_gp_leaf[..log_rows],
        transcript,
    )?;
    let mut r_leaf_prime = [GuestGf128::ZERO; 28];
    let (leaf_en_lin, leaf_h_lin) = verify_bus_leaf_zk(
        &r_gp_leaf[..log_rows],
        v_gp_leaf_lin,
        &proof.leaf_proof,
        zk,
        &mut r_leaf_prime[..log_rows],
        transcript,
    )?;

    let bus_lin = leaf_h_lin.add_pub(gamma_bus + beta_bus[0].mul_u64(TAG_MULDIV));
    let mut r_col_bus = [GuestGf128::ZERO; 8];
    let bus_flin =
        zk.verify_sumcheck_slice(&proof.bus_col_proof, bus_lin, 2, &mut r_col_bus, transcript)?;
    let bus_col_lin = zk.unblind_wire(proof.bus_col_eval, b"md-bus-col", transcript)?;
    let (r_bit6, r_word) = r_col_bus.split_at(6);
    let mut pow2_mle = (GuestGf128::ONE + r_bit6[0] + r_bit6[0] * GuestGf128::bit(1))
        * (GuestGf128::ONE + r_bit6[1] + r_bit6[1] * GuestGf128::bit(2));
    for &rj in &r_bit6[2..] {
        pow2_mle *= GuestGf128::ONE + rj;
    }
    let (w0, w1) = (r_word[0], r_word[1]);
    let (w0_n, w1_n) = (GuestGf128::ONE + w0, GuestGf128::ONE + w1);
    let w_col_eval = (w0_n * w1_n) * beta_bus[1] * pow2_mle
        + eq_eval(r_bus_bit, r_bit6)
            * (w0 * w1_n * beta_bus[2] + w0_n * w1 * beta_bus[3] + w0 * w1 * beta_bus[4]);
    zk.assert_eq_scaled(bus_flin, bus_col_lin, w_col_eval);

    claims.push_pair(comp_id, &r_col, &outer.r_cyc, row_w_lin);
    let bits_en: [GuestGf128; MULDIV_ROW_LOG_BITS] =
        core::array::from_fn(|b| GuestGf128::from_bool(((MULDIV_BIT_EN >> b) & 1) != 0));
    claims.push_pair(comp_id, &bits_en, &r_leaf_prime[..log_rows], leaf_en_lin);
    let mut col_bus_padded = [GuestGf128::ZERO; MULDIV_ROW_LOG_BITS];
    col_bus_padded[..8].copy_from_slice(&r_col_bus);
    claims.push_pair(comp_id, &col_bus_padded, &r_leaf_prime[..log_rows], bus_col_lin);

    Ok(gp_root_lin)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verify_coproc_half_bus_zk(
    kind: GuestCoprocKind,
    comp_id: usize,
    log_rows: usize,
    is_out: bool,
    r_bus_bit: &[GuestGf128],
    beta_bus: &[GuestGf128; 4],
    gamma_bus: GuestGf128,
    half: &GuestCoprocBusHalfProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
) -> Result<ZkLin, &'static str> {
    let log_beats = if is_out {
        kind.out_log_beats()
    } else {
        kind.in_log_beats()
    };
    let total_log = log_beats + log_rows;
    if total_log > 35 {
        return Err("coproc half bus log_len out of range");
    }
    let mut r_gp_leaf = [GuestGf128::ZERO; 35];
    let (v_gp_leaf_lin, gp_root_lin) = verify_grand_product_zk(
        total_log,
        &half.gp_proof,
        zk,
        &mut r_gp_leaf[..total_log],
        transcript,
    )?;
    let mut r_leaf_prime = [GuestGf128::ZERO; 35];
    let (leaf_en_lin, leaf_h_lin) = verify_bus_leaf_zk(
        &r_gp_leaf[..total_log],
        v_gp_leaf_lin,
        &half.leaf_proof,
        zk,
        &mut r_leaf_prime[..total_log],
        transcript,
    )?;
    let r_beat = &r_leaf_prime[..log_beats];
    let r_row = &r_leaf_prime[log_beats..total_log];

    let eq_b = eq_table(r_beat);
    let b_len = 1usize << log_beats;
    let mut bv = GuestGf128::ZERO;
    let mut beat_idx_mix = GuestGf128::ZERO;
    for b in 0..b_len {
        if kind.beat_word_col(is_out, b).is_some() {
            bv += eq_b[b];
            if b != 0 {
                beat_idx_mix += eq_b[b].mul_u64(b as u64);
            }
        }
    }

    let const_term =
        bv * (gamma_bus + beta_bus[0].mul_u64(kind.tag())) + beta_bus[1] * beat_idx_mix;
    let bv_inv = bv.inv().ok_or("zero beat_valid_mle")?;
    let en_row_lin = zk.lin_scale(leaf_en_lin, bv_inv);

    let bus_init_lin = leaf_h_lin.add_pub(const_term);
    let bus_col_bits = kind.bus_col_log_bits();
    let mut r_col_bus = [GuestGf128::ZERO; 24];
    let bus_flin = zk.verify_sumcheck_slice(
        &half.bus_col_proof,
        bus_init_lin,
        2,
        &mut r_col_bus[..bus_col_bits],
        transcript,
    )?;
    let bus_col_lin = zk.unblind_wire(half.bus_col_eval, b"cp-bus-col", transcript)?;
    let (r_bit6, r_word) = r_col_bus[..bus_col_bits].split_at(6);
    let eq_words = eq_table(r_word);
    let mut word_acc = bv * beta_bus[2] * eq_words[W_COPROC_CID];
    let mut beat_word_acc = GuestGf128::ZERO;
    for b in 0..b_len {
        if let Some(word_idx) = kind.beat_word_col(is_out, b) {
            beat_word_acc += eq_b[b] * eq_words[word_idx];
        }
    }
    word_acc += beta_bus[3] * beat_word_acc;
    let w_col_eval = eq_eval(r_bus_bit, r_bit6) * word_acc;
    zk.assert_eq_scaled(bus_flin, bus_col_lin, w_col_eval);

    let row_log_bits = kind.row_log_bits();
    let mut pad_bus = [GuestGf128::ZERO; 24];
    claims.push_pair(comp_id, &pad_bus[..row_log_bits], r_row, en_row_lin);
    pad_bus[..bus_col_bits].copy_from_slice(&r_col_bus[..bus_col_bits]);
    claims.push_pair(comp_id, &pad_bus[..row_log_bits], r_row, bus_col_lin);

    Ok(gp_root_lin)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verify_coproc_bus_zk(
    kind: GuestCoprocKind,
    comp_id: usize,
    r_in_bit: &[GuestGf128],
    beta_in: &[GuestGf128; 4],
    gamma_in: GuestGf128,
    r_out_bit: &[GuestGf128],
    beta_out: &[GuestGf128; 4],
    gamma_out: GuestGf128,
    proof: &GuestCoprocProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
) -> Result<(ZkLin, ZkLin), &'static str> {
    let n = proof.log_rows;
    if n == 0 || n > 28 {
        return Err("coproc log_rows out of range");
    }
    if proof.s1_row_proof.is_some() != kind.has_s1()
        || proof.s2_row_proof.is_some() != kind.has_s2()
    {
        return Err("s1/s2 subproof presence mismatch");
    }
    let mut outer = SpartanOuterZkResult::default();
    verify_spartan_outer_zk(
        n,
        proof.s1_row_proof.as_ref().map(|p| (p, kind.s1_log_rows())),
        proof.s2_row_proof.as_ref().map(|p| (p, kind.s2_log_rows())),
        false,
        &proof.cyc_proof,
        &proof.cyc_evals,
        b"cp-cyc-evals",
        zk,
        transcript,
        &mut outer,
    )?;

    let eval_mode = kind.eval_combined_matrices_comb(
        &outer.r_row_1,
        &outer.r_row_2,
        &outer.alpha,
        outer.gamma_sc,
    );
    let c_const = match &eval_mode {
        CoprocMatrixEval::Sha256 { c_const } => *c_const,
        #[cfg(not(feature = "verifier_core_only"))]
        CoprocMatrixEval::Keccak { c_const } => *c_const,
        #[cfg(not(feature = "verifier_core_only"))]
        CoprocMatrixEval::Blake3 { c_const } => *c_const,
        #[cfg(not(feature = "verifier_core_only"))]
        CoprocMatrixEval::Uint256 { c_const, .. } => *c_const,
        CoprocMatrixEval::Comb(comb) => comb.c_const,
    };
    let row_log_bits = kind.row_log_bits();
    let (r_col, inner_flin) = spartan_inner_sumcheck_zk(
        &proof.inner_col_proof,
        row_log_bits,
        c_const,
        &outer.cyc_lins,
        &outer.alpha,
        zk,
        transcript,
    )?;
    let m_eval = match eval_mode {
        CoprocMatrixEval::Sha256 { .. } => {
            eval_sha256_at(&outer.r_row_1, &outer.r_row_2, &r_col, &outer.alpha)
        }
        #[cfg(not(feature = "verifier_core_only"))]
        CoprocMatrixEval::Keccak { .. } => eval_keccak_at(&outer.r_row_1, &r_col, &outer.alpha),
        #[cfg(not(feature = "verifier_core_only"))]
        CoprocMatrixEval::Blake3 { .. } => {
            eval_blake3_at(&outer.r_row_1, &outer.r_row_2, &r_col, &outer.alpha)
        }
        #[cfg(not(feature = "verifier_core_only"))]
        CoprocMatrixEval::Uint256 { gamma, .. } => {
            eval_uint256_at(&outer.r_row_1, &outer.r_row_2, &r_col, &outer.alpha, gamma)
        }
        CoprocMatrixEval::Comb(comb) => comb.eval_at(&r_col),
    };
    let row_w_lin = zk.unblind_wire(proof.row_w_eval, b"cp-row-w", transcript)?;
    zk.assert_eq_scaled(inner_flin, row_w_lin, m_eval);

    claims.push_pair(comp_id, &r_col, &outer.r_cyc, row_w_lin);
    let in_root = verify_coproc_half_bus_zk(
        kind,
        comp_id,
        n,
        false,
        r_in_bit,
        beta_in,
        gamma_in,
        &proof.in_bus,
        zk,
        claims,
        transcript,
    )?;
    let out_root = verify_coproc_half_bus_zk(
        kind,
        comp_id,
        n,
        true,
        r_out_bit,
        beta_out,
        gamma_out,
        &proof.out_bus,
        zk,
        claims,
        transcript,
    )?;
    Ok((in_root, out_root))
}

#[inline(never)]
fn comb_pow_lins(zk: &mut GuestZkVerifierCtx<'_>, lins: &[ZkLin], g: GuestGf128) -> ZkLin {
    let mut pairs = [(ZkLin::ZERO, GuestGf128::ZERO); 4];
    let mut pow = GuestGf128::ONE;
    for (i, &lin) in lins.iter().enumerate() {
        pairs[i] = (lin, pow);
        pow *= g;
    }
    zk.lin_comb(GuestGf128::ZERO, &pairs[..lins.len()])
}

struct ShoutWeightsCtx {
    g_cnt: usize,
    g0: GuestGf128,
    g2: GuestGf128,
    g5: GuestGf128,
    g6: GuestGf128,
    g8_opt: Option<GuestGf128>,
    pc_g_opt: Option<(GuestGf128, GuestGf128)>,
    has_pad_mpc: bool,
    eq_buf: Vec<GuestGf128>,
}

impl ShoutWeightsCtx {
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn new(
        vs: &VirtualSpartanZkClaims,
        r_reg_idx_bit: &[GuestGf128],
        sh: &ShiftRouterZkClaims,
        st: &StoreRouterZkClaims,
        g_cnt: usize,
        g0: GuestGf128,
        g2: GuestGf128,
        g5: GuestGf128,
        g6: GuestGf128,
        g8_opt: Option<GuestGf128>,
        pc_g_opt: Option<(GuestGf128, GuestGf128)>,
        has_pad_mpc: bool,
    ) -> Self {
        let (r_p32, _) = pack32_point_and_scale();
        let mut eq_buf = vec![GuestGf128::ZERO; 220];
        let mut off = 0usize;
        for r in [
            &vs.r_bit[..],
            &vs.r_bit[0..5],
            r_reg_idx_bit,
            &r_p32[..],
            &vs.r_boundary_bit[..],
            &sh.r_hlo[..],
            &sh.r_hhi[..],
            &st.r_h[..],
        ] {
            let len = 1usize << r.len();
            crate::field::eq_table_into(r, &mut eq_buf[off..off + len]);
            off += len;
        }
        Self {
            g_cnt,
            g0,
            g2,
            g5,
            g6,
            g8_opt,
            pc_g_opt,
            has_pad_mpc,
            eq_buf,
        }
    }

    #[inline(never)]
    fn fill_unit(&self, w: &mut [GuestGf128], g: usize, lam_g: GuestGf128) {
        let mut c_vec = [GuestGf128::ZERO; 12];
        c_vec[g] = lam_g;
        let b = &self.eq_buf;
        crate::vm_verify::build_rom_col_weights_into(
            w,
            &c_vec[..self.g_cnt],
            self.g0,
            self.g2,
            self.g5,
            self.g6,
            self.g8_opt,
            self.pc_g_opt,
            self.has_pad_mpc,
            &b[0..64],
            &b[64..96],
            &b[96..104],
            &b[104..136],
            &b[136..168],
            &b[168..184],
            &b[184..216],
            &b[216..220],
        );
    }
}

#[inline(never)]
fn verify_shout_inline_zk(
    inline_rom: &crate::proof_types::GuestPreprocessedRom,
    k_rom: usize,
    r_k: &[GuestGf128],
    lams: &[GuestGf128],
    fetch_lins: &[ZkLin],
    read_final_lin: ZkLin,
    wctx: &ShoutWeightsCtx,
    zk: &mut GuestZkVerifierCtx<'_>,
) {
    let g_cnt = wctx.g_cnt;
    let eq_k = eq_table(r_k);
    let bit_acc = crate::vm_verify::acc_inline_rom_bits(inline_rom, k_rom, &eq_k);
    let mut wg = vec![GuestGf128::ZERO; 1usize << ROM_ROW_LOG_BITS];
    let mut pairs = [(ZkLin::ZERO, GuestGf128::ZERO); 12];
    for g in 0..g_cnt {
        wctx.fill_unit(&mut wg, g, lams[g]);
        pairs[g] = (fetch_lins[g], crate::field::dot(&bit_acc, &wg));
    }
    let rhs_lin = zk.lin_comb(GuestGf128::ZERO, &pairs[..g_cnt]);
    zk.assert_eq(read_final_lin, rhs_lin);
}

#[cfg(not(feature = "inline_rom_only"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verify_shout_committed_zk(
    hdr: &crate::proof_types::GuestCommittedRomHeader,
    rom_open: &GuestRomOpeningProof,
    bc_addr_bits: usize,
    next_after_end: Option<(u32, u32)>,
    r_k: &[GuestGf128],
    lams: &[GuestGf128],
    fetch_lins: &[ZkLin],
    read_final_lin: ZkLin,
    wctx: &ShoutWeightsCtx,
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    let g_cnt = wctx.g_cnt;
    let mut r_b = Vec::new();
    let col_final_lin = zk.verify_sumcheck_into(
        &rom_open.col_sumcheck,
        read_final_lin,
        ROM_ROW_LOG_BITS,
        2,
        &mut r_b,
        transcript,
    )?;
    let eq_rb = eq_table(&r_b);
    let mut wg = vec![GuestGf128::ZERO; 1usize << ROM_ROW_LOG_BITS];
    let mut pairs = [(ZkLin::ZERO, GuestGf128::ZERO); 12];
    for g in 0..g_cnt {
        wctx.fill_unit(&mut wg, g, lams[g]);
        pairs[g] = (fetch_lins[g], dot(&wg, &eq_rb));
    }
    let w_lin = zk.lin_comb(GuestGf128::ZERO, &pairs[..g_cnt]);
    zk.assert_eq_scaled(col_final_lin, w_lin, rom_open.rom_point_eval);
    transcript.absorb_gf128(b"rom-point-eval", rom_open.rom_point_eval);
    let rom_layout = GuestMosaicLayout::from_log_bits(&[bc_addr_bits + ROM_ROW_LOG_BITS])?;
    let mut point = Vec::with_capacity(ROM_ROW_LOG_BITS + bc_addr_bits);
    point.extend_from_slice(&r_b);
    point.extend_from_slice(r_k);
    let mut rom_claims = vec![GuestBitClaim {
        comp_id: 0,
        point,
        value: rom_open.rom_point_eval,
    }];
    crate::vm_verify::append_next_arch_first_rom_claim(
        &mut rom_claims,
        bc_addr_bits,
        next_after_end,
        transcript,
    );
    verify_mosaic(
        &rom_layout,
        &hdr.rom_commitment,
        &rom_claims,
        &rom_open.mosaic_proof,
        transcript,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verify_binary_shout_zk(
    rom: GuestRomOracle<'_>,
    bc_addr_bits: usize,
    c_bits: usize,
    log_cycles: usize,
    base_comp: usize,
    vs: &VirtualSpartanZkClaims,
    r_reg_idx_bit: &[GuestGf128],
    r_reg_idx_cyc: &[GuestGf128],
    reg_idx_lins: &[ZkLin; 3],
    sh: &ShiftRouterZkClaims,
    st: &StoreRouterZkClaims,
    muldiv_shout: Option<(&[GuestGf128], ZkLin, ZkLin)>,
    precompile_shout: Option<(
        &[GuestGf128],
        ZkLin,
        ZkLin,
        ZkLin,
        &[GuestGf128],
        ZkLin,
        ZkLin,
        ZkLin,
    )>,
    next_after_end: Option<(u32, u32)>,
    proof: &GuestBinaryShoutProof,
    rom_opening: Option<&GuestRomOpeningProof>,
    zk: &mut GuestZkVerifierCtx<'_>,
    claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    if c_bits == 0 || bc_addr_bits % c_bits != 0 {
        return Err("rom_addr_bits must be divisible by c_bits");
    }
    let d = bc_addr_bits / c_bits;
    let k_rom = 1usize << bc_addr_bits;

    let g0 = transcript.challenge_gf128();
    let g2 = transcript.challenge_gf128();
    let g5 = transcript.challenge_gf128();
    let g6 = transcript.challenge_gf128();

    let g0_lin = comb_pow_lins(zk, &[vs.bc_imm, vs.bc_meta_lo, vs.bc_meta_hi, vs.bc_flags], g0);
    let g2_lin = comb_pow_lins(zk, &[vs.sh_micro_pc_claim, vs.sh_arch_first_claim], g2);
    let g5_lin = comb_pow_lins(zk, reg_idx_lins, g5);
    let g6_lin = comb_pow_lins(zk, &[sh.q_lo_lin, sh.q_hi_lin], g6);

    let mut group_lins = [(ZkLin::ZERO); 12];
    group_lins[..8].copy_from_slice(&[
        g0_lin,
        vs.pc_is_jalr_claim,
        g2_lin,
        ZkLin::public(vs.init_mpc_claim),
        ZkLin::public(vs.final_mpc_claim),
        g5_lin,
        g6_lin,
        st.q_st_lin,
    ]);
    let zero_cyc = vec![GuestGf128::ZERO; log_cycles];
    let final_cyc = crate::vm_verify::cycle_bits_vec(vs.final_mpc_cycle, log_cycles);
    let pad_cyc_opt = vs
        .pad_mpc_claim
        .map(|(a, _)| crate::vm_verify::cycle_bits_vec(a, log_cycles));
    let mut r_js: [&[GuestGf128]; 12] = [
        &vs.r_cyc,
        &vs.r_pc,
        &vs.r_sh,
        &zero_cyc,
        &final_cyc,
        r_reg_idx_cyc,
        &sh.r_shift_cyc,
        &st.r_st_cyc_out,
        &[],
        &[],
        &[],
        &[],
    ];
    let mut g_cnt = 8usize;

    let g8_opt = muldiv_shout.map(|(r_leaf_p, en_lin, op_lin)| {
        let g8 = transcript.challenge_gf128();
        group_lins[g_cnt] = comb_pow_lins(zk, &[en_lin, op_lin], g8);
        r_js[g_cnt] = r_leaf_p;
        g_cnt += 1;
        g8
    });
    let pc_g_opt = precompile_shout.map(
        |(r_in_p, en_in, tag_in, beat_in, r_out_p, en_out, tag_out, beat_out)| {
            let g_in = transcript.challenge_gf128();
            let g_out = transcript.challenge_gf128();
            group_lins[g_cnt] = comb_pow_lins(zk, &[en_in, tag_in, beat_in], g_in);
            r_js[g_cnt] = r_in_p;
            g_cnt += 1;
            group_lins[g_cnt] = comb_pow_lins(zk, &[en_out, tag_out, beat_out], g_out);
            r_js[g_cnt] = r_out_p;
            g_cnt += 1;
            (g_in, g_out)
        },
    );
    let has_pad_mpc = if let (Some((_, pad_claim)), Some(ref pad_cyc)) = (vs.pad_mpc_claim, &pad_cyc_opt) {
        group_lins[g_cnt] = ZkLin::public(pad_claim);
        r_js[g_cnt] = pad_cyc.as_slice();
        g_cnt += 1;
        true
    } else {
        false
    };

    if proof.group_fetch_evals.len() != g_cnt {
        return Err("shout group count mismatch");
    }
    let mut lams = [GuestGf128::ZERO; 12];
    transcript.challenge_fill(&mut lams[..g_cnt]);
    let mut pairs = [(ZkLin::ZERO, GuestGf128::ZERO); 12];
    for g in 0..g_cnt {
        pairs[g] = (group_lins[g], lams[g]);
    }
    let init_lin = zk.lin_comb(GuestGf128::ZERO, &pairs[..g_cnt]);
    let mut r_k = Vec::new();
    let read_final_lin = zk.verify_sumcheck_into(
        &proof.read_proof,
        init_lin,
        bc_addr_bits,
        2,
        &mut r_k,
        transcript,
    )?;
    let mut fetch_lins = [ZkLin::ZERO; 12];
    zk.unblind_into(&mut fetch_lins[..g_cnt], &proof.group_fetch_evals, b"shout-fetch-evals", transcript)?;

    let wctx = ShoutWeightsCtx::new(
        vs,
        r_reg_idx_bit,
        sh,
        st,
        g_cnt,
        g0,
        g2,
        g5,
        g6,
        g8_opt,
        pc_g_opt,
        has_pad_mpc,
    );

    if let GuestRomOracle::Inline(inline_rom) = rom {
        if rom_opening.is_some() {
            return Err("unexpected rom_opening for inline ROM");
        }
        verify_shout_inline_zk(
            inline_rom,
            k_rom,
            &r_k,
            &lams,
            &fetch_lins,
            read_final_lin,
            &wctx,
            zk,
        );
    }

    let mut mus = [GuestGf128::ZERO; 12];
    transcript.challenge_fill(&mut mus[..g_cnt]);
    for g in 0..g_cnt {
        pairs[g] = (fetch_lins[g], mus[g]);
    }
    let virt_lin = zk.lin_comb(GuestGf128::ZERO, &pairs[..g_cnt]);
    verify_addr_virtualization_zk(
        d,
        c_bits,
        base_comp,
        &r_k,
        &r_js[..g_cnt],
        &mus[..g_cnt],
        virt_lin,
        &proof.addr_virt_proof,
        zk,
        claims,
        transcript,
    )?;
    verify_onehot_batch_zk(
        d,
        c_bits,
        log_cycles,
        base_comp,
        &proof.onehot_proof,
        zk,
        claims,
        transcript,
    )?;

    #[cfg(not(feature = "inline_rom_only"))]
    if let GuestRomOracle::Committed(hdr) = rom {
        let rom_open = rom_opening.ok_or("missing rom_opening for committed ROM")?;
        verify_shout_committed_zk(
            hdr,
            rom_open,
            bc_addr_bits,
            next_after_end,
            &r_k,
            &lams,
            &fetch_lins,
            read_final_lin,
            &wctx,
            zk,
            transcript,
        )?;
    }

    Ok(())
}

#[derive(Default)]
struct CpuBusPortOut {
    root: ZkLin,
    r_leaf: Vec<GuestGf128>,
    en: ZkLin,
    tag: ZkLin,
    op_or_beat: ZkLin,
}

#[derive(Default)]
struct MuldivShoutOut {
    r_leaf: Vec<GuestGf128>,
    en: ZkLin,
    op: ZkLin,
}

#[derive(Default)]
struct PrecompilesShoutOut {
    r_in_leaf: Vec<GuestGf128>,
    r_out_leaf: Vec<GuestGf128>,
    in_en: ZkLin,
    in_tag: ZkLin,
    in_beat: ZkLin,
    out_en: ZkLin,
    out_tag: ZkLin,
    out_beat: ZkLin,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verify_cpu_bus_port_zk(
    log_cycles: usize,
    r_bus_bit: &[GuestGf128],
    beta: &[GuestGf128],
    gamma: GuestGf128,
    gp_proof: &crate::bus::GuestGrandProductProof,
    leaf_proof: &crate::bus::GuestBusLeafProof,
    words: &[GuestGf128],
    words_label: &[u8],
    word_comp_ids: &[usize],
    pub_tag: Option<u64>,
    tag_eval: GuestGf128,
    tag_label: &[u8],
    op_or_beat_eval: GuestGf128,
    op_or_beat_label: &[u8],
    zk: &mut GuestZkVerifierCtx<'_>,
    claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
    out: &mut CpuBusPortOut,
) -> Result<(), &'static str> {
    if words.len() != word_comp_ids.len() || words.len() > 4 || log_cycles > 28 {
        return Err("cpu bus word count mismatch");
    }
    let n_words = words.len();
    let mut r_gp = [GuestGf128::ZERO; 28];
    let (v_gp_lin, root_lin) =
        verify_grand_product_zk(log_cycles, gp_proof, zk, &mut r_gp[..log_cycles], transcript)?;
    let mut r_leaf = [GuestGf128::ZERO; 28];
    let (en_lin, h_lin) = verify_bus_leaf_zk(
        &r_gp[..log_cycles],
        v_gp_lin,
        leaf_proof,
        zk,
        &mut r_leaf[..log_cycles],
        transcript,
    )?;
    let mut w_lins = [ZkLin::ZERO; 4];
    zk.unblind_into(&mut w_lins[..n_words], words, words_label, transcript)?;
    let mut pairs = [(ZkLin::ZERO, GuestGf128::ZERO); 6];
    let (tag_lin, op_beat_lin, pub_off, n_fixed) = if let Some(tag_val) = pub_tag {
        let op_lin = zk.unblind_wire(op_or_beat_eval, op_or_beat_label, transcript)?;
        pairs[0] = (op_lin, beta[1]);
        (ZkLin::ZERO, op_lin, gamma + beta[0].mul_u64(tag_val), 1usize)
    } else {
        let tag_lin = zk.unblind_wire(tag_eval, tag_label, transcript)?;
        let beat_lin = zk.unblind_wire(op_or_beat_eval, op_or_beat_label, transcript)?;
        pairs[0] = (tag_lin, beta[0]);
        pairs[1] = (beat_lin, beta[1]);
        (tag_lin, beat_lin, gamma, 2usize)
    };
    for i in 0..n_words {
        pairs[n_fixed + i] = (w_lins[i], beta[2 + i]);
    }
    let exp_h = zk.lin_comb(pub_off, &pairs[..n_fixed + n_words]);
    zk.assert_eq(h_lin, exp_h);
    for (&cid, &wl) in word_comp_ids.iter().zip(&w_lins[..n_words]) {
        claims.push_pair(cid, r_bus_bit, &r_leaf[..log_cycles], wl);
    }
    out.root = root_lin;
    out.r_leaf.clear();
    out.r_leaf.extend_from_slice(&r_leaf[..log_cycles]);
    out.en = en_lin;
    out.tag = tag_lin;
    out.op_or_beat = op_beat_lin;
    Ok(())
}

#[inline(never)]
fn verify_step_muldiv_zk(
    log_cycles: usize,
    bus_aux_cid: usize,
    muldiv_cid: usize,
    md: &crate::proof_types::GuestMagnetarMulDivProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    mosaic_claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
    out: &mut MuldivShoutOut,
) -> Result<(), &'static str> {
    let mut r_bus_bit = [GuestGf128::ZERO; 6];
    let mut beta_bus = [GuestGf128::ZERO; 5];
    transcript.challenge_fill(&mut r_bus_bit);
    transcript.challenge_fill(&mut beta_bus);
    let gamma_bus = transcript.challenge_gf128();

    let mut cpu = CpuBusPortOut::default();
    verify_cpu_bus_port_zk(
        log_cycles,
        &r_bus_bit,
        &beta_bus,
        gamma_bus,
        &md.cpu_gp_proof,
        &md.cpu_leaf_proof,
        &md.cpu_words,
        b"cpu-bus-words",
        &[0, 1, bus_aux_cid],
        Some(TAG_MULDIV),
        GuestGf128::ZERO,
        b"",
        md.cpu_op_eval,
        b"cpu-bus-op",
        zk,
        mosaic_claims,
        transcript,
        &mut cpu,
    )?;

    #[cfg(feature = "verifier_core_only")]
    {
        let _ = (muldiv_cid, r_bus_bit, beta_bus, gamma_bus, md, zk, mosaic_claims, transcript, out, cpu);
        return Err("muldiv disabled in core-only verifier");
    }
    #[cfg(not(feature = "verifier_core_only"))]
    {
        let md_root_lin = verify_muldiv_zk(
            muldiv_cid,
            &r_bus_bit,
            &beta_bus,
            gamma_bus,
            &md.muldiv_proof,
            zk,
            mosaic_claims,
            transcript,
        )?;
        zk.assert_eq(cpu.root, md_root_lin);
        out.r_leaf = cpu.r_leaf;
        out.en = cpu.en;
        out.op = cpu.op_or_beat;
        Ok(())
    }
}

#[inline(never)]
fn verify_step_precompiles_zk(
    log_cycles: usize,
    ccs_specs: &[crate::ccs::GuestDualCcsSpec],
    ids: &crate::vm_verify::CompIds,
    pre: &crate::proof_types::GuestMagnetarPrecompilesProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    mosaic_claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
    out: &mut PrecompilesShoutOut,
) -> Result<(), &'static str> {
    let mut r_in_bit = [GuestGf128::ZERO; 6];
    let mut beta_in = [GuestGf128::ZERO; 4];
    transcript.challenge_fill(&mut r_in_bit);
    transcript.challenge_fill(&mut beta_in);
    let gamma_in = transcript.challenge_gf128();
    let mut r_out_bit = [GuestGf128::ZERO; 6];
    let mut beta_out = [GuestGf128::ZERO; 4];
    transcript.challenge_fill(&mut r_out_bit);
    transcript.challenge_fill(&mut beta_out);
    let gamma_out = transcript.challenge_gf128();

    let mut cpu_in = CpuBusPortOut::default();
    verify_cpu_bus_port_zk(
        log_cycles,
        &r_in_bit,
        &beta_in,
        gamma_in,
        &pre.cpu_in_gp,
        &pre.cpu_in_leaf,
        &pre.cpu_in_words,
        b"pc-in-words",
        &[5, 4],
        None,
        pre.cpu_in_tag_eval,
        b"pc-in-tag",
        pre.cpu_in_beat_eval,
        b"pc-in-beat",
        zk,
        mosaic_claims,
        transcript,
        &mut cpu_in,
    )?;
    let mut cpu_out = CpuBusPortOut::default();
    verify_cpu_bus_port_zk(
        log_cycles,
        &r_out_bit,
        &beta_out,
        gamma_out,
        &pre.cpu_out_gp,
        &pre.cpu_out_leaf,
        &pre.cpu_out_words,
        b"pc-out-words",
        &[5, ids.bus_aux],
        None,
        pre.cpu_out_tag_eval,
        b"pc-out-tag",
        pre.cpu_out_beat_eval,
        b"pc-out-beat",
        zk,
        mosaic_claims,
        transcript,
        &mut cpu_out,
    )?;

    let mut in_roots = [ZkLin::ZERO; 11 + crate::ccs::MAX_CUSTOM_CCS_SLOTS];
    let mut out_roots = [ZkLin::ZERO; 11 + crate::ccs::MAX_CUSTOM_CCS_SLOTS];
    let mut nc = 0usize;
    for (opt_cp, opt_cid, kind) in [
        (&pre.sha256_proof, ids.sha256, GuestCoprocKind::Sha256),
        (&pre.keccak_proof, ids.keccak, GuestCoprocKind::Keccak),
        (&pre.gf128_proof, ids.gf128, GuestCoprocKind::Gf128),
        (&pre.gf128_dot_proof, ids.gf128_dot, GuestCoprocKind::Gf128Dot),
        (&pre.gf128_mul16_proof, ids.gf128_mul16, GuestCoprocKind::Gf128Mul16),
        (&pre.mul32_8_proof, ids.mul32_8, GuestCoprocKind::Mul32x8),
        (&pre.ntt_bfly8_proof, ids.ntt_bfly8, GuestCoprocKind::NttBfly8),
        (&pre.blake3_proof, ids.blake3, GuestCoprocKind::Blake3),
        (&pre.uint256_proof, ids.uint256, GuestCoprocKind::Uint256),
        (&pre.m31_mul8_proof, ids.m31_mul8, GuestCoprocKind::M31Mul8),
        (&pre.gfb254_mul_proof, ids.gfb254_mul, GuestCoprocKind::Gfb254Mul),
    ] {
        if let (Some(cp), Some(cid)) = (opt_cp.as_ref(), opt_cid) {
            #[cfg(feature = "verifier_core_only")]
            if matches!(
                kind,
                GuestCoprocKind::Keccak
                    | GuestCoprocKind::Mul32x8
                    | GuestCoprocKind::NttBfly8
                    | GuestCoprocKind::Blake3
                    | GuestCoprocKind::Uint256
                    | GuestCoprocKind::M31Mul8
                    | GuestCoprocKind::Gfb254Mul
            ) {
                return Err("coproc disabled in core-only verifier");
            }
            let (ir, or) = verify_coproc_bus_zk(
                kind,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                zk,
                mosaic_claims,
                transcript,
            )?;
            in_roots[nc] = ir;
            out_roots[nc] = or;
            nc += 1;
        }
    }
    for (slot, cp) in &pre.custom_ccs_proofs {
        let tag = crate::ccs::TAG_CUSTOM_CCS_BASE + *slot as u64;
        let sp = ccs_specs
            .iter()
            .find(|s| s.tag == tag)
            .ok_or("missing custom CCS spec")?;
        let cid = ids.custom_ccs[*slot as usize].ok_or("missing custom CCS comp_id")?;
        let (ir, or) = crate::ccs::verify_ccs_coproc_bus_zk_guest(
            sp,
            cid,
            cp.ccs_proof.log_rows,
            &r_in_bit,
            &beta_in,
            gamma_in,
            &r_out_bit,
            &beta_out,
            gamma_out,
            cp,
            zk,
            mosaic_claims,
            transcript,
        )?;
        in_roots[nc] = ir;
        out_roots[nc] = or;
        nc += 1;
    }
    if nc == 0 {
        return Err("missing active precompile proof");
    }
    let acc_in = mul_chain_verifier_zk(&in_roots[..nc], zk, transcript)?;
    zk.assert_eq(cpu_in.root, acc_in);
    let acc_out = mul_chain_verifier_zk(&out_roots[..nc], zk, transcript)?;
    zk.assert_eq(cpu_out.root, acc_out);

    out.r_in_leaf = cpu_in.r_leaf;
    out.r_out_leaf = cpu_out.r_leaf;
    out.in_en = cpu_in.en;
    out.in_tag = cpu_in.tag;
    out.in_beat = cpu_in.op_or_beat;
    out.out_en = cpu_out.en;
    out.out_tag = cpu_out.tag;
    out.out_beat = cpu_out.op_or_beat;
    Ok(())
}

// ============================================================================
// Top-Level ZK Guest Verifier Entrypoints
// ============================================================================

#[inline(never)]
fn check_zk_proof_config(
    rom: GuestRomOracle<'_>,
    initial_ram: Option<&GuestSparseInitialRam>,
    initial_regs_sparse: &GuestSparseInitialRam,
    mem_cont_log_rows: Option<usize>,
    proof: &GuestMagnetarZkProof,
) -> Result<GuestCoprocLayout, &'static str> {
    rom.validate()?;
    match rom {
        GuestRomOracle::Inline(_) => {
            if proof.rom_opening.is_some() {
                return Err("unexpected rom_opening for inline ROM");
            }
        }
        #[cfg(not(feature = "inline_rom_only"))]
        GuestRomOracle::Committed(_) => {
            if proof.rom_opening.is_none() {
                return Err("missing rom_opening for committed ROM");
            }
        }
    }
    if let Some(mem) = initial_ram {
        mem.validate(rom.ram_addr_bits())?;
    }
    initial_regs_sparse.validate(REG_ADDR_BITS)?;

    let has_muldiv = rom.uses_muldiv();
    let has_precompiles = rom.uses_precompiles();
    let p_cfg = rom.precompile_cfg();

    if proof.muldiv.is_some() != has_muldiv || proof.precompiles.is_some() != has_precompiles {
        return Err("muldiv/precompiles proof presence mismatch with public ROM");
    }
    if let Some(ref pre) = proof.precompiles {
        if pre.sha256_proof.is_some() != p_cfg.sha256
            || pre.keccak_proof.is_some() != p_cfg.keccak
            || pre.gf128_proof.is_some() != p_cfg.gf128
            || pre.gf128_dot_proof.is_some() != p_cfg.gf128_dot
            || pre.gf128_mul16_proof.is_some() != p_cfg.gf128_mul16
            || pre.mul32_8_proof.is_some() != p_cfg.mul32_8
            || pre.ntt_bfly8_proof.is_some() != p_cfg.ntt_bfly8
            || pre.blake3_proof.is_some() != p_cfg.blake3
            || pre.uint256_proof.is_some() != p_cfg.uint256
            || pre.m31_mul8_proof.is_some() != p_cfg.m31_mul8
            || pre.gfb254_mul_proof.is_some() != p_cfg.gfb254_mul
        {
            return Err("precompile subproof presence mismatch with public ROM");
        }
        let mut proof_mask = 0u16;
        let mut prev_slot: Option<u8> = None;
        for (slot, _) in &pre.custom_ccs_proofs {
            if (*slot as usize) >= crate::ccs::MAX_CUSTOM_CCS_SLOTS {
                return Err("custom CCS slot out of bounds");
            }
            if prev_slot.is_some_and(|p| *slot <= p) {
                return Err("custom CCS proofs must be strictly ascending by slot");
            }
            prev_slot = Some(*slot);
            proof_mask |= 1u16 << *slot;
        }
        if proof_mask != p_cfg.custom_ccs_mask {
            return Err("custom CCS proof slots mismatch with ROM mask");
        }
        if crate::ccs::ccs_registry_digest(p_cfg.custom_ccs_mask, rom.ccs_specs())
            != rom.ccs_specs_digest()
        {
            return Err("custom CCS specs digest mismatch with ROM");
        }
    } else if p_cfg.custom_ccs_mask != 0 {
        return Err("missing precompiles bundle for custom CCS mask");
    }

    Ok(GuestCoprocLayout {
        has_bus_aux: rom.uses_bus_aux(),
        muldiv_log_rows: proof.muldiv.as_ref().map(|m| m.muldiv_proof.log_rows),
        sha256_log_rows: proof
            .precompiles
            .as_ref()
            .and_then(|p| p.sha256_proof.as_ref().map(|c| c.log_rows)),
        keccak_log_rows: proof
            .precompiles
            .as_ref()
            .and_then(|p| p.keccak_proof.as_ref().map(|c| c.log_rows)),
        gf128_log_rows: proof
            .precompiles
            .as_ref()
            .and_then(|p| p.gf128_proof.as_ref().map(|c| c.log_rows)),
        gf128_dot_log_rows: proof
            .precompiles
            .as_ref()
            .and_then(|p| p.gf128_dot_proof.as_ref().map(|c| c.log_rows)),
        gf128_mul16_log_rows: proof
            .precompiles
            .as_ref()
            .and_then(|p| p.gf128_mul16_proof.as_ref().map(|c| c.log_rows)),
        mul32_8_log_rows: proof
            .precompiles
            .as_ref()
            .and_then(|p| p.mul32_8_proof.as_ref().map(|c| c.log_rows)),
        ntt_bfly8_log_rows: proof
            .precompiles
            .as_ref()
            .and_then(|p| p.ntt_bfly8_proof.as_ref().map(|c| c.log_rows)),
        blake3_log_rows: proof
            .precompiles
            .as_ref()
            .and_then(|p| p.blake3_proof.as_ref().map(|c| c.log_rows)),
        uint256_log_rows: proof
            .precompiles
            .as_ref()
            .and_then(|p| p.uint256_proof.as_ref().map(|c| c.log_rows)),
        m31_mul8_log_rows: proof
            .precompiles
            .as_ref()
            .and_then(|p| p.m31_mul8_proof.as_ref().map(|c| c.log_rows)),
        gfb254_mul_log_rows: proof
            .precompiles
            .as_ref()
            .and_then(|p| p.gfb254_mul_proof.as_ref().map(|c| c.log_rows)),
        custom_ccs: {
            let mut arr = [None; crate::ccs::MAX_CUSTOM_CCS_SLOTS];
            if let Some(ref pre) = proof.precompiles {
                for (slot, cp) in &pre.custom_ccs_proofs {
                    let tag = crate::ccs::TAG_CUSTOM_CCS_BASE + *slot as u64;
                    let sp = rom
                        .ccs_specs()
                        .iter()
                        .find(|s| s.tag == tag)
                        .ok_or("missing custom CCS spec")?;
                    arr[*slot as usize] = Some((cp.ccs_proof.log_rows, sp.row_log_bits));
                }
            }
            arr
        },
        mem_cont_log_rows,
    })
}

#[inline(never)]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn verify_magnetar_zk_with_hook(
    rom: GuestRomOracle<'_>,
    rom_digest_bytes: &[u8; 32],
    initial_ram: Option<&GuestSparseInitialRam>,
    ram_m0_override: Option<GuestGf128>,
    initial_ram_digest: &[u8; 32],
    initial_regs_sparse: &GuestSparseInitialRam,
    vs_boundaries: GuestVirtualSpartanBoundaries,
    segment_ctx_digest: Option<&[u8; 32]>,
    mem_cont_log_rows: Option<usize>,
    proof: &GuestMagnetarZkProof,
    before_open: Option<
        &mut dyn FnMut(
            Option<usize>,
            Option<usize>,
            &[GuestGf128; 6],
            &[GuestGf128],
            Option<ZkLin>,
            &mut GuestZkVerifierCtx<'_>,
            &mut ZkMosaicClaims,
            &mut GuestTranscript,
        ) -> Result<(), &'static str>,
    >,
) -> Result<(), &'static str> {
    let coproc_layout = check_zk_proof_config(
        rom,
        initial_ram,
        initial_regs_sparse,
        mem_cont_log_rows,
        proof,
    )?;
    let n = proof.log_cycles;
    let ram_addr_bits = rom.ram_addr_bits();
    let bc_addr_bits = padded_bc_addr_bits(rom.rom_addr_bits());
    let ram_d = ram_addr_bits / 4;
    let bc_d = bc_addr_bits / 4;
    let ids = compute_coproc_comp_ids(coproc_layout, ram_d, bc_d);
    let layout = magnetar_mosaic_layout_zk(n, ram_addr_bits, bc_addr_bits, coproc_layout)?;
    if proof.commitment.log_size != layout.packed_log_len {
        return Err("commitment log_size does not match ZK layout");
    }
    let (exp_rand, exp_prods) = guest_zk_aux_budget(
        n,
        ram_addr_bits,
        bc_addr_bits,
        coproc_layout,
        rom.ccs_specs(),
        &layout,
    );
    if proof.zk_num_rand_slots != exp_rand || proof.zk_num_prods != exp_prods {
        return Err("zk_aux budget does not match public shape");
    }

    let mut zk = GuestZkVerifierCtx::new(
        proof.cm_zk_aux,
        proof.zk_aux_log_m,
        proof.zk_num_rand_slots,
        proof.zk_num_prods,
        &proof.sc_masked_inits,
        &proof.zk_products,
    )?;

    let mut transcript = init_magnetar_transcript(
        rom_digest_bytes,
        initial_ram_digest,
        n,
        bc_addr_bits,
        coproc_layout,
        segment_ctx_digest,
    );
    transcript.absorb_bytes(b"mosaic-root", &proof.commitment.root);
    transcript.absorb_hash(b"zk-aux-cm", &proof.cm_zk_aux);
    transcript.absorb_u64(b"zk-aux-log-m", proof.zk_aux_log_m as u64);
    transcript.absorb_u64(b"zk-aux-rand", proof.zk_num_rand_slots as u64);
    transcript.absorb_u64(b"zk-aux-prod", proof.zk_num_prods as u64);

    let mut mosaic_claims = ZkMosaicClaims::new();
    let mut ram_r_bit = [GuestGf128::ZERO; 6];
    let mut ram_r_k = Vec::new();
    let mut ram_m0_lin: Option<ZkLin> = None;

    {
        let mut vs_zk = VirtualSpartanZkClaims::default();
        verify_virtual_spartan_with_boundaries_zk(
            rom.rom_base(),
            rom.ram_base(),
            vs_boundaries,
            n,
            rom.uses_bus_aux(),
            &proof.virtual_spartan,
            &mut zk,
            &mut transcript,
            &mut vs_zk,
        )?;
        ram_r_bit.copy_from_slice(&vs_zk.r_bit);

        if let Some(ba_lin) = vs_zk.bus_aux {
            mosaic_claims.push_pair(ids.bus_aux, &vs_zk.r_bit, &vs_zk.r_cyc, ba_lin);
        }
        for s in 0..8 {
            mosaic_claims.push_pair(s, &vs_zk.r_bit, &vs_zk.r_cyc, vs_zk.direct_seg_lins[s]);
        }
        let (r_p32, _) = pack32_point_and_scale();
        let pt_next_mpc = [r_p32[0], r_p32[1], r_p32[2], r_p32[3], r_p32[4], GuestGf128::ZERO];
        mosaic_claims.push_pair(7, &pt_next_mpc, &vs_zk.r_pc, vs_zk.ctrl_next_mpc_claim);
        let pt_jalr_tgt = [r_p32[0], r_p32[1], r_p32[2], r_p32[3], r_p32[4], GuestGf128::ONE];
        mosaic_claims.push_pair(7, &pt_jalr_tgt, &vs_zk.r_pc, vs_zk.ctrl_jalr_tgt_claim);

        let mut r_reg_idx_bit = [GuestGf128::ZERO; 3];
        let mut r_reg_idx_cyc = Vec::new();
        let mut reg_idx_lins = [ZkLin::ZERO; 3];
        verify_reg_and_ram_zk(
            ram_addr_bits,
            ram_d,
            n,
            initial_ram,
            ram_m0_override,
            Some(&mut ram_m0_lin),
            Some(&mut ram_r_k),
            initial_regs_sparse,
            &vs_zk,
            proof,
            &mut zk,
            &mut mosaic_claims,
            &mut transcript,
            &mut r_reg_idx_bit,
            &mut r_reg_idx_cyc,
            &mut reg_idx_lins,
        )?;

        verify_routers_coprocs_shout_zk(
            rom,
            bc_addr_bits,
            ram_d,
            n,
            &ids,
            &vs_zk,
            &r_reg_idx_bit,
            &r_reg_idx_cyc,
            &reg_idx_lins,
            vs_boundaries.next_after_end,
            proof,
            &mut zk,
            &mut mosaic_claims,
            &mut transcript,
        )?;
    }

    if let Some(hook) = before_open {
        hook(
            ids.mem_words,
            ids.mem_oh_base,
            &ram_r_bit,
            &ram_r_k,
            ram_m0_lin,
            &mut zk,
            &mut mosaic_claims,
            &mut transcript,
        )?;
    }

    verify_mosaic_zk_with_ctx(
        &layout,
        &proof.commitment,
        &mosaic_claims,
        &proof.mosaic_zk_proof,
        &mut zk,
        &mut transcript,
    )?;
    zk.finish(&proof.zk_aux_proof, &mut transcript)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verify_magnetar_zk_with_digests(
    rom: GuestRomOracle<'_>,
    rom_digest_bytes: &[u8; 32],
    initial_ram: Option<&GuestSparseInitialRam>,
    initial_ram_digest: &[u8; 32],
    initial_regs_sparse: &GuestSparseInitialRam,
    vs_boundaries: GuestVirtualSpartanBoundaries,
    segment_ctx_digest: Option<&[u8; 32]>,
    mem_cont_log_rows: Option<usize>,
    proof: &GuestMagnetarZkProof,
    committed_pub: Option<(&[u64; 4], &GuestDeltaLinkProof)>,
) -> Result<(), &'static str> {
    let mut pub_hook = |_: Option<usize>,
                        _: Option<usize>,
                        _: &[GuestGf128; 6],
                        _: &[GuestGf128],
                        _: Option<ZkLin>,
                        zk: &mut GuestZkVerifierCtx<'_>,
                        mc: &mut ZkMosaicClaims,
                        tr: &mut GuestTranscript|
     -> Result<(), &'static str> {
        if let Some((pub_out_words, reg_end_link)) = committed_pub {
            let mut r_end_bit = [GuestGf128::ZERO; 6];
            let mut r_pub = [GuestGf128::ZERO; 2];
            tr.challenge_fill(&mut r_end_bit);
            tr.challenge_fill(&mut r_pub);
            let r_end_k = [
                r_pub[0],
                r_pub[1],
                GuestGf128::ONE,
                GuestGf128::ZERO,
                GuestGf128::ZERO,
                GuestGf128::ONE,
            ];
            let expected = eval_pub_out_mle(pub_out_words, &r_end_bit, &r_pub);
            verify_delta_link_pub_zk(
                2,
                3,
                14,
                8,
                proof.log_cycles,
                &r_end_bit,
                &r_end_k,
                expected,
                reg_end_link,
                zk,
                mc,
                tr,
            )?;
        }
        Ok(())
    };
    verify_magnetar_zk_with_hook(
        rom,
        rom_digest_bytes,
        initial_ram,
        None,
        initial_ram_digest,
        initial_regs_sparse,
        vs_boundaries,
        segment_ctx_digest,
        mem_cont_log_rows,
        proof,
        if committed_pub.is_some() {
            Some(&mut pub_hook)
        } else {
            None
        },
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verify_reg_and_ram_zk(
    ram_addr_bits: usize,
    ram_d: usize,
    n: usize,
    initial_ram: Option<&GuestSparseInitialRam>,
    ram_m0_override: Option<GuestGf128>,
    out_ram_m0_lin: Option<&mut Option<ZkLin>>,
    out_ram_rk: Option<&mut Vec<GuestGf128>>,
    initial_regs_sparse: &GuestSparseInitialRam,
    vs_zk: &VirtualSpartanZkClaims,
    proof: &GuestMagnetarZkProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    mosaic_claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
    r_reg_idx_bit: &mut [GuestGf128; 3],
    r_reg_idx_cyc: &mut Vec<GuestGf128>,
    reg_idx_lins: &mut [ZkLin; 3],
) -> Result<(), &'static str> {
    let reg_cfg = TwistConfig {
        addr_bits: REG_ADDR_BITS,
        d: 2,
        c_bits: 3,
        num_addr_ports: 3,
        has_write_val_claim: true,
    };
    verify_binary_twist_with_m0_eval_zk(
        reg_cfg,
        Some(initial_regs_sparse),
        None,
        None,
        None,
        10,
        8,
        &vs_zk.r_bit,
        &vs_zk.r_cyc,
        &[vs_zk.reg_rs1, vs_zk.reg_rs2, vs_zk.reg_rd],
        &proof.reg_twist,
        zk,
        mosaic_claims,
        transcript,
    )?;

    transcript.challenge_fill(r_reg_idx_bit);
    *r_reg_idx_cyc = transcript.challenge_vec(n);
    *reg_idx_lins = zk.unblind_array(&proof.reg_idx_evals, b"reg-idx-evals", transcript)?;
    let reg_idx_eta = transcript.challenge_gf128();
    let reg_idx_comb_lin = comb_pow_lins(zk, reg_idx_lins, reg_idx_eta);
    verify_addr_bits_consistency_zk(
        3,
        2,
        3,
        REG_ADDR_BITS,
        10,
        r_reg_idx_bit,
        r_reg_idx_cyc,
        &[GuestGf128::ONE, reg_idx_eta, reg_idx_eta.square()],
        reg_idx_comb_lin,
        &proof.reg_idx_bits_proof,
        zk,
        mosaic_claims,
        transcript,
    )?;

    let ram_cfg = TwistConfig {
        addr_bits: ram_addr_bits,
        d: ram_d,
        c_bits: 4,
        num_addr_ports: 1,
        has_write_val_claim: false,
    };
    verify_binary_twist_with_m0_eval_zk(
        ram_cfg,
        initial_ram,
        ram_m0_override,
        out_ram_m0_lin,
        out_ram_rk,
        16,
        9,
        &vs_zk.r_bit,
        &vs_zk.r_cyc,
        core::slice::from_ref(&vs_zk.ram_old),
        &proof.ram_twist,
        zk,
        mosaic_claims,
        transcript,
    )?;
    verify_addr_bits_consistency_zk(
        1,
        ram_d,
        4,
        ram_addr_bits,
        16,
        &vs_zk.r_bit[0..5],
        &vs_zk.r_cyc,
        &[GuestGf128::ONE],
        vs_zk.ram_addr,
        &proof.ram_addr_bits_proof,
        zk,
        mosaic_claims,
        transcript,
    )?;
    Ok(())
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verify_routers_coprocs_shout_zk(
    rom: GuestRomOracle<'_>,
    bc_addr_bits: usize,
    ram_d: usize,
    n: usize,
    ids: &crate::vm_verify::CompIds,
    vs_zk: &VirtualSpartanZkClaims,
    r_reg_idx_bit: &[GuestGf128],
    r_reg_idx_cyc: &[GuestGf128],
    reg_idx_lins: &[ZkLin; 3],
    next_after_end: Option<(u32, u32)>,
    proof: &GuestMagnetarZkProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    mosaic_claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    let mut shift_zk = ShiftRouterZkClaims::default();
    verify_shift_router_zk(
        &vs_zk.r_bit,
        &vs_zk.r_cyc,
        vs_zk.shift_out,
        &proof.shift_router,
        zk,
        transcript,
        &mut shift_zk,
    )?;
    mosaic_claims.push_pair(0, &shift_zk.r_u, &shift_zk.r_shift_cyc, shift_zk.alu_a_lin);

    let mut store_zk = StoreRouterZkClaims::default();
    verify_store_router_zk(n, &proof.store_router, zk, transcript, &mut store_zk)?;
    mosaic_claims.push_pair(9, &store_zk.r_st_bit, &store_zk.r_st_cyc, store_zk.inc_ram_lin);
    mosaic_claims.push_pair(4, &store_zk.r_u, &store_zk.r_st_cyc_out, store_zk.mem_old_lin);
    mosaic_claims.push_pair(5, &store_zk.r_u, &store_zk.r_st_cyc_out, store_zk.rs2_lin);
    for k in 0..3 {
        let bits6: [GuestGf128; 6] =
            core::array::from_fn(|b| GuestGf128::from_bool((((56 + k) >> b) & 1) != 0));
        mosaic_claims.push_pair(6, &bits6, &store_zk.r_st_cyc_out, store_zk.low_addr_bit_lins[k]);
    }

    let mut md_shout = MuldivShoutOut::default();
    let has_md = if let Some(ref md) = proof.muldiv {
        verify_step_muldiv_zk(
            n,
            ids.bus_aux,
            ids.muldiv.unwrap(),
            md,
            zk,
            mosaic_claims,
            transcript,
            &mut md_shout,
        )?;
        true
    } else {
        false
    };

    let mut pre_shout = PrecompilesShoutOut::default();
    let has_pre = if let Some(ref pre) = proof.precompiles {
        verify_step_precompiles_zk(
            n,
            rom.ccs_specs(),
            ids,
            pre,
            zk,
            mosaic_claims,
            transcript,
            &mut pre_shout,
        )?;
        true
    } else {
        false
    };

    verify_binary_shout_zk(
        rom,
        bc_addr_bits,
        4,
        n,
        16 + ram_d,
        vs_zk,
        r_reg_idx_bit,
        r_reg_idx_cyc,
        reg_idx_lins,
        &shift_zk,
        &store_zk,
        has_md.then_some((md_shout.r_leaf.as_slice(), md_shout.en, md_shout.op)),
        has_pre.then_some((
            pre_shout.r_in_leaf.as_slice(),
            pre_shout.in_en,
            pre_shout.in_tag,
            pre_shout.in_beat,
            pre_shout.r_out_leaf.as_slice(),
            pre_shout.out_en,
            pre_shout.out_tag,
            pre_shout.out_beat,
        )),
        next_after_end,
        &proof.bytecode_shout,
        proof.rom_opening.as_ref(),
        zk,
        mosaic_claims,
        transcript,
    )
}

/// Guest 120-bit Zero-Knowledge Magnetar Verifier (inline ROM).
pub fn verify_magnetar_zk_guest(
    rom: &GuestPreprocessedRom,
    initial_ram: &GuestSparseInitialRam,
    proof: &GuestMagnetarZkProof,
) -> Result<(), &'static str> {
    rom.validate()?;
    initial_ram.validate(rom.ram_addr_bits)?;
    let init_ram_digest = sparse_initial_ram_digest(initial_ram, rom.ram_addr_bits);
    let empty_regs = GuestSparseInitialRam::new();
    let rom_d = rom_digest(rom);
    let bounds = GuestVirtualSpartanBoundaries {
        init_mpc: rom.entry_mpc,
        final_mpc: rom.halt_mpc,
        next_after_end: None,
        active_pad: None,
    };
    verify_magnetar_zk_with_digests(
        GuestRomOracle::Inline(rom),
        &rom_d,
        Some(initial_ram),
        &init_ram_digest,
        &empty_regs,
        bounds,
        None,
        None,
        proof,
        None,
    )
}

pub fn hash_pub_out_words(pub_out_words: &[u64; 4]) -> [u8; 32] {
    let mut h = GuestSha256::new();
    h.update(b"magnetar-pub-out-v1");
    for &w in pub_out_words {
        h.update(&w.to_le_bytes());
    }
    h.finalize()
}

#[inline]
fn eval_pub_out_mle(
    pub_out_words: &[u64; 4],
    r_bit: &[GuestGf128],
    r_pub: &[GuestGf128],
) -> GuestGf128 {
    let eq_bit = eq_table(r_bit);
    let eq_pub = eq_table(r_pub);
    let mut acc = GuestGf128::ZERO;
    for (i, &w) in pub_out_words.iter().enumerate() {
        if w != 0 {
            acc += eq_pub[i] * eval_u64_with_eq6(w, &eq_bit);
        }
    }
    acc
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_delta_link_zk(
    d: usize,
    c_bits: usize,
    base_comp: usize,
    inc_comp_id: usize,
    log_cycles: usize,
    r_bit: &[GuestGf128],
    r_k: &[GuestGf128],
    expected_public: Option<GuestGf128>,
    proof: &GuestDeltaLinkProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    mosaic_claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
) -> Result<ZkLin, &'static str> {
    let init_lin = if let Some(exp) = expected_public {
        if proof.delta_eval != exp {
            return Err("delta_eval != expected_public");
        }
        transcript.absorb_gf128(b"cont-delta", proof.delta_eval);
        ZkLin::public(exp)
    } else {
        zk.unblind_wire(proof.delta_eval, b"cont-delta", transcript)?
    };
    let mut r_j = Vec::new();
    let sc_final_lin = zk.verify_sumcheck_into(
        &proof.sumcheck,
        init_lin,
        log_cycles,
        2,
        &mut r_j,
        transcript,
    )?;
    let wa_lin = zk.unblind_wire(proof.wa_eval, b"cont-delta-wa", transcript)?;
    let inc_lin = zk.unblind_wire(proof.inc_eval, b"cont-delta-inc", transcript)?;
    let prod_lin = zk.verify_product(wa_lin, inc_lin, transcript)?;
    zk.assert_eq(sc_final_lin, prod_lin);

    verify_addr_virtualization_zk(
        d,
        c_bits,
        base_comp,
        r_k,
        &[&r_j],
        &[GuestGf128::ONE],
        wa_lin,
        &proof.addr_virt_proof,
        zk,
        mosaic_claims,
        transcript,
    )?;
    mosaic_claims.push_pair(inc_comp_id, r_bit, &r_j, inc_lin);
    Ok(init_lin)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn verify_delta_link_pub_zk(
    d: usize,
    c_bits: usize,
    base_comp: usize,
    inc_comp_id: usize,
    log_cycles: usize,
    r_bit: &[GuestGf128],
    r_k: &[GuestGf128],
    expected_public: GuestGf128,
    proof: &GuestDeltaLinkProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    mosaic_claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    verify_delta_link_zk(
        d,
        c_bits,
        base_comp,
        inc_comp_id,
        log_cycles,
        r_bit,
        r_k,
        Some(expected_public),
        proof,
        zk,
        mosaic_claims,
        transcript,
    )?;
    Ok(())
}

#[inline(never)]
pub(crate) fn verify_committed_magnetar_zk_guest_with_digests(
    rom: GuestRomOracle<'_>,
    rom_digest_bytes: &[u8; 32],
    initial_ram: &GuestSparseInitialRam,
    init_ram_digest: &[u8; 32],
    committed: &GuestCommittedZkProof,
) -> Result<(), &'static str> {
    let empty_regs = GuestSparseInitialRam::new();
    let bounds = GuestVirtualSpartanBoundaries {
        init_mpc: rom.entry_mpc(),
        final_mpc: rom.halt_mpc(),
        next_after_end: None,
        active_pad: None,
    };
    let pub_out_hash = hash_pub_out_words(&committed.pub_out_words);
    verify_magnetar_zk_with_digests(
        rom,
        rom_digest_bytes,
        Some(initial_ram),
        init_ram_digest,
        &empty_regs,
        bounds,
        Some(&pub_out_hash),
        None,
        &committed.proof,
        Some((&committed.pub_out_words, &committed.reg_end_link)),
    )
}

#[inline(never)]
pub fn verify_committed_magnetar_zk_guest(
    rom: &GuestPreprocessedRom,
    initial_ram: &GuestSparseInitialRam,
    committed: &GuestCommittedZkProof,
) -> Result<(), &'static str> {
    rom.validate()?;
    initial_ram.validate(rom.ram_addr_bits)?;
    let rom_d = rom_digest(rom);
    let init_ram_d = sparse_initial_ram_digest(initial_ram, rom.ram_addr_bits);
    verify_committed_magnetar_zk_guest_with_digests(
        GuestRomOracle::Inline(rom),
        &rom_d,
        initial_ram,
        &init_ram_d,
        committed,
    )
}

#[cfg(not(feature = "inline_rom_only"))]
/// Guest 120-bit Zero-Knowledge Magnetar Verifier (succinct [`GuestCommittedRomHeader`]).
pub fn verify_magnetar_zk_guest_committed_rom(
    rom_hdr: &GuestCommittedRomHeader,
    initial_ram: &GuestSparseInitialRam,
    proof: &GuestMagnetarZkProof,
) -> Result<(), &'static str> {
    rom_hdr.validate()?;
    initial_ram.validate(rom_hdr.ram_addr_bits)?;
    let init_ram_digest = sparse_initial_ram_digest(initial_ram, rom_hdr.ram_addr_bits);
    let empty_regs = GuestSparseInitialRam::new();
    let rom_d = committed_rom_digest(rom_hdr);
    let bounds = GuestVirtualSpartanBoundaries {
        init_mpc: rom_hdr.entry_mpc,
        final_mpc: rom_hdr.halt_mpc,
        next_after_end: None,
        active_pad: None,
    };
    verify_magnetar_zk_with_digests(
        GuestRomOracle::Committed(rom_hdr),
        &rom_d,
        Some(initial_ram),
        &init_ram_digest,
        &empty_regs,
        bounds,
        None,
        None,
        proof,
        None,
    )
}

#[cfg(not(feature = "inline_rom_only"))]
/// Guest 120-bit Zero-Knowledge verifier for a [`GuestCommittedZkProof`] against a succinct
/// [`GuestCommittedRomHeader`] (binding `pub_out_words` via `reg_end_link`).
pub fn verify_committed_magnetar_zk_guest_with_rom_header(
    rom_hdr: &GuestCommittedRomHeader,
    initial_ram: &GuestSparseInitialRam,
    committed: &GuestCommittedZkProof,
) -> Result<(), &'static str> {
    rom_hdr.validate()?;
    initial_ram.validate(rom_hdr.ram_addr_bits)?;
    let rom_d = committed_rom_digest(rom_hdr);
    let init_ram_d = sparse_initial_ram_digest(initial_ram, rom_hdr.ram_addr_bits);
    verify_committed_magnetar_zk_guest_with_digests(
        GuestRomOracle::Committed(rom_hdr),
        &rom_d,
        initial_ram,
        &init_ram_d,
        committed,
    )
}
