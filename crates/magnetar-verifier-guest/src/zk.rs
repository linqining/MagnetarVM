//! `#![no_std]` Zero-Knowledge Magnetar RV64IM verifier parity module (Phase 8B).
//!
//! Feature-gated behind `zk` (enabled by default for host parity & differential tests;
//! disabled via `default-features = false` in `magnetar-recursion-guest` so the
//! bare-metal RV64I ELF stays minimal and within `131,072` B).

use alloc::vec;
use alloc::vec::Vec;

use crate::bus::{TAG_MULDIV};
use crate::field::{
    dot, eq_eval, eq_eval_bool, eq_table, fold_lsb_in_place, frobenius_r_prime_and_c, inc_eval,
    lt_eval, mle_eval, mle_u16_bits, pack16_point_and_scale,
};
use crate::ligerito::{
    verify_level_openings, GuestLigeritoCommitment, GuestLigeritoConfig, GuestLevelProof,
    LIGERITO_LOG_INV_RATE, LIGERITO_MAX_LOG_SIZE, LIGERITO_QUERIES_120BIT,
};
use crate::merkle::{hash_leaf_bytes, verify_pruned, GuestPrunedMerkleProof, Hash};
use crate::mosaic::{
    eval_ring_switch_eq_indicator, GuestMosaicLayout, verify_mosaic, GuestBitClaim,
};
use crate::ntt::GuestBinaryRsCode;
use crate::r1cs::{
    build_muldiv_bus_col_weights, eval_dual_cpu_matrices, eval_muldiv_matrices_comb,
    eval_sha256_at, eval_shift_table_at, eval_store_table_at, CoprocMatrixEval, GuestCoprocKind,
    MULDIV_BIT_EN, MULDIV_ROW_LOG_BITS, MULDIV_S1_LOG_ROWS, MULDIV_S2_LOG_ROWS, REG_ADDR_BITS,
    S1_LOG_ROWS, S2_LOG_ROWS, W_COPROC_CID,
};
use crate::proof_types::{
    GuestAddrBitsProof, GuestAddrVirtProof, GuestBinaryShoutProof, GuestBinaryTwistProof,
    GuestCommittedRomHeader, GuestCoprocBusHalfProof, GuestCoprocProof, GuestMagnetarMulDivProof,
    GuestMagnetarPrecompilesProof, GuestMulDivProof, GuestOneHotProof, GuestPreprocessedRom,
    GuestRomOpeningProof, GuestShiftRouterProof, GuestSparseInitialRam, GuestStoreRouterProof,
    GuestVirtualSpartanProof,
};
use crate::transcript::{verify_sumcheck, GuestSumcheckProof};
use crate::vm_verify::{
    build_rom_col_weights, compute_coproc_comp_ids, eval_sparse_initial_ram_mle,
    init_magnetar_transcript, pack_rom_row_bits, padded_bc_addr_bits, rom_digest,
    committed_rom_digest, sparse_initial_ram_digest, GuestCoprocLayout, GuestRomOracle,
    GuestVirtualSpartanBoundaries, TwistConfig, MAX_AV_D, MAX_LOG_CYCLES,
    MEM_CONT_MIN_LOG_ROWS, MEM_CONT_ROW_LOG_BITS, ROM_ROW_LOG_BITS,
};
use crate::{GuestGf128, GuestTranscript};

pub const LIGERITO_ZK_BLIND_ROWS: usize = 256;
pub const LIGERITO_ZK_MIN_LOG_SIZE: usize = 10;
pub const ZK_SMALL_BLIND_LEN: usize = 256;
pub const ZK_SMALL_LOG_INV_RATE: usize = 2;
pub const ZK_SMALL_QUERIES_120BIT: usize = 182;

// ============================================================================
// Proof Types
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestZkSumcheckProof {
    pub mask_sum: GuestGf128,
    pub masked_rounds: GuestSumcheckProof,
    pub mask_eval: GuestGf128,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestZkSmallVectorProof {
    pub cm_u: Hash,
    pub s_u: GuestGf128,
    pub m_masked: Vec<GuestGf128>,
    pub m_openings: Vec<GuestGf128>,
    pub m_merkle: GuestPrunedMerkleProof,
    pub u_openings: Vec<GuestGf128>,
    pub u_merkle: GuestPrunedMerkleProof,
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
    pub sc_mask_proof: GuestZkSmallVectorProof,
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

fn mask_linear_weights_for_sum(num_vars: usize, degree: usize) -> Vec<GuestGf128> {
    let mut w = vec![GuestGf128::ZERO; num_vars * (degree + 1)];
    if num_vars > 0 {
        for j in 1..=degree {
            w[j] = GuestGf128::ONE;
        }
    }
    w
}

fn mask_linear_weights_for_eval(r: &[GuestGf128], degree: usize) -> Vec<GuestGf128> {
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
struct GuestZkSmallLinearClaim {
    offset: usize,
    weights: Vec<GuestGf128>,
    value: GuestGf128,
}

#[derive(Clone, Debug)]
pub struct GuestZkSparseLinearClaim {
    pub terms: Vec<(usize, GuestGf128)>,
    pub value: GuestGf128,
}

fn verify_masked_sumcheck(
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

fn verify_small_linear_claims(
    cm_m: &Hash,
    log_m: usize,
    claims: &[GuestZkSmallLinearClaim],
    proof: &GuestZkSmallVectorProof,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    if !(9..=22).contains(&log_m) {
        return Err("ZkSmallVectorPcs log_m out of valid range");
    }
    let m = 1usize << log_m;
    if proof.m_masked.len() != m {
        return Err("ZkSmallVectorPcs m_masked length mismatch");
    }
    transcript.absorb_hash(b"zk-small-cm", cm_m);
    transcript.absorb_u64(b"zk-small-log-m", log_m as u64);
    transcript.absorb_u64(b"zk-small-nclaims", claims.len() as u64);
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

    let mut w_ext = vec![GuestGf128::ZERO; m];
    let mut v_comb = GuestGf128::ZERO;
    for (c, &lam) in claims.iter().zip(&lambdas) {
        v_comb += lam * c.value;
        let base = ZK_SMALL_BLIND_LEN + c.offset;
        for (j, &wj) in c.weights.iter().enumerate() {
            w_ext[base + j] += lam * wj;
        }
    }
    verify_weighted_ext(cm_m, log_m, &w_ext, v_comb, proof, transcript)
}

pub fn verify_sparse_linear_claims(
    cm_m: &Hash,
    log_m: usize,
    claims: &[GuestZkSparseLinearClaim],
    proof: &GuestZkSmallVectorProof,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    if !(9..=22).contains(&log_m) {
        return Err("ZkSmallVectorPcs log_m out of valid range");
    }
    let m = 1usize << log_m;
    if proof.m_masked.len() != m {
        return Err("ZkSmallVectorPcs m_masked length mismatch");
    }
    transcript.absorb_hash(b"zk-small-cm", cm_m);
    transcript.absorb_u64(b"zk-small-log-m", log_m as u64);
    transcript.absorb_u64(b"zk-small-nclaims", claims.len() as u64);
    for c in claims {
        transcript.absorb_u64(b"zk-small-nterms", c.terms.len() as u64);
        for &(slot, w) in &c.terms {
            if slot
                .checked_add(ZK_SMALL_BLIND_LEN)
                .map_or(true, |idx| idx >= m)
            {
                return Err("ZkSmallVectorPcs sparse claim slot exceeds m");
            }
            transcript.absorb_u64(b"zk-small-slot", slot as u64);
            transcript.absorb_gf128(b"zk-small-w", w);
        }
        transcript.absorb_gf128(b"zk-small-val", c.value);
    }
    let lambdas = transcript.challenge_vec(claims.len());

    let mut w_ext = vec![GuestGf128::ZERO; m];
    let mut v_comb = GuestGf128::ZERO;
    for (c, &lam) in claims.iter().zip(&lambdas) {
        v_comb += lam * c.value;
        if lam.is_zero() {
            continue;
        }
        for &(slot, w) in &c.terms {
            w_ext[ZK_SMALL_BLIND_LEN + slot] += lam * w;
        }
    }
    verify_weighted_ext(cm_m, log_m, &w_ext, v_comb, proof, transcript)
}

fn verify_weighted_ext(
    cm_m: &Hash,
    log_m: usize,
    w_ext: &[GuestGf128],
    v_comb: GuestGf128,
    proof: &GuestZkSmallVectorProof,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    transcript.absorb_hash(b"zk-small-cmu", &proof.cm_u);
    transcript.absorb_gf128(b"zk-small-su", proof.s_u);
    let zeta = transcript.challenge_nonzero();

    let log_block = log_m + ZK_SMALL_LOG_INV_RATE;
    let rs = GuestBinaryRsCode::new(log_m, log_block);
    let queries = transcript.challenge_distinct_queries(rs.block_len(), ZK_SMALL_QUERIES_120BIT);

    if proof.m_openings.len() != queries.len() || proof.u_openings.len() != queries.len() {
        return Err("ZkSmallVectorPcs query opening count mismatch");
    }
    let m_hashes: Vec<Hash> = proof
        .m_openings
        .iter()
        .map(|v| hash_leaf_bytes(&v.to_le_bytes()))
        .collect();
    if !verify_pruned(cm_m, log_block, &queries, &m_hashes, &proof.m_merkle) {
        return Err("ZkSmallVectorPcs m Merkle verification failed");
    }
    let u_hashes: Vec<Hash> = proof
        .u_openings
        .iter()
        .map(|v| hash_leaf_bytes(&v.to_le_bytes()))
        .collect();
    if !verify_pruned(
        &proof.cm_u,
        log_block,
        &queries,
        &u_hashes,
        &proof.u_merkle,
    ) {
        return Err("ZkSmallVectorPcs u Merkle verification failed");
    }

    let got_inner = dot(&proof.m_masked, w_ext);
    if got_inner != v_comb + zeta * proof.s_u {
        return Err("ZkSmallVectorPcs inner product mismatch");
    }

    let mut cw_masked = vec![GuestGf128::ZERO; rs.block_len()];
    rs.encode_into(&proof.m_masked, &mut cw_masked);
    for ((&q, &mq), &uq) in queries
        .iter()
        .zip(&proof.m_openings)
        .zip(&proof.u_openings)
    {
        if cw_masked[q] != mq + zeta * uq {
            return Err("ZkSmallVectorPcs RS consistency check failed");
        }
    }
    Ok(())
}

fn append_blinded_product_sparse_claims(
    proof: &GuestBlindedProductProof,
    target: GuestGf128,
    offset: usize,
    e: GuestGf128,
    claims_out: &mut Vec<GuestZkSparseLinearClaim>,
) {
    claims_out.push(GuestZkSparseLinearClaim {
        terms: vec![(offset, e), (offset + 3, GuestGf128::ONE)],
        value: proof.z,
    });
    claims_out.push(GuestZkSparseLinearClaim {
        terms: vec![
            (offset + 1, proof.z),
            (offset + 2, e),
            (offset + 4, GuestGf128::ONE),
        ],
        value: GuestGf128::ZERO,
    });
    claims_out.push(GuestZkSparseLinearClaim {
        terms: vec![
            (offset, proof.b_blind),
            (offset + 1, proof.a_blind),
            (offset + 2, GuestGf128::ONE),
            (offset + 5, GuestGf128::ONE),
        ],
        value: proof.a_blind * proof.b_blind + proof.c_blind + target,
    });
}

// ============================================================================
// GuestZkLinear & GuestZkVerifierCtx
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestZkLinear {
    pub pub_offset: GuestGf128,
    pub terms: Vec<(usize, GuestGf128)>,
}

impl GuestZkLinear {
    #[inline]
    pub fn zero() -> Self {
        Self {
            pub_offset: GuestGf128::ZERO,
            terms: Vec::new(),
        }
    }

    #[inline]
    pub fn public(v: GuestGf128) -> Self {
        Self {
            pub_offset: v,
            terms: Vec::new(),
        }
    }

    #[inline]
    pub fn blinded(v_blind: GuestGf128, mask_slot: usize) -> Self {
        Self {
            pub_offset: v_blind,
            terms: vec![(mask_slot, GuestGf128::ONE)],
        }
    }

    pub fn simplify(&mut self) {
        if self.terms.len() <= 1 {
            self.terms.retain(|(_, w)| !w.is_zero());
            return;
        }
        self.terms.sort_unstable_by_key(|(s, _)| *s);
        let mut write = 0usize;
        for read in 0..self.terms.len() {
            let (s, w) = self.terms[read];
            if w.is_zero() {
                continue;
            }
            if write > 0 && self.terms[write - 1].0 == s {
                self.terms[write - 1].1 += w;
                if self.terms[write - 1].1.is_zero() {
                    write -= 1;
                }
            } else {
                self.terms[write] = (s, w);
                write += 1;
            }
        }
        self.terms.truncate(write);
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

    pub fn scale(&self, k: GuestGf128) -> Self {
        if k.is_zero() {
            return Self::zero();
        }
        Self {
            pub_offset: self.pub_offset * k,
            terms: self.terms.iter().map(|&(s, w)| (s, w * k)).collect(),
        }
    }

    pub fn add_scaled_in_place(&mut self, other: &Self, k: GuestGf128) {
        if k.is_zero() {
            return;
        }
        self.pub_offset += other.pub_offset * k;
        for &(s, w) in &other.terms {
            let kw = w * k;
            if !kw.is_zero() {
                self.terms.push((s, kw));
            }
        }
    }

    pub fn into_zero_claim(mut self) -> GuestZkSparseLinearClaim {
        self.simplify();
        GuestZkSparseLinearClaim {
            terms: self.terms,
            value: self.pub_offset,
        }
    }
}

pub struct GuestZkVerifierCtx<'a> {
    cm_zk_aux: Hash,
    log_m: usize,
    num_rand_slots: usize,
    next_rand: usize,
    num_prods: usize,
    next_prod: usize,
    sc_masked_inits: &'a [GuestGf128],
    next_sc: usize,
    products: &'a [GuestBlindedProductProof],
    claims: Vec<GuestZkSparseLinearClaim>,
}

impl<'a> GuestZkVerifierCtx<'a> {
    pub fn new(
        cm_zk_aux: Hash,
        log_m: usize,
        num_rand_slots: usize,
        num_prods: usize,
        sc_masked_inits: &'a [GuestGf128],
        products: &'a [GuestBlindedProductProof],
    ) -> Result<Self, &'static str> {
        let needed = ZK_SMALL_BLIND_LEN
            .checked_add(num_rand_slots)
            .and_then(|x| x.checked_add(6 * num_prods))
            .ok_or("zk_aux size overflow")?;
        if !(9..=22).contains(&log_m) || needed > (1usize << log_m) {
            return Err("invalid zk_aux log_m or capacity");
        }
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
            claims: Vec::new(),
        })
    }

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

    pub fn verify_sumcheck(
        &mut self,
        proof: &GuestSumcheckProof,
        init_lin: &GuestZkLinear,
        num_vars: usize,
        degree: usize,
        transcript: &mut GuestTranscript,
    ) -> Result<(Vec<GuestGf128>, GuestZkLinear), &'static str> {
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
        self.assert_eq(&sum_lin, &GuestZkLinear::public(masked_init));

        let (challenges, masked_final) =
            verify_sumcheck(proof, masked_init, num_vars, degree, transcript)
                .ok_or("masked sumcheck round verification failed")?;

        let eval_w = mask_linear_weights_for_eval(&challenges, degree);
        let mut terms = Vec::with_capacity(eval_w.len());
        for (i, &w) in eval_w.iter().enumerate() {
            if !w.is_zero() {
                terms.push((mask_slot + i, rho * w));
            }
        }
        Ok((
            challenges,
            GuestZkLinear {
                pub_offset: masked_final,
                terms,
            },
        ))
    }

    pub fn unblind_wire(
        &mut self,
        v_blind: GuestGf128,
        label: &[u8],
        transcript: &mut GuestTranscript,
    ) -> Result<GuestZkLinear, &'static str> {
        let slot = self.alloc_rand(1)?;
        transcript.absorb_gf128(label, v_blind);
        Ok(GuestZkLinear::blinded(v_blind, slot))
    }

    pub fn unblind_wires(
        &mut self,
        v_blinds: &[GuestGf128],
        label: &[u8],
        transcript: &mut GuestTranscript,
    ) -> Result<Vec<GuestZkLinear>, &'static str> {
        let base = self.alloc_rand(v_blinds.len())?;
        transcript.absorb_gf128_slice(label, v_blinds);
        Ok((0..v_blinds.len())
            .map(|i| GuestZkLinear::blinded(v_blinds[i], base + i))
            .collect())
    }

    pub fn assert_eq(&mut self, lhs: &GuestZkLinear, rhs: &GuestZkLinear) {
        self.claims.push(lhs.add(rhs).into_zero_claim());
    }

    pub fn verify_product(
        &mut self,
        a_lin: &GuestZkLinear,
        b_lin: &GuestZkLinear,
        transcript: &mut GuestTranscript,
    ) -> Result<GuestZkLinear, &'static str> {
        if self.next_prod >= self.num_prods || self.next_prod >= self.products.len() {
            return Err("missing zk_product entry");
        }
        let pidx = self.next_prod;
        self.next_prod += 1;
        let off = self.num_rand_slots + 6 * pidx;
        let p = &self.products[pidx];

        transcript.absorb_gf128(b"zk-prod-ab", p.a_blind);
        transcript.absorb_gf128(b"zk-prod-bb", p.b_blind);
        transcript.absorb_gf128(b"zk-prod-cb", p.c_blind);
        let e = transcript.challenge_nonzero();

        self.assert_eq(a_lin, &GuestZkLinear::blinded(p.a_blind, off));
        self.assert_eq(b_lin, &GuestZkLinear::blinded(p.b_blind, off + 1));
        append_blinded_product_sparse_claims(p, GuestGf128::ZERO, off, e, &mut self.claims);

        Ok(GuestZkLinear::blinded(p.c_blind, off + 5))
    }

    pub fn finish(
        self,
        aux_proof: &GuestZkSmallVectorProof,
        transcript: &mut GuestTranscript,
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

// ============================================================================
// ZK-Ligerito & ZK-MosaicPCS
// ============================================================================

pub fn ligerito_config_for_log_size_zk(log_size: usize) -> Result<GuestLigeritoConfig, &'static str> {
    if !(LIGERITO_ZK_MIN_LOG_SIZE..=LIGERITO_MAX_LOG_SIZE).contains(&log_size) {
        return Err("ZK-Ligerito log_size out of range");
    }
    let initial_k = if log_size >= 24 {
        6
    } else if log_size >= 14 {
        5
    } else {
        log_size - 9
    };
    let initial_log_m = log_size - initial_k;
    let target_last = if initial_log_m <= 12 { 8 } else { 10 };

    let mut log_dims = Vec::new();
    let mut ks = Vec::new();
    let mut cur = initial_log_m;
    loop {
        if cur - target_last <= 4 {
            let k = cur - target_last;
            log_dims.push(target_last);
            ks.push(k);
            break;
        }
        let k = 4;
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

fn tensor_dot_1_a(yr: &[GuestGf128], a_rem: &[GuestGf128]) -> GuestGf128 {
    let n = yr.len();
    let mut w = vec![GuestGf128::ZERO; n];
    w[0] = GuestGf128::ONE;
    let mut len = 1usize;
    for &aj in a_rem {
        for k in 0..len {
            w[len + k] = w[k] * aj;
        }
        len <<= 1;
    }
    dot(yr, &w)
}

struct ZkVerifierBasis {
    eq_scale: GuestGf128,
    eq_point: Vec<GuestGf128>,
    eq_off: usize,
    rows_hi: Vec<(GuestGf128, Vec<GuestGf128>, usize)>,
    rows_full: Vec<(GuestGf128, Vec<GuestGf128>, usize)>,
}

impl ZkVerifierBasis {
    fn new(r_row_flip: &[GuestGf128]) -> Self {
        Self {
            eq_scale: GuestGf128::ONE,
            eq_point: r_row_flip.to_vec(),
            eq_off: 0,
            rows_hi: Vec::new(),
            rows_full: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn add_queries(
        &mut self,
        rs: &GuestBinaryRsCode,
        opened_rows: &[Vec<GuestGf128>],
        queries: &[usize],
        rho: &[GuestGf128],
        alphas: &[GuestGf128],
        scale: GuestGf128,
        hi_only: bool,
    ) -> GuestGf128 {
        let eq_rho = eq_table(rho);
        let mut s = GuestGf128::ZERO;
        for ((row, &q), &at) in opened_rows.iter().zip(queries).zip(alphas) {
            s += at * dot(row, &eq_rho);
            let a = rs.subspace_evals(q);
            if hi_only {
                self.rows_hi.push((scale * at, a, 0));
            } else {
                self.rows_full.push((scale * at, a, 0));
            }
        }
        s
    }

    fn fold(&mut self, r: GuestGf128) {
        self.eq_scale *= GuestGf128::ONE + self.eq_point[self.eq_off] + r;
        self.eq_off += 1;
        for (c, a, off) in &mut self.rows_hi {
            *c *= GuestGf128::ONE + r * (a[*off] + GuestGf128::ONE);
            *off += 1;
        }
        for (c, a, off) in &mut self.rows_full {
            *c *= GuestGf128::ONE + r * (a[*off] + GuestGf128::ONE);
            *off += 1;
        }
    }

    fn eval_inner(&self, yr_full: &[GuestGf128]) -> GuestGf128 {
        let half = yr_full.len() / 2;
        let yr_hi = &yr_full[half..];
        let eq_rem = eq_table(&self.eq_point[self.eq_off..]);
        let mut total = self.eq_scale * dot(yr_hi, &eq_rem);
        for (c, a, off) in &self.rows_hi {
            total += *c * tensor_dot_1_a(yr_hi, &a[*off..]);
        }
        for (c, a, off) in &self.rows_full {
            total += *c * tensor_dot_1_a(yr_full, &a[*off..]);
        }
        total
    }
}

pub fn verify_multilinear_zk(
    commitment: &GuestLigeritoCommitment,
    point: &[GuestGf128],
    value: GuestGf128,
    proof: &GuestLigeritoZkProof,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    if !(LIGERITO_ZK_MIN_LOG_SIZE..=LIGERITO_MAX_LOG_SIZE).contains(&commitment.log_size) {
        return Err("ZK commitment log_size out of range");
    }
    let expected_cfg = ligerito_config_for_log_size_zk(commitment.log_size)?;
    let cfg = &proof.config;
    if !cfg.is_valid()
        || cfg != &expected_cfg
        || cfg.log_size != commitment.log_size
        || point.len() != cfg.log_size
    {
        return Err("invalid ZK-Ligerito config or point");
    }
    let steps = cfg.recursive_steps();
    if proof.recursive_commitments.len() != steps
        || proof.recursive_proofs.len() != steps - 1
        || proof.recursive_s.len() != steps - 1
        || proof.step_sumchecks.len() != steps
    {
        return Err("ZK-Ligerito proof level count mismatch");
    }

    let (r_col, r_row) = point.split_at(cfg.initial_k);
    let r_row_flip: Vec<GuestGf128> = r_row.iter().map(|&r| GuestGf128::ONE + r).collect();

    cfg.absorb_into(transcript);
    transcript.absorb_hash(b"ligerito-cm0", &commitment.root);
    transcript.absorb_gf128_slice(b"ligerito-point", point);
    transcript.absorb_gf128(b"ligerito-value", value);

    transcript.absorb_hash(b"ligerito-zk-sc-cm", &proof.cm_sc_mask);
    transcript.absorb_u64(b"ligerito-zk-sc-logm", proof.sc_mask_log_m as u64);

    let (rho_0, col_final, _) =
        verify_masked_sumcheck(&proof.col_eval_sc, value, cfg.initial_k, 2, transcript)
            .ok_or("ZK column sumcheck failed")?;
    let inv_eq_col = eq_eval(r_col, &rho_0)
        .inv()
        .ok_or("degenerate eq(r_col, rho_0)")?;
    let u_at_rho0 = col_final * inv_eq_col;

    let mut mask_off = 0usize;
    let mut sc_claims = vec![
        GuestZkSmallLinearClaim {
            offset: 0,
            weights: mask_linear_weights_for_sum(cfg.initial_k, 2),
            value: proof.col_eval_sc.mask_sum,
        },
        GuestZkSmallLinearClaim {
            offset: 0,
            weights: mask_linear_weights_for_eval(&rho_0, 2),
            value: proof.col_eval_sc.mask_eval,
        },
    ];
    mask_off += cfg.initial_k * 3;

    transcript.absorb_hash(b"ligerito-cm", &proof.recursive_commitments[0]);

    let log_rows0 = cfg.initial_log_m + LIGERITO_LOG_INV_RATE;
    let queries0 = transcript.challenge_distinct_queries(1usize << log_rows0, cfg.num_queries);
    let alphas0 = transcript.challenge_vec(queries0.len());
    if !verify_level_openings(
        &commitment.root,
        log_rows0,
        1usize << cfg.initial_k,
        &queries0,
        &proof.initial_proof,
    ) {
        return Err("ZK level 0 Merkle check failed");
    }
    transcript.absorb_gf128(b"ligerito-s0", proof.initial_s);
    let beta0 = transcript.challenge_gf128();

    let rs0 = GuestBinaryRsCode::new(cfg.initial_log_m, log_rows0);
    let mut basis = ZkVerifierBasis::new(&r_row_flip);
    let s0_expected = basis.add_queries(
        &rs0,
        &proof.initial_proof.opened_rows,
        &queries0,
        &rho_0,
        &alphas0,
        beta0,
        true,
    );
    if s0_expected != proof.initial_s {
        return Err("ZK level 0 s0 mismatch");
    }

    let mut running_claim = u_at_rho0 + beta0 * proof.initial_s;

    for step in 0..steps {
        let k = cfg.ks[step];
        let (rs_chal, step_final, _) = verify_masked_sumcheck(
            &proof.step_sumchecks[step],
            running_claim,
            k,
            2,
            transcript,
        )
        .ok_or("ZK recursive sumcheck failed")?;
        for &r in &rs_chal {
            basis.fold(r);
        }
        running_claim = step_final;

        sc_claims.push(GuestZkSmallLinearClaim {
            offset: mask_off,
            weights: mask_linear_weights_for_sum(k, 2),
            value: proof.step_sumchecks[step].mask_sum,
        });
        sc_claims.push(GuestZkSmallLinearClaim {
            offset: mask_off,
            weights: mask_linear_weights_for_eval(&rs_chal, 2),
            value: proof.step_sumchecks[step].mask_eval,
        });
        mask_off += k * 3;

        let log_m_cur = cfg.log_dims[step] + 1;
        let log_rows_cur = log_m_cur + LIGERITO_LOG_INV_RATE;
        let rs_cur = GuestBinaryRsCode::new(log_m_cur, log_rows_cur);
        let cm_cur = &proof.recursive_commitments[step];

        if step == steps - 1 {
            if proof.yr_masked.len() != (1usize << log_m_cur) {
                return Err("ZK yr_masked length mismatch");
            }
            transcript.absorb_hash(b"ligerito-zk-yru-cm", &proof.cm_yr_u);
            transcript.absorb_gf128(b"ligerito-zk-yrsu", proof.yr_s_u);
            let zeta = transcript.challenge_nonzero();
            transcript.absorb_gf128_slice(b"ligerito-zk-yr-masked", &proof.yr_masked);

            let queries =
                transcript.challenge_distinct_queries(1usize << log_rows_cur, cfg.num_queries);
            if !verify_level_openings(
                cm_cur,
                log_rows_cur,
                1usize << k,
                &queries,
                &proof.final_proof,
            ) {
                return Err("ZK final Merkle check failed");
            }
            if proof.yr_u_openings.len() != queries.len() {
                return Err("ZK yr_u openings length mismatch");
            }
            let u_leaves: Vec<Hash> = proof
                .yr_u_openings
                .iter()
                .map(|v| hash_leaf_bytes(&v.to_le_bytes()))
                .collect();
            if !verify_pruned(
                &proof.cm_yr_u,
                log_rows_cur,
                &queries,
                &u_leaves,
                &proof.yr_u_merkle,
            ) {
                return Err("ZK yr_u Merkle check failed");
            }

            let expected_claim = basis.eval_inner(&proof.yr_masked);
            if expected_claim != running_claim + zeta * proof.yr_s_u {
                return Err("ZK final inner product mismatch");
            }

            let eq_final = eq_table(&rs_chal);
            let mut cw_yr_masked = vec![GuestGf128::ZERO; rs_cur.block_len()];
            rs_cur.encode_into(&proof.yr_masked, &mut cw_yr_masked);
            for ((row, &q), &uq) in proof
                .final_proof
                .opened_rows
                .iter()
                .zip(&queries)
                .zip(&proof.yr_u_openings)
            {
                if dot(row, &eq_final) + zeta * uq != cw_yr_masked[q] {
                    return Err("ZK final Ligero row check failed");
                }
            }

            return verify_small_linear_claims(
                &proof.cm_sc_mask,
                proof.sc_mask_log_m,
                &sc_claims,
                &proof.sc_mask_proof,
                transcript,
            );
        }

        let cm_next = &proof.recursive_commitments[step + 1];
        transcript.absorb_hash(b"ligerito-cm", cm_next);

        let queries =
            transcript.challenge_distinct_queries(1usize << log_rows_cur, cfg.num_queries);
        let alphas = transcript.challenge_vec(queries.len());
        if !verify_level_openings(
            cm_cur,
            log_rows_cur,
            1usize << k,
            &queries,
            &proof.recursive_proofs[step],
        ) {
            return Err("ZK recursive Merkle check failed");
        }
        transcript.absorb_gf128(b"ligerito-s", proof.recursive_s[step]);
        let beta = transcript.challenge_gf128();

        let s_expected = basis.add_queries(
            &rs_cur,
            &proof.recursive_proofs[step].opened_rows,
            &queries,
            &rs_chal,
            &alphas,
            beta,
            false,
        );
        if s_expected != proof.recursive_s[step] {
            return Err("ZK recursive s mismatch");
        }
        running_claim += beta * proof.recursive_s[step];
    }

    unreachable!()
}

pub fn mosaic_layout_from_log_bits_zk(
    log_bits_list: &[usize],
) -> Result<GuestMosaicLayout, &'static str> {
    let base = GuestMosaicLayout::from_log_bits(log_bits_list)?;
    let cursor_words: usize = base
        .components
        .iter()
        .map(|c| c.word_offset + (1usize << (c.log_bits - 7)))
        .max()
        .unwrap_or(0);
    let mut packed_words = (1usize << base.packed_log_len).max(1usize << LIGERITO_ZK_MIN_LOG_SIZE);
    loop {
        let packed_log = crate::field::ctz64(packed_words as u64);
        let cfg = ligerito_config_for_log_size_zk(packed_log)?;
        let blind_words = LIGERITO_ZK_BLIND_ROWS * (1usize << cfg.initial_k);
        if cursor_words + blind_words <= packed_words {
            return Ok(GuestMosaicLayout {
                components: base.components,
                total_log_bits: packed_log + 7,
                packed_log_len: packed_log,
            });
        }
        packed_words <<= 1;
    }
}

#[derive(Clone, Debug)]
pub struct GuestZkVerifyBitClaim {
    pub comp_id: usize,
    pub point: Vec<GuestGf128>,
    pub value_lin: GuestZkLinear,
}

pub fn verify_mosaic_zk_with_ctx(
    layout: &GuestMosaicLayout,
    commitment: &GuestLigeritoCommitment,
    claims: &[GuestZkVerifyBitClaim],
    proof: &GuestMosaicZkSharedProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    if claims.is_empty() {
        return Err("empty claim list");
    }
    if layout.total_log_bits != layout.packed_log_len + 7
        || layout.packed_log_len < LIGERITO_ZK_MIN_LOG_SIZE
    {
        return Err("invalid ZK-Mosaic layout dimensions");
    }
    if commitment.log_size != layout.packed_log_len {
        return Err("commitment log_size mismatch");
    }
    let cfg = ligerito_config_for_log_size_zk(layout.packed_log_len)?;
    let blind_words = LIGERITO_ZK_BLIND_ROWS * (1usize << cfg.initial_k);
    for spec in &layout.components {
        let wlen = 1usize << (spec.log_bits - 7);
        if spec.word_offset + wlen > (1usize << layout.packed_log_len) - blind_words {
            return Err("ZK-Mosaic component overlaps blinding region");
        }
    }
    for claim in claims {
        let spec = layout
            .components
            .get(claim.comp_id)
            .ok_or("invalid Mosaic component id")?;
        if claim.point.len() != spec.log_bits {
            return Err("claim point length mismatch");
        }
    }

    transcript.absorb_u64(b"mosaic-num-claims", claims.len() as u64);
    for claim in claims {
        transcript.absorb_u64(b"mosaic-cid", claim.comp_id as u64);
        transcript.absorb_gf128_slice(b"mosaic-pt", &claim.point);
    }
    let alphas = transcript.challenge_vec(claims.len());
    let mut batch_target_lin = GuestZkLinear::zero();
    for (c, &alpha) in claims.iter().zip(&alphas) {
        batch_target_lin.add_scaled_in_place(&c.value_lin, alpha);
    }
    batch_target_lin.simplify();

    let (r_g, batch_final_lin) = zk.verify_sumcheck(
        &proof.batch_sumcheck,
        &batch_target_lin,
        layout.total_log_bits,
        2,
        transcript,
    )?;

    let mut w_at_rg = GuestGf128::ZERO;
    for (claim, &alpha) in claims.iter().zip(&alphas) {
        let spec = &layout.components[claim.comp_id];
        let local_eq = eq_eval(&claim.point, &r_g[..spec.log_bits]);
        let suffix_eq = eq_eval_bool(&r_g[spec.log_bits..], spec.suffix);
        w_at_rg += alpha * local_eq * suffix_eq;
    }
    zk.assert_eq(&batch_final_lin, &GuestZkLinear::public(proof.v_g * w_at_rg));
    transcript.absorb_gf128(b"mosaic-vg", proof.v_g);

    if proof.rs_partials.len() != 128 {
        return Err("rs_partials length != 128");
    }
    let eq_r_g_lo = eq_table(&r_g[..7]);
    let recomposed_vg = dot(&proof.rs_partials, &eq_r_g_lo);
    if recomposed_vg != proof.v_g {
        return Err("ZK ring switch partial sum != v_g");
    }
    transcript.absorb_gf128_slice(b"rs-partials", &proof.rs_partials);
    let r_pp = transcript.challenge_vec(7);

    let mut t_raw = [0u128; 128];
    for (u, &su) in proof.rs_partials.iter().enumerate() {
        let bit_u = 1u128 << u;
        let mut raw = su.to_u128();
        while raw != 0 {
            let j = raw.trailing_zeros() as usize;
            t_raw[j] |= bit_u;
            raw &= raw - 1;
        }
    }
    let t_vec: Vec<GuestGf128> = t_raw.iter().map(|&v| GuestGf128::from_u128(v)).collect();
    let eq_r_pp = eq_table(&r_pp);
    let rs_target = dot(&t_vec, &eq_r_pp);

    let (r_star, rs_final_lin) = zk.verify_sumcheck(
        &proof.rs_sumcheck,
        &GuestZkLinear::public(rs_target),
        layout.packed_log_len,
        2,
        transcript,
    )?;

    let a_at_rstar = eval_ring_switch_eq_indicator(&r_pp, &r_g[7..], &r_star);
    zk.assert_eq(&rs_final_lin, &GuestZkLinear::public(proof.v_star * a_at_rstar));
    transcript.absorb_gf128(b"rs-vstar", proof.v_star);

    verify_multilinear_zk(
        commitment,
        &r_star,
        proof.v_star,
        &proof.ligerito_proof,
        transcript,
    )
}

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
    if bc_addr_bits == 0 || bc_addr_bits > 16 || bc_addr_bits % 4 != 0 {
        return Err("bc_addr_bits must be a multiple of 4 in 4..=16");
    }
    for opt in [
        coproc.muldiv_log_rows,
        coproc.sha256_log_rows,
        coproc.keccak_log_rows,
        coproc.gf128_log_rows,
        coproc.gf128_dot_log_rows,
    ] {
        if let Some(l) = opt {
            if l < 4 || l > MAX_LOG_CYCLES {
                return Err("coprocessor log_rows must be in 4..=28");
            }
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
    for _ in 0..10 {
        log_bits.push(log_cycles + 6);
    }
    for _ in 0..6 {
        log_bits.push(log_cycles + 3);
    }
    for _ in 0..ram_d {
        log_bits.push(log_cycles + 4);
    }
    for _ in 0..bc_d {
        log_bits.push(log_cycles + 4);
    }
    if coproc.has_bus_aux {
        log_bits.push(log_cycles + 6);
    }
    if let Some(l) = coproc.muldiv_log_rows {
        log_bits.push(l + MULDIV_ROW_LOG_BITS);
    }
    if let Some(l) = coproc.sha256_log_rows {
        log_bits.push(l + GuestCoprocKind::Sha256.row_log_bits());
    }
    if let Some(l) = coproc.keccak_log_rows {
        log_bits.push(l + GuestCoprocKind::Keccak.row_log_bits());
    }
    if let Some(l) = coproc.gf128_log_rows {
        log_bits.push(l + GuestCoprocKind::Gf128.row_log_bits());
    }
    if let Some(l) = coproc.gf128_dot_log_rows {
        log_bits.push(l + GuestCoprocKind::Gf128Dot.row_log_bits());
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

struct VirtualSpartanZkClaims {
    r_bit: Vec<GuestGf128>,
    r_cyc: Vec<GuestGf128>,
    direct_seg_lins: [GuestZkLinear; 8],
    reg_rs1: GuestZkLinear,
    reg_rs2: GuestZkLinear,
    reg_rd: GuestZkLinear,
    ram_old: GuestZkLinear,
    shift_out: GuestZkLinear,
    bc_imm: GuestZkLinear,
    bc_meta: GuestZkLinear,
    bc_flags: GuestZkLinear,
    ram_addr: GuestZkLinear,
    bus_aux: Option<GuestZkLinear>,
    r_pc: Vec<GuestGf128>,
    ctrl_next_mpc_claim: GuestZkLinear,
    ctrl_jalr_tgt_claim: GuestZkLinear,
    pc_is_jalr_claim: GuestZkLinear,
    r_sh: Vec<GuestGf128>,
    sh_micro_pc_claim: GuestZkLinear,
    sh_arch_first_claim: GuestZkLinear,
    r_boundary_bit: Vec<GuestGf128>,
    init_mpc_claim: GuestGf128,
    final_mpc_claim: GuestGf128,
}

#[inline]
fn push_zk_word_claim(
    claims: &mut Vec<GuestZkVerifyBitClaim>,
    comp_id: usize,
    r_bit: &[GuestGf128],
    r_j: &[GuestGf128],
    value_lin: GuestZkLinear,
) {
    let mut pt = Vec::with_capacity(r_bit.len() + r_j.len());
    pt.extend_from_slice(r_bit);
    pt.extend_from_slice(r_j);
    claims.push(GuestZkVerifyBitClaim {
        comp_id,
        point: pt,
        value_lin,
    });
}

struct ZkOneHotClaim {
    comp_idx: usize,
    r_u: Vec<GuestGf128>,
    r_j: Vec<GuestGf128>,
    value_lin: GuestZkLinear,
}

#[inline]
fn push_zk_onehot_claims(
    claims: &mut Vec<GuestZkVerifyBitClaim>,
    base_comp_id: usize,
    oh: &[ZkOneHotClaim],
) {
    for cl in oh {
        let mut pt = Vec::with_capacity(cl.r_u.len() + cl.r_j.len());
        pt.extend_from_slice(&cl.r_u);
        pt.extend_from_slice(&cl.r_j);
        claims.push(GuestZkVerifyBitClaim {
            comp_id: base_comp_id + cl.comp_idx,
            point: pt,
            value_lin: cl.value_lin.clone(),
        });
    }
}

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
) -> Result<VirtualSpartanZkClaims, &'static str> {
    if log_cycles == 0 || log_cycles > 30 {
        return Err("log_cycles out of valid range");
    }
    if proof.bus_aux_eval.is_some() != expect_bus_aux {
        return Err("bus_aux presence mismatch with public ROM");
    }
    let n = log_cycles;
    let t = 1usize << n;
    let tau_cyc = transcript.challenge_vec(n);
    let tau_row_1 = transcript.challenge_vec(S1_LOG_ROWS);
    let tau_row_2 = transcript.challenge_vec(S2_LOG_ROWS);

    let (r_row_1, s1_flin) = zk.verify_sumcheck(
        &proof.s1_row_proof,
        &GuestZkLinear::zero(),
        S1_LOG_ROWS,
        3,
        transcript,
    )?;
    let eq1_inv = eq_eval(&tau_row_1, &r_row_1)
        .inv()
        .ok_or("zero eq(tau_row_1, r_row_1)")?;
    let claim_1_lin = s1_flin.scale(eq1_inv);

    let (r_row_2, s2_flin) = zk.verify_sumcheck(
        &proof.s2_row_proof,
        &GuestZkLinear::zero(),
        S2_LOG_ROWS,
        3,
        transcript,
    )?;
    let eq2_inv = eq_eval(&tau_row_2, &r_row_2)
        .inv()
        .ok_or("zero eq(tau_row_2, r_row_2)")?;
    let claim_2_lin = s2_flin.scale(eq2_inv);

    let gamma = transcript.challenge_gf128();
    let mut comb_lin = claim_1_lin;
    comb_lin.add_scaled_in_place(&claim_2_lin, gamma);
    comb_lin.simplify();
    let (r_cyc, cyc_final_lin) =
        zk.verify_sumcheck(&proof.cyc_proof, &comb_lin, n, 3, transcript)?;
    let cyc_lins = zk.unblind_wires(&proof.cyc_evals, b"vs-cyc-evals", transcript)?;
    let p1 = zk.verify_product(&cyc_lins[0], &cyc_lins[1], transcript)?;
    let p2 = zk.verify_product(&cyc_lins[2], &cyc_lins[3], transcript)?;
    let mut sum_lin = p1;
    sum_lin.add_scaled_in_place(&p2, gamma);
    sum_lin.add_scaled_in_place(&cyc_lins[4], GuestGf128::ONE);
    sum_lin.simplify();
    zk.assert_eq(&cyc_final_lin, &sum_lin.scale(eq_eval(&tau_cyc, &r_cyc)));

    let alpha_v = transcript.challenge_vec(5);
    let alpha: [GuestGf128; 5] = [alpha_v[0], alpha_v[1], alpha_v[2], alpha_v[3], alpha_v[4]];
    let (mut m_comb, c_const) = eval_dual_cpu_matrices(
        rom_base,
        ram_base,
        &r_row_1,
        &r_row_2,
        &alpha,
        gamma,
        expect_bus_aux,
    );

    let mut inner_lin = GuestZkLinear::public(c_const);
    for i in 0..5 {
        inner_lin.add_scaled_in_place(&cyc_lins[i], alpha[i]);
    }
    inner_lin.simplify();
    let (r_bit, inner_final_lin) =
        zk.verify_sumcheck(&proof.inner_bit_proof, &inner_lin, 6, 2, transcript)?;

    for &r in &r_bit {
        fold_lsb_in_place(&mut m_comb, r);
    }

    let seg_lins = zk.unblind_wires(&proof.seg_evals, b"vs-seg-evals", transcript)?;
    let bc_flags_lin = zk.unblind_wire(proof.bc_flags_eval, b"vs-bc-flags", transcript)?;
    let ram_addr_lin = zk.unblind_wire(proof.ram_addr_eval, b"vs-ram-addr", transcript)?;
    let bus_aux_lin = proof
        .bus_aux_eval
        .map(|v| zk.unblind_wire(v, b"vs-bus-aux", transcript))
        .transpose()?;

    let mut rhs_lin = GuestZkLinear::zero();
    for s in 0..15 {
        rhs_lin.add_scaled_in_place(&seg_lins[s], m_comb[s]);
    }
    rhs_lin.add_scaled_in_place(&bc_flags_lin, m_comb[15] * (GuestGf128::ONE + r_bit[5]));
    rhs_lin.add_scaled_in_place(&ram_addr_lin, m_comb[15] * r_bit[5]);
    if let Some(ref ba_lin) = bus_aux_lin {
        rhs_lin.add_scaled_in_place(ba_lin, m_comb[16]);
    }
    rhs_lin.simplify();
    zk.assert_eq(&inner_final_lin, &rhs_lin);

    let tau_pc = transcript.challenge_vec(n);
    let (r_pc, pc_final_lin) =
        zk.verify_sumcheck(&proof.pc_cont_proof, &GuestZkLinear::zero(), n, 3, transcript)?;
    let pc_lins = zk.unblind_wires(&proof.pc_cont_evals, b"pc-cont-evals", transcript)?;
    let (w_pc_eval, end_sm_term, end_sa_term) =
        if let Some((end_sm, end_sa)) = boundaries.next_after_end {
            let eq_last = eq_eval_bool(&r_pc, t - 1);
            (
                eq_eval(&tau_pc, &r_pc),
                eq_last.mul_u64(end_sm as u64),
                eq_last.mul_u64(end_sa as u64),
            )
        } else {
            (
                eq_eval(&tau_pc, &r_pc)
                    + eq_eval_bool(&tau_pc, t - 1) * eq_eval_bool(&r_pc, t - 1),
                GuestGf128::ZERO,
                GuestGf128::ZERO,
            )
        };
    let mut d_sum_lin = GuestZkLinear::public(
        end_sm_term + end_sa_term + GuestGf128::from_u128(1u128 << 15),
    );
    d_sum_lin.add_scaled_in_place(&pc_lins[1], GuestGf128::ONE);
    d_sum_lin.add_scaled_in_place(&pc_lins[3], GuestGf128::ONE);
    d_sum_lin.add_scaled_in_place(&pc_lins[2], GuestGf128::ONE);
    d_sum_lin.add_scaled_in_place(&pc_lins[4], GuestGf128::ONE);
    d_sum_lin.simplify();
    let mux_prod = zk.verify_product(&pc_lins[0], &d_sum_lin, transcript)?;
    let mut rhs_pc = GuestZkLinear::public(end_sm_term);
    rhs_pc.add_scaled_in_place(&pc_lins[1], GuestGf128::ONE);
    rhs_pc.add_scaled_in_place(&pc_lins[3], GuestGf128::ONE);
    rhs_pc.add_scaled_in_place(&mux_prod, GuestGf128::ONE);
    rhs_pc.simplify();
    zk.assert_eq(&pc_final_lin, &rhs_pc.scale(w_pc_eval));

    let beta_sh = transcript.challenge_gf128();
    let mut sh_init_lin = pc_lins[3].clone();
    sh_init_lin.add_scaled_in_place(&pc_lins[4], beta_sh);
    sh_init_lin.simplify();
    let (r_sh, shift_final_lin) =
        zk.verify_sumcheck(&proof.pc_shift_proof, &sh_init_lin, n, 2, transcript)?;
    let sh_lins = zk.unblind_wires(&proof.pc_shift_evals, b"pc-shift-evals", transcript)?;
    let mut rhs_sh = sh_lins[0].clone();
    rhs_sh.add_scaled_in_place(&sh_lins[1], beta_sh);
    rhs_sh.simplify();
    zk.assert_eq(&shift_final_lin, &rhs_sh.scale(inc_eval(&r_pc, &r_sh)));

    let r_boundary_bit = transcript.challenge_vec(4);
    let (_, c16) = pack16_point_and_scale();
    let c16_inv = c16.inv().unwrap();
    let mut seg_arr = seg_lins.into_iter();
    let direct_seg_lins: [GuestZkLinear; 8] = core::array::from_fn(|_| seg_arr.next().unwrap());
    let reg_rs1 = seg_arr.next().unwrap();
    let reg_rs2 = seg_arr.next().unwrap();
    let reg_rd = seg_arr.next().unwrap();
    let ram_old = seg_arr.next().unwrap();
    let shift_out = seg_arr.next().unwrap();
    let bc_imm = seg_arr.next().unwrap();
    let bc_meta = seg_arr.next().unwrap();

    Ok(VirtualSpartanZkClaims {
        r_bit,
        r_cyc,
        direct_seg_lins,
        reg_rs1,
        reg_rs2,
        reg_rd,
        ram_old,
        shift_out,
        bc_imm,
        bc_meta,
        bc_flags: bc_flags_lin,
        ram_addr: ram_addr_lin,
        bus_aux: bus_aux_lin,
        r_pc,
        ctrl_next_mpc_claim: pc_lins[1].scale(c16_inv),
        ctrl_jalr_tgt_claim: pc_lins[2].scale(c16_inv),
        pc_is_jalr_claim: pc_lins[0].clone(),
        r_sh,
        sh_micro_pc_claim: sh_lins[0].scale(c16_inv),
        sh_arch_first_claim: sh_lins[1].scale(c16_inv),
        init_mpc_claim: mle_u16_bits(boundaries.init_mpc, &r_boundary_bit),
        final_mpc_claim: mle_u16_bits(boundaries.final_mpc, &r_boundary_bit),
        r_boundary_bit,
    })
}

fn mul_chain_verifier_zk(
    factors: &[GuestZkLinear],
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
) -> Result<GuestZkLinear, &'static str> {
    let mut acc = factors[0].clone();
    for x in &factors[1..] {
        acc = zk.verify_product(&acc, x, transcript)?;
    }
    Ok(acc)
}

fn verify_onehot_batch_zk(
    num_components: usize,
    c_bits: usize,
    log_cycles: usize,
    proof: &GuestOneHotProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
) -> Result<Vec<ZkOneHotClaim>, &'static str> {
    let m = num_components;
    if proof.evals_at_r.len() != m
        || proof.evals_at_r_prime.len() != m
        || proof.evals_at_rho.len() != m
    {
        return Err("onehot eval count mismatch");
    }
    let mut r = Vec::with_capacity(c_bits);
    for _ in 0..c_bits {
        r.push(transcript.challenge_frobenius_safe());
    }
    let (r_prime, c_r) = frobenius_r_prime_and_c(&r).ok_or("invalid frobenius challenge")?;
    let lam = transcript.challenge_vec(m);
    let tau = transcript.challenge_vec(log_cycles);

    let (r_coll, coll_final_lin) = zk.verify_sumcheck(
        &proof.collision_proof,
        &GuestZkLinear::zero(),
        log_cycles,
        4,
        transcript,
    )?;
    let r_lins = zk.unblind_wires(&proof.evals_at_r, b"oh-evals-r", transcript)?;
    let rp_lins = zk.unblind_wires(&proof.evals_at_r_prime, b"oh-evals-rp", transcript)?;
    let mut rhs = GuestZkLinear::zero();
    for comp in 0..m {
        let sq = zk.verify_product(&r_lins[comp], &r_lins[comp], transcript)?;
        let cube = zk.verify_product(&sq, &r_lins[comp], transcript)?;
        rhs.add_scaled_in_place(&cube, lam[comp]);
        rhs.add_scaled_in_place(&rp_lins[comp], lam[comp] * c_r);
    }
    rhs.simplify();
    zk.assert_eq(&coll_final_lin, &rhs.scale(eq_eval(&tau, &r_coll)));

    let rho = transcript.challenge_vec(log_cycles);
    let mu = transcript.challenge_vec(m);
    let init_sum: GuestGf128 = mu.iter().copied().fold(GuestGf128::ZERO, |a, b| a + b);
    let (r_u, rs_final_lin) = zk.verify_sumcheck(
        &proof.row_sum_proof,
        &GuestZkLinear::public(init_sum),
        c_bits,
        1,
        transcript,
    )?;
    let rho_lins = zk.unblind_wires(&proof.evals_at_rho, b"oh-evals-rho", transcript)?;
    let mut rs_rhs = GuestZkLinear::zero();
    for comp in 0..m {
        rs_rhs.add_scaled_in_place(&rho_lins[comp], mu[comp]);
    }
    rs_rhs.simplify();
    zk.assert_eq(&rs_final_lin, &rs_rhs);

    let mut claims = Vec::with_capacity(3 * m);
    for comp in 0..m {
        claims.push(ZkOneHotClaim {
            comp_idx: comp,
            r_u: r.clone(),
            r_j: r_coll.clone(),
            value_lin: r_lins[comp].clone(),
        });
        claims.push(ZkOneHotClaim {
            comp_idx: comp,
            r_u: r_prime.clone(),
            r_j: r_coll.clone(),
            value_lin: rp_lins[comp].clone(),
        });
        claims.push(ZkOneHotClaim {
            comp_idx: comp,
            r_u: r_u.clone(),
            r_j: rho.clone(),
            value_lin: rho_lins[comp].clone(),
        });
    }
    Ok(claims)
}

#[allow(clippy::too_many_arguments)]
fn verify_multi_port_virt_zk(
    p_cnt: usize,
    d: usize,
    c_bits: usize,
    r_k: &[GuestGf128],
    r_j: &[GuestGf128],
    r_jp: &[GuestGf128],
    port_lams: &[GuestGf128],
    mu_wa: GuestGf128,
    init_lin: &GuestZkLinear,
    proof: &GuestAddrVirtProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
) -> Result<Vec<ZkOneHotClaim>, &'static str> {
    let total_comps = p_cnt * d;
    let wa_port = p_cnt - 1;
    if proof.comp_evals.len() != total_comps {
        return Err("mpv comp_evals len mismatch");
    }
    let n = r_j.len();
    let (r_out, final_lin) =
        zk.verify_sumcheck(&proof.sumcheck, init_lin, n, d + 1, transcript)?;
    let clins = zk.unblind_wires(&proof.comp_evals, b"mpv-comp-evals", transcript)?;
    let w_rj = eq_eval(r_j, &r_out);
    let w_wa = port_lams[wa_port] * w_rj + mu_wa * eq_eval(r_jp, &r_out);
    let mut rhs = GuestZkLinear::zero();
    for p in 0..p_cnt {
        let w_p = if p == wa_port {
            w_wa
        } else {
            port_lams[p] * w_rj
        };
        let prod_p = mul_chain_verifier_zk(&clins[p * d..(p + 1) * d], zk, transcript)?;
        rhs.add_scaled_in_place(&prod_p, w_p);
    }
    rhs.simplify();
    zk.assert_eq(&final_lin, &rhs);
    Ok((0..total_comps)
        .map(|idx| {
            let c = idx % d;
            ZkOneHotClaim {
                comp_idx: idx,
                r_u: r_k[c * c_bits..(c + 1) * c_bits].to_vec(),
                r_j: r_out.clone(),
                value_lin: clins[idx].clone(),
            }
        })
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn verify_addr_virtualization_zk(
    d: usize,
    c_bits: usize,
    r_k: &[GuestGf128],
    r_js: &[&[GuestGf128]],
    mus: &[GuestGf128],
    init_lin: &GuestZkLinear,
    proof: &GuestAddrVirtProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
) -> Result<Vec<ZkOneHotClaim>, &'static str> {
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
        return Ok(vec![ZkOneHotClaim {
            comp_idx: 0,
            r_u: r_k.to_vec(),
            r_j: r_js[0].to_vec(),
            value_lin: init_lin.scale(mu_inv),
        }]);
    }
    if proof.comp_evals.len() != d {
        return Err("addr virt comp_evals len mismatch");
    }
    let (r_jp, final_lin) =
        zk.verify_sumcheck(&proof.sumcheck, init_lin, n, d + 1, transcript)?;
    let clins = zk.unblind_wires(&proof.comp_evals, b"av-comp-evals", transcript)?;
    let mut w_eval = GuestGf128::ZERO;
    for (rj, &mu) in r_js.iter().zip(mus.iter()) {
        w_eval += mu * eq_eval(rj, &r_jp);
    }
    let prod = mul_chain_verifier_zk(&clins, zk, transcript)?;
    zk.assert_eq(&final_lin, &prod.scale(w_eval));
    Ok((0..d)
        .map(|c| ZkOneHotClaim {
            comp_idx: c,
            r_u: r_k[c * c_bits..(c + 1) * c_bits].to_vec(),
            r_j: r_jp.clone(),
            value_lin: clins[c].clone(),
        })
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn verify_addr_bits_consistency_zk(
    num_ports: usize,
    d: usize,
    c_bits: usize,
    active_addr_bits: usize,
    r_bit: &[GuestGf128],
    r_cyc: &[GuestGf128],
    port_etas: &[GuestGf128],
    init_lin: &GuestZkLinear,
    proof: &GuestAddrBitsProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
) -> Result<Vec<ZkOneHotClaim>, &'static str> {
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
    if proof.comp_evals.len() != total_comps {
        return Err("addr bits comp_evals len mismatch");
    }
    let (r_u, final_lin) =
        zk.verify_sumcheck(&proof.sumcheck, init_lin, c_bits, 2, transcript)?;
    let clins = zk.unblind_wires(&proof.comp_evals, b"ab-comp-evals", transcript)?;

    let eq_b = eq_table(r_bit);
    let w_size = 1usize << c_bits;
    let mut weights = vec![vec![GuestGf128::ZERO; w_size]; d];
    for m in 0..d {
        for u in 0..w_size {
            let mut acc = GuestGf128::ZERO;
            for t in 0..c_bits {
                let bit_pos = m * c_bits + t;
                if bit_pos < active_addr_bits && bit_pos < eq_b.len() && ((u >> t) & 1) != 0 {
                    acc += eq_b[bit_pos];
                }
            }
            weights[m][u] = acc;
        }
    }
    let mut rhs = GuestZkLinear::zero();
    for p in 0..num_ports {
        let eta = port_etas[p];
        for m in 0..d {
            let wm_ru = mle_eval(&weights[m], &r_u);
            rhs.add_scaled_in_place(&clins[p * d + m], eta * wm_ru);
        }
    }
    rhs.simplify();
    zk.assert_eq(&final_lin, &rhs);
    Ok((0..total_comps)
        .map(|c| ZkOneHotClaim {
            comp_idx: c,
            r_u: r_u.clone(),
            r_j: r_cyc.to_vec(),
            value_lin: clins[c].clone(),
        })
        .collect())
}

struct ZkWordClaim {
    r_bit: Vec<GuestGf128>,
    r_j: Vec<GuestGf128>,
    value_lin: GuestZkLinear,
}

struct ZkBinaryTwistClaims {
    onehot_claims: Vec<ZkOneHotClaim>,
    inc_claims: Vec<ZkWordClaim>,
}

#[allow(clippy::too_many_arguments)]
fn verify_binary_twist_with_m0_eval_zk(
    cfg: TwistConfig,
    initial_mem: Option<&GuestSparseInitialRam>,
    r_bit: &[GuestGf128],
    r_cyc: &[GuestGf128],
    port_lins: &[GuestZkLinear],
    proof: &GuestBinaryTwistProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
) -> Result<ZkBinaryTwistClaims, &'static str> {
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
    let mem = initial_mem.ok_or("missing initial_mem")?;
    mem.validate(cfg.addr_bits)?;

    let n = r_cyc.len();
    let p_cnt = cfg.num_addr_ports;
    let wa_port = p_cnt - 1;
    if port_lins.len() != p_cnt || proof.rw_port_evals.len() != p_cnt {
        return Err("twist port count mismatch");
    }

    let mut inc_claims = Vec::with_capacity(2);
    let mut adj_port_lins = port_lins.to_vec();

    if cfg.has_write_val_claim {
        let v_inc = proof.inc_at_rcyc.ok_or("missing inc_at_rcyc")?;
        let inc_lin = zk.unblind_wire(v_inc, b"twist-inc-rcyc", transcript)?;
        adj_port_lins[wa_port].add_scaled_in_place(&inc_lin, GuestGf128::ONE);
        adj_port_lins[wa_port].simplify();
        inc_claims.push(ZkWordClaim {
            r_bit: r_bit.to_vec(),
            r_j: r_cyc.to_vec(),
            value_lin: inc_lin,
        });
    } else if proof.inc_at_rcyc.is_some() {
        return Err("unexpected inc_at_rcyc");
    }

    let beta = if p_cnt > 1 {
        transcript.challenge_gf128()
    } else {
        GuestGf128::ONE
    };
    let mut port_betas = Vec::with_capacity(p_cnt);
    let mut bpow = GuestGf128::ONE;
    for _ in 0..p_cnt {
        port_betas.push(bpow);
        bpow *= beta;
    }

    let mut rw_init_lin = GuestZkLinear::zero();
    for m in 0..p_cnt {
        rw_init_lin.add_scaled_in_place(&adj_port_lins[m], port_betas[m]);
    }
    rw_init_lin.simplify();
    let (r_j, rw_final_lin) =
        zk.verify_sumcheck(&proof.rw_cyc_proof, &rw_init_lin, n, 3, transcript)?;
    let eq_inv = eq_eval(r_cyc, &r_j).inv().ok_or("zero eq(r_cyc, r_j)")?;
    let addr_init_lin = rw_final_lin.scale(eq_inv);

    let (r_k, addr_final_lin) = zk.verify_sumcheck(
        &proof.rw_addr_proof,
        &addr_init_lin,
        cfg.addr_bits,
        2,
        transcript,
    )?;
    let port_eval_lins =
        zk.unblind_wires(&proof.rw_port_evals, b"twist-rw-ports", transcript)?;
    let rw_val_lin = zk.unblind_wire(proof.rw_val_eval, b"twist-rw-val", transcript)?;
    let mut r_comb_lin = GuestZkLinear::zero();
    for m in 0..p_cnt {
        r_comb_lin.add_scaled_in_place(&port_eval_lins[m], port_betas[m]);
    }
    r_comb_lin.simplify();
    let rw_prod_lin = zk.verify_product(&r_comb_lin, &rw_val_lin, transcript)?;
    zk.assert_eq(&addr_final_lin, &rw_prod_lin);

    let m0_eval = eval_sparse_initial_ram_mle(mem, r_bit, &r_k);
    let mut val_init_lin = rw_val_lin;
    val_init_lin.pub_offset += m0_eval;

    let (r_jp, val_final_lin) =
        zk.verify_sumcheck(&proof.val_eval_proof, &val_init_lin, n, 3, transcript)?;
    let wa_lin = zk.unblind_wire(proof.val_wa_eval, b"twist-val-wa", transcript)?;
    let inc_lin = zk.unblind_wire(proof.val_inc_eval, b"twist-val-inc", transcript)?;
    let val_prod_lin = zk.verify_product(&wa_lin, &inc_lin, transcript)?;
    zk.assert_eq(&val_final_lin, &val_prod_lin.scale(lt_eval(&r_jp, &r_j)));

    inc_claims.push(ZkWordClaim {
        r_bit: r_bit.to_vec(),
        r_j: r_jp.clone(),
        value_lin: inc_lin,
    });

    let mut onehot_claims = if p_cnt == 1 {
        let mu_wa = transcript.challenge_gf128();
        let mut wa_comb_lin = port_eval_lins[0].clone();
        wa_comb_lin.add_scaled_in_place(&wa_lin, mu_wa);
        wa_comb_lin.simplify();
        verify_addr_virtualization_zk(
            cfg.d,
            cfg.c_bits,
            &r_k,
            &[&r_j, &r_jp],
            &[GuestGf128::ONE, mu_wa],
            &wa_comb_lin,
            &proof.port_virt_proof,
            zk,
            transcript,
        )?
    } else {
        let port_lams = transcript.challenge_vec(p_cnt);
        let mu_wa = transcript.challenge_gf128();
        let mut mpv_init_lin = wa_lin.scale(mu_wa);
        for p in 0..p_cnt {
            mpv_init_lin.add_scaled_in_place(&port_eval_lins[p], port_lams[p]);
        }
        mpv_init_lin.simplify();
        verify_multi_port_virt_zk(
            p_cnt,
            cfg.d,
            cfg.c_bits,
            &r_k,
            &r_j,
            &r_jp,
            &port_lams,
            mu_wa,
            &mpv_init_lin,
            &proof.port_virt_proof,
            zk,
            transcript,
        )?
    };

    let oh_claims = verify_onehot_batch_zk(
        p_cnt * cfg.d,
        cfg.c_bits,
        n,
        &proof.onehot_proof,
        zk,
        transcript,
    )?;
    onehot_claims.extend(oh_claims);
    Ok(ZkBinaryTwistClaims {
        onehot_claims,
        inc_claims,
    })
}

struct ShiftRouterZkClaims {
    r_u: Vec<GuestGf128>,
    r_hlo: Vec<GuestGf128>,
    r_hhi: Vec<GuestGf128>,
    r_shift_cyc: Vec<GuestGf128>,
    alu_a_lin: GuestZkLinear,
    q_lo_lin: GuestZkLinear,
    q_hi_lin: GuestZkLinear,
}

fn verify_shift_router_zk(
    r_bit: &[GuestGf128],
    r_cyc: &[GuestGf128],
    shift_out_lin: &GuestZkLinear,
    proof: &GuestShiftRouterProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
) -> Result<ShiftRouterZkClaims, &'static str> {
    if r_bit.len() != 6 {
        return Err("shift r_bit length must be 6");
    }
    let n = r_cyc.len();
    let (stage1_r, s1_flin) =
        zk.verify_sumcheck(&proof.stage1_proof, shift_out_lin, 15, 2, transcript)?;
    let r_u = stage1_r[0..6].to_vec();
    let r_hlo = stage1_r[6..10].to_vec();
    let r_hhi = stage1_r[10..15].to_vec();
    let s1_a_lin = zk.unblind_wire(proof.stage1_a_eval, b"shift-s1-a", transcript)?;
    let m_eval = eval_shift_table_at(r_bit, &r_u, &r_hlo, &r_hhi);
    zk.assert_eq(&s1_flin, &s1_a_lin.scale(m_eval));

    let (r_shift_cyc, s2_flin) =
        zk.verify_sumcheck(&proof.stage2_proof, &s1_a_lin, n, 4, transcript)?;
    let eval_lins = zk.unblind_wires(&proof.stage2_evals, b"shift-s2-evals", transcript)?;
    let prod_lohi = zk.verify_product(&eval_lins[1], &eval_lins[2], transcript)?;
    let prod_all = zk.verify_product(&eval_lins[0], &prod_lohi, transcript)?;
    zk.assert_eq(&s2_flin, &prod_all.scale(eq_eval(r_cyc, &r_shift_cyc)));

    Ok(ShiftRouterZkClaims {
        r_u,
        r_hlo,
        r_hhi,
        r_shift_cyc,
        alu_a_lin: eval_lins[0].clone(),
        q_lo_lin: eval_lins[1].clone(),
        q_hi_lin: eval_lins[2].clone(),
    })
}

struct StoreRouterZkClaims {
    r_st_bit: Vec<GuestGf128>,
    r_st_cyc: Vec<GuestGf128>,
    inc_ram_lin: GuestZkLinear,
    r_u: Vec<GuestGf128>,
    r_h: Vec<GuestGf128>,
    r_st_cyc_out: Vec<GuestGf128>,
    mem_old_lin: GuestZkLinear,
    rs2_lin: GuestZkLinear,
    low_addr_bit_lins: [GuestZkLinear; 3],
    q_st_lin: GuestZkLinear,
}

fn verify_store_router_zk(
    log_cycles: usize,
    proof: &GuestStoreRouterProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
) -> Result<StoreRouterZkClaims, &'static str> {
    let r_st_bit = transcript.challenge_vec(6);
    let r_st_cyc = transcript.challenge_vec(log_cycles);
    let inc_lin = zk.unblind_wire(proof.inc_ram_eval, b"store-inc-eval", transcript)?;
    let (stage1_r, s1_flin) =
        zk.verify_sumcheck(&proof.stage1_proof, &inc_lin, 12, 2, transcript)?;
    let r_u = stage1_r[0..6].to_vec();
    let r_sel = stage1_r[6];
    let r_h = stage1_r[7..9].to_vec();
    let r_off = stage1_r[9..12].to_vec();

    let s1_a_lin = zk.unblind_wire(proof.stage1_a_eval, b"store-s1-a", transcript)?;
    let t_eval = eval_store_table_at(&r_st_bit, &r_u, r_sel, &r_h, &r_off);
    zk.assert_eq(&s1_flin, &s1_a_lin.scale(t_eval));

    let (r_st_cyc_out, s2_flin) =
        zk.verify_sumcheck(&proof.stage2_proof, &s1_a_lin, log_cycles, 6, transcript)?;
    let eval_lins = zk.unblind_wires(&proof.stage2_evals, b"store-s2-evals", transcript)?;
    let mut v_s_lin = eval_lins[0].scale(GuestGf128::ONE + r_sel);
    v_s_lin.add_scaled_in_place(&eval_lins[1], r_sel);
    v_s_lin.simplify();
    let f_lin = |idx: usize, r_o: GuestGf128| -> GuestZkLinear {
        let mut l = eval_lins[3 + idx].clone();
        l.pub_offset += GuestGf128::ONE + r_o;
        l
    };
    let p1 = zk.verify_product(&v_s_lin, &eval_lins[2], transcript)?;
    let p2 = zk.verify_product(&f_lin(0, r_off[0]), &f_lin(1, r_off[1]), transcript)?;
    let p3 = zk.verify_product(&p2, &f_lin(2, r_off[2]), transcript)?;
    let p4 = zk.verify_product(&p1, &p3, transcript)?;
    zk.assert_eq(&s2_flin, &p4.scale(eq_eval(&r_st_cyc, &r_st_cyc_out)));

    Ok(StoreRouterZkClaims {
        r_st_bit,
        r_st_cyc,
        inc_ram_lin: inc_lin,
        r_u,
        r_h,
        r_st_cyc_out,
        mem_old_lin: eval_lins[0].clone(),
        rs2_lin: eval_lins[1].clone(),
        low_addr_bit_lins: [
            eval_lins[3].clone(),
            eval_lins[4].clone(),
            eval_lins[5].clone(),
        ],
        q_st_lin: eval_lins[2].clone(),
    })
}

fn verify_grand_product_zk(
    expected_log_len: usize,
    proof: &crate::bus::GuestGrandProductProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
) -> Result<(Vec<GuestGf128>, GuestZkLinear, GuestZkLinear), &'static str> {
    let n = proof.log_len;
    if n == 0 || n != expected_log_len || proof.layers.len() != n - 1 {
        return Err("grand product log_len/layers mismatch");
    }
    let root_lin = zk.unblind_wire(proof.root_prod, b"gkr-root", transcript)?;
    let l1_lins = zk.unblind_wires(&[proof.l1_0, proof.l1_1], b"gkr-l1", transcript)?;
    let prod1 = zk.verify_product(&l1_lins[0], &l1_lins[1], transcript)?;
    zk.assert_eq(&root_lin, &prod1);

    let alpha0 = transcript.challenge_gf128();
    let mut r_k = vec![alpha0];
    let mut v_k_lin = l1_lins[0].scale(GuestGf128::ONE + alpha0);
    v_k_lin.add_scaled_in_place(&l1_lins[1], alpha0);
    v_k_lin.simplify();

    for (idx, lp) in proof.layers.iter().enumerate() {
        let k = idx + 1;
        let (r_prime, flin) = zk.verify_sumcheck(&lp.sumcheck, &v_k_lin, k, 3, transcript)?;
        let u_lins = zk.unblind_wires(&[lp.u0, lp.u1], b"gkr-u", transcript)?;
        let prod_u = zk.verify_product(&u_lins[0], &u_lins[1], transcript)?;
        zk.assert_eq(&flin, &prod_u.scale(eq_eval(&r_k, &r_prime)));

        let alpha_k = transcript.challenge_gf128();
        let mut next_r = Vec::with_capacity(k + 1);
        next_r.push(alpha_k);
        next_r.extend_from_slice(&r_prime);
        r_k = next_r;

        let mut next_v = u_lins[0].scale(GuestGf128::ONE + alpha_k);
        next_v.add_scaled_in_place(&u_lins[1], alpha_k);
        next_v.simplify();
        v_k_lin = next_v;
    }
    Ok((r_k, v_k_lin, root_lin))
}

fn verify_bus_leaf_zk(
    r_leaf: &[GuestGf128],
    v_leaf_lin: &GuestZkLinear,
    proof: &crate::bus::GuestBusLeafProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
) -> Result<(Vec<GuestGf128>, GuestZkLinear, GuestZkLinear), &'static str> {
    let n = r_leaf.len();
    let mut init_lin = v_leaf_lin.clone();
    init_lin.pub_offset += GuestGf128::ONE;
    let (r_prime, flin) = zk.verify_sumcheck(&proof.sumcheck, &init_lin, n, 3, transcript)?;
    let eval_lins = zk.unblind_wires(&[proof.en_eval, proof.h_eval], b"bus-leaf-evals", transcript)?;
    let mut h1_lin = eval_lins[1].clone();
    h1_lin.pub_offset += GuestGf128::ONE;
    let prod_lin = zk.verify_product(&eval_lins[0], &h1_lin, transcript)?;
    zk.assert_eq(&flin, &prod_lin.scale(eq_eval(r_leaf, &r_prime)));
    Ok((r_prime, eval_lins[0].clone(), eval_lins[1].clone()))
}

fn verify_muldiv_zk(
    comp_id: usize,
    r_bus_bit: &[GuestGf128],
    beta_bus: &[GuestGf128; 5],
    gamma_bus: GuestGf128,
    proof: &GuestMulDivProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
) -> Result<(GuestZkLinear, Vec<GuestZkVerifyBitClaim>), &'static str> {
    let log_rows = proof.log_rows;
    if !(4..=24).contains(&log_rows) || r_bus_bit.len() != 6 {
        return Err("invalid MulDiv log_rows or r_bus_bit");
    }
    let tau_cyc = transcript.challenge_vec(log_rows);
    let tau_row_1 = transcript.challenge_vec(MULDIV_S1_LOG_ROWS);
    let tau_row_2 = transcript.challenge_vec(MULDIV_S2_LOG_ROWS);

    let (r_row_1, f1) = zk.verify_sumcheck(
        &proof.s1_row_proof,
        &GuestZkLinear::zero(),
        MULDIV_S1_LOG_ROWS,
        3,
        transcript,
    )?;
    let eq1_inv = eq_eval(&tau_row_1, &r_row_1).inv().ok_or("zero eq1")?;
    let c1_lin = f1.scale(eq1_inv);

    let (r_row_2, f2) = zk.verify_sumcheck(
        &proof.s2_row_proof,
        &GuestZkLinear::zero(),
        MULDIV_S2_LOG_ROWS,
        3,
        transcript,
    )?;
    let eq2_inv = eq_eval(&tau_row_2, &r_row_2).inv().ok_or("zero eq2")?;
    let c2_lin = f2.scale(eq2_inv);

    let gamma_sc = transcript.challenge_gf128();
    let mut comb_lin = c1_lin;
    comb_lin.add_scaled_in_place(&c2_lin, gamma_sc);
    comb_lin.simplify();
    let (r_cyc, cyc_flin) =
        zk.verify_sumcheck(&proof.cyc_proof, &comb_lin, log_rows, 3, transcript)?;
    let cyc_lins = zk.unblind_wires(&proof.cyc_evals, b"md-cyc-evals", transcript)?;
    let p1 = zk.verify_product(&cyc_lins[0], &cyc_lins[1], transcript)?;
    let p2 = zk.verify_product(&cyc_lins[2], &cyc_lins[3], transcript)?;
    let mut sum_cyc = p1;
    sum_cyc.add_scaled_in_place(&p2, gamma_sc);
    sum_cyc.add_scaled_in_place(&cyc_lins[4], GuestGf128::ONE);
    sum_cyc.simplify();
    zk.assert_eq(&cyc_flin, &sum_cyc.scale(eq_eval(&tau_cyc, &r_cyc)));

    let alpha_v = transcript.challenge_vec(5);
    let alpha: [GuestGf128; 5] = [alpha_v[0], alpha_v[1], alpha_v[2], alpha_v[3], alpha_v[4]];
    let comb = eval_muldiv_matrices_comb(&r_row_1, &r_row_2, &alpha, gamma_sc);
    let mut inner_lin = GuestZkLinear::public(comb.c_const);
    for i in 0..5 {
        inner_lin.add_scaled_in_place(&cyc_lins[i], alpha[i]);
    }
    inner_lin.simplify();
    let (r_col, inner_flin) = zk.verify_sumcheck(
        &proof.inner_col_proof,
        &inner_lin,
        MULDIV_ROW_LOG_BITS,
        2,
        transcript,
    )?;
    let row_w_lin = zk.unblind_wire(proof.row_w_eval, b"md-row-w", transcript)?;
    zk.assert_eq(&inner_flin, &row_w_lin.scale(comb.eval_at(&r_col)));

    let (r_gp_leaf, v_gp_leaf_lin, gp_root_lin) =
        verify_grand_product_zk(log_rows, &proof.gp_proof, zk, transcript)?;
    let (r_leaf_prime, leaf_en_lin, leaf_h_lin) =
        verify_bus_leaf_zk(&r_gp_leaf, &v_gp_leaf_lin, &proof.leaf_proof, zk, transcript)?;

    let w_col_bus = build_muldiv_bus_col_weights(r_bus_bit, beta_bus);
    let mut bus_lin = leaf_h_lin;
    bus_lin.pub_offset += gamma_bus + beta_bus[0].mul_u64(TAG_MULDIV);
    let (r_col_bus, bus_flin) =
        zk.verify_sumcheck(&proof.bus_col_proof, &bus_lin, 8, 2, transcript)?;
    let bus_col_lin = zk.unblind_wire(proof.bus_col_eval, b"md-bus-col", transcript)?;
    zk.assert_eq(&bus_flin, &bus_col_lin.scale(mle_eval(&w_col_bus, &r_col_bus)));

    let mut claims = Vec::with_capacity(3);
    let mut pt1 = Vec::with_capacity(MULDIV_ROW_LOG_BITS + log_rows);
    pt1.extend_from_slice(&r_col);
    pt1.extend_from_slice(&r_cyc);
    claims.push(GuestZkVerifyBitClaim {
        comp_id,
        point: pt1,
        value_lin: row_w_lin,
    });
    let mut pt2 = Vec::with_capacity(MULDIV_ROW_LOG_BITS + log_rows);
    for b in 0..MULDIV_ROW_LOG_BITS {
        pt2.push(GuestGf128::from_bool(((MULDIV_BIT_EN >> b) & 1) != 0));
    }
    pt2.extend_from_slice(&r_leaf_prime);
    claims.push(GuestZkVerifyBitClaim {
        comp_id,
        point: pt2,
        value_lin: leaf_en_lin,
    });
    let mut pt3 = Vec::with_capacity(MULDIV_ROW_LOG_BITS + log_rows);
    pt3.extend_from_slice(&r_col_bus);
    pt3.resize(MULDIV_ROW_LOG_BITS, GuestGf128::ZERO);
    pt3.extend_from_slice(&r_leaf_prime);
    claims.push(GuestZkVerifyBitClaim {
        comp_id,
        point: pt3,
        value_lin: bus_col_lin,
    });

    Ok((gp_root_lin, claims))
}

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
    transcript: &mut GuestTranscript,
) -> Result<(GuestZkLinear, [GuestZkVerifyBitClaim; 2]), &'static str> {
    let log_beats = if is_out {
        kind.out_log_beats()
    } else {
        kind.in_log_beats()
    };
    let (r_gp_leaf, v_gp_leaf_lin, gp_root_lin) =
        verify_grand_product_zk(log_beats + log_rows, &half.gp_proof, zk, transcript)?;
    let (r_leaf_prime, leaf_en_lin, leaf_h_lin) =
        verify_bus_leaf_zk(&r_gp_leaf, &v_gp_leaf_lin, &half.leaf_proof, zk, transcript)?;
    let r_beat = &r_leaf_prime[..log_beats];
    let r_row = &r_leaf_prime[log_beats..];

    let eq_b = eq_table(r_beat);
    let eq_bus = eq_table(r_bus_bit);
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

    let mut w_col_bus = vec![GuestGf128::ZERO; 1usize << kind.bus_col_log_bits()];
    let cid_scale = bv * beta_bus[2];
    for (k, &eb) in eq_bus.iter().enumerate() {
        w_col_bus[W_COPROC_CID * 64 + k] += cid_scale * eb;
    }
    for b in 0..b_len {
        if let Some(word_idx) = kind.beat_word_col(is_out, b) {
            let scale = beta_bus[3] * eq_b[b];
            if !scale.is_zero() {
                let base = word_idx * 64;
                for (k, &eb) in eq_bus.iter().enumerate() {
                    w_col_bus[base + k] += scale * eb;
                }
            }
        }
    }
    let const_term =
        bv * (gamma_bus + beta_bus[0].mul_u64(kind.tag())) + beta_bus[1] * beat_idx_mix;
    let bv_inv = bv.inv().ok_or("zero beat_valid_mle")?;
    let en_row_lin = leaf_en_lin.scale(bv_inv);

    let mut bus_init_lin = leaf_h_lin;
    bus_init_lin.pub_offset += const_term;
    let (r_col_bus, bus_flin) = zk.verify_sumcheck(
        &half.bus_col_proof,
        &bus_init_lin,
        kind.bus_col_log_bits(),
        2,
        transcript,
    )?;
    let bus_col_lin = zk.unblind_wire(half.bus_col_eval, b"cp-bus-col", transcript)?;
    zk.assert_eq(&bus_flin, &bus_col_lin.scale(mle_eval(&w_col_bus, &r_col_bus)));

    let row_log_bits = kind.row_log_bits();
    let mut pt_en = vec![GuestGf128::ZERO; row_log_bits];
    pt_en.extend_from_slice(r_row);
    let mut pt_col = Vec::with_capacity(row_log_bits + log_rows);
    pt_col.extend_from_slice(&r_col_bus);
    pt_col.resize(row_log_bits, GuestGf128::ZERO);
    pt_col.extend_from_slice(r_row);

    Ok((
        gp_root_lin,
        [
            GuestZkVerifyBitClaim {
                comp_id,
                point: pt_en,
                value_lin: en_row_lin,
            },
            GuestZkVerifyBitClaim {
                comp_id,
                point: pt_col,
                value_lin: bus_col_lin,
            },
        ],
    ))
}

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
    transcript: &mut GuestTranscript,
) -> Result<(GuestZkLinear, GuestZkLinear, Vec<GuestZkVerifyBitClaim>), &'static str> {
    let n = proof.log_rows;
    if n == 0 || n > 28 {
        return Err("coproc log_rows out of range");
    }
    if proof.s1_row_proof.is_some() != kind.has_s1()
        || proof.s2_row_proof.is_some() != kind.has_s2()
    {
        return Err("s1/s2 subproof presence mismatch");
    }
    let tau_cyc = transcript.challenge_vec(n);
    let (r_row_1, c1_lin) = if let Some(ref s1p) = proof.s1_row_proof {
        let tau_row_1 = transcript.challenge_vec(kind.s1_log_rows());
        let (r1, f1) = zk.verify_sumcheck(
            s1p,
            &GuestZkLinear::zero(),
            kind.s1_log_rows(),
            3,
            transcript,
        )?;
        let inv1 = eq_eval(&tau_row_1, &r1).inv().ok_or("zero eq1")?;
        (r1, f1.scale(inv1))
    } else {
        (Vec::new(), GuestZkLinear::zero())
    };
    let (r_row_2, c2_lin) = if let Some(ref s2p) = proof.s2_row_proof {
        let tau_row_2 = transcript.challenge_vec(kind.s2_log_rows());
        let (r2, f2) = zk.verify_sumcheck(
            s2p,
            &GuestZkLinear::zero(),
            kind.s2_log_rows(),
            3,
            transcript,
        )?;
        let inv2 = eq_eval(&tau_row_2, &r2).inv().ok_or("zero eq2")?;
        (r2, f2.scale(inv2))
    } else {
        (Vec::new(), GuestZkLinear::zero())
    };

    let gamma_sc = transcript.challenge_gf128();
    let mut comb_lin = c1_lin;
    comb_lin.add_scaled_in_place(&c2_lin, gamma_sc);
    comb_lin.simplify();
    let (r_cyc, cyc_flin) = zk.verify_sumcheck(&proof.cyc_proof, &comb_lin, n, 3, transcript)?;
    let cyc_lins = zk.unblind_wires(&proof.cyc_evals, b"cp-cyc-evals", transcript)?;
    let p1 = zk.verify_product(&cyc_lins[0], &cyc_lins[1], transcript)?;
    let p2 = zk.verify_product(&cyc_lins[2], &cyc_lins[3], transcript)?;
    let mut sum_cyc = p1;
    sum_cyc.add_scaled_in_place(&p2, gamma_sc);
    sum_cyc.add_scaled_in_place(&cyc_lins[4], GuestGf128::ONE);
    sum_cyc.simplify();
    zk.assert_eq(&cyc_flin, &sum_cyc.scale(eq_eval(&tau_cyc, &r_cyc)));

    let alpha_v = transcript.challenge_vec(5);
    let alpha: [GuestGf128; 5] = [alpha_v[0], alpha_v[1], alpha_v[2], alpha_v[3], alpha_v[4]];
    let eval_mode = kind.eval_combined_matrices_comb(&r_row_1, &r_row_2, &alpha, gamma_sc);
    let c_const = match &eval_mode {
        CoprocMatrixEval::Sha256 { c_const } => *c_const,
        CoprocMatrixEval::Comb(comb) => comb.c_const,
    };
    let mut inner_lin = GuestZkLinear::public(c_const);
    for i in 0..5 {
        inner_lin.add_scaled_in_place(&cyc_lins[i], alpha[i]);
    }
    inner_lin.simplify();
    let row_log_bits = kind.row_log_bits();
    let (r_col, inner_flin) =
        zk.verify_sumcheck(&proof.inner_col_proof, &inner_lin, row_log_bits, 2, transcript)?;
    let m_eval = match eval_mode {
        CoprocMatrixEval::Sha256 { .. } => eval_sha256_at(&r_row_1, &r_row_2, &r_col, &alpha),
        CoprocMatrixEval::Comb(comb) => comb.eval_at(&r_col),
    };
    let row_w_lin = zk.unblind_wire(proof.row_w_eval, b"cp-row-w", transcript)?;
    zk.assert_eq(&inner_flin, &row_w_lin.scale(m_eval));

    let mut r1cs_pt = Vec::with_capacity(row_log_bits + n);
    r1cs_pt.extend_from_slice(&r_col);
    r1cs_pt.extend_from_slice(&r_cyc);

    let (in_root, in_cls) = verify_coproc_half_bus_zk(
        kind,
        comp_id,
        n,
        false,
        r_in_bit,
        beta_in,
        gamma_in,
        &proof.in_bus,
        zk,
        transcript,
    )?;
    let (out_root, out_cls) = verify_coproc_half_bus_zk(
        kind,
        comp_id,
        n,
        true,
        r_out_bit,
        beta_out,
        gamma_out,
        &proof.out_bus,
        zk,
        transcript,
    )?;

    let mut claims = Vec::with_capacity(5);
    claims.push(GuestZkVerifyBitClaim {
        comp_id,
        point: r1cs_pt,
        value_lin: row_w_lin,
    });
    claims.extend(in_cls);
    claims.extend(out_cls);
    Ok((in_root, out_root, claims))
}

#[allow(clippy::too_many_arguments)]
fn verify_binary_shout_zk(
    rom: GuestRomOracle<'_>,
    bc_addr_bits: usize,
    c_bits: usize,
    log_cycles: usize,
    vs: &VirtualSpartanZkClaims,
    r_reg_idx_bit: &[GuestGf128],
    r_reg_idx_cyc: &[GuestGf128],
    reg_idx_lins: &[GuestZkLinear; 3],
    sh: &ShiftRouterZkClaims,
    st: &StoreRouterZkClaims,
    muldiv_shout: Option<(&[GuestGf128], &GuestZkLinear, &GuestZkLinear)>,
    precompile_shout: Option<(
        &[GuestGf128],
        &GuestZkLinear,
        &GuestZkLinear,
        &GuestZkLinear,
        &[GuestGf128],
        &GuestZkLinear,
        &GuestZkLinear,
        &GuestZkLinear,
    )>,
    proof: &GuestBinaryShoutProof,
    rom_opening: Option<&GuestRomOpeningProof>,
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
) -> Result<Vec<ZkOneHotClaim>, &'static str> {
    if c_bits == 0 || bc_addr_bits % c_bits != 0 {
        return Err("rom_addr_bits must be divisible by c_bits");
    }
    let d = bc_addr_bits / c_bits;
    let k_rom = 1usize << bc_addr_bits;

    let g0 = transcript.challenge_gf128();
    let g2 = transcript.challenge_gf128();
    let g5 = transcript.challenge_gf128();
    let g6 = transcript.challenge_gf128();

    let mut g0_lin = vs.bc_imm.clone();
    g0_lin.add_scaled_in_place(&vs.bc_meta, g0);
    g0_lin.add_scaled_in_place(&vs.bc_flags, g0.square());
    g0_lin.simplify();

    let mut g2_lin = vs.sh_micro_pc_claim.clone();
    g2_lin.add_scaled_in_place(&vs.sh_arch_first_claim, g2);
    g2_lin.simplify();

    let mut g5_lin = reg_idx_lins[0].clone();
    g5_lin.add_scaled_in_place(&reg_idx_lins[1], g5);
    g5_lin.add_scaled_in_place(&reg_idx_lins[2], g5.square());
    g5_lin.simplify();

    let mut g6_lin = sh.q_lo_lin.clone();
    g6_lin.add_scaled_in_place(&sh.q_hi_lin, g6);
    g6_lin.simplify();

    let mut group_lins = vec![
        g0_lin,
        vs.pc_is_jalr_claim.clone(),
        g2_lin,
        GuestZkLinear::public(vs.init_mpc_claim),
        GuestZkLinear::public(vs.final_mpc_claim),
        g5_lin,
        g6_lin,
        st.q_st_lin.clone(),
    ];
    let mut r_js: Vec<Vec<GuestGf128>> = vec![
        vs.r_cyc.clone(),
        vs.r_pc.clone(),
        vs.r_sh.clone(),
        vec![GuestGf128::ZERO; log_cycles],
        vec![GuestGf128::ONE; log_cycles],
        r_reg_idx_cyc.to_vec(),
        sh.r_shift_cyc.clone(),
        st.r_st_cyc_out.clone(),
    ];

    let g8_opt = muldiv_shout.map(|(r_leaf_p, en_lin, op_lin)| {
        let g8 = transcript.challenge_gf128();
        let mut lin = en_lin.clone();
        lin.add_scaled_in_place(op_lin, g8);
        lin.simplify();
        group_lins.push(lin);
        r_js.push(r_leaf_p.to_vec());
        g8
    });
    let pc_g_opt = precompile_shout.map(
        |(r_in_p, en_in, tag_in, beat_in, r_out_p, en_out, tag_out, beat_out)| {
            let g_in = transcript.challenge_gf128();
            let g_out = transcript.challenge_gf128();
            let mut lin_in = en_in.clone();
            lin_in.add_scaled_in_place(tag_in, g_in);
            lin_in.add_scaled_in_place(beat_in, g_in.square());
            lin_in.simplify();
            group_lins.push(lin_in);
            r_js.push(r_in_p.to_vec());
            let mut lin_out = en_out.clone();
            lin_out.add_scaled_in_place(tag_out, g_out);
            lin_out.add_scaled_in_place(beat_out, g_out.square());
            lin_out.simplify();
            group_lins.push(lin_out);
            r_js.push(r_out_p.to_vec());
            (g_in, g_out)
        },
    );

    let g_cnt = group_lins.len();
    if proof.group_fetch_evals.len() != g_cnt {
        return Err("shout group count mismatch");
    }
    let lams = transcript.challenge_vec(g_cnt);
    let mut init_lin = GuestZkLinear::zero();
    for g in 0..g_cnt {
        init_lin.add_scaled_in_place(&group_lins[g], lams[g]);
    }
    init_lin.simplify();
    let (r_k, read_final_lin) =
        zk.verify_sumcheck(&proof.read_proof, &init_lin, bc_addr_bits, 2, transcript)?;
    let fetch_lins = zk.unblind_wires(&proof.group_fetch_evals, b"shout-fetch-evals", transcript)?;

    let eq6 = eq_table(&vs.r_bit);
    let eq5 = eq_table(&vs.r_bit[0..5]);
    let eq3 = eq_table(r_reg_idx_bit);
    let (r_p16, _) = pack16_point_and_scale();
    let eq_p16 = eq_table(&r_p16);
    let eq_bnd = eq_table(&vs.r_boundary_bit);
    let eq_hlo = eq_table(&sh.r_hlo);
    let eq_hhi = eq_table(&sh.r_hhi);
    let eq_hst = eq_table(&st.r_h);

    let build_unit_weights = |c_vec: &[GuestGf128]| {
        build_rom_col_weights(
            c_vec,
            g0,
            g2,
            g5,
            g6,
            g8_opt,
            pc_g_opt,
            &eq6,
            &eq5,
            &eq3,
            &eq_p16,
            &eq_bnd,
            &eq_hlo,
            &eq_hhi,
            &eq_hst,
        )
    };

    if let GuestRomOracle::Inline(inline_rom) = rom {
        if rom_opening.is_some() {
            return Err("unexpected rom_opening for inline ROM");
        }
        let eq_k = eq_table(&r_k);
        let mut wg_all = Vec::with_capacity(g_cnt);
        let mut c_g = vec![GuestGf128::ZERO; g_cnt];
        for g in 0..g_cnt {
            c_g[g] = lams[g];
            wg_all.push(build_unit_weights(&c_g));
            c_g[g] = GuestGf128::ZERO;
        }
        let mut val_rk = vec![GuestGf128::ZERO; g_cnt];
        for k in 0..k_rom {
            let ek = eq_k[k];
            if ek.is_zero() {
                continue;
            }
            let e = inline_rom.rom_entry_padded(k);
            let words = pack_rom_row_bits(&e, inline_rom.dma_op(k as u16));
            for g in 0..g_cnt {
                let w = &wg_all[g];
                let mut row_eval = GuestGf128::ZERO;
                for (chunk, &bits) in words.iter().enumerate() {
                    let base = chunk * 64;
                    let mut m = bits;
                    while m != 0 {
                        let b = m.trailing_zeros() as usize;
                        row_eval += w[base + b];
                        m &= m - 1;
                    }
                }
                val_rk[g] += ek * row_eval;
            }
        }
        let mut rhs_lin = GuestZkLinear::zero();
        for g in 0..g_cnt {
            rhs_lin.add_scaled_in_place(&fetch_lins[g], val_rk[g]);
        }
        rhs_lin.simplify();
        zk.assert_eq(&read_final_lin, &rhs_lin);
    }

    let mus = transcript.challenge_vec(g_cnt);
    let mut virt_lin = GuestZkLinear::zero();
    for g in 0..g_cnt {
        virt_lin.add_scaled_in_place(&fetch_lins[g], mus[g]);
    }
    virt_lin.simplify();
    let r_js_ref: Vec<&[GuestGf128]> = r_js.iter().map(|v| v.as_slice()).collect();
    let mut claims = verify_addr_virtualization_zk(
        d,
        c_bits,
        &r_k,
        &r_js_ref,
        &mus,
        &virt_lin,
        &proof.addr_virt_proof,
        zk,
        transcript,
    )?;
    let oh_claims = verify_onehot_batch_zk(d, c_bits, log_cycles, &proof.onehot_proof, zk, transcript)?;
    claims.extend(oh_claims);

    if let GuestRomOracle::Committed(hdr) = rom {
        let rom_open = rom_opening.ok_or("missing rom_opening for committed ROM")?;
        let (r_b, col_final_lin) = zk.verify_sumcheck(
            &rom_open.col_sumcheck,
            &read_final_lin,
            ROM_ROW_LOG_BITS,
            2,
            transcript,
        )?;
        let eq_rb = eq_table(&r_b);
        let mut w_lin = GuestZkLinear::zero();
        let mut c_g = vec![GuestGf128::ZERO; g_cnt];
        for g in 0..g_cnt {
            c_g[g] = lams[g];
            let wg = build_unit_weights(&c_g);
            c_g[g] = GuestGf128::ZERO;
            let coeff = dot(&wg, &eq_rb);
            w_lin.add_scaled_in_place(&fetch_lins[g], coeff);
        }
        w_lin.simplify();
        zk.assert_eq(&col_final_lin, &w_lin.scale(rom_open.rom_point_eval));
        transcript.absorb_gf128(b"rom-point-eval", rom_open.rom_point_eval);
        let rom_layout = GuestMosaicLayout::from_log_bits(&[bc_addr_bits + ROM_ROW_LOG_BITS])?;
        let mut point = Vec::with_capacity(ROM_ROW_LOG_BITS + bc_addr_bits);
        point.extend_from_slice(&r_b);
        point.extend_from_slice(&r_k);
        verify_mosaic(
            &rom_layout,
            &hdr.rom_commitment,
            &[GuestBitClaim {
                comp_id: 0,
                point,
                value: rom_open.rom_point_eval,
            }],
            &rom_open.mosaic_proof,
            transcript,
        )?;
    }

    Ok(claims)
}

// ============================================================================
// Top-Level ZK Guest Verifier Entrypoints
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn verify_magnetar_zk_before_open_with_rom_digest<'a>(
    rom: GuestRomOracle<'_>,
    rom_digest_bytes: &[u8; 32],
    initial_ram_digest: &[u8; 32],
    initial_ram: Option<&GuestSparseInitialRam>,
    initial_regs_sparse: &GuestSparseInitialRam,
    vs_boundaries: GuestVirtualSpartanBoundaries,
    segment_ctx_digest: Option<&[u8; 32]>,
    mem_cont_log_rows: Option<usize>,
    proof: &'a GuestMagnetarZkProof,
) -> Result<
    (
        GuestMosaicLayout,
        Vec<GuestZkVerifyBitClaim>,
        GuestTranscript,
        GuestZkVerifierCtx<'a>,
    ),
    &'static str,
> {
    rom.validate()?;
    match rom {
        GuestRomOracle::Inline(_) => {
            if proof.rom_opening.is_some() {
                return Err("unexpected rom_opening for inline ROM");
            }
        }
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

    let n = proof.log_cycles;
    let ram_addr_bits = rom.ram_addr_bits();
    let bc_addr_bits = padded_bc_addr_bits(rom.rom_addr_bits());
    let ram_d = ram_addr_bits / 4;
    let bc_d = bc_addr_bits / 4;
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
        {
            return Err("precompile subproof presence mismatch with public ROM");
        }
    }

    let coproc_layout = GuestCoprocLayout {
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
        mem_cont_log_rows,
    };
    let ids = compute_coproc_comp_ids(coproc_layout, ram_d, bc_d);
    let layout = magnetar_mosaic_layout_zk(n, ram_addr_bits, bc_addr_bits, coproc_layout)?;
    if proof.commitment.log_size != layout.packed_log_len {
        return Err("commitment log_size does not match ZK layout");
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

    let mut mosaic_claims: Vec<GuestZkVerifyBitClaim> = Vec::with_capacity(96);

    // Step 2: Virtual Spartan (ZK)
    let vs_zk = verify_virtual_spartan_with_boundaries_zk(
        rom.rom_base(),
        rom.ram_base(),
        vs_boundaries,
        n,
        rom.uses_bus_aux(),
        &proof.virtual_spartan,
        &mut zk,
        &mut transcript,
    )?;
    if let Some(ref ba_lin) = vs_zk.bus_aux {
        push_zk_word_claim(
            &mut mosaic_claims,
            ids.bus_aux,
            &vs_zk.r_bit,
            &vs_zk.r_cyc,
            ba_lin.clone(),
        );
    }
    for s in 0..8 {
        push_zk_word_claim(
            &mut mosaic_claims,
            s,
            &vs_zk.r_bit,
            &vs_zk.r_cyc,
            vs_zk.direct_seg_lins[s].clone(),
        );
    }
    let (r_p16, _) = pack16_point_and_scale();
    let mut pt_next_mpc = r_p16.to_vec();
    pt_next_mpc.push(GuestGf128::ZERO);
    pt_next_mpc.push(GuestGf128::ZERO);
    push_zk_word_claim(
        &mut mosaic_claims,
        7,
        &pt_next_mpc,
        &vs_zk.r_pc,
        vs_zk.ctrl_next_mpc_claim.clone(),
    );
    let mut pt_jalr_tgt = r_p16.to_vec();
    pt_jalr_tgt.push(GuestGf128::ONE);
    pt_jalr_tgt.push(GuestGf128::ZERO);
    push_zk_word_claim(
        &mut mosaic_claims,
        7,
        &pt_jalr_tgt,
        &vs_zk.r_pc,
        vs_zk.ctrl_jalr_tgt_claim.clone(),
    );

    // Step 3: Register BinaryTwist + Index Bits (ZK)
    let reg_cfg = TwistConfig {
        addr_bits: REG_ADDR_BITS,
        d: 2,
        c_bits: 3,
        num_addr_ports: 3,
        has_write_val_claim: true,
    };
    let reg_twist_zk = verify_binary_twist_with_m0_eval_zk(
        reg_cfg,
        Some(initial_regs_sparse),
        &vs_zk.r_bit,
        &vs_zk.r_cyc,
        &[vs_zk.reg_rs1.clone(), vs_zk.reg_rs2.clone(), vs_zk.reg_rd.clone()],
        &proof.reg_twist,
        &mut zk,
        &mut transcript,
    )?;
    push_zk_onehot_claims(&mut mosaic_claims, 10, &reg_twist_zk.onehot_claims);
    for cl in &reg_twist_zk.inc_claims {
        push_zk_word_claim(&mut mosaic_claims, 8, &cl.r_bit, &cl.r_j, cl.value_lin.clone());
    }

    let r_reg_idx_bit = transcript.challenge_vec(3);
    let r_reg_idx_cyc = transcript.challenge_vec(n);
    let reg_idx_lins_vec = zk.unblind_wires(&proof.reg_idx_evals, b"reg-idx-evals", &mut transcript)?;
    let reg_idx_lins: [GuestZkLinear; 3] = [
        reg_idx_lins_vec[0].clone(),
        reg_idx_lins_vec[1].clone(),
        reg_idx_lins_vec[2].clone(),
    ];
    let reg_idx_eta = transcript.challenge_gf128();
    let mut reg_idx_comb_lin = reg_idx_lins[0].clone();
    reg_idx_comb_lin.add_scaled_in_place(&reg_idx_lins[1], reg_idx_eta);
    reg_idx_comb_lin.add_scaled_in_place(&reg_idx_lins[2], reg_idx_eta.square());
    reg_idx_comb_lin.simplify();
    let reg_idx_zk_oh = verify_addr_bits_consistency_zk(
        3,
        2,
        3,
        REG_ADDR_BITS,
        &r_reg_idx_bit,
        &r_reg_idx_cyc,
        &[GuestGf128::ONE, reg_idx_eta, reg_idx_eta.square()],
        &reg_idx_comb_lin,
        &proof.reg_idx_bits_proof,
        &mut zk,
        &mut transcript,
    )?;
    push_zk_onehot_claims(&mut mosaic_claims, 10, &reg_idx_zk_oh);

    // Step 4: RAM BinaryTwist + Address Bits (ZK)
    let ram_cfg = TwistConfig {
        addr_bits: ram_addr_bits,
        d: ram_d,
        c_bits: 4,
        num_addr_ports: 1,
        has_write_val_claim: false,
    };
    let ram_twist_zk = verify_binary_twist_with_m0_eval_zk(
        ram_cfg,
        initial_ram,
        &vs_zk.r_bit,
        &vs_zk.r_cyc,
        core::slice::from_ref(&vs_zk.ram_old),
        &proof.ram_twist,
        &mut zk,
        &mut transcript,
    )?;
    push_zk_onehot_claims(&mut mosaic_claims, 16, &ram_twist_zk.onehot_claims);
    for cl in &ram_twist_zk.inc_claims {
        push_zk_word_claim(&mut mosaic_claims, 9, &cl.r_bit, &cl.r_j, cl.value_lin.clone());
    }
    let ram_ab_zk = verify_addr_bits_consistency_zk(
        1,
        ram_d,
        4,
        ram_addr_bits,
        &vs_zk.r_bit[0..5],
        &vs_zk.r_cyc,
        &[GuestGf128::ONE],
        &vs_zk.ram_addr,
        &proof.ram_addr_bits_proof,
        &mut zk,
        &mut transcript,
    )?;
    push_zk_onehot_claims(&mut mosaic_claims, 16, &ram_ab_zk);

    // Step 5: Shift & Store BinaryRouters (ZK)
    let shift_zk = verify_shift_router_zk(
        &vs_zk.r_bit,
        &vs_zk.r_cyc,
        &vs_zk.shift_out,
        &proof.shift_router,
        &mut zk,
        &mut transcript,
    )?;
    push_zk_word_claim(
        &mut mosaic_claims,
        0,
        &shift_zk.r_u,
        &shift_zk.r_shift_cyc,
        shift_zk.alu_a_lin.clone(),
    );

    let store_zk = verify_store_router_zk(n, &proof.store_router, &mut zk, &mut transcript)?;
    push_zk_word_claim(
        &mut mosaic_claims,
        9,
        &store_zk.r_st_bit,
        &store_zk.r_st_cyc,
        store_zk.inc_ram_lin.clone(),
    );
    push_zk_word_claim(
        &mut mosaic_claims,
        4,
        &store_zk.r_u,
        &store_zk.r_st_cyc_out,
        store_zk.mem_old_lin.clone(),
    );
    push_zk_word_claim(
        &mut mosaic_claims,
        5,
        &store_zk.r_u,
        &store_zk.r_st_cyc_out,
        store_zk.rs2_lin.clone(),
    );
    for k in 0..3 {
        let bits6: Vec<GuestGf128> = (0..6)
            .map(|b| GuestGf128::from_bool((((56 + k) >> b) & 1) != 0))
            .collect();
        push_zk_word_claim(
            &mut mosaic_claims,
            6,
            &bits6,
            &store_zk.r_st_cyc_out,
            store_zk.low_addr_bit_lins[k].clone(),
        );
    }

    // Step 5b: Optional MulDiv (ZK)
    let mut md_shout_r: Option<Vec<GuestGf128>> = None;
    let mut md_shout_lins: Option<(GuestZkLinear, GuestZkLinear)> = None;
    if let Some(ref md) = proof.muldiv {
        let r_bus_bit = transcript.challenge_vec(6);
        let beta_v = transcript.challenge_vec(5);
        let beta_bus: [GuestGf128; 5] = [beta_v[0], beta_v[1], beta_v[2], beta_v[3], beta_v[4]];
        let gamma_bus = transcript.challenge_gf128();

        let (r_gp_leaf, v_gp_leaf_lin, cpu_root_lin) =
            verify_grand_product_zk(n, &md.cpu_gp_proof, &mut zk, &mut transcript)?;
        let (r_cpu_leaf_prime, cpu_en_lin, cpu_h_lin) = verify_bus_leaf_zk(
            &r_gp_leaf,
            &v_gp_leaf_lin,
            &md.cpu_leaf_proof,
            &mut zk,
            &mut transcript,
        )?;
        let cw_lins = zk.unblind_wires(&md.cpu_words, b"cpu-bus-words", &mut transcript)?;
        let op_lin = zk.unblind_wire(md.cpu_op_eval, b"cpu-bus-op", &mut transcript)?;

        let mut exp_h_lin = GuestZkLinear::public(gamma_bus + beta_bus[0].mul_u64(TAG_MULDIV));
        exp_h_lin.add_scaled_in_place(&op_lin, beta_bus[1]);
        exp_h_lin.add_scaled_in_place(&cw_lins[0], beta_bus[2]);
        exp_h_lin.add_scaled_in_place(&cw_lins[1], beta_bus[3]);
        exp_h_lin.add_scaled_in_place(&cw_lins[2], beta_bus[4]);
        exp_h_lin.simplify();
        zk.assert_eq(&cpu_h_lin, &exp_h_lin);

        push_zk_word_claim(
            &mut mosaic_claims,
            0,
            &r_bus_bit,
            &r_cpu_leaf_prime,
            cw_lins[0].clone(),
        );
        push_zk_word_claim(
            &mut mosaic_claims,
            1,
            &r_bus_bit,
            &r_cpu_leaf_prime,
            cw_lins[1].clone(),
        );
        push_zk_word_claim(
            &mut mosaic_claims,
            ids.bus_aux,
            &r_bus_bit,
            &r_cpu_leaf_prime,
            cw_lins[2].clone(),
        );

        let (md_root_lin, md_zk_claims) = verify_muldiv_zk(
            ids.muldiv.unwrap(),
            &r_bus_bit,
            &beta_bus,
            gamma_bus,
            &md.muldiv_proof,
            &mut zk,
            &mut transcript,
        )?;
        zk.assert_eq(&cpu_root_lin, &md_root_lin);
        mosaic_claims.extend(md_zk_claims);
        md_shout_r = Some(r_cpu_leaf_prime);
        md_shout_lins = Some((cpu_en_lin, op_lin));
    }

    // Step 5c: Optional Split Precompiles (ZK)
    let mut pre_shout_r: Option<(Vec<GuestGf128>, Vec<GuestGf128>)> = None;
    let mut pre_shout_lins: Option<(
        GuestZkLinear,
        GuestZkLinear,
        GuestZkLinear,
        GuestZkLinear,
        GuestZkLinear,
        GuestZkLinear,
    )> = None;
    if let Some(ref pre) = proof.precompiles {
        let r_in_bit = transcript.challenge_vec(6);
        let bv_in = transcript.challenge_vec(4);
        let beta_in = [bv_in[0], bv_in[1], bv_in[2], bv_in[3]];
        let gamma_in = transcript.challenge_gf128();
        let r_out_bit = transcript.challenge_vec(6);
        let bv_out = transcript.challenge_vec(4);
        let beta_out = [bv_out[0], bv_out[1], bv_out[2], bv_out[3]];
        let gamma_out = transcript.challenge_gf128();

        let (r_in_gp, v_in_gp_lin, cpu_in_root_lin) =
            verify_grand_product_zk(n, &pre.cpu_in_gp, &mut zk, &mut transcript)?;
        let (r_in_leaf, in_en_lin, in_h_lin) = verify_bus_leaf_zk(
            &r_in_gp,
            &v_in_gp_lin,
            &pre.cpu_in_leaf,
            &mut zk,
            &mut transcript,
        )?;
        let iw_lins = zk.unblind_wires(&pre.cpu_in_words, b"pc-in-words", &mut transcript)?;
        let in_tag_lin = zk.unblind_wire(pre.cpu_in_tag_eval, b"pc-in-tag", &mut transcript)?;
        let in_beat_lin = zk.unblind_wire(pre.cpu_in_beat_eval, b"pc-in-beat", &mut transcript)?;
        let mut exp_h_in = GuestZkLinear::public(gamma_in);
        exp_h_in.add_scaled_in_place(&in_tag_lin, beta_in[0]);
        exp_h_in.add_scaled_in_place(&in_beat_lin, beta_in[1]);
        exp_h_in.add_scaled_in_place(&iw_lins[0], beta_in[2]);
        exp_h_in.add_scaled_in_place(&iw_lins[1], beta_in[3]);
        exp_h_in.simplify();
        zk.assert_eq(&in_h_lin, &exp_h_in);
        push_zk_word_claim(&mut mosaic_claims, 5, &r_in_bit, &r_in_leaf, iw_lins[0].clone());
        push_zk_word_claim(&mut mosaic_claims, 4, &r_in_bit, &r_in_leaf, iw_lins[1].clone());

        let (r_out_gp, v_out_gp_lin, cpu_out_root_lin) =
            verify_grand_product_zk(n, &pre.cpu_out_gp, &mut zk, &mut transcript)?;
        let (r_out_leaf, out_en_lin, out_h_lin) = verify_bus_leaf_zk(
            &r_out_gp,
            &v_out_gp_lin,
            &pre.cpu_out_leaf,
            &mut zk,
            &mut transcript,
        )?;
        let ow_lins = zk.unblind_wires(&pre.cpu_out_words, b"pc-out-words", &mut transcript)?;
        let out_tag_lin = zk.unblind_wire(pre.cpu_out_tag_eval, b"pc-out-tag", &mut transcript)?;
        let out_beat_lin = zk.unblind_wire(pre.cpu_out_beat_eval, b"pc-out-beat", &mut transcript)?;
        let mut exp_h_out = GuestZkLinear::public(gamma_out);
        exp_h_out.add_scaled_in_place(&out_tag_lin, beta_out[0]);
        exp_h_out.add_scaled_in_place(&out_beat_lin, beta_out[1]);
        exp_h_out.add_scaled_in_place(&ow_lins[0], beta_out[2]);
        exp_h_out.add_scaled_in_place(&ow_lins[1], beta_out[3]);
        exp_h_out.simplify();
        zk.assert_eq(&out_h_lin, &exp_h_out);
        push_zk_word_claim(&mut mosaic_claims, 5, &r_out_bit, &r_out_leaf, ow_lins[0].clone());
        push_zk_word_claim(
            &mut mosaic_claims,
            ids.bus_aux,
            &r_out_bit,
            &r_out_leaf,
            ow_lins[1].clone(),
        );

        let mut in_roots = Vec::with_capacity(4);
        let mut out_roots = Vec::with_capacity(4);
        for (opt_cp, opt_cid, kind) in [
            (&pre.sha256_proof, ids.sha256, GuestCoprocKind::Sha256),
            (&pre.keccak_proof, ids.keccak, GuestCoprocKind::Keccak),
            (&pre.gf128_proof, ids.gf128, GuestCoprocKind::Gf128),
            (&pre.gf128_dot_proof, ids.gf128_dot, GuestCoprocKind::Gf128Dot),
        ] {
            if let (Some(cp), Some(cid)) = (opt_cp.as_ref(), opt_cid) {
                let (ir, or, cls) = verify_coproc_bus_zk(
                    kind,
                    cid,
                    &r_in_bit,
                    &beta_in,
                    gamma_in,
                    &r_out_bit,
                    &beta_out,
                    gamma_out,
                    cp,
                    &mut zk,
                    &mut transcript,
                )?;
                in_roots.push(ir);
                out_roots.push(or);
                mosaic_claims.extend(cls);
            }
        }
        if in_roots.is_empty() {
            return Err("missing active precompile proof");
        }
        let mut acc_in = in_roots[0].clone();
        for r in &in_roots[1..] {
            acc_in = zk.verify_product(&acc_in, r, &mut transcript)?;
        }
        zk.assert_eq(&cpu_in_root_lin, &acc_in);

        let mut acc_out = out_roots[0].clone();
        for r in &out_roots[1..] {
            acc_out = zk.verify_product(&acc_out, r, &mut transcript)?;
        }
        zk.assert_eq(&cpu_out_root_lin, &acc_out);

        pre_shout_r = Some((r_in_leaf, r_out_leaf));
        pre_shout_lins = Some((
            in_en_lin,
            in_tag_lin,
            in_beat_lin,
            out_en_lin,
            out_tag_lin,
            out_beat_lin,
        ));
    }

    // Step 6: Batched Bytecode BinaryShout + optional CommittedRom (ZK)
    let bc_zk_oh = verify_binary_shout_zk(
        rom,
        bc_addr_bits,
        4,
        n,
        &vs_zk,
        &r_reg_idx_bit,
        &r_reg_idx_cyc,
        &reg_idx_lins,
        &shift_zk,
        &store_zk,
        md_shout_r
            .as_ref()
            .zip(md_shout_lins.as_ref())
            .map(|(r, (a, b))| (r.as_slice(), a, b)),
        pre_shout_r.as_ref().zip(pre_shout_lins.as_ref()).map(
            |((ri, ro), (t0, t1, t2, t3, t4, t5))| (ri.as_slice(), t0, t1, t2, ro.as_slice(), t3, t4, t5),
        ),
        &proof.bytecode_shout,
        proof.rom_opening.as_ref(),
        &mut zk,
        &mut transcript,
    )?;
    push_zk_onehot_claims(&mut mosaic_claims, 16 + ram_d, &bc_zk_oh);

    Ok((layout, mosaic_claims, transcript, zk))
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
    };
    let (layout, claims, mut transcript, mut zk) =
        verify_magnetar_zk_before_open_with_rom_digest(
            GuestRomOracle::Inline(rom),
            &rom_d,
            &init_ram_digest,
            Some(initial_ram),
            &empty_regs,
            bounds,
            None,
            None,
            proof,
        )?;
    verify_mosaic_zk_with_ctx(
        &layout,
        &proof.commitment,
        &claims,
        &proof.mosaic_zk_proof,
        &mut zk,
        &mut transcript,
    )?;
    zk.finish(&proof.zk_aux_proof, &mut transcript)
}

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
    };
    let (layout, claims, mut transcript, mut zk) =
        verify_magnetar_zk_before_open_with_rom_digest(
            GuestRomOracle::Committed(rom_hdr),
            &rom_d,
            &init_ram_digest,
            Some(initial_ram),
            &empty_regs,
            bounds,
            None,
            None,
            proof,
        )?;
    verify_mosaic_zk_with_ctx(
        &layout,
        &proof.commitment,
        &claims,
        &proof.mosaic_zk_proof,
        &mut zk,
        &mut transcript,
    )?;
    zk.finish(&proof.zk_aux_proof, &mut transcript)
}
