//! `#![no_std]` Cross-Segment Offline Memory Checking (`TAG_MEM_CONT`) &
//! Continuation-to-Tree-Recursion verifier (`WrapContSeg` / `MergeCont` / `FinalizeCont`).
//!
//! Mirrors `magnetar_fast::{mem_cont, continuation}` statement-by-statement for both
//! transparent (Non-ZK) and 120-bit Zero-Knowledge (`feature = "zk"`) continuations.

#[cfg(feature = "nonzk")]
use alloc::vec;
use alloc::vec::Vec;

use crate::bus::{GuestBusLeafProof, GuestGrandProductProof, TAG_MEM_CONT};
#[cfg(feature = "nonzk")]
use crate::bus::{verify_bus_leaf, verify_grand_product};
use crate::field::{eq_eval, eq_eval_bool, eq_table, eval_u64_with_eq6, mle_eval};
#[cfg(feature = "cont_join")]
use crate::ligerito::GuestLigeritoCommitment;
use crate::merkle::Hash;
#[cfg(all(feature = "nonzk", feature = "cont_join"))]
use crate::mosaic::{GuestMosaicLayout, GuestMosaicProof};
#[cfg(feature = "nonzk")]
use crate::mosaic::{verify_mosaic, GuestBitClaim};
use crate::proof_types::{
    read_bus_leaf, read_grand_product, read_sumcheck, GuestSparseInitialRam, WireReader,
};
#[cfg(feature = "cont_lift")]
use crate::proof_types::{
    read_addr_virt, read_delta_link_from, read_rom_from, GuestAddrVirtProof, GuestDeltaLinkProof,
};
#[cfg(any(feature = "cont_lift", feature = "cont_join"))]
use crate::proof_types::read_committed_rom_header_from;
#[cfg(feature = "cont_join")]
use crate::proof_types::read_sparse_ram_from;
#[cfg(all(feature = "nonzk", feature = "cont_join"))]
use crate::proof_types::{read_committed_proof_from, read_mosaic_proof, GuestCommittedProof};
#[cfg(all(feature = "nonzk", feature = "cont_lift"))]
use crate::proof_types::{read_magnetar_proof_from, GuestMagnetarProof};
#[cfg(feature = "cont_lift")]
use crate::r1cs::REG_ADDR_BITS;
use crate::transcript::GuestSumcheckProof;
#[cfg(feature = "nonzk")]
use crate::transcript::verify_sumcheck;
#[cfg(feature = "cont_lift")]
use crate::vm_verify::{eval_reg_array_mle, GuestVirtualSpartanBoundaries};
#[cfg(all(feature = "nonzk", feature = "cont_lift"))]
use crate::vm_verify::hash_end_regs;
#[cfg(feature = "cont_join")]
use crate::vm_verify::{committed_rom_digest, eval_sparse_initial_ram_mle, sparse_initial_ram_digest};
use crate::vm_verify::{GuestRomOracle, MEM_CONT_MIN_LOG_ROWS, MEM_CONT_ROW_LOG_BITS};
#[cfg(all(feature = "nonzk", feature = "cont_join"))]
use crate::vm_verify::verify_committed_magnetar_guest_with_digests;
#[cfg(all(feature = "nonzk", feature = "cont_lift"))]
use crate::vm_verify::{
    push_onehot_claims, verify_addr_virtualization, verify_delta_link,
    verify_magnetar_guest_before_open_with_rom_digest,
};
#[cfg(all(feature = "zk", feature = "cont_join"))]
use crate::proof_types::{
    read_blinded_product_from, read_committed_zk_proof_from, read_mosaic_zk_shared_from,
    read_zk_small_vector_from, GuestCommittedZkProof,
};
#[cfg(all(feature = "zk", feature = "cont_lift"))]
use crate::proof_types::read_magnetar_zk_proof_from;
#[cfg(feature = "zk")]
use crate::zk::{
    spartan_inner_sumcheck_zk, verify_bus_leaf_zk, verify_grand_product_zk,
    verify_spartan_outer_zk, GuestZkVerifierCtx, SpartanOuterZkResult, ZkLin, ZkMosaicClaims,
};
#[cfg(all(feature = "zk", feature = "cont_join"))]
use crate::zk::{
    mosaic_layout_from_log_bits_zk, verify_committed_magnetar_zk_guest_with_digests,
    verify_mosaic_zk_with_ctx, GuestBlindedProductProof, GuestMosaicZkSharedProof,
    GuestZkSmallVectorProof,
};
#[cfg(all(feature = "zk", feature = "cont_lift"))]
use crate::zk::{
    verify_addr_virtualization_zk, verify_delta_link_zk, verify_magnetar_zk_with_hook,
    GuestMagnetarZkProof,
};
use crate::{GuestGf128, GuestSha256, GuestTranscript};

const COL_ADDR_BASE: usize = 0;
const COL_TS_BASE: usize = 192;
const COL_TS_GAP_BASE: usize = 256;
const COL_CARRIES_TS_BASE: usize = 272;
const COL_ADDR_DIFF_BASE: usize = 288;
const COL_EN: usize = 316;
const COL_NOT_ROW0: usize = 317;
const COL_SORT_EN: usize = 318;
const COL_ADDR_PREV_BASE: usize = 320;
const COL_CARRIES_ADDR_BASE: usize = 352;
const COL_EN_PREV: usize = 380;
const REG_PUB_IO_0: usize = 36;

/// On bare-metal RV64I (`bump` allocator), skipping recursive `Drop` glue for
/// large decoded proof structs avoids kilobytes of dead `.text` cleanup paths
/// on `?` early-return branches while still dropping normally on host targets.
struct GuestNoDrop<T>(core::mem::ManuallyDrop<T>);

impl<T> GuestNoDrop<T> {
    #[inline(always)]
    fn new(val: T) -> Self {
        Self(core::mem::ManuallyDrop::new(val))
    }
}

impl<T> core::ops::Deref for GuestNoDrop<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> core::ops::DerefMut for GuestNoDrop<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

#[cfg(not(target_arch = "riscv64"))]
impl<T> Drop for GuestNoDrop<T> {
    fn drop(&mut self) {
        unsafe { core::mem::ManuallyDrop::drop(&mut self.0) };
    }
}

// ============================================================================
// Wire Types & Continuation Statement
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestSegmentBoundary {
    pub seg_idx: u64,
    pub log_cycles: usize,
    pub active_cycles: usize,
    pub start_mpc: u32,
    pub final_mpc: u32,
    pub next_mpc: u32,
    pub next_arch_first_u32: u32,
    pub start_regs: [u64; 64],
    pub end_regs: [u64; 64],
}

impl GuestSegmentBoundary {
    #[inline(never)]
    pub fn digest(&self) -> Hash {
        let mut h = GuestSha256::new();
        h.update(b"magnetar-seg-boundary-v2");
        h.update(&self.seg_idx.to_le_bytes());
        h.update(&(self.log_cycles as u64).to_le_bytes());
        h.update(&(self.active_cycles as u64).to_le_bytes());
        h.update(&self.start_mpc.to_le_bytes());
        h.update(&self.final_mpc.to_le_bytes());
        h.update(&self.next_mpc.to_le_bytes());
        h.update(&self.next_arch_first_u32.to_le_bytes());
        for &r in &self.start_regs {
            h.update(&r.to_le_bytes());
        }
        for &r in &self.end_regs {
            h.update(&r.to_le_bytes());
        }
        h.finalize()
    }

    #[inline(never)]
    pub fn salted_digest(&self, salt: &Hash) -> Hash {
        let inner = self.digest();
        let mut h = GuestSha256::new();
        h.update(b"magnetar-salted-seg-boundary-v1");
        h.update(salt);
        h.update(&inner);
        h.finalize()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestMemContChallenges {
    pub gamma: GuestGf128,
    pub beta: [GuestGf128; 4],
    pub r_bit6: [GuestGf128; 6],
}

impl GuestMemContChallenges {
    pub fn sample(transcript: &mut GuestTranscript) -> Self {
        let gamma = transcript.challenge_gf128();
        let mut beta = [GuestGf128::ZERO; 4];
        transcript.challenge_fill(&mut beta);
        let mut r_bit6 = [GuestGf128::ZERO; 6];
        transcript.challenge_fill(&mut r_bit6);
        Self {
            gamma,
            beta,
            r_bit6,
        }
    }

    #[inline(never)]
    pub fn digest(&self) -> Hash {
        let mut h = GuestSha256::new();
        h.update(b"magnetar-mem-cont-ch-v1");
        h.update(&self.gamma.to_le_bytes());
        for b in &self.beta {
            h.update(&b.to_le_bytes());
        }
        for r in &self.r_bit6 {
            h.update(&r.to_le_bytes());
        }
        h.finalize()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContinuationStatement {
    pub leaf_verifier_rom_digest: Hash,
    pub leaf_verifier_init_ram_digest: Hash,
    pub verifier_rom_digest: Hash,
    pub verifier_init_ram_digest: Hash,
    pub app_rom_digest: Hash,
    pub app_init_ram_digest: Hash,
    pub window_log_cycles: u64,
    pub total_segments: u64,
    pub start_seg_idx: u64,
    pub end_seg_idx: u64,
    pub start_mpc: u32,
    pub final_mpc: u32,
    pub next_mpc: u32,
    pub is_finalized: u8,
    pub start_regs_digest: Hash,
    pub end_regs_digest: Hash,
    pub cm_root: Hash,
    pub global_ch_digest: Hash,
    pub read_prod: [u64; 2],
    pub write_prod: [u64; 2],
    pub pub_io_digest: Hash,
}

impl ContinuationStatement {
    pub const ZERO: Self = Self {
        leaf_verifier_rom_digest: [0u8; 32],
        leaf_verifier_init_ram_digest: [0u8; 32],
        verifier_rom_digest: [0u8; 32],
        verifier_init_ram_digest: [0u8; 32],
        app_rom_digest: [0u8; 32],
        app_init_ram_digest: [0u8; 32],
        window_log_cycles: 0,
        total_segments: 0,
        start_seg_idx: 0,
        end_seg_idx: 0,
        start_mpc: 0,
        final_mpc: 0,
        next_mpc: 0,
        is_finalized: 0,
        start_regs_digest: [0u8; 32],
        end_regs_digest: [0u8; 32],
        cm_root: [0u8; 32],
        global_ch_digest: [0u8; 32],
        read_prod: [0, 0],
        write_prod: [0, 0],
        pub_io_digest: [0u8; 32],
    };

    #[inline(never)]
    pub fn digest(&self) -> Hash {
        let mut h = GuestSha256::new();
        h.update(b"magnetar-cont-stmt-v2");
        h.update(&self.leaf_verifier_rom_digest);
        h.update(&self.leaf_verifier_init_ram_digest);
        h.update(&self.verifier_rom_digest);
        h.update(&self.verifier_init_ram_digest);
        h.update(&self.app_rom_digest);
        h.update(&self.app_init_ram_digest);
        h.update(&self.window_log_cycles.to_le_bytes());
        h.update(&self.total_segments.to_le_bytes());
        h.update(&self.start_seg_idx.to_le_bytes());
        h.update(&self.end_seg_idx.to_le_bytes());
        h.update(&self.start_mpc.to_le_bytes());
        h.update(&self.final_mpc.to_le_bytes());
        h.update(&self.next_mpc.to_le_bytes());
        h.update(&[self.is_finalized]);
        h.update(&self.start_regs_digest);
        h.update(&self.end_regs_digest);
        h.update(&self.cm_root);
        h.update(&self.global_ch_digest);
        h.update(&self.read_prod[0].to_le_bytes());
        h.update(&self.read_prod[1].to_le_bytes());
        h.update(&self.write_prod[0].to_le_bytes());
        h.update(&self.write_prod[1].to_le_bytes());
        h.update(&self.pub_io_digest);
        h.finalize()
    }
}

#[inline(never)]
pub fn leaf_continuation_cm(seg_idx: u64, boundary_digest: &Hash, seg_root: &Hash) -> Hash {
    let mut h = GuestSha256::new();
    h.update(b"magnetar-cont-leaf-cm-v1");
    h.update(&seg_idx.to_le_bytes());
    h.update(boundary_digest);
    h.update(seg_root);
    h.finalize()
}

#[inline(never)]
pub fn node_continuation_cm(left: &Hash, right: &Hash) -> Hash {
    let mut h = GuestSha256::new();
    h.update(b"magnetar-cont-node-cm-v1");
    h.update(left);
    h.update(right);
    h.finalize()
}

#[inline(never)]
pub fn derive_mem_cont_challenges_tree(
    rom_digest_bytes: &Hash,
    public_ram_digest: &Hash,
    total_segments: u64,
    cm_root: &Hash,
    scrub_root: &Hash,
) -> GuestMemContChallenges {
    let mut t = GuestTranscript::new(b"magnetar-mem-cont-tree-v1");
    t.absorb_bytes(b"rom-digest", rom_digest_bytes);
    t.absorb_bytes(b"init-ram-digest", public_ram_digest);
    t.absorb_u64(b"num-segs", total_segments);
    t.absorb_bytes(b"cm-root", cm_root);
    t.absorb_bytes(b"scrub-root", scrub_root);
    GuestMemContChallenges::sample(&mut t)
}

#[derive(Clone, Debug)]
pub struct GuestCoprocR1csProof {
    pub log_rows: usize,
    pub s1_row_proof: Option<GuestSumcheckProof>,
    pub s2_row_proof: Option<GuestSumcheckProof>,
    pub cyc_proof: GuestSumcheckProof,
    pub cyc_evals: [GuestGf128; 5],
    pub inner_col_proof: GuestSumcheckProof,
    pub row_w_eval: GuestGf128,
}

#[derive(Clone, Debug)]
pub struct GuestMemTableProof {
    pub log_rows: usize,
    pub r1cs: GuestCoprocR1csProof,
    pub not_row0_eval: GuestGf128,
    pub shift_v_f: GuestGf128,
    pub shift_sumcheck: GuestSumcheckProof,
    pub shift_f_addr: GuestGf128,
    pub shift_f_en: GuestGf128,
    pub shift_g_addr: GuestGf128,
    pub shift_g_en: GuestGf128,
    pub oh_sc: GuestSumcheckProof,
    pub oh_evals: Vec<GuestGf128>,
    pub addr_bit_evals: Vec<GuestGf128>,
}

#[derive(Clone, Debug)]
pub struct GuestTableMProof {
    pub sc: GuestSumcheckProof,
    pub en_eval: GuestGf128,
    pub word_evals: Vec<GuestGf128>,
    pub oh_evals: Vec<GuestGf128>,
}

#[derive(Clone, Debug)]
pub struct GuestMemGpHalfProof {
    pub root_prod: GuestGf128,
    pub gp: GuestGrandProductProof,
    pub leaf: GuestBusLeafProof,
    pub words: Vec<GuestGf128>,
}

#[cfg(feature = "cont_lift")]
#[derive(Clone, Debug)]
pub struct GuestMemContSegmentProof {
    pub table: GuestMemTableProof,
    pub comp_sumcheck: GuestSumcheckProof,
    pub comp_v_ra: GuestGf128,
    pub comp_v_valid: GuestGf128,
    pub comp_ra_virt: GuestAddrVirtProof,
    pub comp_valid_sc: GuestSumcheckProof,
    pub comp_valid_en: GuestGf128,
    pub comp_valid_oh: Vec<GuestGf128>,
    pub m_init_eval: GuestGf128,
    pub m_init_proof: GuestTableMProof,
    pub delta_link: GuestDeltaLinkProof,
    pub delta_table_proof: GuestTableMProof,
    pub read_bus: GuestMemGpHalfProof,
    pub write_bus: GuestMemGpHalfProof,
}

#[cfg(all(feature = "nonzk", feature = "cont_lift"))]
#[derive(Clone, Debug)]
pub struct GuestSegmentProof {
    pub boundary: GuestSegmentBoundary,
    pub proof: GuestMagnetarProof,
    pub reg_end_link: GuestDeltaLinkProof,
    pub mem_cont: GuestMemContSegmentProof,
}

#[cfg(all(feature = "nonzk", feature = "cont_join"))]
#[derive(Clone, Debug)]
pub struct GuestMemScrubProof {
    pub commitment: GuestLigeritoCommitment,
    pub table: GuestMemTableProof,
    pub init_ram_eval: GuestGf128,
    pub init_ram_proof: GuestTableMProof,
    pub init_write_bus: GuestMemGpHalfProof,
    pub final_read_bus: GuestMemGpHalfProof,
    pub mosaic_proof: GuestMosaicProof,
}

#[cfg(all(feature = "zk", feature = "cont_lift"))]
#[derive(Clone, Debug)]
pub struct GuestSegmentZkProof {
    pub boundary: GuestSegmentBoundary,
    pub boundary_salt: Hash,
    pub boundary_commitment: Hash,
    pub start_link_salt: Hash,
    pub end_link_salt: Hash,
    pub proof: GuestMagnetarZkProof,
    pub reg_end_link: GuestDeltaLinkProof,
    pub mem_cont: GuestMemContSegmentProof,
}

#[cfg(all(feature = "zk", feature = "cont_join"))]
#[derive(Clone, Debug)]
pub struct GuestMemScrubZkProof {
    pub commitment: GuestLigeritoCommitment,
    pub cm_zk_aux: Hash,
    pub zk_aux_log_m: usize,
    pub zk_num_rand_slots: usize,
    pub zk_num_prods: usize,
    pub zk_sc_inits: Vec<GuestGf128>,
    pub zk_products: Vec<GuestBlindedProductProof>,
    pub table: GuestMemTableProof,
    pub init_ram_eval: GuestGf128,
    pub init_ram_proof: GuestTableMProof,
    pub init_write_bus: GuestMemGpHalfProof,
    pub final_read_bus: GuestMemGpHalfProof,
    pub mosaic_zk_proof: GuestMosaicZkSharedProof,
    pub zk_aux_proof: GuestZkSmallVectorProof,
}

// ============================================================================
// Wire Decoders
// ============================================================================

#[cfg(feature = "cont_lift")]
#[inline(never)]
fn read_segment_boundary(r: &mut WireReader<'_>) -> GuestSegmentBoundary {
    let seg_idx = r.read_u64();
    let log_cycles = r.read_usize();
    let active_cycles = r.read_u64() as usize;
    let start_mpc = r.read_u32();
    let final_mpc = r.read_u32();
    let next_mpc = r.read_u32();
    let next_arch_first_u32 = r.read_u32();
    let mut start_regs = [0u64; 64];
    for slot in &mut start_regs {
        *slot = r.read_u64();
    }
    let mut end_regs = [0u64; 64];
    for slot in &mut end_regs {
        *slot = r.read_u64();
    }
    GuestSegmentBoundary {
        seg_idx,
        log_cycles,
        active_cycles,
        start_mpc,
        final_mpc,
        next_mpc,
        next_arch_first_u32,
        start_regs,
        end_regs,
    }
}

#[cfg(feature = "cont_lift")]
#[inline(never)]
fn read_mem_cont_challenges(r: &mut WireReader<'_>) -> GuestMemContChallenges {
    let gamma = r.read_gf128();
    let beta = r.read_gf128_array::<4>();
    let r_bit6 = r.read_gf128_array::<6>();
    GuestMemContChallenges {
        gamma,
        beta,
        r_bit6,
    }
}

#[inline(never)]
pub(crate) fn read_continuation_stmt(r: &mut WireReader<'_>) -> ContinuationStatement {
    ContinuationStatement {
        leaf_verifier_rom_digest: r.read_hash(),
        leaf_verifier_init_ram_digest: r.read_hash(),
        verifier_rom_digest: r.read_hash(),
        verifier_init_ram_digest: r.read_hash(),
        app_rom_digest: r.read_hash(),
        app_init_ram_digest: r.read_hash(),
        window_log_cycles: r.read_u64(),
        total_segments: r.read_u64(),
        start_seg_idx: r.read_u64(),
        end_seg_idx: r.read_u64(),
        start_mpc: r.read_u32(),
        final_mpc: r.read_u32(),
        next_mpc: r.read_u32(),
        is_finalized: r.read_u8(),
        start_regs_digest: r.read_hash(),
        end_regs_digest: r.read_hash(),
        cm_root: r.read_hash(),
        global_ch_digest: r.read_hash(),
        read_prod: [r.read_u64(), r.read_u64()],
        write_prod: [r.read_u64(), r.read_u64()],
        pub_io_digest: r.read_hash(),
    }
}

pub fn decode_continuation_statement(bytes: &[u8]) -> Result<ContinuationStatement, &'static str> {
    let mut r = WireReader::new(bytes);
    let s = read_continuation_stmt(&mut r);
    r.finish()?;
    Ok(s)
}

#[inline(never)]
fn read_coproc_r1cs(r: &mut WireReader<'_>) -> GuestCoprocR1csProof {
    let log_rows = r.read_usize();
    let s1_row_proof = r.read_opt_sumcheck();
    let s2_row_proof = r.read_opt_sumcheck();
    let cyc_proof = read_sumcheck(r);
    let cyc_evals = r.read_gf128_array::<5>();
    let inner_col_proof = read_sumcheck(r);
    let row_w_eval = r.read_gf128();
    GuestCoprocR1csProof {
        log_rows,
        s1_row_proof,
        s2_row_proof,
        cyc_proof,
        cyc_evals,
        inner_col_proof,
        row_w_eval,
    }
}

#[inline(never)]
fn read_mem_table(r: &mut WireReader<'_>) -> GuestMemTableProof {
    let log_rows = r.read_usize();
    let r1cs = read_coproc_r1cs(r);
    let not_row0_eval = r.read_gf128();
    let shift_v_f = r.read_gf128();
    let shift_sumcheck = read_sumcheck(r);
    let shift_f_addr = r.read_gf128();
    let shift_f_en = r.read_gf128();
    let shift_g_addr = r.read_gf128();
    let shift_g_en = r.read_gf128();
    let oh_sc = read_sumcheck(r);
    let oh_evals = r.read_gf128_vec();
    let addr_bit_evals = r.read_gf128_vec();
    GuestMemTableProof {
        log_rows,
        r1cs,
        not_row0_eval,
        shift_v_f,
        shift_sumcheck,
        shift_f_addr,
        shift_f_en,
        shift_g_addr,
        shift_g_en,
        oh_sc,
        oh_evals,
        addr_bit_evals,
    }
}

#[inline(never)]
fn read_table_m(r: &mut WireReader<'_>) -> GuestTableMProof {
    let sc = read_sumcheck(r);
    let en_eval = r.read_gf128();
    let word_evals = r.read_gf128_vec();
    let oh_evals = r.read_gf128_vec();
    GuestTableMProof {
        sc,
        en_eval,
        word_evals,
        oh_evals,
    }
}

#[inline(never)]
fn read_mem_gp_half(r: &mut WireReader<'_>) -> GuestMemGpHalfProof {
    let root_prod = r.read_gf128();
    let gp = read_grand_product(r);
    let leaf = read_bus_leaf(r);
    let words = r.read_gf128_vec();
    GuestMemGpHalfProof {
        root_prod,
        gp,
        leaf,
        words,
    }
}

#[cfg(feature = "cont_lift")]
#[inline(never)]
fn read_mem_cont_segment(r: &mut WireReader<'_>) -> GuestMemContSegmentProof {
    let table = read_mem_table(r);
    let comp_sumcheck = read_sumcheck(r);
    let comp_v_ra = r.read_gf128();
    let comp_v_valid = r.read_gf128();
    let comp_ra_virt = read_addr_virt(r);
    let comp_valid_sc = read_sumcheck(r);
    let comp_valid_en = r.read_gf128();
    let comp_valid_oh = r.read_gf128_vec();
    let m_init_eval = r.read_gf128();
    let m_init_proof = read_table_m(r);
    let delta_link = read_delta_link_from(r);
    let delta_table_proof = read_table_m(r);
    let read_bus = read_mem_gp_half(r);
    let write_bus = read_mem_gp_half(r);
    GuestMemContSegmentProof {
        table,
        comp_sumcheck,
        comp_v_ra,
        comp_v_valid,
        comp_ra_virt,
        comp_valid_sc,
        comp_valid_en,
        comp_valid_oh,
        m_init_eval,
        m_init_proof,
        delta_link,
        delta_table_proof,
        read_bus,
        write_bus,
    }
}

#[cfg(all(feature = "nonzk", feature = "cont_lift"))]
#[inline(never)]
fn read_segment_proof(r: &mut WireReader<'_>) -> GuestSegmentProof {
    let boundary = read_segment_boundary(r);
    let proof = read_magnetar_proof_from(r);
    let reg_end_link = read_delta_link_from(r);
    let mem_cont = read_mem_cont_segment(r);
    GuestSegmentProof {
        boundary,
        proof,
        reg_end_link,
        mem_cont,
    }
}

#[cfg(all(feature = "nonzk", feature = "cont_join"))]
#[inline(never)]
fn read_mem_scrub_proof(r: &mut WireReader<'_>) -> GuestMemScrubProof {
    let commitment = GuestLigeritoCommitment {
        root: r.read_hash(),
        log_size: r.read_usize(),
    };
    let table = read_mem_table(r);
    let init_ram_eval = r.read_gf128();
    let init_ram_proof = read_table_m(r);
    let init_write_bus = read_mem_gp_half(r);
    let final_read_bus = read_mem_gp_half(r);
    let mosaic_proof = read_mosaic_proof(r);
    GuestMemScrubProof {
        commitment,
        table,
        init_ram_eval,
        init_ram_proof,
        init_write_bus,
        final_read_bus,
        mosaic_proof,
    }
}

#[cfg(all(feature = "zk", feature = "cont_lift"))]
#[inline(never)]
fn read_segment_zk_proof(r: &mut WireReader<'_>) -> GuestSegmentZkProof {
    let boundary = read_segment_boundary(r);
    let boundary_salt = r.read_hash();
    let boundary_commitment = r.read_hash();
    let start_link_salt = r.read_hash();
    let end_link_salt = r.read_hash();
    let proof = read_magnetar_zk_proof_from(r);
    let reg_end_link = read_delta_link_from(r);
    let mem_cont = read_mem_cont_segment(r);
    GuestSegmentZkProof {
        boundary,
        boundary_salt,
        boundary_commitment,
        start_link_salt,
        end_link_salt,
        proof,
        reg_end_link,
        mem_cont,
    }
}

#[cfg(all(feature = "zk", feature = "cont_join"))]
#[inline(never)]
fn read_mem_scrub_zk_proof(r: &mut WireReader<'_>) -> GuestMemScrubZkProof {
    let commitment = GuestLigeritoCommitment {
        root: r.read_hash(),
        log_size: r.read_usize(),
    };
    let cm_zk_aux = r.read_hash();
    let zk_aux_log_m = r.read_usize();
    let zk_num_rand_slots = r.read_usize();
    let zk_num_prods = r.read_usize();
    let zk_sc_inits = r.read_gf128_vec();
    let n_prod = r.read_count_shift(1 << 20, 6);
    let mut zk_products = Vec::with_capacity(n_prod);
    for _ in 0..n_prod {
        if r.err.is_some() {
            break;
        }
        zk_products.push(read_blinded_product_from(r));
    }
    let table = read_mem_table(r);
    let init_ram_eval = r.read_gf128();
    let init_ram_proof = read_table_m(r);
    let init_write_bus = read_mem_gp_half(r);
    let final_read_bus = read_mem_gp_half(r);
    let mosaic_zk_proof = read_mosaic_zk_shared_from(r);
    let zk_aux_proof = read_zk_small_vector_from(r);
    GuestMemScrubZkProof {
        commitment,
        cm_zk_aux,
        zk_aux_log_m,
        zk_num_rand_slots,
        zk_num_prods,
        zk_sc_inits,
        zk_products,
        table,
        init_ram_eval,
        init_ram_proof,
        init_write_bus,
        final_read_bus,
        mosaic_zk_proof,
        zk_aux_proof,
    }
}

// ============================================================================
// Shared Math & Streaming MemTable R1CS Evaluator
// ============================================================================

#[inline(never)]
fn eq_next_eval(tau: &[GuestGf128], r: &[GuestGf128]) -> GuestGf128 {
    let l = tau.len();
    let mut prefix = [GuestGf128::ONE; 28];
    let mut cur = GuestGf128::ONE;
    for b in 0..l {
        prefix[b] = cur;
        cur *= tau[b] * (GuestGf128::ONE + r[b]);
    }
    let mut acc = GuestGf128::ZERO;
    let mut suf = GuestGf128::ONE;
    for k in (0..l).rev() {
        acc += prefix[k] * ((GuestGf128::ONE + tau[k]) * r[k]) * suf;
        suf *= GuestGf128::ONE + tau[k] + r[k];
    }
    acc
}

#[inline(never)]
fn prefix9(lo: &[GuestGf128], hi_idx: usize) -> [GuestGf128; MEM_CONT_ROW_LOG_BITS] {
    let mut out = [GuestGf128::ZERO; MEM_CONT_ROW_LOG_BITS];
    let n = lo.len();
    out[..n].copy_from_slice(lo);
    for b in 0..(MEM_CONT_ROW_LOG_BITS - n) {
        out[n + b] = GuestGf128::from_bool(((hi_idx >> b) & 1) != 0);
    }
    out
}

#[inline(always)]
fn bit_col_prefix(col_bit: usize) -> [GuestGf128; MEM_CONT_ROW_LOG_BITS] {
    prefix9(&[], col_bit)
}

#[inline(always)]
fn half32_prefix(half_idx: usize, r_bit5: &[GuestGf128]) -> [GuestGf128; MEM_CONT_ROW_LOG_BITS] {
    prefix9(&r_bit5[..5], half_idx)
}

#[inline(always)]
fn word512_prefix(word_idx: usize, r_bit6: &[GuestGf128]) -> [GuestGf128; MEM_CONT_ROW_LOG_BITS] {
    prefix9(&r_bit6[..6], word_idx)
}

#[cfg(feature = "nonzk")]
#[inline(never)]
fn push_plain_pair(
    claims: &mut Vec<GuestBitClaim>,
    comp_id: usize,
    a: &[GuestGf128],
    b: &[GuestGf128],
    value: GuestGf128,
) {
    let mut pt = Vec::with_capacity(a.len() + b.len());
    pt.extend_from_slice(a);
    pt.extend_from_slice(b);
    claims.push(GuestBitClaim {
        comp_id,
        point: pt,
        value,
    });
}

#[cfg(feature = "cont_lift")]
#[inline(never)]
fn regs_to_sparse(regs: &[u64; 64]) -> GuestSparseInitialRam {
    let mut entries = Vec::new();
    for (i, &v) in regs.iter().enumerate() {
        if v != 0 {
            entries.push((i as u32, v));
        }
    }
    GuestSparseInitialRam { entries }
}

/// Streaming evaluator for `build_mem_table_spec(ram_addr_bits, ts_bound)` reusing `R1csCombAccum`.
#[inline(never)]
fn eval_mem_table_matrices_comb(
    ram_addr_bits: usize,
    ts_bound: u16,
    r_row_1: &[GuestGf128],
    alpha: &[GuestGf128; 5],
) -> (Vec<GuestGf128>, GuestGf128) {
    const C1: u16 = 512;
    let mut acc = crate::r1cs::R1csCombAccum::new(512, 512, r_row_1, &[], *alpha, GuestGf128::ZERO);

    // 1. Row 0 invariants
    acc.push_s1(&[C1, COL_NOT_ROW0 as u16], &[C1, COL_EN as u16], &[]);
    for b in 0..ram_addr_bits {
        acc.push_s1(&[C1, COL_NOT_ROW0 as u16], &[(COL_ADDR_BASE + b) as u16], &[]);
    }

    // 2. High zero bits of `addr` and `ts_init`
    for b in ram_addr_bits..64 {
        acc.push_s1(&[C1], &[(COL_ADDR_BASE + b) as u16], &[]);
    }
    for b in 16..64 {
        acc.push_s1(&[C1], &[(COL_TS_BASE + b) as u16], &[]);
    }

    // 3. Monotone prefix & sorting gate
    acc.push_s1(&[COL_EN as u16], &[C1, COL_EN_PREV as u16], &[]);
    acc.push_s1(&[COL_EN as u16], &[COL_NOT_ROW0 as u16], &[COL_SORT_EN as u16]);
    for b in 0..ram_addr_bits {
        acc.push_s1(&[C1, COL_SORT_EN as u16], &[(COL_ADDR_DIFF_BASE + b) as u16], &[]);
    }

    // 4. Strict sorting ripple-carry adder `addr_prev + 1 + addr_diff == addr`
    for b in 0..ram_addr_bits {
        let a_col = (COL_ADDR_PREV_BASE + b) as u16;
        let d_col = (COL_ADDR_DIFF_BASE + b) as u16;
        let out_col = (COL_ADDR_BASE + b) as u16;
        let cin_col = if b == 0 {
            COL_SORT_EN as u16
        } else {
            (COL_CARRIES_ADDR_BASE + b - 1) as u16
        };
        let cout_col = (COL_CARRIES_ADDR_BASE + b) as u16;
        acc.push_s1(&[a_col, cin_col], &[d_col, cin_col], &[cout_col, cin_col]);
        acc.push_s1(&[COL_SORT_EN as u16], &[a_col, d_col, cin_col, out_col], &[]);
    }
    acc.push_s1(&[C1], &[(COL_CARRIES_ADDR_BASE + ram_addr_bits - 1) as u16], &[]);

    // 5. 16-bit timestamp bound ripple-carry adder `ts_init + ts_gap == ts_bound`
    for b in 0..16 {
        let t_col = (COL_TS_BASE + b) as u16;
        let g_col = (COL_TS_GAP_BASE + b) as u16;
        let cout_col = (COL_CARRIES_TS_BASE + b) as u16;
        let rhs: &[u16] = if ((ts_bound >> b) & 1) != 0 {
            &[COL_EN as u16]
        } else {
            &[]
        };
        if b == 0 {
            acc.push_s1(&[t_col], &[g_col], &[cout_col]);
            acc.push_s1(&[COL_EN as u16], &[t_col, g_col], rhs);
        } else {
            let cin_col = (COL_CARRIES_TS_BASE + b - 1) as u16;
            acc.push_s1(&[t_col, cin_col], &[g_col, cin_col], &[cout_col, cin_col]);
            acc.push_s1(&[COL_EN as u16], &[t_col, g_col, cin_col], rhs);
        }
    }
    acc.push_s1(&[C1], &[(COL_CARRIES_TS_BASE + 15) as u16], &[]);

    acc.finish()
}

#[cfg(all(feature = "zk", feature = "cont_lift"))]
#[inline(never)]
fn hash_zk_ring_salt(salt: &Hash) -> Hash {
    let mut h = GuestSha256::new();
    h.update(b"magnetar-zk-ring-v1");
    h.update(salt);
    h.finalize()
}

#[cfg(all(feature = "zk", feature = "cont_lift"))]
#[inline(never)]
fn hash_salted_boundary_state(mpc: u32, regs: &[u64; 64], salt: &Hash) -> Hash {
    let mut h = GuestSha256::new();
    h.update(b"magnetar-zk-state-v1");
    h.update(&mpc.to_le_bytes());
    for &w in regs {
        h.update(&w.to_le_bytes());
    }
    h.update(salt);
    h.finalize()
}

#[cfg(all(feature = "zk", feature = "cont_lift"))]
#[inline(never)]
fn zk_gp_prf_factor(domain: &[u8], salt: &Hash) -> GuestGf128 {
    let mut h = GuestSha256::new();
    h.update(b"magnetar-zk-gp-blind-v1");
    h.update(domain);
    h.update(salt);
    let d = h.finalize();
    let lo = u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]);
    let hi = u64::from_le_bytes([d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15]]);
    let x = GuestGf128([lo, hi]);
    if x.is_zero() {
        GuestGf128::ONE
    } else {
        x
    }
}

#[cfg(feature = "cont_lift")]
#[inline(never)]
fn validate_segment_boundary(
    app_rom: GuestRomOracle<'_>,
    b: &GuestSegmentBoundary,
    window_log_cycles: u64,
    total_segments: u64,
    proof_log_cycles: usize,
) -> Result<(GuestVirtualSpartanBoundaries, Hash), &'static str> {
    if total_segments == 0 || total_segments > u16::MAX as u64 || window_log_cycles < 4 || window_log_cycles > 28 {
        return Err("total_segments or window_log_cycles out of range");
    }
    if b.seg_idx >= total_segments
        || b.log_cycles < 4
        || (b.log_cycles as u64) > window_log_cycles
        || proof_log_cycles != b.log_cycles
    {
        return Err("segment index or log_cycles mismatch");
    }
    let seg_len = 1usize << b.log_cycles;
    if b.active_cycles == 0 || b.active_cycles > seg_len {
        return Err("invalid segment active_cycles");
    }
    if b.start_regs[0] != 0 || b.end_regs[0] != 0 {
        return Err("register x0 must remain zero");
    }
    let rom_len = match app_rom {
        GuestRomOracle::Inline(r) => r.entries.len(),
        #[cfg(not(feature = "inline_rom_only"))]
        GuestRomOracle::Committed(h) => 1usize << h.rom_addr_bits,
    };
    if (b.start_mpc as usize) >= rom_len
        || (b.final_mpc as usize) >= rom_len
        || (b.next_mpc as usize) >= rom_len
    {
        return Err("boundary micro-PC out of ROM range");
    }
    if let GuestRomOracle::Inline(r) = app_rom {
        if b.next_arch_first_u32 != r.rom_entry_padded(b.next_mpc as usize).arch_first_u32() {
            return Err("boundary next_arch_first_u32 mismatch");
        }
    }
    if b.seg_idx == 0 {
        if b.start_mpc != app_rom.entry_mpc() {
            return Err("segment 0 start_mpc != entry_mpc");
        }
        if b.start_regs.iter().any(|&v| v != 0) {
            return Err("segment 0 start_regs must be zero");
        }
    }
    let halt_mpc = app_rom.halt_mpc();
    let mut pub_io_digest = [0u8; 32];
    if b.seg_idx + 1 >= total_segments {
        if b.active_cycles != seg_len {
            return Err("final segment active_cycles != 2^log_cycles");
        }
        if b.final_mpc != halt_mpc || b.next_mpc != halt_mpc || b.next_arch_first_u32 != 0 {
            return Err("final segment did not halt at halt_mpc");
        }
        for i in 0..4 {
            pub_io_digest[i * 8..(i + 1) * 8]
                .copy_from_slice(&b.end_regs[REG_PUB_IO_0 + i].to_le_bytes());
        }
    }

    let bounds = GuestVirtualSpartanBoundaries {
        init_mpc: b.start_mpc,
        final_mpc: b.final_mpc,
        next_after_end: Some((b.next_mpc, b.next_arch_first_u32)),
        active_pad: if b.active_cycles < seg_len {
            Some((b.active_cycles, halt_mpc))
        } else {
            None
        },
    };
    Ok((bounds, pub_io_digest))
}

#[cfg(feature = "cont_join")]
#[inline(never)]
fn merge_cont_statements(
    v_rom_d: &Hash,
    v_ram_d: &Hash,
    left: &ContinuationStatement,
    right: &ContinuationStatement,
) -> Result<ContinuationStatement, &'static str> {
    if left.is_finalized != 0 || right.is_finalized != 0 {
        return Err("cannot merge already finalized continuation statement");
    }
    if left.leaf_verifier_rom_digest != right.leaf_verifier_rom_digest
        || left.leaf_verifier_init_ram_digest != right.leaf_verifier_init_ram_digest
        || &left.verifier_rom_digest != v_rom_d
        || &right.verifier_rom_digest != v_rom_d
        || &left.verifier_init_ram_digest != v_ram_d
        || &right.verifier_init_ram_digest != v_ram_d
    {
        return Err("merge_cont verifier identity mismatch");
    }
    if left.app_rom_digest != right.app_rom_digest
        || left.app_init_ram_digest != right.app_init_ram_digest
        || left.window_log_cycles != right.window_log_cycles
        || left.total_segments != right.total_segments
        || left.global_ch_digest != right.global_ch_digest
    {
        return Err("merge_cont statement metadata mismatch");
    }
    if left.start_seg_idx >= left.end_seg_idx
        || right.start_seg_idx >= right.end_seg_idx
        || left.end_seg_idx != right.start_seg_idx
        || right.end_seg_idx > left.total_segments
    {
        return Err("merge_cont segment range not contiguous");
    }
    if left.next_mpc != right.start_mpc || left.end_regs_digest != right.start_regs_digest {
        return Err("merge_cont boundary control-flow or register mismatch");
    }
    let rp = GuestGf128(left.read_prod) * GuestGf128(right.read_prod);
    let wp = GuestGf128(left.write_prod) * GuestGf128(right.write_prod);
    Ok(ContinuationStatement {
        leaf_verifier_rom_digest: left.leaf_verifier_rom_digest,
        leaf_verifier_init_ram_digest: left.leaf_verifier_init_ram_digest,
        verifier_rom_digest: *v_rom_d,
        verifier_init_ram_digest: *v_ram_d,
        app_rom_digest: left.app_rom_digest,
        app_init_ram_digest: left.app_init_ram_digest,
        window_log_cycles: left.window_log_cycles,
        total_segments: left.total_segments,
        start_seg_idx: left.start_seg_idx,
        end_seg_idx: right.end_seg_idx,
        start_mpc: left.start_mpc,
        final_mpc: right.final_mpc,
        next_mpc: right.next_mpc,
        is_finalized: 0,
        start_regs_digest: left.start_regs_digest,
        end_regs_digest: right.end_regs_digest,
        cm_root: node_continuation_cm(&left.cm_root, &right.cm_root),
        global_ch_digest: left.global_ch_digest,
        read_prod: rp.0,
        write_prod: wp.0,
        pub_io_digest: right.pub_io_digest,
    })
}

#[cfg(feature = "cont_join")]
#[inline(never)]
fn finalize_cont_statement(
    v_rom_d: &Hash,
    v_ram_d: &Hash,
    acc: &ContinuationStatement,
    init_write_prod: GuestGf128,
    final_read_prod: GuestGf128,
) -> Result<ContinuationStatement, &'static str> {
    if init_write_prod * GuestGf128(acc.write_prod)
        != GuestGf128(acc.read_prod) * final_read_prod
    {
        return Err("global TAG_MEM_CONT multiset product mismatch");
    }
    Ok(ContinuationStatement {
        leaf_verifier_rom_digest: acc.leaf_verifier_rom_digest,
        leaf_verifier_init_ram_digest: acc.leaf_verifier_init_ram_digest,
        verifier_rom_digest: *v_rom_d,
        verifier_init_ram_digest: *v_ram_d,
        app_rom_digest: acc.app_rom_digest,
        app_init_ram_digest: acc.app_init_ram_digest,
        window_log_cycles: acc.window_log_cycles,
        total_segments: acc.total_segments,
        start_seg_idx: 0,
        end_seg_idx: acc.total_segments,
        start_mpc: 0,
        final_mpc: 0,
        next_mpc: 0,
        is_finalized: 1,
        start_regs_digest: [0u8; 32],
        end_regs_digest: [0u8; 32],
        cm_root: acc.cm_root,
        global_ch_digest: acc.global_ch_digest,
        read_prod: [0, 0],
        write_prod: [0, 0],
        pub_io_digest: acc.pub_io_digest,
    })
}

#[cfg(feature = "cont_join")]
#[inline(never)]
fn init_scrub_transcript(
    app_rom_digest: &Hash,
    app_init_ram_digest: &Hash,
    total_segments: u64,
) -> GuestTranscript {
    let mut t = GuestTranscript::new(b"magnetar-mem-scrub-v1");
    t.absorb_bytes(b"rom-digest", app_rom_digest);
    t.absorb_bytes(b"init-ram-digest", app_init_ram_digest);
    t.absorb_u64(b"num-segs", total_segments);
    t
}

#[cfg(feature = "cont_join")]
#[inline(never)]
fn scrub_log_bits(log_rows: usize, ram_addr_bits: usize) -> Vec<usize> {
    let ram_d = ram_addr_bits / 4;
    let mut lb = Vec::with_capacity(1 + ram_d);
    lb.push(log_rows + MEM_CONT_ROW_LOG_BITS);
    for _ in 0..ram_d {
        lb.push(log_rows + 4);
    }
    lb
}

#[cfg(all(feature = "zk", feature = "cont_join"))]
#[inline]
fn scrub_zk_budget(log_rows: usize, ram_addr_bits: usize) -> (usize, usize) {
    let ram_d = ram_addr_bits / 4;
    let gp_r = 2 * log_rows * log_rows + 8 * log_rows + 32;
    let gp_p = log_rows + 5;
    let rand = 2 * gp_r + (ram_d + 24) * log_rows + 16 * ram_d + 384;
    let prods = 2 * gp_p + 4 * ram_d + 24;
    (rand, prods)
}

// ============================================================================
// Non-ZK Guest MemCont + MemScrub Verifiers
// ============================================================================

#[cfg(feature = "nonzk")]
#[inline(never)]
fn verify_mem_table_r1cs_plain(
    ram_addr_bits: usize,
    ts_bound: u16,
    comp_words: usize,
    proof: &GuestCoprocR1csProof,
    mosaic_claims: &mut Vec<GuestBitClaim>,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    let n = proof.log_rows;
    if n == 0 || n > 28 {
        return Err("mem_table r1cs log_rows out of range");
    }
    let s1p = proof
        .s1_row_proof
        .as_ref()
        .ok_or("missing mem_table s1_row_proof")?;
    if proof.s2_row_proof.is_some() {
        return Err("unexpected mem_table s2_row_proof");
    }
    let tau_cyc = transcript.challenge_vec(n);
    let tau_row_1 = transcript.challenge_vec(8);
    let (r_row_1, f1) = verify_sumcheck(s1p, GuestGf128::ZERO, 8, 3, transcript)
        .ok_or("mem_table s1 row sumcheck failed")?;
    let inv1 = eq_eval(&tau_row_1, &r_row_1)
        .inv()
        .ok_or("zero mem_table eq1")?;
    let claim_1_cyc = f1 * inv1;

    let gamma_sc = transcript.challenge_gf128();
    let (r_cyc, cyc_final) = verify_sumcheck(&proof.cyc_proof, claim_1_cyc, n, 3, transcript)
        .ok_or("mem_table cyc sumcheck failed")?;
    let [va1, vb1, va2, vb2, vc_comb] = proof.cyc_evals;
    let expected_cyc =
        eq_eval(&tau_cyc, &r_cyc) * (va1 * vb1 + gamma_sc * (va2 * vb2) + vc_comb);
    if cyc_final != expected_cyc {
        return Err("mem_table cyc final mismatch");
    }
    transcript.absorb_gf128_slice(b"cp-cyc-evals", &proof.cyc_evals);

    let mut alpha = [GuestGf128::ZERO; 5];
    transcript.challenge_fill(&mut alpha);
    let (m_comb, c_const) = eval_mem_table_matrices_comb(ram_addr_bits, ts_bound, &r_row_1, &alpha);
    let mut inner_claim = c_const;
    for i in 0..5 {
        inner_claim += alpha[i] * proof.cyc_evals[i];
    }
    let (r_col, inner_final) = verify_sumcheck(
        &proof.inner_col_proof,
        inner_claim,
        MEM_CONT_ROW_LOG_BITS,
        2,
        transcript,
    )
    .ok_or("mem_table inner col sumcheck failed")?;
    if inner_final != mle_eval(&m_comb, &r_col) * proof.row_w_eval {
        return Err("mem_table inner col final mismatch");
    }
    transcript.absorb_gf128(b"cp-row-w", proof.row_w_eval);
    push_plain_pair(mosaic_claims, comp_words, &r_col, &r_cyc, proof.row_w_eval);
    Ok(())
}

#[cfg(feature = "nonzk")]
#[inline(never)]
fn verify_mem_table_plain(
    ram_addr_bits: usize,
    ts_bound: u16,
    comp_words: usize,
    comp_oh_base: usize,
    proof: &GuestMemTableProof,
    mosaic_claims: &mut Vec<GuestBitClaim>,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    let log_rows = proof.log_rows;
    if log_rows < MEM_CONT_MIN_LOG_ROWS || log_rows > 28 || proof.r1cs.log_rows != log_rows {
        return Err("mem_table log_rows out of range or mismatch");
    }
    let ram_d = ram_addr_bits / 4;

    // 1. Row-local R1CS
    verify_mem_table_r1cs_plain(
        ram_addr_bits,
        ts_bound,
        comp_words,
        &proof.r1cs,
        mosaic_claims,
        transcript,
    )?;

    // 2. `not_row0` check
    let r_zero_chk = transcript.challenge_vec(log_rows);
    let eq_zero_pt = vec![GuestGf128::ZERO; log_rows];
    let expected_not_row0 = GuestGf128::ONE + eq_eval(&eq_zero_pt, &r_zero_chk);
    if proof.not_row0_eval != expected_not_row0 {
        return Err("not_row0 eval mismatch");
    }
    push_plain_pair(
        mosaic_claims,
        comp_words,
        &bit_col_prefix(COL_NOT_ROW0),
        &r_zero_chk,
        proof.not_row0_eval,
    );

    // 3. Shift continuity
    let tau_sh = transcript.challenge_vec(log_rows);
    let r_sh5 = transcript.challenge_vec(5);
    let beta_sh = transcript.challenge_gf128();
    transcript.absorb_gf128(b"mem-sh-vf", proof.shift_v_f);
    let eta_sh = transcript.challenge_gf128();
    let ones_pt = vec![GuestGf128::ONE; log_rows];
    let eq_ones = eq_eval(&tau_sh, &ones_pt);
    let claim_sh = proof.shift_v_f + eta_sh * (proof.shift_v_f + eq_ones * beta_sh);
    let (r_sh_row, sh_final) = verify_sumcheck(&proof.shift_sumcheck, claim_sh, log_rows, 2, transcript)
        .ok_or("mem_table shift sumcheck failed")?;
    let w_f_eval = eq_eval(&tau_sh, &r_sh_row) + eq_ones * eq_eval(&ones_pt, &r_sh_row);
    let w_g_eval = eq_next_eval(&tau_sh, &r_sh_row) + eq_ones * eq_eval(&eq_zero_pt, &r_sh_row);
    let f_eval = proof.shift_f_addr + beta_sh * proof.shift_f_en;
    let g_eval = proof.shift_g_addr + beta_sh * proof.shift_g_en;
    if sh_final != w_f_eval * f_eval + eta_sh * w_g_eval * g_eval {
        return Err("mem_table shift final mismatch");
    }
    let sh_evals = [
        proof.shift_f_addr,
        proof.shift_f_en,
        proof.shift_g_addr,
        proof.shift_g_en,
    ];
    transcript.absorb_gf128_slice(b"mem-sh-evals", &sh_evals);
    push_plain_pair(mosaic_claims, comp_words, &half32_prefix(0, &r_sh5), &r_sh_row, proof.shift_f_addr);
    push_plain_pair(mosaic_claims, comp_words, &bit_col_prefix(COL_EN), &r_sh_row, proof.shift_f_en);
    push_plain_pair(mosaic_claims, comp_words, &half32_prefix(10, &r_sh5), &r_sh_row, proof.shift_g_addr);
    push_plain_pair(mosaic_claims, comp_words, &bit_col_prefix(COL_EN_PREV), &r_sh_row, proof.shift_g_en);

    // 4. Exact one-hot nibble check
    if proof.oh_evals.len() != ram_d || proof.addr_bit_evals.len() != ram_addr_bits {
        return Err("mem_table oh/addr_bit len mismatch");
    }
    let tau_oh_row = transcript.challenge_vec(log_rows);
    let tau_oh = transcript.challenge_vec(4);
    let eta_oh = transcript.challenge_gf128();
    let mut eta_pows = Vec::with_capacity(ram_d);
    let mut cur_eta = GuestGf128::ONE;
    for _ in 0..ram_d {
        eta_pows.push(cur_eta);
        cur_eta *= eta_oh;
    }
    let mut oh_claim = GuestGf128::ZERO;
    for (c, &ov) in proof.oh_evals.iter().enumerate() {
        oh_claim += eta_pows[c] * ov;
    }
    transcript.absorb_gf128_slice(b"mem-oh-evals", &proof.oh_evals);
    let (r_oh_row, oh_final) = verify_sumcheck(&proof.oh_sc, oh_claim, log_rows, 5, transcript)
        .ok_or("mem_table oh sumcheck failed")?;
    transcript.absorb_gf128_slice(b"mem-oh-addr-bits", &proof.addr_bit_evals);
    let mut rhs_oh = GuestGf128::ZERO;
    for c in 0..ram_d {
        let mut prod = eta_pows[c];
        for b in 0..4 {
            prod *= GuestGf128::ONE + tau_oh[b] + proof.addr_bit_evals[4 * c + b];
        }
        rhs_oh += prod;
    }
    if oh_final != rhs_oh * eq_eval(&tau_oh_row, &r_oh_row) {
        return Err("mem_table oh final mismatch");
    }
    for (c, &ov) in proof.oh_evals.iter().enumerate() {
        push_plain_pair(mosaic_claims, comp_oh_base + c, &tau_oh, &tau_oh_row, ov);
    }
    for (b, &av) in proof.addr_bit_evals.iter().enumerate() {
        push_plain_pair(mosaic_claims, comp_words, &bit_col_prefix(COL_ADDR_BASE + b), &r_oh_row, av);
    }
    Ok(())
}

#[cfg(feature = "nonzk")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verify_table_m_eval_plain(
    log_rows: usize,
    ram_addr_bits: usize,
    comp_words: usize,
    comp_oh_base: usize,
    word_indices: &[usize],
    r_bit: &[GuestGf128],
    r_k: &[GuestGf128],
    expected_claim: GuestGf128,
    proof: &GuestTableMProof,
    mosaic_claims: &mut Vec<GuestBitClaim>,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    let ram_d = ram_addr_bits / 4;
    if proof.word_evals.len() != word_indices.len() || proof.oh_evals.len() != ram_d {
        return Err("table_m evals len mismatch");
    }
    let (r_row, final_val) =
        verify_sumcheck(&proof.sc, expected_claim, log_rows, ram_d + 2, transcript)
            .ok_or("table_m sumcheck failed")?;
    let mut w_sum = GuestGf128::ZERO;
    for &we in &proof.word_evals {
        w_sum += we;
    }
    let mut rhs = proof.en_eval * w_sum;
    for &oe in &proof.oh_evals {
        rhs *= oe;
    }
    if final_val != rhs {
        return Err("table_m final product mismatch");
    }
    transcript.absorb_gf128(b"mem-m-en", proof.en_eval);
    transcript.absorb_gf128_slice(b"mem-m-words", &proof.word_evals);
    transcript.absorb_gf128_slice(b"mem-m-oh", &proof.oh_evals);

    push_plain_pair(mosaic_claims, comp_words, &bit_col_prefix(COL_EN), &r_row, proof.en_eval);
    for (&widx, &weval) in word_indices.iter().zip(&proof.word_evals) {
        push_plain_pair(mosaic_claims, comp_words, &word512_prefix(widx, r_bit), &r_row, weval);
    }
    for (c, &oeval) in proof.oh_evals.iter().enumerate() {
        push_plain_pair(mosaic_claims, comp_oh_base + c, &r_k[4 * c..4 * c + 4], &r_row, oeval);
    }
    Ok(())
}

#[cfg(feature = "nonzk")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verify_mem_gp_half_plain(
    log_rows: usize,
    comp_words: usize,
    val_word_idx: usize,
    ts_const: Option<u64>,
    ch: &GuestMemContChallenges,
    proof: &GuestMemGpHalfProof,
    mosaic_claims: &mut Vec<GuestBitClaim>,
    transcript: &mut GuestTranscript,
) -> Result<GuestGf128, &'static str> {
    let expected_words = if ts_const.is_some() { 2 } else { 3 };
    if proof.words.len() != expected_words || proof.gp.root_prod != proof.root_prod {
        return Err("mem_gp word count or root_prod mismatch");
    }
    let (r_gp_leaf, v_gp_leaf) = verify_grand_product(log_rows, &proof.gp, transcript)?;
    let r_prime = verify_bus_leaf(&r_gp_leaf, v_gp_leaf, &proof.leaf, transcript)?;
    let ts_term = if let Some(t) = ts_const {
        let eq6 = eq_table(&ch.r_bit6);
        proof.leaf.en_eval * eval_u64_with_eq6(t, &eq6)
    } else {
        proof.words[2]
    };
    let expected_h = (ch.gamma + ch.beta[0].mul_u64(TAG_MEM_CONT)) * proof.leaf.en_eval
        + ch.beta[1] * proof.words[0]
        + ch.beta[2] * proof.words[1]
        + ch.beta[3] * ts_term;
    if proof.leaf.h_eval != expected_h {
        return Err("mem_gp h_eval mismatch");
    }
    transcript.absorb_gf128_slice(b"mem-gp-words", &proof.words);

    push_plain_pair(mosaic_claims, comp_words, &bit_col_prefix(COL_EN), &r_prime, proof.leaf.en_eval);
    push_plain_pair(mosaic_claims, comp_words, &word512_prefix(0, &ch.r_bit6), &r_prime, proof.words[0]);
    push_plain_pair(mosaic_claims, comp_words, &word512_prefix(val_word_idx, &ch.r_bit6), &r_prime, proof.words[1]);
    if ts_const.is_none() {
        push_plain_pair(mosaic_claims, comp_words, &word512_prefix(3, &ch.r_bit6), &r_prime, proof.words[2]);
    }
    Ok(proof.root_prod)
}

#[cfg(all(feature = "nonzk", feature = "cont_lift"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn verify_mem_cont_segment_guest(
    seg_idx: u64,
    log_cycles: usize,
    ram_addr_bits: usize,
    comp_mem_words: usize,
    comp_mem_oh_base: usize,
    ram_r_bit: &[GuestGf128],
    ram_r_k: &[GuestGf128],
    global_ch: &GuestMemContChallenges,
    proof: &GuestMemContSegmentProof,
    mosaic_claims: &mut Vec<GuestBitClaim>,
    transcript: &mut GuestTranscript,
) -> Result<(GuestGf128, GuestGf128), &'static str> {
    let ram_d = ram_addr_bits / 4;
    let log_rows = proof.table.log_rows;

    // 1. MemTable
    verify_mem_table_plain(
        ram_addr_bits,
        seg_idx as u16,
        comp_mem_words,
        comp_mem_oh_base,
        &proof.table,
        mosaic_claims,
        transcript,
    )?;

    // 2. Completeness
    let r_j_val = transcript.challenge_vec(log_cycles);
    let (r_k_val, comp_final) =
        verify_sumcheck(&proof.comp_sumcheck, GuestGf128::ONE, ram_addr_bits, 2, transcript)
            .ok_or("mem_cont completeness sumcheck failed")?;
    if comp_final != proof.comp_v_ra * proof.comp_v_valid {
        return Err("mem_cont completeness product mismatch");
    }
    transcript.absorb_gf128_slice(b"mem-comp-vals", &[proof.comp_v_ra, proof.comp_v_valid]);

    let ra_oh = verify_addr_virtualization(
        ram_d,
        4,
        &r_k_val,
        &[&r_j_val],
        &[GuestGf128::ONE],
        proof.comp_v_ra,
        &proof.comp_ra_virt,
        transcript,
    )?;
    push_onehot_claims(mosaic_claims, 16, &ra_oh);

    if proof.comp_valid_oh.len() != ram_d {
        return Err("comp_valid_oh len mismatch");
    }
    let (r_v_row, valid_final) = verify_sumcheck(
        &proof.comp_valid_sc,
        proof.comp_v_valid,
        log_rows,
        ram_d + 1,
        transcript,
    )
    .ok_or("mem_cont valid_sc failed")?;
    let mut rhs_v = proof.comp_valid_en;
    for &vo in &proof.comp_valid_oh {
        rhs_v *= vo;
    }
    if valid_final != rhs_v {
        return Err("mem_cont valid product mismatch");
    }
    transcript.absorb_gf128(b"mem-comp-ven", proof.comp_valid_en);
    transcript.absorb_gf128_slice(b"mem-comp-voh", &proof.comp_valid_oh);
    push_plain_pair(mosaic_claims, comp_mem_words, &bit_col_prefix(COL_EN), &r_v_row, proof.comp_valid_en);
    for (c, &vo) in proof.comp_valid_oh.iter().enumerate() {
        push_plain_pair(mosaic_claims, comp_mem_oh_base + c, &r_k_val[4 * c..4 * c + 4], &r_v_row, vo);
    }

    // 3. Initial RAM binding
    transcript.absorb_gf128(b"mem-cont-minit", proof.m_init_eval);
    verify_table_m_eval_plain(
        log_rows,
        ram_addr_bits,
        comp_mem_words,
        comp_mem_oh_base,
        &[1],
        ram_r_bit,
        ram_r_k,
        proof.m_init_eval,
        &proof.m_init_proof,
        mosaic_claims,
        transcript,
    )?;

    // 4. Final RAM binding
    let r_bit_f = transcript.challenge_vec(6);
    let r_k_f = transcript.challenge_vec(ram_addr_bits);
    let delta_eval = verify_delta_link(
        ram_d,
        4,
        16,
        9,
        log_cycles,
        &r_bit_f,
        &r_k_f,
        &proof.delta_link,
        mosaic_claims,
        transcript,
    )?;
    verify_table_m_eval_plain(
        log_rows,
        ram_addr_bits,
        comp_mem_words,
        comp_mem_oh_base,
        &[1, 2],
        &r_bit_f,
        &r_k_f,
        delta_eval,
        &proof.delta_table_proof,
        mosaic_claims,
        transcript,
    )?;

    // 5. TAG_MEM_CONT Grand-Product accumulators
    let read_prod = verify_mem_gp_half_plain(
        log_rows,
        comp_mem_words,
        1,
        None,
        global_ch,
        &proof.read_bus,
        mosaic_claims,
        transcript,
    )?;
    let write_prod = verify_mem_gp_half_plain(
        log_rows,
        comp_mem_words,
        2,
        Some(seg_idx + 1),
        global_ch,
        &proof.write_bus,
        mosaic_claims,
        transcript,
    )?;
    Ok((read_prod, write_prod))
}

#[cfg(all(feature = "nonzk", feature = "cont_join"))]
#[inline(never)]
pub fn verify_mem_scrub_guest(
    ram_addr_bits: usize,
    total_segments: u64,
    initial_ram: &GuestSparseInitialRam,
    global_ch: &GuestMemContChallenges,
    proof: &GuestMemScrubProof,
    transcript: &mut GuestTranscript,
) -> Result<(GuestGf128, GuestGf128), &'static str> {
    let layout = GuestMosaicLayout::from_log_bits(&scrub_log_bits(proof.table.log_rows, ram_addr_bits))?;
    if proof.commitment.log_size != layout.packed_log_len {
        return Err("mem_scrub commitment log_size mismatch");
    }
    transcript.absorb_bytes(b"mem-scrub-root", &proof.commitment.root);
    let mut claims = Vec::new();

    verify_mem_table_plain(
        ram_addr_bits,
        total_segments as u16,
        0,
        1,
        &proof.table,
        &mut claims,
        transcript,
    )?;

    let r_bit_init = transcript.challenge_vec(6);
    let r_k_init = transcript.challenge_vec(ram_addr_bits);
    let expected_init = eval_sparse_initial_ram_mle(initial_ram, &r_bit_init, &r_k_init);
    if proof.init_ram_eval != expected_init {
        return Err("mem_scrub init_ram MLE mismatch");
    }
    verify_table_m_eval_plain(
        proof.table.log_rows,
        ram_addr_bits,
        0,
        1,
        &[1],
        &r_bit_init,
        &r_k_init,
        proof.init_ram_eval,
        &proof.init_ram_proof,
        &mut claims,
        transcript,
    )?;

    let init_write_prod = verify_mem_gp_half_plain(
        proof.table.log_rows,
        0,
        1,
        Some(0),
        global_ch,
        &proof.init_write_bus,
        &mut claims,
        transcript,
    )?;
    let final_read_prod = verify_mem_gp_half_plain(
        proof.table.log_rows,
        0,
        2,
        None,
        global_ch,
        &proof.final_read_bus,
        &mut claims,
        transcript,
    )?;

    verify_mosaic(
        &layout,
        &proof.commitment,
        &claims,
        &proof.mosaic_proof,
        transcript,
    )?;
    Ok((init_write_prod, final_read_prod))
}

#[cfg(all(feature = "nonzk", feature = "cont_lift"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_wrap_cont_seg_nonzk(
    leaf_verifier_rom_digest: Hash,
    leaf_verifier_init_ram_digest: Hash,
    verifier_rom_digest: Hash,
    verifier_init_ram_digest: Hash,
    app_rom: GuestRomOracle<'_>,
    app_init_ram_digest: Hash,
    window_log_cycles: u64,
    total_segments: u64,
    global_ch: &GuestMemContChallenges,
    seg: &GuestSegmentProof,
) -> Result<ContinuationStatement, &'static str> {
    app_rom.validate()?;
    let b = &seg.boundary;
    let (bounds, pub_io_digest) = validate_segment_boundary(
        app_rom,
        b,
        window_log_cycles,
        total_segments,
        seg.proof.log_cycles,
    )?;
    let app_rom_d = app_rom.digest();
    let ram_addr_bits = app_rom.ram_addr_bits();
    let ctx = b.digest();
    let start_regs_sparse = regs_to_sparse(&b.start_regs);

    let mut captured_r_bit = [GuestGf128::ZERO; 6];
    let mut captured_r_k = Vec::new();
    let m_init = seg.mem_cont.m_init_eval;
    let mut resolver = |rb: &[GuestGf128], rk: &[GuestGf128]| -> Result<GuestGf128, &'static str> {
        captured_r_bit.copy_from_slice(&rb[..6]);
        captured_r_k.clear();
        captured_r_k.extend_from_slice(rk);
        Ok(m_init)
    };

    let mut prep = verify_magnetar_guest_before_open_with_rom_digest(
        app_rom,
        &app_rom_d,
        &app_init_ram_digest,
        None,
        Some(&mut resolver),
        &start_regs_sparse,
        bounds,
        Some(&ctx),
        Some(seg.mem_cont.table.log_rows),
        &seg.proof,
    )?;
    let cw = prep.comp_mem_words.ok_or("missing comp_mem_words")?;
    let coh = prep.comp_mem_oh_base.ok_or("missing comp_mem_oh_base")?;

    let (read_prod, write_prod) = verify_mem_cont_segment_guest(
        b.seg_idx,
        b.log_cycles,
        ram_addr_bits,
        cw,
        coh,
        &captured_r_bit,
        &captured_r_k,
        global_ch,
        &seg.mem_cont,
        &mut prep.mosaic_claims,
        &mut prep.transcript,
    )?;

    let r_end_bit = prep.transcript.challenge_vec(6);
    let r_end_k = prep.transcript.challenge_vec(REG_ADDR_BITS);
    let got = verify_delta_link(
        2,
        3,
        14,
        8,
        b.log_cycles,
        &r_end_bit,
        &r_end_k,
        &seg.reg_end_link,
        &mut prep.mosaic_claims,
        &mut prep.transcript,
    )?;
    let expected = eval_reg_array_mle(&b.start_regs, &r_end_bit, &r_end_k)
        + eval_reg_array_mle(&b.end_regs, &r_end_bit, &r_end_k);
    if got != expected {
        return Err("reg_end_link boundary mismatch");
    }

    verify_mosaic(
        &prep.layout,
        &seg.proof.commitment,
        &prep.mosaic_claims,
        &seg.proof.mosaic_proof,
        &mut prep.transcript,
    )?;

    Ok(ContinuationStatement {
        leaf_verifier_rom_digest,
        leaf_verifier_init_ram_digest,
        verifier_rom_digest,
        verifier_init_ram_digest,
        app_rom_digest: app_rom_d,
        app_init_ram_digest,
        window_log_cycles,
        total_segments,
        start_seg_idx: b.seg_idx,
        end_seg_idx: b.seg_idx + 1,
        start_mpc: b.start_mpc,
        final_mpc: b.final_mpc,
        next_mpc: b.next_mpc,
        is_finalized: 0,
        start_regs_digest: hash_end_regs(&b.start_regs),
        end_regs_digest: hash_end_regs(&b.end_regs),
        cm_root: leaf_continuation_cm(b.seg_idx, &ctx, &seg.proof.commitment.root),
        global_ch_digest: global_ch.digest(),
        read_prod: read_prod.0,
        write_prod: write_prod.0,
        pub_io_digest,
    })
}

// ============================================================================
// 120-bit ZK Guest MemCont + MemScrub Verifiers
// ============================================================================

#[cfg(feature = "zk")]
#[inline(never)]
fn push_bit_col_zk(
    mc: &mut ZkMosaicClaims,
    comp: usize,
    col_bit: usize,
    r_row: &[GuestGf128],
    lin: ZkLin,
) {
    mc.push_pair(comp, &bit_col_prefix(col_bit), r_row, lin);
}

#[cfg(feature = "zk")]
#[inline(never)]
fn push_word512_zk(
    mc: &mut ZkMosaicClaims,
    comp: usize,
    word_idx: usize,
    r_bit6: &[GuestGf128],
    r_row: &[GuestGf128],
    lin: ZkLin,
) {
    mc.push_pair(comp, &word512_prefix(word_idx, r_bit6), r_row, lin);
}

#[cfg(feature = "zk")]
#[inline(never)]
fn zk_prod_chain(
    zk: &mut GuestZkVerifierCtx<'_>,
    mut acc: ZkLin,
    factors: &[ZkLin],
    transcript: &mut GuestTranscript,
) -> Result<ZkLin, &'static str> {
    for &f in factors {
        acc = zk.verify_product(acc, f, transcript)?;
    }
    Ok(acc)
}

#[cfg(feature = "zk")]
#[inline(never)]
fn verify_mem_table_r1cs_zk(
    ram_addr_bits: usize,
    ts_bound: u16,
    comp_words: usize,
    proof: &GuestCoprocR1csProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    mosaic_claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    let n = proof.log_rows;
    if n == 0 || n > 28 {
        return Err("mem_table r1cs log_rows out of range");
    }
    let s1p = proof
        .s1_row_proof
        .as_ref()
        .ok_or("missing mem_table s1_row_proof")?;
    if proof.s2_row_proof.is_some() {
        return Err("unexpected mem_table s2_row_proof");
    }
    let mut outer = SpartanOuterZkResult::default();
    verify_spartan_outer_zk(
        n,
        Some((s1p, 8)),
        None,
        false,
        &proof.cyc_proof,
        &proof.cyc_evals,
        b"cp-cyc-evals",
        zk,
        transcript,
        &mut outer,
    )?;
    let (m_comb, c_const) =
        eval_mem_table_matrices_comb(ram_addr_bits, ts_bound, &outer.r_row_1, &outer.alpha);
    let (r_col, inner_final_lin) = spartan_inner_sumcheck_zk(
        &proof.inner_col_proof,
        MEM_CONT_ROW_LOG_BITS,
        c_const,
        &outer.cyc_lins,
        &outer.alpha,
        zk,
        transcript,
    )?;
    let row_w_lin = zk.unblind_wire(proof.row_w_eval, b"cp-row-w", transcript)?;
    zk.assert_eq_scaled(inner_final_lin, row_w_lin, mle_eval(&m_comb, &r_col));
    mosaic_claims.push_pair(comp_words, &r_col, &outer.r_cyc, row_w_lin);
    Ok(())
}

#[cfg(feature = "zk")]
#[inline(never)]
fn verify_mem_table_zk(
    ram_addr_bits: usize,
    ts_bound: u16,
    comp_words: usize,
    comp_oh_base: usize,
    proof: &GuestMemTableProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    mosaic_claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    let log_rows = proof.log_rows;
    if log_rows < MEM_CONT_MIN_LOG_ROWS || log_rows > 28 || proof.r1cs.log_rows != log_rows {
        return Err("mem_table log_rows out of range or mismatch");
    }
    let ram_d = ram_addr_bits / 4;

    // 1. Row-local R1CS
    verify_mem_table_r1cs_zk(
        ram_addr_bits,
        ts_bound,
        comp_words,
        &proof.r1cs,
        zk,
        mosaic_claims,
        transcript,
    )?;

    // 2. `not_row0` check (reuse 2 stack point buffers across steps 2-4)
    let mut pt_a = [GuestGf128::ZERO; 28];
    let mut pt_b = [GuestGf128::ZERO; 28];
    transcript.challenge_fill(&mut pt_a[..log_rows]);
    let expected_not_row0 = GuestGf128::ONE + eq_eval_bool(&pt_a[..log_rows], 0);
    if proof.not_row0_eval != expected_not_row0 {
        return Err("not_row0 eval mismatch");
    }
    push_bit_col_zk(
        mosaic_claims,
        comp_words,
        COL_NOT_ROW0,
        &pt_a[..log_rows],
        ZkLin::public(proof.not_row0_eval),
    );

    // 3. Shift continuity
    transcript.challenge_fill(&mut pt_a[..log_rows]);
    let mut r_sh5 = [GuestGf128::ZERO; 5];
    transcript.challenge_fill(&mut r_sh5);
    let beta_sh = transcript.challenge_gf128();
    let vf_lin = zk.unblind_wire(proof.shift_v_f, b"mem-sh-vf", transcript)?;
    let eta_sh = transcript.challenge_gf128();
    let last_idx = (1usize << log_rows) - 1;
    let eq_ones = eq_eval_bool(&pt_a[..log_rows], last_idx);
    let claim_lin = zk.lin_comb(
        eta_sh * eq_ones * beta_sh,
        &[(vf_lin, GuestGf128::ONE + eta_sh)],
    );
    let sh_final_lin = zk.verify_sumcheck_slice(
        &proof.shift_sumcheck,
        claim_lin,
        2,
        &mut pt_b[..log_rows],
        transcript,
    )?;
    let w_f_eval =
        eq_eval(&pt_a[..log_rows], &pt_b[..log_rows]) + eq_ones * eq_eval_bool(&pt_b[..log_rows], last_idx);
    let w_g_eval =
        eq_next_eval(&pt_a[..log_rows], &pt_b[..log_rows]) + eq_ones * eq_eval_bool(&pt_b[..log_rows], 0);
    let sh_evals = [
        proof.shift_f_addr,
        proof.shift_f_en,
        proof.shift_g_addr,
        proof.shift_g_en,
    ];
    let mut sh_lins = [ZkLin::ZERO; 4];
    zk.unblind_into(&mut sh_lins, &sh_evals, b"mem-sh-evals", transcript)?;
    let expected_sh_lin = zk.lin_comb(
        GuestGf128::ZERO,
        &[
            (sh_lins[0], w_f_eval),
            (sh_lins[1], w_f_eval * beta_sh),
            (sh_lins[2], eta_sh * w_g_eval),
            (sh_lins[3], eta_sh * w_g_eval * beta_sh),
        ],
    );
    zk.assert_eq(sh_final_lin, expected_sh_lin);
    let r_sh_row = &pt_b[..log_rows];
    mosaic_claims.push_pair(comp_words, &half32_prefix(0, &r_sh5), r_sh_row, sh_lins[0]);
    push_bit_col_zk(mosaic_claims, comp_words, COL_EN, r_sh_row, sh_lins[1]);
    mosaic_claims.push_pair(comp_words, &half32_prefix(10, &r_sh5), r_sh_row, sh_lins[2]);
    push_bit_col_zk(mosaic_claims, comp_words, COL_EN_PREV, r_sh_row, sh_lins[3]);

    // 4. Exact one-hot nibble check
    if ram_d > 8 || ram_addr_bits > 32 || proof.oh_evals.len() != ram_d || proof.addr_bit_evals.len() != ram_addr_bits {
        return Err("mem_table oh/addr_bit len mismatch");
    }
    transcript.challenge_fill(&mut pt_a[..log_rows]);
    let mut tau_oh = [GuestGf128::ZERO; 4];
    transcript.challenge_fill(&mut tau_oh);
    let eta_oh = transcript.challenge_gf128();
    let mut eta_pows = [GuestGf128::ZERO; 8];
    let mut cur_eta = GuestGf128::ONE;
    for slot in &mut eta_pows[..ram_d] {
        *slot = cur_eta;
        cur_eta *= eta_oh;
    }
    let mut oh_lins = [ZkLin::ZERO; 8];
    zk.unblind_into(&mut oh_lins[..ram_d], &proof.oh_evals, b"mem-oh-evals", transcript)?;
    let mut oh_pairs = [(ZkLin::ZERO, GuestGf128::ZERO); 8];
    for c in 0..ram_d {
        oh_pairs[c] = (oh_lins[c], eta_pows[c]);
    }
    let claim_oh_lin = zk.lin_comb(GuestGf128::ZERO, &oh_pairs[..ram_d]);
    let oh_final_lin = zk.verify_sumcheck_slice(
        &proof.oh_sc,
        claim_oh_lin,
        5,
        &mut pt_b[..log_rows],
        transcript,
    )?;
    let tau_oh_row = &pt_a[..log_rows];
    let r_oh_row = &pt_b[..log_rows];
    let eq_oh_scalar = eq_eval(tau_oh_row, r_oh_row);
    let mut bit_lins = [ZkLin::ZERO; 32];
    zk.unblind_into(
        &mut bit_lins[..ram_addr_bits],
        &proof.addr_bit_evals,
        b"mem-oh-addr-bits",
        transcript,
    )?;
    for c in 0..ram_d {
        let mut s = [ZkLin::ZERO; 4];
        for j in 0..4 {
            s[j] = bit_lins[4 * c + j].add_pub(GuestGf128::ONE + tau_oh[j]);
        }
        let p_c = zk_prod_chain(zk, s[0], &s[1..], transcript)?;
        oh_pairs[c] = (p_c, eta_pows[c]);
    }
    let sum_lin = zk.lin_comb(GuestGf128::ZERO, &oh_pairs[..ram_d]);
    zk.assert_eq_scaled(oh_final_lin, sum_lin, eq_oh_scalar);

    for c in 0..ram_d {
        mosaic_claims.push_pair(comp_oh_base + c, &tau_oh, tau_oh_row, oh_lins[c]);
    }
    for b in 0..ram_addr_bits {
        push_bit_col_zk(mosaic_claims, comp_words, COL_ADDR_BASE + b, r_oh_row, bit_lins[b]);
    }
    Ok(())
}

#[cfg(feature = "zk")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verify_table_m_eval_zk(
    log_rows: usize,
    ram_addr_bits: usize,
    comp_words: usize,
    comp_oh_base: usize,
    word_indices: &[usize],
    r_bit: &[GuestGf128],
    r_k: &[GuestGf128],
    expected_claim_lin: ZkLin,
    sc: &GuestSumcheckProof,
    en_eval: GuestGf128,
    word_evals: &[GuestGf128],
    oh_evals: &[GuestGf128],
    en_label: &[u8],
    oh_label: &[u8],
    zk: &mut GuestZkVerifierCtx<'_>,
    mosaic_claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    let ram_d = ram_addr_bits / 4;
    let nw = word_indices.len();
    if log_rows > 28 || nw > 2 || ram_d > 8 || word_evals.len() != nw || oh_evals.len() != ram_d {
        return Err("table_m evals len mismatch");
    }
    let deg = ram_d + 1 + usize::from(nw > 0);
    let mut r_row = [GuestGf128::ZERO; 28];
    let final_lin = zk.verify_sumcheck_slice(
        sc,
        expected_claim_lin,
        deg,
        &mut r_row[..log_rows],
        transcript,
    )?;
    let r_row = &r_row[..log_rows];
    let en_l = zk.unblind_wire(en_eval, en_label, transcript)?;
    let mut w_ls = [ZkLin::ZERO; 2];
    if nw > 0 {
        zk.unblind_into(&mut w_ls[..nw], word_evals, b"mem-m-words", transcript)?;
    }
    let mut oh_ls = [ZkLin::ZERO; 8];
    zk.unblind_into(&mut oh_ls[..ram_d], oh_evals, oh_label, transcript)?;

    let base_l = if nw == 0 {
        en_l
    } else {
        let w_sum = if nw == 1 {
            w_ls[0]
        } else {
            zk.lin_sum(GuestGf128::ZERO, &w_ls[..nw])
        };
        zk.verify_product(en_l, w_sum, transcript)?
    };
    let full_prod = zk_prod_chain(zk, base_l, &oh_ls[..ram_d], transcript)?;
    zk.assert_eq(final_lin, full_prod);

    push_bit_col_zk(mosaic_claims, comp_words, COL_EN, r_row, en_l);
    for i in 0..nw {
        push_word512_zk(mosaic_claims, comp_words, word_indices[i], r_bit, r_row, w_ls[i]);
    }
    for c in 0..ram_d {
        mosaic_claims.push_pair(comp_oh_base + c, &r_k[4 * c..4 * c + 4], r_row, oh_ls[c]);
    }
    Ok(())
}

#[cfg(feature = "zk")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verify_mem_gp_half_zk(
    log_rows: usize,
    comp_words: usize,
    val_word_idx: usize,
    ts_const: Option<u64>,
    ch: &GuestMemContChallenges,
    proof: &GuestMemGpHalfProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    mosaic_claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
) -> Result<GuestGf128, &'static str> {
    let expected_words = if ts_const.is_some() { 2 } else { 3 };
    if log_rows > 28 || proof.words.len() != expected_words {
        return Err("mem_gp word count mismatch");
    }
    let mut r_gp_leaf = [GuestGf128::ZERO; 28];
    let (v_leaf_lin, root_lin) = verify_grand_product_zk(
        log_rows,
        &proof.gp,
        zk,
        &mut r_gp_leaf[..log_rows],
        transcript,
    )?;
    zk.assert_eq(root_lin, ZkLin::public(proof.root_prod));
    let mut r_prime = [GuestGf128::ZERO; 28];
    let (en_l, h_l) = verify_bus_leaf_zk(
        &r_gp_leaf[..log_rows],
        v_leaf_lin,
        &proof.leaf,
        zk,
        &mut r_prime[..log_rows],
        transcript,
    )?;
    let r_prime = &r_prime[..log_rows];

    let mut w_ls = [ZkLin::ZERO; 3];
    zk.unblind_into(
        &mut w_ls[..expected_words],
        &proof.words,
        b"mem-gp-words",
        transcript,
    )?;
    let base_coeff = ch.gamma + ch.beta[0].mul_u64(TAG_MEM_CONT);
    let expected_h_lin = if let Some(t) = ts_const {
        let eq6 = eq_table(&ch.r_bit6);
        let t_eval = eval_u64_with_eq6(t, &eq6);
        zk.lin_comb(
            GuestGf128::ZERO,
            &[
                (en_l, base_coeff + ch.beta[3] * t_eval),
                (w_ls[0], ch.beta[1]),
                (w_ls[1], ch.beta[2]),
            ],
        )
    } else {
        zk.lin_comb(
            GuestGf128::ZERO,
            &[
                (en_l, base_coeff),
                (w_ls[0], ch.beta[1]),
                (w_ls[1], ch.beta[2]),
                (w_ls[2], ch.beta[3]),
            ],
        )
    };
    zk.assert_eq(h_l, expected_h_lin);

    push_bit_col_zk(mosaic_claims, comp_words, COL_EN, r_prime, en_l);
    push_word512_zk(mosaic_claims, comp_words, 0, &ch.r_bit6, r_prime, w_ls[0]);
    push_word512_zk(mosaic_claims, comp_words, val_word_idx, &ch.r_bit6, r_prime, w_ls[1]);
    if ts_const.is_none() {
        push_word512_zk(mosaic_claims, comp_words, 3, &ch.r_bit6, r_prime, w_ls[2]);
    }
    Ok(proof.root_prod)
}

#[cfg(all(feature = "zk", feature = "cont_lift"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_mem_cont_segment_guest_zk(
    seg_idx: u64,
    log_cycles: usize,
    ram_addr_bits: usize,
    comp_mem_words: usize,
    comp_mem_oh_base: usize,
    ram_r_bit: &[GuestGf128],
    ram_r_k: &[GuestGf128],
    m_init_lin: ZkLin,
    global_ch: &GuestMemContChallenges,
    proof: &GuestMemContSegmentProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    mosaic_claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
) -> Result<(GuestGf128, GuestGf128), &'static str> {
    let ram_d = ram_addr_bits / 4;
    let log_rows = proof.table.log_rows;

    // 1. MemTable
    verify_mem_table_zk(
        ram_addr_bits,
        seg_idx as u16,
        comp_mem_words,
        comp_mem_oh_base,
        &proof.table,
        zk,
        mosaic_claims,
        transcript,
    )?;

    // 2. Completeness (reuse 2 stack point buffers across steps 2 & 4)
    if log_cycles > 28 || log_rows > 28 || ram_addr_bits > 32 || ram_d > 8 || proof.comp_valid_oh.len() != ram_d {
        return Err("mem_cont_seg dimensions mismatch");
    }
    let mut pt_a = [GuestGf128::ZERO; 32];
    let mut pt_b = [GuestGf128::ZERO; 32];
    transcript.challenge_fill(&mut pt_a[..log_cycles]);
    let comp_final_lin = zk.verify_sumcheck_slice(
        &proof.comp_sumcheck,
        ZkLin::public(GuestGf128::ONE),
        2,
        &mut pt_b[..ram_addr_bits],
        transcript,
    )?;
    let mut cls = [ZkLin::ZERO; 2];
    zk.unblind_into(
        &mut cls,
        &[proof.comp_v_ra, proof.comp_v_valid],
        b"mem-comp-vals",
        transcript,
    )?;
    let prod = zk.verify_product(cls[0], cls[1], transcript)?;
    zk.assert_eq(comp_final_lin, prod);

    verify_addr_virtualization_zk(
        ram_d,
        4,
        16,
        &pt_b[..ram_addr_bits],
        &[&pt_a[..log_cycles]],
        &[GuestGf128::ONE],
        cls[0],
        &proof.comp_ra_virt,
        zk,
        mosaic_claims,
        transcript,
    )?;

    verify_table_m_eval_zk(
        log_rows,
        ram_addr_bits,
        comp_mem_words,
        comp_mem_oh_base,
        &[],
        &[],
        &pt_b[..ram_addr_bits],
        cls[1],
        &proof.comp_valid_sc,
        proof.comp_valid_en,
        &[],
        &proof.comp_valid_oh,
        b"mem-comp-ven",
        b"mem-comp-voh",
        zk,
        mosaic_claims,
        transcript,
    )?;

    // 3. Initial RAM binding (blinded wire `m_init_lin` unblinded inside RAM BinaryTwist)
    verify_table_m_eval_zk(
        log_rows,
        ram_addr_bits,
        comp_mem_words,
        comp_mem_oh_base,
        &[1],
        ram_r_bit,
        ram_r_k,
        m_init_lin,
        &proof.m_init_proof.sc,
        proof.m_init_proof.en_eval,
        &proof.m_init_proof.word_evals,
        &proof.m_init_proof.oh_evals,
        b"mem-m-en",
        b"mem-m-oh",
        zk,
        mosaic_claims,
        transcript,
    )?;

    // 4. Final RAM binding
    let mut r_bit_f = [GuestGf128::ZERO; 6];
    transcript.challenge_fill(&mut r_bit_f);
    transcript.challenge_fill(&mut pt_b[..ram_addr_bits]);
    let delta_lin = verify_delta_link_zk(
        ram_d,
        4,
        16,
        9,
        log_cycles,
        &r_bit_f,
        &pt_b[..ram_addr_bits],
        None,
        &proof.delta_link,
        zk,
        mosaic_claims,
        transcript,
    )?;
    verify_table_m_eval_zk(
        log_rows,
        ram_addr_bits,
        comp_mem_words,
        comp_mem_oh_base,
        &[1, 2],
        &r_bit_f,
        &pt_b[..ram_addr_bits],
        delta_lin,
        &proof.delta_table_proof.sc,
        proof.delta_table_proof.en_eval,
        &proof.delta_table_proof.word_evals,
        &proof.delta_table_proof.oh_evals,
        b"mem-m-en",
        b"mem-m-oh",
        zk,
        mosaic_claims,
        transcript,
    )?;

    // 5. TAG_MEM_CONT Grand-Product accumulators
    let read_prod = verify_mem_gp_half_zk(
        log_rows,
        comp_mem_words,
        1,
        None,
        global_ch,
        &proof.read_bus,
        zk,
        mosaic_claims,
        transcript,
    )?;
    let write_prod = verify_mem_gp_half_zk(
        log_rows,
        comp_mem_words,
        2,
        Some(seg_idx + 1),
        global_ch,
        &proof.write_bus,
        zk,
        mosaic_claims,
        transcript,
    )?;
    Ok((read_prod, write_prod))
}

#[cfg(all(feature = "zk", feature = "cont_join"))]
#[inline(never)]
pub fn verify_mem_scrub_guest_zk(
    ram_addr_bits: usize,
    total_segments: u64,
    initial_ram: &GuestSparseInitialRam,
    global_ch: &GuestMemContChallenges,
    proof: &GuestMemScrubZkProof,
    transcript: &mut GuestTranscript,
) -> Result<(GuestGf128, GuestGf128), &'static str> {
    let layout = mosaic_layout_from_log_bits_zk(&scrub_log_bits(proof.table.log_rows, ram_addr_bits))?;
    if proof.commitment.log_size != layout.packed_log_len {
        return Err("mem_scrub commitment log_size mismatch");
    }
    let (exp_rand, exp_prods) = scrub_zk_budget(proof.table.log_rows, ram_addr_bits);
    if proof.zk_num_rand_slots != exp_rand || proof.zk_num_prods != exp_prods {
        return Err("mem_scrub zk budget mismatch");
    }
    let mut zk = GuestZkVerifierCtx::new(
        proof.cm_zk_aux,
        proof.zk_aux_log_m,
        proof.zk_num_rand_slots,
        proof.zk_num_prods,
        &proof.zk_sc_inits,
        &proof.zk_products,
    )?;

    transcript.absorb_bytes(b"mem-scrub-root", &proof.commitment.root);
    transcript.absorb_bytes(b"mem-scrub-zk-aux", &proof.cm_zk_aux);
    transcript.absorb_u64(b"mem-scrub-zk-logm", proof.zk_aux_log_m as u64);
    transcript.absorb_u64(b"mem-scrub-zk-rand", proof.zk_num_rand_slots as u64);
    transcript.absorb_u64(b"mem-scrub-zk-prods", proof.zk_num_prods as u64);
    let mut claims = ZkMosaicClaims::new();

    verify_mem_table_zk(
        ram_addr_bits,
        total_segments as u16,
        0,
        1,
        &proof.table,
        &mut zk,
        &mut claims,
        transcript,
    )?;

    if ram_addr_bits > 32 {
        return Err("mem_scrub ram_addr_bits out of range");
    }
    let mut r_bit_init = [GuestGf128::ZERO; 6];
    transcript.challenge_fill(&mut r_bit_init);
    let mut r_k_init = [GuestGf128::ZERO; 32];
    transcript.challenge_fill(&mut r_k_init[..ram_addr_bits]);
    let expected_init =
        eval_sparse_initial_ram_mle(initial_ram, &r_bit_init, &r_k_init[..ram_addr_bits]);
    if proof.init_ram_eval != expected_init {
        return Err("mem_scrub init_ram MLE mismatch");
    }
    verify_table_m_eval_zk(
        proof.table.log_rows,
        ram_addr_bits,
        0,
        1,
        &[1],
        &r_bit_init,
        &r_k_init[..ram_addr_bits],
        ZkLin::public(proof.init_ram_eval),
        &proof.init_ram_proof.sc,
        proof.init_ram_proof.en_eval,
        &proof.init_ram_proof.word_evals,
        &proof.init_ram_proof.oh_evals,
        b"mem-m-en",
        b"mem-m-oh",
        &mut zk,
        &mut claims,
        transcript,
    )?;

    let init_write_prod = verify_mem_gp_half_zk(
        proof.table.log_rows,
        0,
        1,
        Some(0),
        global_ch,
        &proof.init_write_bus,
        &mut zk,
        &mut claims,
        transcript,
    )?;
    let final_read_prod = verify_mem_gp_half_zk(
        proof.table.log_rows,
        0,
        2,
        None,
        global_ch,
        &proof.final_read_bus,
        &mut zk,
        &mut claims,
        transcript,
    )?;

    verify_mosaic_zk_with_ctx(
        &layout,
        &proof.commitment,
        &claims,
        &proof.mosaic_zk_proof,
        &mut zk,
        transcript,
    )?;
    zk.finish(&proof.zk_aux_proof, transcript)?;
    Ok((init_write_prod, final_read_prod))
}

#[cfg(all(feature = "zk", feature = "cont_lift"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_wrap_cont_seg_zk(
    out: &mut ContinuationStatement,
    app_rom: GuestRomOracle<'_>,
    global_ch: &GuestMemContChallenges,
    seg: &GuestSegmentZkProof,
) -> Result<(), &'static str> {
    app_rom.validate()?;
    let b = &seg.boundary;
    if b.salted_digest(&seg.boundary_salt) != seg.boundary_commitment {
        return Err("salted boundary commitment mismatch");
    }
    let (bounds, pub_io_digest) = validate_segment_boundary(
        app_rom,
        b,
        out.window_log_cycles,
        out.total_segments,
        seg.proof.log_cycles,
    )?;
    let app_rom_d = app_rom.digest();
    let ram_addr_bits = app_rom.ram_addr_bits();
    let ctx = seg.boundary_commitment;
    let start_regs_sparse = GuestNoDrop::new(regs_to_sparse(&b.start_regs));
    let mut read_prod = GuestGf128::ZERO;
    let mut write_prod = GuestGf128::ZERO;
    let mut hook = |comp_mem_words: Option<usize>,
                    comp_mem_oh_base: Option<usize>,
                    ram_r_bit: &[GuestGf128; 6],
                    ram_r_k: &[GuestGf128],
                    ram_m0_lin: Option<ZkLin>,
                    zk: &mut GuestZkVerifierCtx<'_>,
                    mosaic_claims: &mut ZkMosaicClaims,
                    transcript: &mut GuestTranscript|
     -> Result<(), &'static str> {
        let cw = comp_mem_words.ok_or("missing comp_mem_words")?;
        let coh = comp_mem_oh_base.ok_or("missing comp_mem_oh_base")?;
        let m0_lin = ram_m0_lin.ok_or("missing blinded ram_m0_lin")?;
        let (rp, wp) = verify_mem_cont_segment_guest_zk(
            b.seg_idx,
            b.log_cycles,
            ram_addr_bits,
            cw,
            coh,
            ram_r_bit,
            ram_r_k,
            m0_lin,
            global_ch,
            &seg.mem_cont,
            zk,
            mosaic_claims,
            transcript,
        )?;
        read_prod = rp;
        write_prod = wp;

        let mut r_end_bit = [GuestGf128::ZERO; 6];
        let mut r_end_k = [GuestGf128::ZERO; REG_ADDR_BITS];
        transcript.challenge_fill(&mut r_end_bit);
        transcript.challenge_fill(&mut r_end_k);
        let expected = eval_reg_array_mle(&b.start_regs, &r_end_bit, &r_end_k)
            + eval_reg_array_mle(&b.end_regs, &r_end_bit, &r_end_k);
        verify_delta_link_zk(
            2,
            3,
            14,
            8,
            b.log_cycles,
            &r_end_bit,
            &r_end_k,
            Some(expected),
            &seg.reg_end_link,
            zk,
            mosaic_claims,
            transcript,
        )?;
        Ok(())
    };

    verify_magnetar_zk_with_hook(
        app_rom,
        &app_rom_d,
        None,
        Some(seg.mem_cont.m_init_eval),
        &out.app_init_ram_digest,
        &start_regs_sparse,
        bounds,
        Some(&ctx),
        Some(seg.mem_cont.table.log_rows),
        &seg.proof,
        Some(&mut hook),
    )?;

    let r_start = zk_gp_prf_factor(b"read", &seg.start_link_salt);
    let r_end_inv = zk_gp_prf_factor(b"read", &seg.end_link_salt)
        .inv()
        .ok_or("zero read PRF factor")?;
    let blinded_read = (read_prod * r_start) * r_end_inv;

    let w_start = zk_gp_prf_factor(b"write", &seg.start_link_salt);
    let w_end_inv = zk_gp_prf_factor(b"write", &seg.end_link_salt)
        .inv()
        .ok_or("zero write PRF factor")?;
    let blinded_write = (write_prod * w_start) * w_end_inv;

    out.app_rom_digest = app_rom_d;
    out.start_seg_idx = b.seg_idx;
    out.end_seg_idx = b.seg_idx + 1;
    out.start_mpc = 0;
    out.final_mpc = 0;
    out.next_mpc = 0;
    out.is_finalized = 0;
    out.start_regs_digest = if b.seg_idx == 0 {
        hash_zk_ring_salt(&seg.start_link_salt)
    } else {
        hash_salted_boundary_state(b.start_mpc, &b.start_regs, &seg.start_link_salt)
    };
    out.end_regs_digest = if b.seg_idx + 1 == out.total_segments {
        hash_zk_ring_salt(&seg.end_link_salt)
    } else {
        hash_salted_boundary_state(b.next_mpc, &b.end_regs, &seg.end_link_salt)
    };
    out.cm_root = leaf_continuation_cm(b.seg_idx, &ctx, &seg.proof.commitment.root);
    out.global_ch_digest = global_ch.digest();
    out.read_prod = blinded_read.0;
    out.write_prod = blinded_write.0;
    out.pub_io_digest = pub_io_digest;
    Ok(())
}

// ============================================================================
// Streaming Continuation Recursion Dispatch (Non-ZK & 120-bit ZK)
// ============================================================================

#[cfg(feature = "cont_join")]
#[inline(never)]
fn read_opt_leaf_verifier(
    r: &mut WireReader<'_>,
) -> Result<Option<(crate::proof_types::GuestCommittedRomHeader, GuestSparseInitialRam, Hash, Hash)>, &'static str>
{
    if !r.read_bool() {
        return Ok(None);
    }
    let hdr = read_committed_rom_header_from(r);
    let ram = read_sparse_ram_from(r);
    hdr.validate()?;
    ram.validate(hdr.ram_addr_bits)?;
    let rd = committed_rom_digest(&hdr);
    let md = sparse_initial_ram_digest(&ram, hdr.ram_addr_bits);
    Ok(Some((hdr, ram, rd, md)))
}

#[cfg(all(feature = "nonzk", feature = "cont_join"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verify_cont_child_nonzk(
    stmt: &ContinuationStatement,
    proof: &GuestCommittedProof,
    join_hdr: &crate::proof_types::GuestCommittedRomHeader,
    join_ram: &GuestSparseInitialRam,
    join_rom_d: &Hash,
    join_ram_d: &Hash,
    leaf_opt: Option<&(crate::proof_types::GuestCommittedRomHeader, GuestSparseInitialRam, Hash, Hash)>,
) -> Result<(), &'static str> {
    if stmt.start_seg_idx >= stmt.end_seg_idx {
        return Err("invalid child segment range");
    }
    if stmt.end_seg_idx - stmt.start_seg_idx == 1 {
        let (lhdr, lram, lrd, lmd) = leaf_opt.ok_or("missing leaf verifier header")?;
        if &stmt.leaf_verifier_rom_digest != lrd || &stmt.leaf_verifier_init_ram_digest != lmd {
            return Err("child leaf verifier digest mismatch");
        }
        verify_committed_magnetar_guest_with_digests(
            GuestRomOracle::Committed(lhdr),
            lrd,
            lram,
            lmd,
            proof,
        )?;
    } else {
        if &stmt.verifier_rom_digest != join_rom_d || &stmt.verifier_init_ram_digest != join_ram_d {
            return Err("child join verifier digest mismatch");
        }
        verify_committed_magnetar_guest_with_digests(
            GuestRomOracle::Committed(join_hdr),
            join_rom_d,
            join_ram,
            join_ram_d,
            proof,
        )?;
    }
    if proof.public_io_digest() != stmt.digest() {
        return Err("cont child proof digest mismatch");
    }
    Ok(())
}

#[cfg(feature = "nonzk")]
#[inline(never)]
pub fn execute_cont_recursion_nonzk_from_reader(
    r: &mut WireReader<'_>,
) -> Result<ContinuationStatement, &'static str> {
    let tag = r.read_u8();
    if let Some(e) = r.err {
        return Err(e);
    }
    match tag {
        #[cfg(feature = "cont_lift")]
        0 => {
            let leaf_v_rom_d = r.read_hash();
            let leaf_v_ram_d = r.read_hash();
            let join_v_rom_d = r.read_hash();
            let join_v_ram_d = r.read_hash();
            let app_rom = GuestNoDrop::new(read_rom_from(r));
            let app_ram_d = r.read_hash();
            let window_log_cycles = r.read_u64();
            let total_segments = r.read_u64();
            let global_ch = read_mem_cont_challenges(r);
            let seg = GuestNoDrop::new(read_segment_proof(r));
            r.finish()?;
            exec_wrap_cont_seg_nonzk(
                leaf_v_rom_d,
                leaf_v_ram_d,
                join_v_rom_d,
                join_v_ram_d,
                GuestRomOracle::Inline(&app_rom),
                app_ram_d,
                window_log_cycles,
                total_segments,
                &global_ch,
                &seg,
            )
        }
        #[cfg(all(feature = "cont_lift", not(feature = "inline_rom_only")))]
        6 => {
            let leaf_v_rom_d = r.read_hash();
            let leaf_v_ram_d = r.read_hash();
            let join_v_rom_d = r.read_hash();
            let join_v_ram_d = r.read_hash();
            let app_rom_hdr = read_committed_rom_header_from(r);
            let app_ram_d = r.read_hash();
            let window_log_cycles = r.read_u64();
            let total_segments = r.read_u64();
            let global_ch = read_mem_cont_challenges(r);
            let seg = GuestNoDrop::new(read_segment_proof(r));
            r.finish()?;
            exec_wrap_cont_seg_nonzk(
                leaf_v_rom_d,
                leaf_v_ram_d,
                join_v_rom_d,
                join_v_ram_d,
                GuestRomOracle::Committed(&app_rom_hdr),
                app_ram_d,
                window_log_cycles,
                total_segments,
                &global_ch,
                &seg,
            )
        }
        #[cfg(feature = "cont_join")]
        1 => {
            let v_rom_hdr = read_committed_rom_header_from(r);
            let v_init_ram = read_sparse_ram_from(r);
            v_rom_hdr.validate()?;
            v_init_ram.validate(v_rom_hdr.ram_addr_bits)?;
            let v_rom_d = committed_rom_digest(&v_rom_hdr);
            let v_ram_d = sparse_initial_ram_digest(&v_init_ram, v_rom_hdr.ram_addr_bits);
            let leaf_v = read_opt_leaf_verifier(r)?;

            let left_stmt = read_continuation_stmt(r);
            let left_proof: GuestCommittedProof = read_committed_proof_from(r);
            verify_cont_child_nonzk(
                &left_stmt,
                &left_proof,
                &v_rom_hdr,
                &v_init_ram,
                &v_rom_d,
                &v_ram_d,
                leaf_v.as_ref(),
            )?;
            drop(left_proof);

            let right_stmt = read_continuation_stmt(r);
            let right_proof: GuestCommittedProof = read_committed_proof_from(r);
            r.finish()?;
            verify_cont_child_nonzk(
                &right_stmt,
                &right_proof,
                &v_rom_hdr,
                &v_init_ram,
                &v_rom_d,
                &v_ram_d,
                leaf_v.as_ref(),
            )?;
            merge_cont_statements(&v_rom_d, &v_ram_d, &left_stmt, &right_stmt)
        }
        #[cfg(feature = "cont_join")]
        2 => {
            let v_rom_hdr = read_committed_rom_header_from(r);
            let v_init_ram = read_sparse_ram_from(r);
            v_rom_hdr.validate()?;
            v_init_ram.validate(v_rom_hdr.ram_addr_bits)?;
            let v_rom_d = committed_rom_digest(&v_rom_hdr);
            let v_ram_d = sparse_initial_ram_digest(&v_init_ram, v_rom_hdr.ram_addr_bits);
            let leaf_v = read_opt_leaf_verifier(r)?;

            let acc_stmt = read_continuation_stmt(r);
            let acc_proof: GuestCommittedProof = read_committed_proof_from(r);
            if acc_stmt.is_finalized != 0
                || acc_stmt.total_segments == 0
                || acc_stmt.total_segments > u16::MAX as u64
                || acc_stmt.start_seg_idx != 0
                || acc_stmt.end_seg_idx != acc_stmt.total_segments
                || acc_stmt.verifier_rom_digest != v_rom_d
                || acc_stmt.verifier_init_ram_digest != v_ram_d
            {
                return Err("finalize_cont invalid accumulator statement");
            }
            verify_cont_child_nonzk(
                &acc_stmt,
                &acc_proof,
                &v_rom_hdr,
                &v_init_ram,
                &v_rom_d,
                &v_ram_d,
                leaf_v.as_ref(),
            )?;
            drop(acc_proof);

            let app_init_ram = read_sparse_ram_from(r);
            let ram_addr_bits = r.read_usize();
            let mem_scrub = read_mem_scrub_proof(r);
            r.finish()?;
            if ram_addr_bits == 0 || ram_addr_bits > 28 || ram_addr_bits % 4 != 0 {
                return Err("finalize_cont invalid ram_addr_bits");
            }
            app_init_ram.validate(ram_addr_bits)?;
            if sparse_initial_ram_digest(&app_init_ram, ram_addr_bits)
                != acc_stmt.app_init_ram_digest
            {
                return Err("finalize_cont app_init_ram digest mismatch");
            }
            let global_ch = derive_mem_cont_challenges_tree(
                &acc_stmt.app_rom_digest,
                &acc_stmt.app_init_ram_digest,
                acc_stmt.total_segments,
                &acc_stmt.cm_root,
                &mem_scrub.commitment.root,
            );
            if global_ch.digest() != acc_stmt.global_ch_digest {
                return Err("finalize_cont global_ch Fiat-Shamir mismatch");
            }
            let mut scrub_t = init_scrub_transcript(
                &acc_stmt.app_rom_digest,
                &acc_stmt.app_init_ram_digest,
                acc_stmt.total_segments,
            );
            let (init_write_prod, final_read_prod) = verify_mem_scrub_guest(
                ram_addr_bits,
                acc_stmt.total_segments,
                &app_init_ram,
                &global_ch,
                &mem_scrub,
                &mut scrub_t,
            )?;
            finalize_cont_statement(
                &v_rom_d,
                &v_ram_d,
                &acc_stmt,
                init_write_prod,
                final_read_prod,
            )
        }
        _ => Err("unknown non-ZK continuation recursion tag"),
    }
}

#[cfg(all(feature = "zk", feature = "cont_join"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verify_cont_child_zk(
    stmt: &ContinuationStatement,
    proof: &GuestCommittedZkProof,
    join_hdr: &crate::proof_types::GuestCommittedRomHeader,
    join_ram: &GuestSparseInitialRam,
    join_rom_d: &Hash,
    join_ram_d: &Hash,
    leaf_opt: Option<&(crate::proof_types::GuestCommittedRomHeader, GuestSparseInitialRam, Hash, Hash)>,
) -> Result<(), &'static str> {
    if stmt.start_seg_idx >= stmt.end_seg_idx {
        return Err("invalid child segment range");
    }
    if stmt.end_seg_idx - stmt.start_seg_idx == 1 {
        let (lhdr, lram, lrd, lmd) = leaf_opt.ok_or("missing leaf verifier header")?;
        if &stmt.leaf_verifier_rom_digest != lrd || &stmt.leaf_verifier_init_ram_digest != lmd {
            return Err("child leaf verifier digest mismatch");
        }
        verify_committed_magnetar_zk_guest_with_digests(
            GuestRomOracle::Committed(lhdr),
            lrd,
            lram,
            lmd,
            proof,
        )?;
    } else {
        if &stmt.verifier_rom_digest != join_rom_d || &stmt.verifier_init_ram_digest != join_ram_d {
            return Err("child join verifier digest mismatch");
        }
        verify_committed_magnetar_zk_guest_with_digests(
            GuestRomOracle::Committed(join_hdr),
            join_rom_d,
            join_ram,
            join_ram_d,
            proof,
        )?;
    }
    if proof.public_io_digest() != stmt.digest() {
        return Err("cont_zk child proof digest mismatch");
    }
    Ok(())
}

#[cfg(feature = "zk")]
#[inline(never)]
pub fn execute_cont_recursion_zk_from_reader(
    r: &mut WireReader<'_>,
) -> Result<ContinuationStatement, &'static str> {
    let tag = r.read_u8();
    if let Some(e) = r.err {
        return Err(e);
    }
    match tag {
        #[cfg(feature = "cont_lift")]
        3 => {
            let mut out = ContinuationStatement::ZERO;
            out.leaf_verifier_rom_digest = r.read_hash();
            out.leaf_verifier_init_ram_digest = r.read_hash();
            out.verifier_rom_digest = r.read_hash();
            out.verifier_init_ram_digest = r.read_hash();
            let app_rom = GuestNoDrop::new(read_rom_from(r));
            out.app_init_ram_digest = r.read_hash();
            out.window_log_cycles = r.read_u64();
            out.total_segments = r.read_u64();
            let global_ch = read_mem_cont_challenges(r);
            let seg = GuestNoDrop::new(read_segment_zk_proof(r));
            r.finish()?;
            exec_wrap_cont_seg_zk(&mut out, GuestRomOracle::Inline(&app_rom), &global_ch, &seg)?;
            Ok(out)
        }
        #[cfg(all(feature = "cont_lift", not(feature = "inline_rom_only")))]
        7 => {
            let mut out = ContinuationStatement::ZERO;
            out.leaf_verifier_rom_digest = r.read_hash();
            out.leaf_verifier_init_ram_digest = r.read_hash();
            out.verifier_rom_digest = r.read_hash();
            out.verifier_init_ram_digest = r.read_hash();
            let app_rom_hdr = read_committed_rom_header_from(r);
            out.app_init_ram_digest = r.read_hash();
            out.window_log_cycles = r.read_u64();
            out.total_segments = r.read_u64();
            let global_ch = read_mem_cont_challenges(r);
            let seg = GuestNoDrop::new(read_segment_zk_proof(r));
            r.finish()?;
            exec_wrap_cont_seg_zk(&mut out, GuestRomOracle::Committed(&app_rom_hdr), &global_ch, &seg)?;
            Ok(out)
        }
        #[cfg(feature = "cont_join")]
        4 => {
            let v_rom_hdr = read_committed_rom_header_from(r);
            let v_init_ram = read_sparse_ram_from(r);
            v_rom_hdr.validate()?;
            v_init_ram.validate(v_rom_hdr.ram_addr_bits)?;
            let v_rom_d = committed_rom_digest(&v_rom_hdr);
            let v_ram_d = sparse_initial_ram_digest(&v_init_ram, v_rom_hdr.ram_addr_bits);
            let leaf_v = read_opt_leaf_verifier(r)?;

            let left_stmt = read_continuation_stmt(r);
            let left_proof: GuestCommittedZkProof = read_committed_zk_proof_from(r);
            verify_cont_child_zk(
                &left_stmt,
                &left_proof,
                &v_rom_hdr,
                &v_init_ram,
                &v_rom_d,
                &v_ram_d,
                leaf_v.as_ref(),
            )?;
            drop(left_proof);

            let right_stmt = read_continuation_stmt(r);
            let right_proof: GuestCommittedZkProof = read_committed_zk_proof_from(r);
            r.finish()?;
            verify_cont_child_zk(
                &right_stmt,
                &right_proof,
                &v_rom_hdr,
                &v_init_ram,
                &v_rom_d,
                &v_ram_d,
                leaf_v.as_ref(),
            )?;
            merge_cont_statements(&v_rom_d, &v_ram_d, &left_stmt, &right_stmt)
        }
        #[cfg(feature = "cont_join")]
        5 => {
            let v_rom_hdr = read_committed_rom_header_from(r);
            let v_init_ram = read_sparse_ram_from(r);
            v_rom_hdr.validate()?;
            v_init_ram.validate(v_rom_hdr.ram_addr_bits)?;
            let v_rom_d = committed_rom_digest(&v_rom_hdr);
            let v_ram_d = sparse_initial_ram_digest(&v_init_ram, v_rom_hdr.ram_addr_bits);
            let leaf_v = read_opt_leaf_verifier(r)?;

            let acc_stmt = read_continuation_stmt(r);
            let acc_proof: GuestCommittedZkProof = read_committed_zk_proof_from(r);
            if acc_stmt.is_finalized != 0
                || acc_stmt.total_segments == 0
                || acc_stmt.total_segments > u16::MAX as u64
                || acc_stmt.start_seg_idx != 0
                || acc_stmt.end_seg_idx != acc_stmt.total_segments
                || acc_stmt.verifier_rom_digest != v_rom_d
                || acc_stmt.verifier_init_ram_digest != v_ram_d
                || acc_stmt.start_regs_digest != acc_stmt.end_regs_digest
            {
                return Err("finalize_cont_zk invalid accumulator statement");
            }
            verify_cont_child_zk(
                &acc_stmt,
                &acc_proof,
                &v_rom_hdr,
                &v_init_ram,
                &v_rom_d,
                &v_ram_d,
                leaf_v.as_ref(),
            )?;
            drop(acc_proof);

            let app_init_ram = read_sparse_ram_from(r);
            let ram_addr_bits = r.read_usize();
            let mem_scrub = read_mem_scrub_zk_proof(r);
            r.finish()?;
            if ram_addr_bits == 0 || ram_addr_bits > 28 || ram_addr_bits % 4 != 0 {
                return Err("finalize_cont_zk invalid ram_addr_bits");
            }
            app_init_ram.validate(ram_addr_bits)?;
            if sparse_initial_ram_digest(&app_init_ram, ram_addr_bits)
                != acc_stmt.app_init_ram_digest
            {
                return Err("finalize_cont_zk app_init_ram digest mismatch");
            }
            let global_ch = derive_mem_cont_challenges_tree(
                &acc_stmt.app_rom_digest,
                &acc_stmt.app_init_ram_digest,
                acc_stmt.total_segments,
                &acc_stmt.cm_root,
                &mem_scrub.commitment.root,
            );
            if global_ch.digest() != acc_stmt.global_ch_digest {
                return Err("finalize_cont_zk global_ch Fiat-Shamir mismatch");
            }
            let mut scrub_t = init_scrub_transcript(
                &acc_stmt.app_rom_digest,
                &acc_stmt.app_init_ram_digest,
                acc_stmt.total_segments,
            );
            let (init_write_prod, final_read_prod) = verify_mem_scrub_guest_zk(
                ram_addr_bits,
                acc_stmt.total_segments,
                &app_init_ram,
                &global_ch,
                &mem_scrub,
                &mut scrub_t,
            )?;
            finalize_cont_statement(
                &v_rom_d,
                &v_ram_d,
                &acc_stmt,
                init_write_prod,
                final_read_prod,
            )
        }
        _ => Err("unknown ZK continuation recursion tag"),
    }
}
