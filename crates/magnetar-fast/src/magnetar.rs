//! End-to-End Magnetar RV64I zkVM Prover & Statement-Only Verifier (Construction 3, Paper §5.5).
//!
//! Wires all 7 steps of Magnetar with ONE single `MosaicPCS` commitment (`cm_G`),
//! Diamond–Posen Ring Switching, and ONE single Multilinear `Ligerito` opening at
//! 120-bit provable security using ONLY SHA-256 and proven unique-decoding-radius
//! Reed–Solomon proximity gaps:
//!
//! 1. Pack all committed bit polynomials (`<= 816 bits/cycle <= 1024 bits/cycle`)
//!    zero-copy into `P_G` and commit once (`commit_mosaic`).
//! 2. Virtual Spartan (`s1` 128 F_2 rows + `s2` 64 GF(2^128) rows) + Cross-Step PC Continuity.
//! 3. Register BinaryTwist (`K=64, p=2+1, d=2`) + Register Index-Bit Consistency.
//! 4. RAM BinaryTwist (`K=2^a_ram, p=1, ra=wa, d=a_ram/4`) + RAM Address-Bit Consistency.
//! 5. Shift BinaryRouter (Eq. 5) + Sub-Word Store BinaryRouter (Eq. 6).
//! 6. Batched Bytecode BinaryShout (8 groups, 14 ROM views -> 1 read sumcheck + 1 addr virt).
//! 7. Single `MosaicPCS` opening (`open_mosaic`) proving ALL ~80 accumulated bit claims!

use crate::bus::{
    prove_bus_leaf, prove_bus_leaf_inner, prove_grand_product, prove_grand_product_inner,
    verify_bus_leaf, verify_bus_leaf_inner, verify_grand_product, verify_grand_product_inner,
    BusError, BusLeafProof, GrandProductProof, MAX_CUSTOM_CCS_SLOTS, TAG_CUSTOM_CCS_BASE, TAG_HINT,
    TAG_MULDIV,
};
use crate::ccs::{
    ccs_coproc_zk_budget, pack_ccs_component, prove_ccs_coproc_bus_inner,
    verify_ccs_coproc_bus_inner, CcsCoprocProof, CcsError, CcsPluginRegistry, DualCcsSpec,
};
use crate::field::{eq_table, mle_eval, mle_u32_bits, pack32_point_and_scale, ByteBitLut, Gf128};
use crate::ligerito::LigeritoCommitment;
use crate::mem_cont::{
    MemContError, MemTableWitness, MEM_CONT_MIN_LOG_ROWS, MEM_CONT_ROW_LOG_BITS,
};
use crate::merkle::Hash;
use crate::mosaic::{
    commit_mosaic, commit_mosaic_zk, open_mosaic, open_mosaic_ref, open_mosaic_zk_with_ctx,
    verify_mosaic, verify_mosaic_zk_with_ctx, warm_up_ring_switch, BitClaim, MosaicCommitted,
    MosaicError, MosaicLayout, MosaicProof, MosaicZkSharedProof, ZkBitClaim, ZkVerifyBitClaim,
};
use crate::muldiv::{
    pack_muldiv_component, prove_muldiv, prove_muldiv_inner, universal_muldiv_r1cs, verify_muldiv,
    verify_muldiv_inner, MulDivError, MulDivProof, MULDIV_ROW_LOG_BITS,
};
use crate::precompile::blake3::{blake3_coproc_spec_cached, pack_blake3_rows, BLAKE3_ROW_LOG_BITS};
use crate::precompile::gf128::{
    gf128_coproc_spec_cached, gf128_dot_coproc_spec_cached, gf128_mul16_coproc_spec_cached,
    pack_gf128_dot_rows, pack_gf128_mul16_rows, pack_gf128_rows, GF128_DOT_ROW_LOG_BITS,
    GF128_MUL16_ROW_LOG_BITS, GF128_ROW_LOG_BITS,
};
use crate::precompile::gfb254::{
    gfb254_mul_coproc_spec_cached, pack_gfb254_mul_rows, GFB254_MUL_ROW_LOG_BITS,
};
use crate::precompile::keccak::{keccak_coproc_spec_cached, pack_keccak_rows, KECCAK_ROW_LOG_BITS};
use crate::precompile::m31_mul::{
    m31_mul8_coproc_spec_cached, pack_m31_mul8_rows, M31_MUL8_ROW_LOG_BITS,
};
use crate::precompile::mul32::{
    mul32_8_coproc_spec_cached, pack_mul32_8_rows, MUL32_8_ROW_LOG_BITS,
};
use crate::precompile::ntt_bfly::{
    ntt_bfly8_coproc_spec_cached, pack_ntt_bfly8_rows, NTT_BFLY8_ROW_LOG_BITS,
};
use crate::precompile::sha256::{pack_sha256_rows, sha256_coproc_spec_cached, SHA256_ROW_LOG_BITS};
use crate::precompile::uint256::{
    pack_uint256_rows, uint256_coproc_spec_cached, UINT256_ROW_LOG_BITS,
};
use crate::precompile::{
    pack_coproc_component, prove_coproc_bus, prove_coproc_bus_inner, verify_coproc_bus,
    verify_coproc_bus_inner, CoprocProof, PrecompileConfig, PrecompileError,
};
use crate::rng::ZkRng;
use crate::router::{
    prove_shift_router, prove_shift_router_inner, prove_store_router, prove_store_router_inner,
    rom_q_hi_val, rom_q_lo_val, rom_q_st_val, verify_shift_router, verify_shift_router_inner,
    verify_store_router, verify_store_router_inner, RouterError, ShiftRouterClaims,
    ShiftRouterProof, StoreRouterClaims, StoreRouterProof,
};
#[cfg(test)]
use crate::rv64i::build_dual_cpu_r1cs;
use crate::rv64i::{
    cached_dual_cpu_r1cs, cycle_witness_words, decode_dma_op, BytecodeEntry, CompactTrace,
    DualCpuR1cs, PreprocessedRom, ShiftOp, StoreKind, F_IS_JALR, F_RD_MULDIV, MAX_ROM_ADDR_BITS,
    REG_ADDR_BITS,
};
use crate::sparse_ram::SparseInitialRam;
use crate::sumcheck::{prove_product2_rounds, verify_sumcheck, SumcheckProof};
use crate::transcript::Transcript;
pub use crate::tree_recursion::{
    prove_single_segment_with_hints_zk, verify_single_segment_zk, CommittedZkProof,
};
use crate::twist_shout::{
    prove_addr_bits_consistency, prove_addr_bits_consistency_inner, prove_binary_shout_ext,
    prove_binary_shout_ext_inner, prove_binary_twist, prove_binary_twist_inner, split_addr_digits,
    split_addr_digits_u32, verify_addr_bits_consistency, verify_addr_bits_consistency_inner,
    verify_binary_shout, verify_binary_shout_deferred, verify_binary_shout_deferred_zk,
    verify_binary_shout_inner, verify_binary_twist_with_m0_eval,
    verify_binary_twist_with_m0_eval_inner, AddrBitsProof, BinaryShoutProof, BinaryTwistProof,
    OneHotClaim, PortAddrs, ShoutGroup, TwistConfig, TwistShoutError, ZkOneHotClaim,
    ZkVerifyOneHotClaim,
};
use crate::virtual_spartan::{
    prove_virtual_spartan_with_boundaries, prove_virtual_spartan_with_boundaries_zk,
    verify_virtual_spartan_with_boundaries, verify_virtual_spartan_with_boundaries_zk,
    VirtualSpartanBoundaries, VirtualSpartanClaims, VirtualSpartanError, VirtualSpartanProof,
    VirtualSpartanZkClaims,
};
use crate::zk_sumcheck::{
    prove_product2_rounds_opt, BlindedProductProof, ZkLinear, ZkProverCtx, ZkSmallVectorProof,
    ZkVal, ZkVerifierCtx,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::time::Instant;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MagnetarError {
    #[error("invalid trace parameters: {0}")]
    InvalidParams(&'static str),
    #[error(transparent)]
    VirtualSpartan(#[from] VirtualSpartanError),
    #[error(transparent)]
    TwistShout(#[from] TwistShoutError),
    #[error(transparent)]
    Router(#[from] RouterError),
    #[error(transparent)]
    Mosaic(#[from] MosaicError),
    #[error(transparent)]
    Bus(#[from] BusError),
    #[error(transparent)]
    MulDiv(#[from] MulDivError),
    #[error(transparent)]
    Precompile(#[from] PrecompileError),
    #[error(transparent)]
    MemCont(#[from] MemContError),
    #[error("CCS error: {0}")]
    Ccs(#[from] CcsError),
}

/// Optional GKR Grand-Product Bus + RV64M `MulDiv` coprocessor proof bundle.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MagnetarMulDivProof {
    pub cpu_gp_proof: GrandProductProof,
    pub cpu_leaf_proof: BusLeafProof,
    /// `[alu_a (rs1), alu_b (rs2), bus_aux (rd)]` evaluated at `(r_bus_bit, r_cpu_leaf_prime)`.
    pub cpu_words: [Gf128; 3],
    /// Numeric `op_u8(r_cpu_leaf_prime)` over `GF(2^128)`.
    pub cpu_op_eval: Gf128,
    pub muldiv_proof: MulDivProof,
}

/// Optional split (IN/OUT) GKR Grand-Product Bus + Crypto Precompiles proof bundle.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MagnetarPrecompilesProof {
    pub cpu_in_gp: GrandProductProof,
    pub cpu_in_leaf: BusLeafProof,
    /// `[cid (rs2_copy), word_in (mem_old_copy)]` at `(r_in_bit, r_in_leaf)`.
    pub cpu_in_words: [Gf128; 2],
    pub cpu_in_tag_eval: Gf128,
    pub cpu_in_beat_eval: Gf128,

    pub cpu_out_gp: GrandProductProof,
    pub cpu_out_leaf: BusLeafProof,
    /// `[cid (rs2_copy), word_out (bus_aux)]` at `(r_out_bit, r_out_leaf)`.
    pub cpu_out_words: [Gf128; 2],
    pub cpu_out_tag_eval: Gf128,
    pub cpu_out_beat_eval: Gf128,

    pub sha256_proof: Option<CoprocProof>,
    pub keccak_proof: Option<CoprocProof>,
    pub gf128_proof: Option<CoprocProof>,
    pub gf128_dot_proof: Option<CoprocProof>,
    #[serde(default)]
    pub gf128_mul16_proof: Option<CoprocProof>,
    #[serde(default)]
    pub mul32_8_proof: Option<CoprocProof>,
    #[serde(default)]
    pub ntt_bfly8_proof: Option<CoprocProof>,
    #[serde(default)]
    pub blake3_proof: Option<CoprocProof>,
    #[serde(default)]
    pub uint256_proof: Option<CoprocProof>,
    #[serde(default)]
    pub m31_mul8_proof: Option<CoprocProof>,
    #[serde(default)]
    pub gfb254_mul_proof: Option<CoprocProof>,
    /// Mode A pluggable custom Structured CCS coprocessor proofs, sorted by ascending `slot` (`0..16`).
    #[serde(default)]
    pub custom_ccs_proofs: Vec<(u8, CcsCoprocProof)>,
}

/// Optional coprocessor log-row counts for [`magnetar_mosaic_layout`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MagnetarCoprocLayout {
    pub has_bus_aux: bool,
    pub muldiv_log_rows: Option<usize>,
    pub sha256_log_rows: Option<usize>,
    pub keccak_log_rows: Option<usize>,
    pub gf128_log_rows: Option<usize>,
    pub gf128_dot_log_rows: Option<usize>,
    pub gf128_mul16_log_rows: Option<usize>,
    pub mul32_8_log_rows: Option<usize>,
    pub ntt_bfly8_log_rows: Option<usize>,
    pub blake3_log_rows: Option<usize>,
    pub uint256_log_rows: Option<usize>,
    pub m31_mul8_log_rows: Option<usize>,
    pub gfb254_mul_log_rows: Option<usize>,
    /// Optional custom CCS slot layouts: `Some((log_rows, row_log_bits))`.
    pub custom_ccs: [Option<(usize, usize)>; MAX_CUSTOM_CCS_SLOTS],
    pub mem_cont_log_rows: Option<usize>,
}

impl MagnetarCoprocLayout {
    #[inline]
    pub fn has_custom_ccs(self) -> bool {
        self.custom_ccs.iter().any(|x| x.is_some())
    }

    #[inline]
    pub fn any(self) -> bool {
        self.has_bus_aux
            || self.muldiv_log_rows.is_some()
            || self.sha256_log_rows.is_some()
            || self.keccak_log_rows.is_some()
            || self.gf128_log_rows.is_some()
            || self.gf128_dot_log_rows.is_some()
            || self.gf128_mul16_log_rows.is_some()
            || self.mul32_8_log_rows.is_some()
            || self.ntt_bfly8_log_rows.is_some()
            || self.blake3_log_rows.is_some()
            || self.uint256_log_rows.is_some()
            || self.m31_mul8_log_rows.is_some()
            || self.gfb254_mul_log_rows.is_some()
            || self.has_custom_ccs()
            || self.mem_cont_log_rows.is_some()
    }
}

/// Append the continuation boundary `ROM[next_mpc].arch_first_u32 == next_arch_first_u32` claim
/// to a `CommittedRom` `RomOpeningProof` when `next_after_end` is present.
fn append_next_arch_first_rom_claim(
    claims: &mut Vec<BitClaim>,
    bc_addr_bits: usize,
    next_after_end: Option<(u32, u32)>,
    transcript: &mut Transcript,
) {
    if let Some((next_mpc, next_arch_first_u32)) = next_after_end {
        let r_next = transcript.challenge_vec(5);
        let mut pt = Vec::with_capacity(ROM_ROW_LOG_BITS + bc_addr_bits);
        pt.extend_from_slice(&r_next);
        // `arch_first_u32` sits at bits 160..192 = 0b0101_00000 inside each 512-bit ROM row.
        pt.push(Gf128::ONE);
        pt.push(Gf128::ZERO);
        pt.push(Gf128::ONE);
        pt.push(Gf128::ZERO);
        for i in 0..bc_addr_bits {
            pt.push(if ((next_mpc >> i) & 1) != 0 {
                Gf128::ONE
            } else {
                Gf128::ZERO
            });
        }
        let val = mle_u32_bits(next_arch_first_u32, &r_next);
        claims.push(BitClaim {
            comp_id: 0,
            point: pt,
            value: val,
        });
    }
}

/// Succinct opening of a [`CommittedRom`] at the BinaryShout lookup point `r_k`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RomOpeningProof {
    pub col_sumcheck: SumcheckProof,
    pub rom_point_eval: Gf128,
    pub mosaic_proof: MosaicProof,
}

/// Complete Magnetar RV64IM zkVM proof (transparent, post-quantum, standard SHA-256 only).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MagnetarProof {
    pub log_cycles: usize,
    pub commitment: LigeritoCommitment,
    pub virtual_spartan: VirtualSpartanProof,
    pub reg_twist: BinaryTwistProof,
    /// `[rs1_idx, rs2_idx, rd_idx]` bit-MLE evaluations at `(r_reg_idx_bit, r_reg_idx_cyc)`.
    pub reg_idx_evals: [Gf128; 3],
    pub reg_idx_bits_proof: AddrBitsProof,
    pub ram_twist: BinaryTwistProof,
    pub ram_addr_bits_proof: AddrBitsProof,
    pub shift_router: ShiftRouterProof,
    pub store_router: StoreRouterProof,
    pub muldiv: Option<MagnetarMulDivProof>,
    pub precompiles: Option<MagnetarPrecompilesProof>,
    pub bytecode_shout: BinaryShoutProof,
    pub rom_opening: Option<RomOpeningProof>,
    pub mosaic_proof: MosaicProof,
}

impl MagnetarProof {
    /// Serialized proof size in bytes (`bincode`).
    pub fn serialized_size(&self) -> usize {
        bincode::serialized_size(self).unwrap_or(0) as usize
    }
}

/// Complete 120-bit Zero-Knowledge Magnetar RV64IM zkVM proof (`ZkMode::Standard`).
///
/// Shares one pre-committed auxiliary `ZkSmallVectorPcs` (`cm_zk_aux`) across all sumchecks,
/// blinded wire evaluations, Beaver multiplication triples, and MosaicPCS batching/ring-switching,
/// revealing nothing about intermediate witness values, hints, or private trace data.
///
/// **Trace-shape metadata note**: `log_cycles`, `muldiv` (`log_rows`), and active `precompiles`
/// (`*_log_rows`) are public structural shape parameters (`\lceil \log_2(\cdot) \rceil` buckets).
/// Applications requiring strict execution-length or precompile-count hiding should pad traces to
/// fixed power-of-two shapes or compress proofs via `RecursiveProver::wrap_leaf_zk_committed` /
/// `ContinuationRecursiveProver::compress_continuation_zk`, whose outer recursive statements hide
/// inner cycle counts and coprocessor activation shapes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MagnetarZkProof {
    pub log_cycles: usize,
    pub commitment: LigeritoCommitment,
    pub cm_zk_aux: Hash,
    pub zk_aux_log_m: usize,
    pub zk_num_rand_slots: usize,
    pub zk_num_prods: usize,
    pub sc_masked_inits: Vec<Gf128>,
    pub zk_products: Vec<BlindedProductProof>,
    pub virtual_spartan: VirtualSpartanProof,
    pub reg_twist: BinaryTwistProof,
    /// Blinded `[rs1_idx, rs2_idx, rd_idx]` bit-MLE evaluations at `(r_reg_idx_bit, r_reg_idx_cyc)`.
    pub reg_idx_evals: [Gf128; 3],
    pub reg_idx_bits_proof: AddrBitsProof,
    pub ram_twist: BinaryTwistProof,
    pub ram_addr_bits_proof: AddrBitsProof,
    pub shift_router: ShiftRouterProof,
    pub store_router: StoreRouterProof,
    pub muldiv: Option<MagnetarMulDivProof>,
    pub precompiles: Option<MagnetarPrecompilesProof>,
    pub bytecode_shout: BinaryShoutProof,
    pub rom_opening: Option<RomOpeningProof>,
    pub mosaic_zk_proof: MosaicZkSharedProof,
    pub zk_aux_proof: ZkSmallVectorProof,
}

impl MagnetarZkProof {
    /// Serialized proof size in bytes (`bincode`).
    pub fn serialized_size(&self) -> usize {
        bincode::serialized_size(self).unwrap_or(0) as usize
    }
}

/// Detailed per-stage prover timings in milliseconds.
#[derive(Clone, Debug, Default)]
pub struct MagnetarTimings {
    pub pack_ms: f64,
    pub commit_ms: f64,
    pub virtual_spartan_ms: f64,
    pub reg_twist_ms: f64,
    pub ram_twist_ms: f64,
    pub routers_ms: f64,
    pub muldiv_ms: f64,
    pub precompiles_ms: f64,
    pub bytecode_shout_ms: f64,
    pub mosaic_open_ms: f64,
    pub total_ms: f64,
}

/// Round `rom_addr_bits` up to a multiple of 4 (`4, 8, 12, 16, 20, 24`) for 16-way (`c=4`) Shout decomposition.
#[inline]
pub fn padded_bc_addr_bits(rom_addr_bits: usize) -> usize {
    ((rom_addr_bits.max(4) + 3) / 4) * 4
}

/// Canonical MosaicPCS component layout for Magnetar:
/// - `0..8`: 8 Direct CPU segments (`64 * T` bits each)
/// - `8`: `reg_inc` (`64 * T` bits)
/// - `9`: `ram_inc` (`64 * T` bits)
/// - `10..16`: 6 Register Twist one-hot components (`8 * T` bits each)
/// - `16 .. 16 + ram_d`: RAM Twist one-hot components (`16 * T` bits each)
/// - `16 + ram_d .. 16 + ram_d + bc_d`: Bytecode Shout one-hot components (`16 * T` bits each)
/// Maximum supported `log_cycles` (prevents shift overflows and guarantees `Ligerito` stays within `2^30` rows).
pub const MAX_LOG_CYCLES: usize = 28;

pub fn magnetar_mosaic_layout(
    log_cycles: usize,
    ram_addr_bits: usize,
    bc_addr_bits: usize,
    coproc: MagnetarCoprocLayout,
) -> Result<MosaicLayout, MagnetarError> {
    magnetar_mosaic_layout_inner(log_cycles, ram_addr_bits, bc_addr_bits, coproc, false)
}

/// Zero-Knowledge MosaicPCS layout reserving blinding tail rows for 120-bit ZK.
pub fn magnetar_mosaic_layout_zk(
    log_cycles: usize,
    ram_addr_bits: usize,
    bc_addr_bits: usize,
    coproc: MagnetarCoprocLayout,
) -> Result<MosaicLayout, MagnetarError> {
    magnetar_mosaic_layout_inner(log_cycles, ram_addr_bits, bc_addr_bits, coproc, true)
}

fn magnetar_mosaic_layout_inner(
    log_cycles: usize,
    ram_addr_bits: usize,
    bc_addr_bits: usize,
    coproc: MagnetarCoprocLayout,
    is_zk: bool,
) -> Result<MosaicLayout, MagnetarError> {
    if log_cycles < 4 || log_cycles > MAX_LOG_CYCLES {
        return Err(MagnetarError::InvalidParams("log_cycles must be in 4..=28"));
    }
    if ram_addr_bits == 0 || ram_addr_bits > 28 || ram_addr_bits % 4 != 0 {
        return Err(MagnetarError::InvalidParams(
            "ram_addr_bits must be a multiple of 4 in 4..=28",
        ));
    }
    if bc_addr_bits == 0 || bc_addr_bits > 24 || bc_addr_bits % 4 != 0 {
        return Err(MagnetarError::InvalidParams(
            "bc_addr_bits must be a multiple of 4 in 4..=24",
        ));
    }
    for opt in [
        coproc.muldiv_log_rows,
        coproc.sha256_log_rows,
        coproc.keccak_log_rows,
        coproc.gf128_log_rows,
        coproc.gf128_dot_log_rows,
        coproc.gf128_mul16_log_rows,
        coproc.mul32_8_log_rows,
        coproc.ntt_bfly8_log_rows,
        coproc.blake3_log_rows,
        coproc.uint256_log_rows,
        coproc.m31_mul8_log_rows,
        coproc.gfb254_mul_log_rows,
    ] {
        if let Some(l) = opt {
            if l < 4 || l > MAX_LOG_CYCLES {
                return Err(MagnetarError::InvalidParams(
                    "coprocessor log_rows must be in 4..=28",
                ));
            }
        }
    }
    if let Some(l) = coproc.mem_cont_log_rows {
        if l < MEM_CONT_MIN_LOG_ROWS || l > MAX_LOG_CYCLES {
            return Err(MagnetarError::InvalidParams(
                "mem_cont_log_rows must be in 3..=28",
            ));
        }
    }
    let ram_d = ram_addr_bits / 4;
    let bc_d = bc_addr_bits / 4;

    let mut log_bits = Vec::with_capacity(24 + 2 * ram_d + bc_d);
    for _ in 0..10 {
        log_bits.push(log_cycles + 6); // 8 direct segs + reg_inc + ram_inc
    }
    for _ in 0..6 {
        log_bits.push(log_cycles + 3); // 6 reg one-hot components (W = 8)
    }
    for _ in 0..ram_d {
        log_bits.push(log_cycles + 4); // RAM one-hot components (W = 16)
    }
    for _ in 0..bc_d {
        log_bits.push(log_cycles + 4); // Bytecode one-hot components (W = 16)
    }
    if coproc.has_bus_aux {
        log_bits.push(log_cycles + 6); // shared bus_aux
    }
    if let Some(l) = coproc.muldiv_log_rows {
        log_bits.push(l + MULDIV_ROW_LOG_BITS);
    }
    if let Some(l) = coproc.sha256_log_rows {
        log_bits.push(l + SHA256_ROW_LOG_BITS);
    }
    if let Some(l) = coproc.keccak_log_rows {
        log_bits.push(l + KECCAK_ROW_LOG_BITS);
    }
    if let Some(l) = coproc.gf128_log_rows {
        log_bits.push(l + GF128_ROW_LOG_BITS);
    }
    if let Some(l) = coproc.gf128_dot_log_rows {
        log_bits.push(l + GF128_DOT_ROW_LOG_BITS);
    }
    if let Some(l) = coproc.gf128_mul16_log_rows {
        log_bits.push(l + GF128_MUL16_ROW_LOG_BITS);
    }
    if let Some(l) = coproc.mul32_8_log_rows {
        log_bits.push(l + MUL32_8_ROW_LOG_BITS);
    }
    if let Some(l) = coproc.ntt_bfly8_log_rows {
        log_bits.push(l + NTT_BFLY8_ROW_LOG_BITS);
    }
    if let Some(l) = coproc.blake3_log_rows {
        log_bits.push(l + BLAKE3_ROW_LOG_BITS);
    }
    if let Some(l) = coproc.uint256_log_rows {
        log_bits.push(l + UINT256_ROW_LOG_BITS);
    }
    if let Some(l) = coproc.m31_mul8_log_rows {
        log_bits.push(l + M31_MUL8_ROW_LOG_BITS);
    }
    if let Some(l) = coproc.gfb254_mul_log_rows {
        log_bits.push(l + GFB254_MUL_ROW_LOG_BITS);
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
    Ok(if is_zk {
        MosaicLayout::from_log_bits_zk(&log_bits)?
    } else {
        MosaicLayout::from_log_bits(&log_bits)?
    })
}

/// Deterministic upper-bound `(num_rand_slots, num_prods)` budget for shared `ZkProverCtx` / `ZkVerifierCtx`.
/// Depends solely on public shape parameters (`n, ram_addr_bits, bc_addr_bits, coproc, layout_total_bits`).
pub fn zk_aux_budget(
    log_cycles: usize,
    ram_addr_bits: usize,
    bc_addr_bits: usize,
    coproc: MagnetarCoprocLayout,
    layout: &MosaicLayout,
) -> (usize, usize) {
    zk_aux_budget_with_ccs(log_cycles, ram_addr_bits, bc_addr_bits, coproc, &[], layout)
}

/// Deterministic upper-bound `(num_rand_slots, num_prods)` budget including optional custom CCS slots.
/// When `ccs_specs` is empty and `!coproc.has_custom_ccs()`, this is bit-for-bit identical to [`zk_aux_budget`].
pub fn zk_aux_budget_with_ccs(
    log_cycles: usize,
    ram_addr_bits: usize,
    bc_addr_bits: usize,
    coproc: MagnetarCoprocLayout,
    ccs_specs: &[DualCcsSpec],
    layout: &MosaicLayout,
) -> (usize, usize) {
    let n = log_cycles;
    let ram_d = ram_addr_bits / 4;
    let bc_d = bc_addr_bits / 4;

    // Base non-GP cost (VirtualSpartan + RegTwist/Idx + RamTwist/AB + Routers + Shout + RomOpen + DeltaLink + Mosaic + shared Ligerito sc_mask):
    // Exact per-n sumcheck mask coefficient is (69 + ram_d + bc_d).
    let mut rand = 448
        + (69 + ram_d + bc_d) * n
        + 3 * (ram_addr_bits + bc_addr_bits)
        + 3 * (layout.total_log_bits + 2 * layout.packed_log_len);
    let mut prods = 32 + 4 * ram_d + 4 * bc_d;

    let gp_cost = |l: usize| -> (usize, usize) { (2 * l * l + 4 * l + 24, l + 4) };

    if let Some(ml) = coproc.muldiv_log_rows {
        let (r, p) = gp_cost(n);
        rand += r;
        prods += p;
        let (r, p) = gp_cost(ml);
        rand += r;
        prods += p;
        rand += 4 * ml + 160;
        prods += 4;
    }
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
            let (r, p) = gp_cost(pl + in_b);
            rand += r;
            prods += p;
            let (r, p) = gp_cost(pl + out_b);
            rand += r;
            prods += p;
            rand += 4 * pl + 192;
            prods += 6;
        }
    }
    for (slot, entry) in coproc.custom_ccs.iter().enumerate() {
        if let Some((pl, _)) = entry {
            let tag = TAG_CUSTOM_CCS_BASE + slot as u64;
            if let Some(sp) = ccs_specs.iter().find(|s| s.tag == tag) {
                let (r, p) = ccs_coproc_zk_budget(sp, *pl);
                rand += r;
                prods += p + 2;
            }
        }
    }
    if coproc.sha256_log_rows.is_some()
        || coproc.keccak_log_rows.is_some()
        || coproc.gf128_log_rows.is_some()
        || coproc.gf128_dot_log_rows.is_some()
        || coproc.gf128_mul16_log_rows.is_some()
        || coproc.mul32_8_log_rows.is_some()
        || coproc.ntt_bfly8_log_rows.is_some()
        || coproc.blake3_log_rows.is_some()
        || coproc.uint256_log_rows.is_some()
        || coproc.m31_mul8_log_rows.is_some()
        || coproc.gfb254_mul_log_rows.is_some()
        || coproc.has_custom_ccs()
    {
        // CPU IN & OUT GPs + root combining products (up to 2 * (11 - 1) = 20 products)
        let (r, p) = gp_cost(n);
        rand += 2 * r;
        prods += 2 * p;
        prods += 20;
    }
    if let Some(mc_l) = coproc.mem_cont_log_rows {
        let (r, p) = gp_cost(mc_l);
        rand += 2 * r + (3 * ram_d + 24) * mc_l + (2 * ram_d + 6) * n + 16 * ram_d + 384;
        prods += 2 * p + 8 * ram_d + 24;
    }

    (rand, prods)
}

/// Bit arity of each preprocessed ROM row (`2^9 = 512` bits = 4 `Gf128` words).
pub const ROM_ROW_LOG_BITS: usize = 9;

/// Public succinct header for a Mosaic-committed `PreprocessedRom`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommittedRomHeader {
    pub rom_base: u64,
    pub ram_base: u64,
    pub ram_addr_bits: usize,
    pub entry_mpc: u32,
    pub halt_mpc: u32,
    pub trap_mpc: u32,
    pub rom_addr_bits: usize,
    pub precompile_cfg: PrecompileConfig,
    pub uses_muldiv: bool,
    pub rom_commitment: LigeritoCommitment,
    /// Canonical digest over `(custom_ccs_mask, custom_ccs_specs)` (`[0u8; 32]` when unused).
    #[serde(default)]
    pub ccs_specs_digest: [u8; 32],
}

impl CommittedRomHeader {
    #[inline]
    pub fn uses_precompiles(&self) -> bool {
        self.precompile_cfg.any_crypto()
    }

    #[inline]
    pub fn uses_bus_aux(&self) -> bool {
        self.uses_muldiv || self.precompile_cfg.any()
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if self.rom_addr_bits < 4 || self.rom_addr_bits > MAX_ROM_ADDR_BITS {
            return Err("invalid rom_addr_bits");
        }
        if self.ram_addr_bits == 0 || self.ram_addr_bits > 28 || self.ram_addr_bits % 4 != 0 {
            return Err("invalid ram_addr_bits");
        }
        if self.rom_base % 2 != 0 {
            return Err("rom_base must be 2-byte aligned");
        }
        let ram_bytes = 1u64 << (self.ram_addr_bits + 3);
        if self.ram_base & (ram_bytes - 1) != 0 {
            return Err("ram_base must be aligned to RAM byte size");
        }
        let rom_len = 1usize << self.rom_addr_bits;
        if (self.entry_mpc as usize) >= rom_len
            || (self.halt_mpc as usize) >= rom_len
            || (self.trap_mpc as usize) >= rom_len
        {
            return Err("entry/halt/trap mpc out of range");
        }
        if self.halt_mpc == self.trap_mpc {
            return Err("halt_mpc must differ from trap_mpc");
        }
        let bc_addr_bits = padded_bc_addr_bits(self.rom_addr_bits);
        let expected_packed_log_len = (bc_addr_bits + ROM_ROW_LOG_BITS) - 7;
        if self.rom_commitment.log_size != expected_packed_log_len {
            return Err("rom_commitment log_size mismatch");
        }
        Ok(())
    }
}

/// Prover-owned preprocessed ROM commitment + retained `MosaicCommitted` opening state.
#[derive(Clone)]
pub struct CommittedRom {
    pub header: CommittedRomHeader,
    pub committed: MosaicCommitted,
}

/// Pack one ROM row `(e, raw_dma)` into 512 bits (`[w0, w1, w2, w3]` `Gf128` words).
///
/// Layout:
/// - `w0` (`0..128`):   `0..64` `imm`, `64..128` `meta_lo` (`micro_pc` `64..96`, `fallthrough_mpc` `96..128`)
/// - `w1` (`128..256`): `128..192` `meta_hi` (`branch_mpc` `128..160`, `arch_first_u32` `160..192`),
///                      `192..224` `flags`, `224..230` `rs1`, `230..236` `rs2`, `236..242` `rd`,
///                      `242..246` `store_oh`, `246` `is_muldiv`, `247..256` zero
/// - `w2` (`256..384`): `256..272` `shift_lo`, `272..304` `shift_hi`,
///                      `304` `dma_in.en`, `305..310` `dma_in.tag` (5b), `310..317` `dma_in.beat` (7b),
///                      `317` `dma_out.en`, `318..323` `dma_out.tag` (5b), `323..330` `dma_out.beat` (7b),
///                      `330..384` zero
/// - `w3` (`384..512`): zero (reserved)
pub fn pack_rom_row_bits(e: &BytecodeEntry, raw_dma: u16) -> [Gf128; 4] {
    let w0 = (e.imm as u128) | ((e.meta_lo_word() as u128) << 64);
    let mut w1 = (e.meta_hi_word() as u128) | ((e.flags as u128) << 64);
    w1 |= ((e.rs1 & 0x3f) as u128) << 96;
    w1 |= ((e.rs2 & 0x3f) as u128) << 102;
    w1 |= ((e.rd & 0x3f) as u128) << 108;
    if let Some(h) = e.store_kind.one_hot_idx() {
        w1 |= 1u128 << (114 + h as usize);
    }
    if (e.flags & (1u32 << F_RD_MULDIV)) != 0 && raw_dma == 0 {
        w1 |= 1u128 << 118;
    }
    let mut w2 = 0u128;
    if let Some((lo_s, hi_s)) = e.shift_op.to_routing_pair(e.shift_amt) {
        w2 |= 1u128 << (lo_s as usize);
        w2 |= 1u128 << (16 + hi_s as usize);
    }
    if let Some((tag, is_out, beat)) = decode_dma_op(raw_dma) {
        if tag != TAG_HINT {
            assert!(tag < 32, "DMA precompile tag {} >= 32", tag);
            let base = if !is_out { 48usize } else { 61usize };
            w2 |= 1u128 << base;
            w2 |= (tag as u128) << (base + 1);
            w2 |= ((beat & 0x7f) as u128) << (base + 6);
        }
    }
    [Gf128(w0), Gf128(w1), Gf128(w2), Gf128::ZERO]
}

impl CommittedRom {
    /// Pre-commit once to `rom`'s 512-bit-per-row preprocessed lookup matrix.
    pub fn from_rom(rom: &PreprocessedRom) -> Result<Self, MagnetarError> {
        rom.validate().map_err(MagnetarError::InvalidParams)?;
        let bc_addr_bits = padded_bc_addr_bits(rom.rom_addr_bits);
        let k_rom = 1usize << bc_addr_bits;
        let layout = MosaicLayout::from_log_bits(&[bc_addr_bits + ROM_ROW_LOG_BITS])?;
        let mut packed = vec![Gf128::ZERO; layout.packed_len()];
        for k in 0..k_rom {
            let [w0, w1, w2, w3] =
                pack_rom_row_bits(&rom_entry_padded(rom, k), rom.dma_op(k as u32));
            packed[4 * k] = w0;
            packed[4 * k + 1] = w1;
            packed[4 * k + 2] = w2;
            packed[4 * k + 3] = w3;
        }
        let committed = commit_mosaic(layout, packed)?;
        let rom_commitment = committed.commitment();
        let header = CommittedRomHeader {
            rom_base: rom.rom_base,
            ram_base: rom.ram_base,
            ram_addr_bits: rom.ram_addr_bits,
            entry_mpc: rom.entry_mpc,
            halt_mpc: rom.halt_mpc,
            trap_mpc: rom.trap_mpc,
            rom_addr_bits: rom.rom_addr_bits,
            precompile_cfg: rom.precompile_cfg,
            uses_muldiv: rom.uses_muldiv(),
            rom_commitment,
            ccs_specs_digest: rom.ccs_specs_digest,
        };
        Ok(Self { header, committed })
    }
}

/// Deterministic SHA-256 digest of a [`CommittedRomHeader`].
pub fn committed_rom_digest(hdr: &CommittedRomHeader) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"magnetar-committed-rom-v2");
    h.update(hdr.rom_base.to_le_bytes());
    h.update(hdr.ram_base.to_le_bytes());
    h.update((hdr.ram_addr_bits as u64).to_le_bytes());
    h.update(hdr.entry_mpc.to_le_bytes());
    h.update(hdr.halt_mpc.to_le_bytes());
    h.update(hdr.trap_mpc.to_le_bytes());
    h.update((hdr.rom_addr_bits as u64).to_le_bytes());
    h.update([
        hdr.precompile_cfg.sha256 as u8,
        hdr.precompile_cfg.keccak as u8,
        hdr.precompile_cfg.gf128 as u8,
        hdr.precompile_cfg.gf128_dot as u8,
        hdr.precompile_cfg.hint as u8,
    ]);
    if hdr.precompile_cfg.gf128_mul16 {
        h.update(b"ext-gf128-mul16");
    }
    if hdr.precompile_cfg.mul32_8 {
        h.update(b"ext-mul32-8");
    }
    if hdr.precompile_cfg.ntt_bfly8 {
        h.update(b"ext-ntt-bfly8");
    }
    if hdr.precompile_cfg.blake3 {
        h.update(b"ext-blake3");
    }
    if hdr.precompile_cfg.uint256 {
        h.update(b"ext-uint256");
    }
    if hdr.precompile_cfg.m31_mul8 {
        h.update(b"ext-m31-mul8");
    }
    if hdr.precompile_cfg.gfb254_mul {
        h.update(b"ext-gfb254-mul");
    }
    if hdr.precompile_cfg.custom_ccs_mask != 0 {
        h.update(b"ext-custom-ccs");
        h.update(hdr.precompile_cfg.custom_ccs_mask.to_le_bytes());
        h.update(hdr.ccs_specs_digest);
    }
    h.update([hdr.uses_muldiv as u8]);
    h.update((hdr.rom_commitment.log_size as u64).to_le_bytes());
    h.update(hdr.rom_commitment.root);
    h.finalize().into()
}

/// Deterministic SHA-256 digest of the public `PreprocessedRom`.
pub fn rom_digest(rom: &PreprocessedRom) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"magnetar-rom-v2");
    h.update(rom.rom_base.to_le_bytes());
    h.update(rom.ram_base.to_le_bytes());
    h.update((rom.ram_addr_bits as u64).to_le_bytes());
    h.update(rom.entry_mpc.to_le_bytes());
    h.update(rom.halt_mpc.to_le_bytes());
    h.update(rom.trap_mpc.to_le_bytes());
    h.update((rom.entries.len() as u64).to_le_bytes());
    for e in &rom.entries {
        h.update(e.meta_lo_word().to_le_bytes());
        h.update(e.meta_hi_word().to_le_bytes());
        h.update(e.imm.to_le_bytes());
        h.update(e.flags.to_le_bytes());
        h.update([
            e.rs1,
            e.rs2,
            e.rd,
            e.shift_op as u8,
            e.shift_amt,
            e.store_kind as u8,
        ]);
    }
    if rom.dma_ops.iter().any(|&op| op != 0) {
        for &v in &rom.dma_ops {
            h.update(v.to_le_bytes());
        }
    }
    h.update([
        rom.precompile_cfg.sha256 as u8,
        rom.precompile_cfg.keccak as u8,
        rom.precompile_cfg.gf128 as u8,
        rom.precompile_cfg.gf128_dot as u8,
        rom.precompile_cfg.hint as u8,
    ]);
    if rom.precompile_cfg.gf128_mul16 {
        h.update(b"ext-gf128-mul16");
    }
    if rom.precompile_cfg.mul32_8 {
        h.update(b"ext-mul32-8");
    }
    if rom.precompile_cfg.ntt_bfly8 {
        h.update(b"ext-ntt-bfly8");
    }
    if rom.precompile_cfg.blake3 {
        h.update(b"ext-blake3");
    }
    if rom.precompile_cfg.uint256 {
        h.update(b"ext-uint256");
    }
    if rom.precompile_cfg.m31_mul8 {
        h.update(b"ext-m31-mul8");
    }
    if rom.precompile_cfg.gfb254_mul {
        h.update(b"ext-gfb254-mul");
    }
    if rom.precompile_cfg.custom_ccs_mask != 0 {
        h.update(b"ext-custom-ccs");
        h.update(rom.precompile_cfg.custom_ccs_mask.to_le_bytes());
        h.update(rom.ccs_specs_digest);
    }
    h.finalize().into()
}

/// Initialize the Fiat–Shamir transcript with the public statement.
fn init_magnetar_transcript(
    rom_digest_bytes: &[u8; 32],
    initial_ram_digest: &[u8; 32],
    log_cycles: usize,
    bc_addr_bits: usize,
    coproc: MagnetarCoprocLayout,
    segment_ctx_digest: Option<&[u8; 32]>,
) -> Transcript {
    let mut t = Transcript::new(b"magnetar-rv64i-v1");
    t.absorb_bytes(b"rom-digest", rom_digest_bytes);
    t.absorb_bytes(b"init-ram-digest", initial_ram_digest);
    t.absorb_u64(b"log-cycles", log_cycles as u64);
    t.absorb_u64(b"bc-addr-bits", bc_addr_bits as u64);
    t.absorb_u64(
        b"muldiv-log-rows",
        coproc.muldiv_log_rows.map_or(u64::MAX, |v| v as u64),
    );
    t.absorb_u64(
        b"sha256-log-rows",
        coproc.sha256_log_rows.map_or(u64::MAX, |v| v as u64),
    );
    t.absorb_u64(
        b"keccak-log-rows",
        coproc.keccak_log_rows.map_or(u64::MAX, |v| v as u64),
    );
    t.absorb_u64(
        b"gf128-log-rows",
        coproc.gf128_log_rows.map_or(u64::MAX, |v| v as u64),
    );
    t.absorb_u64(
        b"gf128-dot-log-rows",
        coproc.gf128_dot_log_rows.map_or(u64::MAX, |v| v as u64),
    );
    if let Some(gl) = coproc.gf128_mul16_log_rows {
        t.absorb_u64(b"gf128-mul16-log-rows", gl as u64);
    }
    if let Some(ml) = coproc.mul32_8_log_rows {
        t.absorb_u64(b"mul32-8-log-rows", ml as u64);
    }
    if let Some(nl) = coproc.ntt_bfly8_log_rows {
        t.absorb_u64(b"ntt-bfly8-log-rows", nl as u64);
    }
    if let Some(bl) = coproc.blake3_log_rows {
        t.absorb_u64(b"blake3-log-rows", bl as u64);
    }
    if let Some(ul) = coproc.uint256_log_rows {
        t.absorb_u64(b"uint256-log-rows", ul as u64);
    }
    if let Some(m31l) = coproc.m31_mul8_log_rows {
        t.absorb_u64(b"m31-mul8-log-rows", m31l as u64);
    }
    if let Some(gbl) = coproc.gfb254_mul_log_rows {
        t.absorb_u64(b"gfb254-mul-log-rows", gbl as u64);
    }
    for (slot, entry) in coproc.custom_ccs.iter().enumerate() {
        if let Some((log_rows, row_log_bits)) = entry {
            t.absorb_u64(b"ccs-slot", slot as u64);
            t.absorb_u64(b"ccs-log-rows", *log_rows as u64);
            t.absorb_u64(b"ccs-row-log-bits", *row_log_bits as u64);
        }
    }
    t.absorb_u64(
        b"mem-cont-log-rows",
        coproc.mem_cont_log_rows.map_or(u64::MAX, |v| v as u64),
    );
    if let Some(ctx) = segment_ctx_digest {
        t.absorb_bytes(b"seg-ctx", ctx);
    }
    t
}

#[inline]
fn eval_word_slice_at(words: &[u64], bus_lut: &ByteBitLut, eq_cyc: &[Gf128]) -> Gf128 {
    words
        .par_iter()
        .zip(eq_cyc.par_iter())
        .map(|(&w, &ew)| {
            if w == 0 {
                Gf128::ZERO
            } else {
                ew * bus_lut.eval_u64(w)
            }
        })
        .reduce(|| Gf128::ZERO, |a, b| a + b)
}

/// Helper: push a 64-bit word claim `(r_bit[0..6], r_j)` into `mosaic_claims`.
pub(crate) fn push_word_claim(
    claims: &mut Vec<BitClaim>,
    comp_id: usize,
    r_bit: &[Gf128],
    r_j: &[Gf128],
    value: Gf128,
) {
    let mut pt = Vec::with_capacity(r_bit.len() + r_j.len());
    pt.extend_from_slice(r_bit);
    pt.extend_from_slice(r_j);
    claims.push(BitClaim {
        comp_id,
        point: pt,
        value,
    });
}

/// Helper: push one-hot claims mapped to `base_comp_id + cl.comp_idx`.
pub(crate) fn push_onehot_claims(
    claims: &mut Vec<BitClaim>,
    base_comp_id: usize,
    oh: &[OneHotClaim],
) {
    for cl in oh {
        let mut pt = Vec::with_capacity(cl.r_u.len() + cl.r_j.len());
        pt.extend_from_slice(&cl.r_u);
        pt.extend_from_slice(&cl.r_j);
        claims.push(BitClaim {
            comp_id: base_comp_id + cl.comp_idx,
            point: pt,
            value: cl.value,
        });
    }
}

pub(crate) fn push_zk_word_claim(
    claims: &mut Vec<ZkBitClaim>,
    comp_id: usize,
    r_bit: &[Gf128],
    r_j: &[Gf128],
    value: ZkVal,
) {
    let mut pt = Vec::with_capacity(r_bit.len() + r_j.len());
    pt.extend_from_slice(r_bit);
    pt.extend_from_slice(r_j);
    claims.push(ZkBitClaim {
        comp_id,
        point: pt,
        value,
    });
}

pub(crate) fn push_zk_onehot_claims(
    claims: &mut Vec<ZkBitClaim>,
    base_comp_id: usize,
    oh: &[ZkOneHotClaim],
) {
    for cl in oh {
        let mut pt = Vec::with_capacity(cl.r_u.len() + cl.r_j.len());
        pt.extend_from_slice(&cl.r_u);
        pt.extend_from_slice(&cl.r_j);
        claims.push(ZkBitClaim {
            comp_id: base_comp_id + cl.comp_idx,
            point: pt,
            value: cl.value.clone(),
        });
    }
}

pub(crate) fn push_zk_verify_word_claim(
    claims: &mut Vec<ZkVerifyBitClaim>,
    comp_id: usize,
    r_bit: &[Gf128],
    r_j: &[Gf128],
    value_lin: ZkLinear,
) {
    let mut pt = Vec::with_capacity(r_bit.len() + r_j.len());
    pt.extend_from_slice(r_bit);
    pt.extend_from_slice(r_j);
    claims.push(ZkVerifyBitClaim {
        comp_id,
        point: pt,
        value_lin,
    });
}

pub(crate) fn push_zk_verify_onehot_claims(
    claims: &mut Vec<ZkVerifyBitClaim>,
    base_comp_id: usize,
    oh: &[ZkVerifyOneHotClaim],
) {
    for cl in oh {
        let mut pt = Vec::with_capacity(cl.r_u.len() + cl.r_j.len());
        pt.extend_from_slice(&cl.r_u);
        pt.extend_from_slice(&cl.r_j);
        claims.push(ZkVerifyBitClaim {
            comp_id: base_comp_id + cl.comp_idx,
            point: pt,
            value_lin: cl.value_lin.clone(),
        });
    }
}

/// Canonical ROM entry for index `k in 0..(1 << bc_addr_bits)`.
#[inline]
fn rom_entry_padded(rom: &PreprocessedRom, k: usize) -> BytecodeEntry {
    if k < rom.entries.len() {
        rom.entries[k]
    } else {
        BytecodeEntry {
            micro_pc: k as u32,
            fallthrough_mpc: rom.trap_mpc,
            branch_mpc: 0,
            arch_pc_half: 0,
            is_first_uop: false,
            rs1: 0,
            rs2: 0,
            rd: 0,
            imm: 0,
            flags: 0,
            shift_op: ShiftOp::None,
            shift_amt: 0,
            store_kind: StoreKind::None,
        }
    }
}

#[inline]
fn cycle_bits_vec(idx: usize, log_cycles: usize) -> Vec<Gf128> {
    (0..log_cycles)
        .map(|b| Gf128::from_bool(((idx >> b) & 1) != 0))
        .collect()
}

struct ShoutChallengeSpec {
    g0: Gf128,
    g2: Gf128,
    g5: Gf128,
    g6: Gf128,
    g8_opt: Option<Gf128>,
    pc_g_opt: Option<(Gf128, Gf128)>,
    has_pad_mpc: bool,
    eq6: Vec<Gf128>,
    eq5: Vec<Gf128>,
    eq3: Vec<Gf128>,
    eq_p32: Vec<Gf128>,
    eq_bnd: Vec<Gf128>,
    eq_hlo: Vec<Gf128>,
    eq_hhi: Vec<Gf128>,
    eq_hst: Vec<Gf128>,
    group_claims: Vec<Gf128>,
    r_js: Vec<Vec<Gf128>>,
}

#[allow(clippy::too_many_arguments)]
fn derive_shout_challenges(
    log_cycles: usize,
    vs: &VirtualSpartanClaims,
    r_reg_idx_bit: &[Gf128],
    r_reg_idx_cyc: &[Gf128],
    reg_idx_evals: &[Gf128; 3],
    sh: &ShiftRouterClaims,
    st: &StoreRouterClaims,
    muldiv_shout: Option<(&[Gf128], Gf128, Gf128)>,
    precompile_shout: Option<(&[Gf128], Gf128, Gf128, Gf128, &[Gf128], Gf128, Gf128, Gf128)>,
    transcript: &mut Transcript,
) -> ShoutChallengeSpec {
    let g0 = transcript.challenge_gf128();
    let g2 = transcript.challenge_gf128();
    let g5 = transcript.challenge_gf128();
    let g6 = transcript.challenge_gf128();

    let eq6 = eq_table(&vs.r_bit);
    let eq5 = eq_table(&vs.r_bit[0..5]);
    let eq3 = eq_table(r_reg_idx_bit);
    let (r_p32, _) = pack32_point_and_scale();
    let eq_p32 = eq_table(&r_p32);
    let eq_bnd = eq_table(&vs.r_boundary_bit);
    let eq_hlo = eq_table(&sh.r_hlo);
    let eq_hhi = eq_table(&sh.r_hhi);
    let eq_hst = eq_table(&st.r_h);

    let g0_2 = g0.square();
    let g0_3 = g0_2 * g0;
    let g5_2 = g5.square();

    let mut group_claims = vec![
        vs.bc_imm + g0 * vs.bc_meta_lo + g0_2 * vs.bc_meta_hi + g0_3 * vs.bc_flags,
        vs.pc_is_jalr_claim,
        vs.sh_micro_pc_claim + g2 * vs.sh_arch_first_claim,
        vs.init_mpc_claim,
        vs.final_mpc_claim,
        reg_idx_evals[0] + g5 * reg_idx_evals[1] + g5_2 * reg_idx_evals[2],
        sh.q_lo_claim + g6 * sh.q_hi_claim,
        st.q_st_claim,
    ];
    let mut r_js = vec![
        vs.r_cyc.clone(),
        vs.r_pc.clone(),
        vs.r_sh.clone(),
        vec![Gf128::ZERO; log_cycles],
        cycle_bits_vec(vs.final_mpc_cycle, log_cycles),
        r_reg_idx_cyc.to_vec(),
        sh.r_shift_cyc.clone(),
        st.r_st_cyc_out.clone(),
    ];

    let g8_opt = muldiv_shout.map(|(r_leaf_p, en_eval, op_eval)| {
        let g8 = transcript.challenge_gf128();
        group_claims.push(en_eval + g8 * op_eval);
        r_js.push(r_leaf_p.to_vec());
        g8
    });
    let pc_g_opt = precompile_shout.map(
        |(r_in_p, en_in, tag_in, beat_in, r_out_p, en_out, tag_out, beat_out)| {
            let g_in = transcript.challenge_gf128();
            let g_in_2 = g_in.square();
            let g_out = transcript.challenge_gf128();
            let g_out_2 = g_out.square();
            group_claims.push(en_in + g_in * tag_in + g_in_2 * beat_in);
            r_js.push(r_in_p.to_vec());
            group_claims.push(en_out + g_out * tag_out + g_out_2 * beat_out);
            r_js.push(r_out_p.to_vec());
            (g_in, g_out)
        },
    );
    let has_pad_mpc = if let Some((pad_cyc, pad_claim)) = vs.pad_mpc_claim {
        group_claims.push(pad_claim);
        r_js.push(cycle_bits_vec(pad_cyc, log_cycles));
        true
    } else {
        false
    };

    ShoutChallengeSpec {
        g0,
        g2,
        g5,
        g6,
        g8_opt,
        pc_g_opt,
        has_pad_mpc,
        eq6,
        eq5,
        eq3,
        eq_p32,
        eq_bnd,
        eq_hlo,
        eq_hhi,
        eq_hst,
        group_claims,
        r_js,
    }
}

fn build_rom_col_weights(
    spec: &ShoutChallengeSpec,
    lams: &[Gf128],
    group_fetch_evals: &[Gf128],
) -> Vec<Gf128> {
    let g_cnt = spec.group_claims.len();
    debug_assert_eq!(lams.len(), g_cnt);
    debug_assert_eq!(group_fetch_evals.len(), g_cnt);
    let mut c = Vec::with_capacity(g_cnt);
    for g in 0..g_cnt {
        c.push(lams[g] * group_fetch_evals[g]);
    }
    let mut w = vec![Gf128::ZERO; 1usize << ROM_ROW_LOG_BITS];
    let g0_2 = spec.g0.square();
    let g0_3 = g0_2 * spec.g0;
    let g5_2 = spec.g5.square();

    // g = 0: imm (0..64), meta_lo (64..128), meta_hi (128..192), flags (192..224)
    let c0 = c[0];
    let c0_g0 = c0 * spec.g0;
    let c0_g0_2 = c0 * g0_2;
    let c0_g0_3 = c0 * g0_3;
    for b in 0..64 {
        w[b] += c0 * spec.eq6[b];
        w[64 + b] += c0_g0 * spec.eq6[b];
        w[128 + b] += c0_g0_2 * spec.eq6[b];
    }
    for b in 0..32 {
        w[192 + b] += c0_g0_3 * spec.eq5[b];
    }

    // g = 1: is_jalr
    w[192 + F_IS_JALR] += c[1];

    // g = 2: sh_micro_pc (64..96) + g2 * arch_first_u32 (160..192)
    let c2 = c[2];
    let c2_g2 = c2 * spec.g2;
    for b in 0..32 {
        w[64 + b] += c2 * spec.eq_p32[b];
        w[160 + b] += c2_g2 * spec.eq_p32[b];
    }

    // g = 3, 4: init/final micro_pc (64..96)
    let mut c_bnd = c[3] + c[4];

    // g = 5: rs1 (224..230), rs2 (230..236), rd (236..242)
    let c5 = c[5];
    let c5_g5 = c5 * spec.g5;
    let c5_g5_2 = c5 * g5_2;
    for b in 0..6 {
        w[224 + b] += c5 * spec.eq3[b];
        w[230 + b] += c5_g5 * spec.eq3[b];
        w[236 + b] += c5_g5_2 * spec.eq3[b];
    }

    // g = 6: shift lo (256..272), hi (272..304)
    let c6 = c[6];
    let c6_g6 = c6 * spec.g6;
    for b in 0..16 {
        w[256 + b] += c6 * spec.eq_hlo[b];
    }
    for b in 0..32 {
        w[272 + b] += c6_g6 * spec.eq_hhi[b];
    }

    // g = 7: store kind (242..246)
    let c7 = c[7];
    for b in 0..4 {
        w[242 + b] += c7 * spec.eq_hst[b];
    }

    let mut next_g = 8usize;
    if let Some(g8) = spec.g8_opt {
        let c8 = c[next_g];
        next_g += 1;
        let c8_g8 = c8 * g8;
        w[246] += c8;
        for j in 0..4 {
            w[128 + j] += c8_g8.mul_u64(1u64 << j);
        }
    }
    if let Some((g_in, g_out)) = spec.pc_g_opt {
        let cin = c[next_g];
        let cout = c[next_g + 1];
        next_g += 2;
        let cin_g1 = cin * g_in;
        let cin_g2 = cin * g_in.square();
        w[304] += cin;
        for j in 0..5 {
            w[305 + j] += cin_g1.mul_u64(1u64 << j);
        }
        for j in 0..7 {
            w[310 + j] += cin_g2.mul_u64(1u64 << j);
        }
        let cout_g1 = cout * g_out;
        let cout_g2 = cout * g_out.square();
        w[317] += cout;
        for j in 0..5 {
            w[318 + j] += cout_g1.mul_u64(1u64 << j);
        }
        for j in 0..7 {
            w[323 + j] += cout_g2.mul_u64(1u64 << j);
        }
    }
    if spec.has_pad_mpc {
        c_bnd += c[next_g];
    }
    for b in 0..32 {
        w[64 + b] += c_bnd * spec.eq_bnd[b];
    }
    w
}

/// Evaluate `col_evals[col] = sum_k eq_k[k] * R[k][col]` for all 512 columns using
/// L1-resident 4-bit nibble buckets (ZERO field multiplications! Word 3 is identically zero).
fn compute_rom_col_evals(packed: &[Gf128], eq_k: &[Gf128]) -> Vec<Gf128> {
    let k_rom = eq_k.len();
    debug_assert!(packed.len() >= 4 * k_rom);
    let mut b0 = [[Gf128::ZERO; 16]; 32];
    let mut b1 = [[Gf128::ZERO; 16]; 32];
    let mut b2 = [[Gf128::ZERO; 16]; 32];
    for (k, &ek) in eq_k.iter().enumerate() {
        if ek.is_zero() {
            continue;
        }
        let w0 = packed[4 * k].0;
        if w0 != 0 {
            for nib in 0..32 {
                let d = ((w0 >> (nib * 4)) & 0xf) as usize;
                if d != 0 {
                    b0[nib][d] += ek;
                }
            }
        }
        let w1 = packed[4 * k + 1].0;
        if w1 != 0 {
            for nib in 0..32 {
                let d = ((w1 >> (nib * 4)) & 0xf) as usize;
                if d != 0 {
                    b1[nib][d] += ek;
                }
            }
        }
        let w2 = packed[4 * k + 2].0;
        if w2 != 0 {
            for nib in 0..32 {
                let d = ((w2 >> (nib * 4)) & 0xf) as usize;
                if d != 0 {
                    b2[nib][d] += ek;
                }
            }
        }
    }
    let mut out = vec![Gf128::ZERO; 1usize << ROM_ROW_LOG_BITS];
    for nib in 0..32 {
        for bit in 0..4 {
            let mut acc0 = Gf128::ZERO;
            let mut acc1 = Gf128::ZERO;
            let mut acc2 = Gf128::ZERO;
            for d in 1..16 {
                if ((d >> bit) & 1) != 0 {
                    acc0 += b0[nib][d];
                    acc1 += b1[nib][d];
                    acc2 += b2[nib][d];
                }
            }
            out[nib * 4 + bit] = acc0;
            out[128 + nib * 4 + bit] = acc1;
            out[256 + nib * 4 + bit] = acc2;
        }
    }
    out
}

/// Build the batched `ShoutGroup`s deterministically from the public `rom` and
/// claims produced by Steps 2, 3, and 5 (identical on Prover and Inline Verifier!).
fn build_shout_groups(
    rom: &PreprocessedRom,
    bc_addr_bits: usize,
    spec: &ShoutChallengeSpec,
    has_muldiv: bool,
    has_precompiles: bool,
) -> Vec<ShoutGroup> {
    let k_rom = 1usize << bc_addr_bits;
    let lut6 = ByteBitLut::from_weights(&spec.eq6);
    let (r_p32, _) = pack32_point_and_scale();
    let eval_u32_eq5 = |v: u32| -> Gf128 {
        let mut acc = Gf128::ZERO;
        let mut m = v;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            m &= m - 1;
            acc += spec.eq5[b];
        }
        acc
    };
    let eval_u8_eq3 = |v: u8| -> Gf128 {
        let mut acc = Gf128::ZERO;
        for b in 0..REG_ADDR_BITS {
            if ((v >> b) & 1) != 0 {
                acc += spec.eq3[b];
            }
        }
        acc
    };

    let mut t0 = Vec::with_capacity(k_rom);
    let mut t1 = Vec::with_capacity(k_rom);
    let mut t2 = Vec::with_capacity(k_rom);
    let mut t34 = Vec::with_capacity(k_rom);
    let mut t5 = Vec::with_capacity(k_rom);
    let mut t6 = Vec::with_capacity(k_rom);
    let mut t7 = Vec::with_capacity(k_rom);

    let g0_2 = spec.g0.square();
    let g0_3 = g0_2 * spec.g0;
    let g5_2 = spec.g5.square();

    for k in 0..k_rom {
        let e = rom_entry_padded(rom, k);
        let meta_lo = e.meta_lo_word();
        let meta_hi = e.meta_hi_word();
        t0.push(
            lut6.eval_u64(e.imm)
                + spec.g0 * lut6.eval_u64(meta_lo)
                + g0_2 * lut6.eval_u64(meta_hi)
                + g0_3 * eval_u32_eq5(e.flags),
        );
        t1.push(Gf128::from_bool(((e.flags >> F_IS_JALR) & 1) != 0));
        t2.push(
            mle_u32_bits(e.micro_pc, &r_p32) + spec.g2 * mle_u32_bits(e.arch_first_u32(), &r_p32),
        );
        let mut t34_k = Gf128::ZERO;
        let mut m = e.micro_pc;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            m &= m - 1;
            t34_k += spec.eq_bnd[b];
        }
        t34.push(t34_k);
        t5.push(eval_u8_eq3(e.rs1) + spec.g5 * eval_u8_eq3(e.rs2) + g5_2 * eval_u8_eq3(e.rd));
        t6.push(
            rom_q_lo_val(e.shift_op, e.shift_amt, &spec.eq_hlo)
                + spec.g6 * rom_q_hi_val(e.shift_op, e.shift_amt, &spec.eq_hhi),
        );
        t7.push(rom_q_st_val(e.store_kind, &spec.eq_hst));
    }

    let t_pad = if spec.has_pad_mpc {
        Some(t34.clone())
    } else {
        None
    };
    let mut groups = vec![
        ShoutGroup {
            r_j: spec.r_js[0].clone(),
            val_table: t0,
            claim: spec.group_claims[0],
        },
        ShoutGroup {
            r_j: spec.r_js[1].clone(),
            val_table: t1,
            claim: spec.group_claims[1],
        },
        ShoutGroup {
            r_j: spec.r_js[2].clone(),
            val_table: t2,
            claim: spec.group_claims[2],
        },
        ShoutGroup {
            r_j: spec.r_js[3].clone(),
            val_table: t34.clone(),
            claim: spec.group_claims[3],
        },
        ShoutGroup {
            r_j: spec.r_js[4].clone(),
            val_table: t34,
            claim: spec.group_claims[4],
        },
        ShoutGroup {
            r_j: spec.r_js[5].clone(),
            val_table: t5,
            claim: spec.group_claims[5],
        },
        ShoutGroup {
            r_j: spec.r_js[6].clone(),
            val_table: t6,
            claim: spec.group_claims[6],
        },
        ShoutGroup {
            r_j: spec.r_js[7].clone(),
            val_table: t7,
            claim: spec.group_claims[7],
        },
    ];
    let mut next_g = 8usize;
    if has_muldiv {
        let g8 = spec.g8_opt.unwrap();
        let mut t8 = Vec::with_capacity(k_rom);
        for k in 0..k_rom {
            let e = rom_entry_padded(rom, k);
            let en_k = ((e.flags >> F_RD_MULDIV) & 1) != 0 && rom.dma_op(k as u32) == 0;
            let op_k = (e.branch_mpc & 0xf) as u64;
            t8.push(Gf128::from_bool(en_k) + g8.mul_u64(op_k));
        }
        groups.push(ShoutGroup {
            r_j: spec.r_js[next_g].clone(),
            val_table: t8,
            claim: spec.group_claims[next_g],
        });
        next_g += 1;
    }
    if has_precompiles {
        let (g_in, g_out) = spec.pc_g_opt.unwrap();
        let g_in_2 = g_in.square();
        let g_out_2 = g_out.square();
        let mut t_in = Vec::with_capacity(k_rom);
        let mut t_out = Vec::with_capacity(k_rom);
        for k in 0..k_rom {
            if let Some((tag, is_out, beat)) = decode_dma_op(rom.dma_op(k as u32)) {
                if tag == TAG_HINT {
                    t_in.push(Gf128::ZERO);
                    t_out.push(Gf128::ZERO);
                } else if !is_out {
                    t_in.push(Gf128::ONE + g_in.mul_u64(tag) + g_in_2.mul_u64(beat as u64));
                    t_out.push(Gf128::ZERO);
                } else {
                    t_in.push(Gf128::ZERO);
                    t_out.push(Gf128::ONE + g_out.mul_u64(tag) + g_out_2.mul_u64(beat as u64));
                }
            } else {
                t_in.push(Gf128::ZERO);
                t_out.push(Gf128::ZERO);
            }
        }
        groups.push(ShoutGroup {
            r_j: spec.r_js[next_g].clone(),
            val_table: t_in,
            claim: spec.group_claims[next_g],
        });
        groups.push(ShoutGroup {
            r_j: spec.r_js[next_g + 1].clone(),
            val_table: t_out,
            claim: spec.group_claims[next_g + 1],
        });
        next_g += 2;
    }
    if let Some(tp) = t_pad {
        groups.push(ShoutGroup {
            r_j: spec.r_js[next_g].clone(),
            val_table: tp,
            claim: spec.group_claims[next_g],
        });
    }
    groups
}

/// Shared deterministic component ID assignment matching `magnetar_mosaic_layout`.
struct MagnetarCompIds {
    bus_aux: usize,
    muldiv: Option<usize>,
    sha256: Option<usize>,
    keccak: Option<usize>,
    gf128: Option<usize>,
    gf128_dot: Option<usize>,
    gf128_mul16: Option<usize>,
    mul32_8: Option<usize>,
    ntt_bfly8: Option<usize>,
    blake3: Option<usize>,
    uint256: Option<usize>,
    m31_mul8: Option<usize>,
    gfb254_mul: Option<usize>,
    custom_ccs: [Option<usize>; MAX_CUSTOM_CCS_SLOTS],
    mem_words: Option<usize>,
    mem_oh_base: Option<usize>,
}

fn compute_coproc_comp_ids(
    coproc: MagnetarCoprocLayout,
    ram_d: usize,
    bc_d: usize,
) -> MagnetarCompIds {
    let bus_aux = 16 + ram_d + bc_d;
    let mut next_comp = bus_aux + usize::from(coproc.has_bus_aux);
    let muldiv = coproc.muldiv_log_rows.map(|_| {
        let id = next_comp;
        next_comp += 1;
        id
    });
    let sha256 = coproc.sha256_log_rows.map(|_| {
        let id = next_comp;
        next_comp += 1;
        id
    });
    let keccak = coproc.keccak_log_rows.map(|_| {
        let id = next_comp;
        next_comp += 1;
        id
    });
    let gf128 = coproc.gf128_log_rows.map(|_| {
        let id = next_comp;
        next_comp += 1;
        id
    });
    let gf128_dot = coproc.gf128_dot_log_rows.map(|_| {
        let id = next_comp;
        next_comp += 1;
        id
    });
    let gf128_mul16 = coproc.gf128_mul16_log_rows.map(|_| {
        let id = next_comp;
        next_comp += 1;
        id
    });
    let mul32_8 = coproc.mul32_8_log_rows.map(|_| {
        let id = next_comp;
        next_comp += 1;
        id
    });
    let ntt_bfly8 = coproc.ntt_bfly8_log_rows.map(|_| {
        let id = next_comp;
        next_comp += 1;
        id
    });
    let blake3 = coproc.blake3_log_rows.map(|_| {
        let id = next_comp;
        next_comp += 1;
        id
    });
    let uint256 = coproc.uint256_log_rows.map(|_| {
        let id = next_comp;
        next_comp += 1;
        id
    });
    let m31_mul8 = coproc.m31_mul8_log_rows.map(|_| {
        let id = next_comp;
        next_comp += 1;
        id
    });
    let gfb254_mul = coproc.gfb254_mul_log_rows.map(|_| {
        let id = next_comp;
        next_comp += 1;
        id
    });
    let mut custom_ccs = [None; MAX_CUSTOM_CCS_SLOTS];
    for (slot, entry) in coproc.custom_ccs.iter().enumerate() {
        if entry.is_some() {
            custom_ccs[slot] = Some(next_comp);
            next_comp += 1;
        }
    }
    let mem_words = coproc.mem_cont_log_rows.map(|_| {
        let id = next_comp;
        next_comp += 1;
        id
    });
    let mem_oh_base = coproc.mem_cont_log_rows.map(|_| {
        let id = next_comp;
        next_comp += ram_d;
        id
    });
    MagnetarCompIds {
        bus_aux,
        muldiv,
        sha256,
        keccak,
        gf128,
        gf128_dot,
        gf128_mul16,
        mul32_8,
        ntt_bfly8,
        blake3,
        uint256,
        m31_mul8,
        gfb254_mul,
        custom_ccs,
        mem_words,
        mem_oh_base,
    }
}

pub(crate) struct MagnetarCommittedSegment {
    pub log_cycles: usize,
    pub ram_addr_bits: usize,
    pub bc_addr_bits: usize,
    pub coproc_layout: MagnetarCoprocLayout,
    pub comp_bus_aux: usize,
    pub comp_muldiv: Option<usize>,
    pub comp_sha256: Option<usize>,
    pub comp_keccak: Option<usize>,
    pub comp_gf128: Option<usize>,
    pub comp_gf128_dot: Option<usize>,
    pub comp_gf128_mul16: Option<usize>,
    pub comp_mul32_8: Option<usize>,
    pub comp_ntt_bfly8: Option<usize>,
    pub comp_blake3: Option<usize>,
    pub comp_uint256: Option<usize>,
    pub comp_m31_mul8: Option<usize>,
    pub comp_gfb254_mul: Option<usize>,
    pub comp_custom_ccs: [Option<usize>; MAX_CUSTOM_CCS_SLOTS],
    pub comp_mem_words: Option<usize>,
    pub comp_mem_oh_base: Option<usize>,
    pub t_start: Instant,
    pub timings: MagnetarTimings,
    pub trace: CompactTrace,
    pub layout: MosaicLayout,
    pub committed: MosaicCommitted,
    pub commitment: LigeritoCommitment,
    pub md_rows: Option<Vec<[u64; 256]>>,
    pub sha_spec: Option<&'static crate::precompile::CoprocSpec>,
    pub sha_flat: Option<Vec<u64>>,
    pub kec_spec: Option<&'static crate::precompile::CoprocSpec>,
    pub kec_flat: Option<Vec<u64>>,
    pub gf_spec: Option<&'static crate::precompile::CoprocSpec>,
    pub gf_flat: Option<Vec<u64>>,
    pub gf_dot_spec: Option<&'static crate::precompile::CoprocSpec>,
    pub gf_dot_flat: Option<Vec<u64>>,
    pub gf_mul16_spec: Option<&'static crate::precompile::CoprocSpec>,
    pub gf_mul16_flat: Option<Vec<u64>>,
    pub mul32_8_spec: Option<&'static crate::precompile::CoprocSpec>,
    pub mul32_8_flat: Option<Vec<u64>>,
    pub ntt_bfly8_spec: Option<&'static crate::precompile::CoprocSpec>,
    pub ntt_bfly8_flat: Option<Vec<u64>>,
    pub blake3_spec: Option<&'static crate::precompile::CoprocSpec>,
    pub blake3_flat: Option<Vec<u64>>,
    pub uint256_spec: Option<&'static crate::precompile::CoprocSpec>,
    pub uint256_flat: Option<Vec<u64>>,
    pub m31_mul8_spec: Option<&'static crate::precompile::CoprocSpec>,
    pub m31_mul8_flat: Option<Vec<u64>>,
    pub gfb254_mul_spec: Option<&'static crate::precompile::CoprocSpec>,
    pub gfb254_mul_flat: Option<Vec<u64>>,
    pub custom_ccs_flats: Vec<(u8, Vec<u64>)>,
}

pub(crate) struct MagnetarSegmentPrepared {
    pub log_cycles: usize,
    pub t_start: Instant,
    pub timings: MagnetarTimings,
    pub committed: MosaicCommitted,
    pub commitment: LigeritoCommitment,
    pub mosaic_claims: Vec<BitClaim>,
    pub transcript: Transcript,
    pub ram_r_bit: Vec<Gf128>,
    pub ram_r_k: Vec<Gf128>,
    pub ram_m0_eval: Gf128,
    pub comp_mem_words: Option<usize>,
    pub comp_mem_oh_base: Option<usize>,
    pub reg_wa_digits: Vec<Vec<u8>>,
    pub ram_digits: Vec<Vec<u8>>,
    pub ram_addr: Vec<u32>,
    pub reg_inc: Vec<u64>,
    pub ram_inc: Vec<u64>,
    pub vs_proof: VirtualSpartanProof,
    pub reg_twist: BinaryTwistProof,
    pub reg_idx_evals: [Gf128; 3],
    pub reg_idx_bits_proof: AddrBitsProof,
    pub ram_twist: BinaryTwistProof,
    pub ram_addr_bits_proof: AddrBitsProof,
    pub shift_router: ShiftRouterProof,
    pub store_router: StoreRouterProof,
    pub muldiv: Option<MagnetarMulDivProof>,
    pub precompiles: Option<MagnetarPrecompilesProof>,
    pub bytecode_shout: BinaryShoutProof,
    pub rom_opening: Option<RomOpeningProof>,
}

pub(crate) fn finish_magnetar_open(
    mut prep: MagnetarSegmentPrepared,
) -> Result<(MagnetarProof, MagnetarTimings), MagnetarError> {
    let t_open = Instant::now();
    let mosaic_proof = open_mosaic(prep.committed, &prep.mosaic_claims, &mut prep.transcript)?;
    prep.timings.mosaic_open_ms = t_open.elapsed().as_secs_f64() * 1e3;
    prep.timings.total_ms = prep.t_start.elapsed().as_secs_f64() * 1e3;

    let proof = MagnetarProof {
        log_cycles: prep.log_cycles,
        commitment: prep.commitment,
        virtual_spartan: prep.vs_proof,
        reg_twist: prep.reg_twist,
        reg_idx_evals: prep.reg_idx_evals,
        reg_idx_bits_proof: prep.reg_idx_bits_proof,
        ram_twist: prep.ram_twist,
        ram_addr_bits_proof: prep.ram_addr_bits_proof,
        shift_router: prep.shift_router,
        store_router: prep.store_router,
        muldiv: prep.muldiv,
        precompiles: prep.precompiles,
        bytecode_shout: prep.bytecode_shout,
        rom_opening: prep.rom_opening,
        mosaic_proof,
    };
    Ok((proof, prep.timings))
}

/// End-to-end prover using a pre-committed `CommittedRom` (producing a succinct `RomOpeningProof`).
pub(crate) struct MagnetarZkPrepared {
    pub log_cycles: usize,
    pub t_start: Instant,
    pub timings: MagnetarTimings,
    pub committed: MosaicCommitted,
    pub commitment: LigeritoCommitment,
    pub cm_zk_aux: Hash,
    pub zk_aux_log_m: usize,
    pub zk_num_rand_slots: usize,
    pub zk_num_prods: usize,
    pub zk: ZkProverCtx,
    pub rng: ZkRng,
    pub mosaic_claims: Vec<ZkBitClaim>,
    pub transcript: Transcript,
    #[allow(dead_code)]
    pub ram_r_bit: Vec<Gf128>,
    #[allow(dead_code)]
    pub ram_r_k: Vec<Gf128>,
    #[allow(dead_code)]
    pub ram_m0_eval: Gf128,
    #[allow(dead_code)]
    pub ram_m0_blinded: Option<(Gf128, ZkVal)>,
    #[allow(dead_code)]
    pub comp_mem_words: Option<usize>,
    #[allow(dead_code)]
    pub comp_mem_oh_base: Option<usize>,
    pub reg_wa_digits: Vec<Vec<u8>>,
    #[allow(dead_code)]
    pub ram_digits: Vec<Vec<u8>>,
    #[allow(dead_code)]
    pub ram_addr: Vec<u32>,
    pub reg_inc: Vec<u64>,
    #[allow(dead_code)]
    pub ram_inc: Vec<u64>,
    pub vs_proof: VirtualSpartanProof,
    pub reg_twist: BinaryTwistProof,
    pub reg_idx_evals: [Gf128; 3],
    pub reg_idx_bits_proof: AddrBitsProof,
    pub ram_twist: BinaryTwistProof,
    pub ram_addr_bits_proof: AddrBitsProof,
    pub shift_router: ShiftRouterProof,
    pub store_router: StoreRouterProof,
    pub muldiv: Option<MagnetarMulDivProof>,
    pub precompiles: Option<MagnetarPrecompilesProof>,
    pub bytecode_shout: BinaryShoutProof,
    pub rom_opening: Option<RomOpeningProof>,
}

pub(crate) fn finish_magnetar_open_zk(
    mut prep: MagnetarZkPrepared,
) -> Result<(MagnetarZkProof, MagnetarTimings), MagnetarError> {
    let t_open = Instant::now();
    let mosaic_zk_proof = open_mosaic_zk_with_ctx(
        prep.committed,
        &prep.mosaic_claims,
        &mut prep.zk,
        &mut prep.rng,
        &mut prep.transcript,
    )?;
    let (sc_masked_inits, zk_products, zk_aux_proof) =
        prep.zk.finish(&mut prep.rng, &mut prep.transcript);
    prep.timings.mosaic_open_ms = t_open.elapsed().as_secs_f64() * 1e3;
    prep.timings.total_ms = prep.t_start.elapsed().as_secs_f64() * 1e3;
    if std::env::var_os("MAGNETAR_PROFILE_ALL").is_some() {
        let tm = &prep.timings;
        eprintln!(
            "  [magnetar_zk n={}] pack={:.1}ms commit={:.1}ms vs={:.1}ms reg={:.1}ms ram={:.1}ms rt={:.1}ms md={:.1}ms pc={:.1}ms shout={:.1}ms mosaic_open={:.1}ms total={:.1}ms",
            prep.log_cycles,
            tm.pack_ms,
            tm.commit_ms,
            tm.virtual_spartan_ms,
            tm.reg_twist_ms,
            tm.ram_twist_ms,
            tm.routers_ms,
            tm.muldiv_ms,
            tm.precompiles_ms,
            tm.bytecode_shout_ms,
            tm.mosaic_open_ms,
            tm.total_ms,
        );
    }

    let proof = MagnetarZkProof {
        log_cycles: prep.log_cycles,
        commitment: prep.commitment,
        cm_zk_aux: prep.cm_zk_aux,
        zk_aux_log_m: prep.zk_aux_log_m,
        zk_num_rand_slots: prep.zk_num_rand_slots,
        zk_num_prods: prep.zk_num_prods,
        sc_masked_inits,
        zk_products,
        virtual_spartan: prep.vs_proof,
        reg_twist: prep.reg_twist,
        reg_idx_evals: prep.reg_idx_evals,
        reg_idx_bits_proof: prep.reg_idx_bits_proof,
        ram_twist: prep.ram_twist,
        ram_addr_bits_proof: prep.ram_addr_bits_proof,
        shift_router: prep.shift_router,
        store_router: prep.store_router,
        muldiv: prep.muldiv,
        precompiles: prep.precompiles,
        bytecode_shout: prep.bytecode_shout,
        rom_opening: prep.rom_opening,
        mosaic_zk_proof,
        zk_aux_proof,
    };
    Ok((proof, prep.timings))
}

/// End-to-end 120-bit Zero-Knowledge Magnetar prover using a pre-committed `CommittedRom`.
pub fn prove_magnetar_zk_with_rom(
    rom: &PreprocessedRom,
    committed_rom: &CommittedRom,
    trace: CompactTrace,
    r1cs: Option<&DualCpuR1cs>,
    rng: &mut ZkRng,
) -> Result<(MagnetarZkProof, MagnetarTimings), MagnetarError> {
    let bounds = VirtualSpartanBoundaries {
        init_mpc: rom.entry_mpc,
        final_mpc: rom.halt_mpc,
        next_after_end: None,
        active_pad: None,
    };
    let empty_regs = SparseInitialRam::new();
    trace
        .initial_ram
        .validate(rom.ram_addr_bits)
        .map_err(MagnetarError::InvalidParams)?;
    let ram_digest = trace.initial_ram.digest(rom.ram_addr_bits);
    let seg = commit_magnetar_segment_zk(rom, trace, None, rng)?;
    let prep = prove_magnetar_committed_zk_with_rom_commitment(
        rom,
        Some(committed_rom),
        seg,
        bounds,
        &empty_regs,
        &ram_digest,
        None,
        None,
        false,
        r1cs,
        rng,
    )?;
    finish_magnetar_open_zk(prep)
}

/// End-to-end 120-bit Zero-Knowledge Magnetar RV64IM zkVM Prover (`ZkMode::Standard`).
pub fn prove_magnetar_zk(
    rom: &PreprocessedRom,
    trace: CompactTrace,
    r1cs: Option<&DualCpuR1cs>,
    rng: &mut ZkRng,
) -> Result<(MagnetarZkProof, MagnetarTimings), MagnetarError> {
    let bounds = VirtualSpartanBoundaries {
        init_mpc: rom.entry_mpc,
        final_mpc: rom.halt_mpc,
        next_after_end: None,
        active_pad: None,
    };
    let empty_regs = SparseInitialRam::new();
    trace
        .initial_ram
        .validate(rom.ram_addr_bits)
        .map_err(MagnetarError::InvalidParams)?;
    let ram_digest = trace.initial_ram.digest(rom.ram_addr_bits);
    let seg = commit_magnetar_segment_zk(rom, trace, None, rng)?;
    let prep = prove_magnetar_committed_zk(
        rom,
        seg,
        bounds,
        &empty_regs,
        &ram_digest,
        None,
        None,
        false,
        r1cs,
        rng,
    )?;
    finish_magnetar_open_zk(prep)
}

pub fn prove_magnetar_with_rom(
    rom: &PreprocessedRom,
    committed_rom: &CommittedRom,
    trace: CompactTrace,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<(MagnetarProof, MagnetarTimings), MagnetarError> {
    let bounds = VirtualSpartanBoundaries {
        init_mpc: rom.entry_mpc,
        final_mpc: rom.halt_mpc,
        next_after_end: None,
        active_pad: None,
    };
    let empty_regs = SparseInitialRam::new();
    trace
        .initial_ram
        .validate(rom.ram_addr_bits)
        .map_err(MagnetarError::InvalidParams)?;
    let ram_digest = trace.initial_ram.digest(rom.ram_addr_bits);
    let seg = commit_magnetar_segment(rom, trace, None)?;
    let prep = prove_magnetar_committed_with_rom_commitment(
        rom,
        Some(committed_rom),
        seg,
        bounds,
        &empty_regs,
        &ram_digest,
        None,
        None,
        false,
        r1cs,
    )?;
    finish_magnetar_open(prep)
}

/// End-to-end Magnetar RV64I Prover (Construction 3, Paper §5.5)!
///
/// Consumes `trace` so its memory (~56 B/cycle) is freed BEFORE `open_mosaic`,
/// minimizing peak RSS at large trace lengths (`2^20`–`2^22`)!
pub fn prove_magnetar(
    rom: &PreprocessedRom,
    trace: CompactTrace,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<(MagnetarProof, MagnetarTimings), MagnetarError> {
    let bounds = VirtualSpartanBoundaries {
        init_mpc: rom.entry_mpc,
        final_mpc: rom.halt_mpc,
        next_after_end: None,
        active_pad: None,
    };
    let empty_regs = SparseInitialRam::new();
    trace
        .initial_ram
        .validate(rom.ram_addr_bits)
        .map_err(MagnetarError::InvalidParams)?;
    let ram_digest = trace.initial_ram.digest(rom.ram_addr_bits);
    let seg = commit_magnetar_segment(rom, trace, None)?;
    let prep = prove_magnetar_committed(
        rom,
        seg,
        bounds,
        &empty_regs,
        &ram_digest,
        None,
        None,
        false,
        r1cs,
    )?;
    finish_magnetar_open(prep)
}

/// Pass 1 of Magnetar prover: pack all CPU/Twist/Shout/Coprocessor/MemCont bits into
/// `P_G` and commit via Mosaic/Ligerito (touches ZERO Fiat-Shamir challenges).
pub(crate) fn commit_magnetar_segment(
    rom: &PreprocessedRom,
    trace: CompactTrace,
    mem_cont: Option<&MemTableWitness>,
) -> Result<MagnetarCommittedSegment, MagnetarError> {
    commit_magnetar_segment_inner(rom, trace, mem_cont, None)
}

/// Zero-Knowledge Pass 1 of Magnetar prover: uses ZK Mosaic layout + blinds `P_G` with `rng`.
pub(crate) fn commit_magnetar_segment_zk(
    rom: &PreprocessedRom,
    trace: CompactTrace,
    mem_cont: Option<&MemTableWitness>,
    rng: &mut ZkRng,
) -> Result<MagnetarCommittedSegment, MagnetarError> {
    commit_magnetar_segment_inner(rom, trace, mem_cont, Some(rng))
}

fn commit_magnetar_segment_inner(
    rom: &PreprocessedRom,
    mut trace: CompactTrace,
    mem_cont: Option<&MemTableWitness>,
    zk_rng: Option<&mut ZkRng>,
) -> Result<MagnetarCommittedSegment, MagnetarError> {
    warm_up_ring_switch();
    rom.validate().map_err(MagnetarError::InvalidParams)?;
    if trace.num_cycles != 1usize << trace.log_cycles {
        return Err(MagnetarError::InvalidParams("num_cycles != 2^log_cycles"));
    }
    if trace.log_cycles < 4 || trace.log_cycles > MAX_LOG_CYCLES {
        return Err(MagnetarError::InvalidParams("log_cycles must be in 4..=28"));
    }

    let t_total = Instant::now();
    let mut timings = MagnetarTimings::default();

    let n = trace.log_cycles;
    let t = trace.num_cycles;
    let ram_addr_bits = rom.ram_addr_bits;
    let bc_addr_bits = padded_bc_addr_bits(rom.rom_addr_bits);
    let ram_d = ram_addr_bits / 4;
    let bc_d = bc_addr_bits / 4;
    let has_muldiv = rom.uses_muldiv();
    let p_cfg = rom.precompile_cfg;
    let coproc_layout = MagnetarCoprocLayout {
        has_bus_aux: rom.uses_bus_aux(),
        muldiv_log_rows: if has_muldiv {
            Some(
                trace
                    .muldiv_events
                    .len()
                    .next_power_of_two()
                    .max(16)
                    .trailing_zeros() as usize,
            )
        } else {
            None
        },
        sha256_log_rows: if p_cfg.sha256 {
            Some(
                trace
                    .sha256_events
                    .len()
                    .next_power_of_two()
                    .max(16)
                    .trailing_zeros() as usize,
            )
        } else {
            None
        },
        keccak_log_rows: if p_cfg.keccak {
            Some(
                trace
                    .keccak_events
                    .len()
                    .next_power_of_two()
                    .max(16)
                    .trailing_zeros() as usize,
            )
        } else {
            None
        },
        gf128_log_rows: if p_cfg.gf128 {
            Some(
                trace
                    .gf128_events
                    .len()
                    .next_power_of_two()
                    .max(16)
                    .trailing_zeros() as usize,
            )
        } else {
            None
        },
        gf128_dot_log_rows: if p_cfg.gf128_dot {
            Some(
                trace
                    .gf128_dot_events
                    .len()
                    .next_power_of_two()
                    .max(16)
                    .trailing_zeros() as usize,
            )
        } else {
            None
        },
        gf128_mul16_log_rows: if p_cfg.gf128_mul16 {
            Some(
                trace
                    .gf128_mul16_events
                    .len()
                    .next_power_of_two()
                    .max(16)
                    .trailing_zeros() as usize,
            )
        } else {
            None
        },
        mul32_8_log_rows: if p_cfg.mul32_8 {
            Some(
                trace
                    .mul32_8_events
                    .len()
                    .next_power_of_two()
                    .max(16)
                    .trailing_zeros() as usize,
            )
        } else {
            None
        },
        ntt_bfly8_log_rows: if p_cfg.ntt_bfly8 {
            Some(
                trace
                    .ntt_bfly8_events
                    .len()
                    .next_power_of_two()
                    .max(16)
                    .trailing_zeros() as usize,
            )
        } else {
            None
        },
        blake3_log_rows: if p_cfg.blake3 {
            Some(
                trace
                    .blake3_events
                    .len()
                    .next_power_of_two()
                    .max(16)
                    .trailing_zeros() as usize,
            )
        } else {
            None
        },
        uint256_log_rows: if p_cfg.uint256 {
            Some(
                trace
                    .uint256_events
                    .len()
                    .next_power_of_two()
                    .max(16)
                    .trailing_zeros() as usize,
            )
        } else {
            None
        },
        m31_mul8_log_rows: if p_cfg.m31_mul8 {
            Some(
                trace
                    .m31_mul8_events
                    .len()
                    .next_power_of_two()
                    .max(16)
                    .trailing_zeros() as usize,
            )
        } else {
            None
        },
        gfb254_mul_log_rows: if p_cfg.gfb254_mul {
            Some(
                trace
                    .gfb254_mul_events
                    .len()
                    .next_power_of_two()
                    .max(16)
                    .trailing_zeros() as usize,
            )
        } else {
            None
        },
        custom_ccs: {
            let mut arr = [None; MAX_CUSTOM_CCS_SLOTS];
            for sp in &rom.custom_ccs_specs {
                let slot = sp.tag.saturating_sub(TAG_CUSTOM_CCS_BASE) as usize;
                if slot < MAX_CUSTOM_CCS_SLOTS && p_cfg.has_custom_ccs(slot as u8) {
                    let row_words = sp.row_u64_words();
                    let raw_len = trace
                        .custom_ccs_rows
                        .iter()
                        .find(|(s, _)| *s as usize == slot)
                        .map(|(_, b)| b.len() / row_words)
                        .unwrap_or(0);
                    let min_rows = sp.rows_per_call().max(16);
                    let log_rows =
                        raw_len.max(min_rows).next_power_of_two().trailing_zeros() as usize;
                    arr[slot] = Some((log_rows, sp.row_log_bits));
                }
            }
            arr
        },
        mem_cont_log_rows: mem_cont.map(|m| m.log_rows),
    };
    let ids = compute_coproc_comp_ids(coproc_layout, ram_d, bc_d);
    let comp_bus_aux = ids.bus_aux;
    let comp_muldiv = ids.muldiv;
    let comp_sha256 = ids.sha256;
    let comp_keccak = ids.keccak;
    let comp_gf128 = ids.gf128;
    let comp_gf128_dot = ids.gf128_dot;
    let comp_gf128_mul16 = ids.gf128_mul16;
    let comp_mul32_8 = ids.mul32_8;
    let comp_ntt_bfly8 = ids.ntt_bfly8;
    let comp_blake3 = ids.blake3;
    let comp_uint256 = ids.uint256;
    let comp_m31_mul8 = ids.m31_mul8;
    let comp_gfb254_mul = ids.gfb254_mul;
    let comp_custom_ccs = ids.custom_ccs;
    let comp_mem_words = ids.mem_words;
    let comp_mem_oh_base = ids.mem_oh_base;

    let layout = magnetar_mosaic_layout_inner(
        n,
        ram_addr_bits,
        bc_addr_bits,
        coproc_layout,
        zk_rng.is_some(),
    )?;

    // =========================================================================
    // Step 1: Pack ALL committed bit polynomials directly into ONE `P_G` & Commit!
    // =========================================================================
    let t_pack = Instant::now();
    let mut packed_g = vec![Gf128::ZERO; layout.packed_len()];

    // Pack the 8 Direct CPU segments (`0..8`) + `reg_inc` (`8`) + `ram_inc` (`9`) in parallel!
    // Split `packed_g` into disjoint component slices via unsafe pointer wrapper (each component
    // occupies a strictly disjoint `[word_offset .. word_offset + word_len]` interval!).
    #[derive(Clone, Copy)]
    struct MutPtr(*mut Gf128);
    unsafe impl Send for MutPtr {}
    unsafe impl Sync for MutPtr {}

    let base_ptr = MutPtr(packed_g.as_mut_ptr());
    let seg_offsets: [usize; 8] = core::array::from_fn(|s| layout.components[s].word_offset);

    // Compute & write all 8 direct segments directly into `packed_g` in parallel chunks!
    let chunk_sz = 1024usize.min(t);
    let num_chunks = t / chunk_sz;
    (0..num_chunks).into_par_iter().for_each(|cid| {
        let start = cid * chunk_sz;
        let ptr = &base_ptr;
        unsafe {
            let mut seg_ptrs = [core::ptr::null_mut::<u64>(); 8];
            for s in 0..8 {
                seg_ptrs[s] = (ptr.0.add(seg_offsets[s]) as *mut u64).add(start);
            }
            for k in 0..chunk_sz {
                let w = cycle_witness_words(rom, &trace, start + k);
                for s in 0..8 {
                    *seg_ptrs[s].add(k) = w[s];
                }
            }
        }
    });

    // Copy `reg_inc` (comp 8) and `ram_inc` (comp 9) directly into `packed_g` and immediately
    // release the duplicate `Vec<u64>`s from `trace` (saves 1.0 GiB at 2^26, 512 MiB at 2^25!).
    {
        let s8 = &layout.components[8];
        let dst8: &mut [u64] =
            bytemuck::cast_slice_mut(&mut packed_g[s8.word_offset..s8.word_offset + s8.word_len()]);
        dst8.copy_from_slice(&trace.reg_inc);
        trace.reg_inc = Vec::new();
        let s9 = &layout.components[9];
        let dst9: &mut [u64] =
            bytemuck::cast_slice_mut(&mut packed_g[s9.word_offset..s9.word_offset + s9.word_len()]);
        dst9.copy_from_slice(&trace.ram_inc);
        trace.ram_inc = Vec::new();
    }

    // Pack Register (6 x c=3), RAM (`ram_d` x c=4), and Bytecode (`bc_d` x c=4) one-hot components
    // directly into `packed_g` in ONE single zero-allocation parallel pass!
    {
        let reg_offsets: [usize; 6] =
            core::array::from_fn(|i| layout.components[10 + i].word_offset);
        let ram_offsets: Vec<usize> = (0..ram_d)
            .map(|i| layout.components[16 + i].word_offset)
            .collect();
        let bc_offsets: Vec<usize> = (0..bc_d)
            .map(|i| layout.components[16 + ram_d + i].word_offset)
            .collect();

        let oh_chunk = 4096usize.min(t);
        let oh_num_chunks = t / oh_chunk;
        (0..oh_num_chunks).into_par_iter().for_each(|cid| {
            let start = cid * oh_chunk;
            let ptr = &base_ptr;
            unsafe {
                let reg_ptrs: [*mut u8; 6] =
                    core::array::from_fn(|i| (ptr.0.add(reg_offsets[i]) as *mut u8).add(start));
                let mut ram_ptrs = [core::ptr::null_mut::<u16>(); 8];
                for i in 0..ram_d {
                    ram_ptrs[i] = (ptr.0.add(ram_offsets[i]) as *mut u16).add(start);
                }
                let mut bc_ptrs = [core::ptr::null_mut::<u16>(); 8];
                for i in 0..bc_d {
                    bc_ptrs[i] = (ptr.0.add(bc_offsets[i]) as *mut u16).add(start);
                }
                for k in 0..oh_chunk {
                    let cyc = start + k;
                    let mpc_val = trace.mpc[cyc];
                    let e = &rom.entries[mpc_val as usize];
                    *reg_ptrs[0].add(k) = 1u8 << (e.rs1 & 7);
                    *reg_ptrs[1].add(k) = 1u8 << ((e.rs1 >> 3) & 7);
                    *reg_ptrs[2].add(k) = 1u8 << (e.rs2 & 7);
                    *reg_ptrs[3].add(k) = 1u8 << ((e.rs2 >> 3) & 7);
                    *reg_ptrs[4].add(k) = 1u8 << (e.rd & 7);
                    *reg_ptrs[5].add(k) = 1u8 << ((e.rd >> 3) & 7);

                    let ra = trace.ram_addr[cyc];
                    for i in 0..ram_d {
                        *ram_ptrs[i].add(k) = (1u16 << ((ra >> (i * 4)) & 0xf)).to_le();
                    }
                    for i in 0..bc_d {
                        *bc_ptrs[i].add(k) = (1u16 << ((mpc_val >> (i * 4)) & 0xf)).to_le();
                    }
                }
            }
        });
    }

    // Optional RV64M + Precompiles shared `bus_aux` (`comp_bus_aux`) written directly into `packed_g`.
    if coproc_layout.has_bus_aux {
        let spec = &layout.components[comp_bus_aux];
        let dst: &mut [u64] = bytemuck::cast_slice_mut(
            &mut packed_g[spec.word_offset..spec.word_offset + spec.word_len()],
        );
        dst.par_chunks_mut(4096)
            .enumerate()
            .for_each(|(ci, chunk)| {
                let base = ci * 4096;
                for k in 0..chunk.len() {
                    let cyc = base + k;
                    chunk[k] =
                        if (rom.entries[trace.mpc[cyc] as usize].flags & (1 << F_RD_MULDIV)) != 0 {
                            trace.rd_val[cyc]
                        } else {
                            0
                        };
                }
            });
    }
    let md_rows: Option<Vec<[u64; 256]>> =
        if let (Some(md_log), Some(cid)) = (coproc_layout.muldiv_log_rows, comp_muldiv) {
            let spec = &layout.components[cid];
            Some(pack_muldiv_component(
                &trace.muldiv_events,
                md_log,
                &mut packed_g[spec.word_offset..spec.word_offset + spec.word_len()],
            ))
        } else {
            None
        };
    let sha_spec = if p_cfg.sha256 {
        Some(sha256_coproc_spec_cached())
    } else {
        None
    };
    let sha_flat: Option<Vec<u64>> = if let (Some(sl), Some(cid), Some(ref sp)) = (
        coproc_layout.sha256_log_rows,
        comp_sha256,
        sha_spec.as_deref(),
    ) {
        let flat = pack_sha256_rows(&trace.sha256_events, sl);
        let lspec = &layout.components[cid];
        pack_coproc_component(
            sp,
            &flat,
            sl,
            &mut packed_g[lspec.word_offset..lspec.word_offset + lspec.word_len()],
        );
        Some(flat)
    } else {
        None
    };
    let kec_spec = if p_cfg.keccak {
        Some(keccak_coproc_spec_cached())
    } else {
        None
    };
    let kec_flat: Option<Vec<u64>> = if let (Some(kl), Some(cid), Some(ref sp)) = (
        coproc_layout.keccak_log_rows,
        comp_keccak,
        kec_spec.as_deref(),
    ) {
        let flat = pack_keccak_rows(&trace.keccak_events, kl);
        let lspec = &layout.components[cid];
        pack_coproc_component(
            sp,
            &flat,
            kl,
            &mut packed_g[lspec.word_offset..lspec.word_offset + lspec.word_len()],
        );
        Some(flat)
    } else {
        None
    };
    let gf_spec = if p_cfg.gf128 {
        Some(gf128_coproc_spec_cached())
    } else {
        None
    };
    let gf_flat: Option<Vec<u64>> = if let (Some(gl), Some(cid), Some(ref sp)) =
        (coproc_layout.gf128_log_rows, comp_gf128, gf_spec.as_deref())
    {
        let flat = pack_gf128_rows(&trace.gf128_events, gl);
        let lspec = &layout.components[cid];
        pack_coproc_component(
            sp,
            &flat,
            gl,
            &mut packed_g[lspec.word_offset..lspec.word_offset + lspec.word_len()],
        );
        Some(flat)
    } else {
        None
    };
    let gf_dot_spec = if p_cfg.gf128_dot {
        Some(gf128_dot_coproc_spec_cached())
    } else {
        None
    };
    let gf_dot_flat: Option<Vec<u64>> = if let (Some(dl), Some(cid), Some(ref sp)) = (
        coproc_layout.gf128_dot_log_rows,
        comp_gf128_dot,
        gf_dot_spec.as_deref(),
    ) {
        let flat = pack_gf128_dot_rows(&trace.gf128_dot_events, dl);
        let lspec = &layout.components[cid];
        pack_coproc_component(
            sp,
            &flat,
            dl,
            &mut packed_g[lspec.word_offset..lspec.word_offset + lspec.word_len()],
        );
        Some(flat)
    } else {
        None
    };
    let gf_mul16_spec = if p_cfg.gf128_mul16 {
        Some(gf128_mul16_coproc_spec_cached())
    } else {
        None
    };
    let gf_mul16_flat: Option<Vec<u64>> = if let (Some(ml), Some(cid), Some(ref sp)) = (
        coproc_layout.gf128_mul16_log_rows,
        comp_gf128_mul16,
        gf_mul16_spec.as_deref(),
    ) {
        let flat = pack_gf128_mul16_rows(&trace.gf128_mul16_events, ml);
        let lspec = &layout.components[cid];
        pack_coproc_component(
            sp,
            &flat,
            ml,
            &mut packed_g[lspec.word_offset..lspec.word_offset + lspec.word_len()],
        );
        Some(flat)
    } else {
        None
    };
    let mul32_8_spec = if p_cfg.mul32_8 {
        Some(mul32_8_coproc_spec_cached())
    } else {
        None
    };
    let mul32_8_flat: Option<Vec<u64>> = if let (Some(ml), Some(cid), Some(ref sp)) = (
        coproc_layout.mul32_8_log_rows,
        comp_mul32_8,
        mul32_8_spec.as_deref(),
    ) {
        let flat = pack_mul32_8_rows(&trace.mul32_8_events, ml);
        let lspec = &layout.components[cid];
        pack_coproc_component(
            sp,
            &flat,
            ml,
            &mut packed_g[lspec.word_offset..lspec.word_offset + lspec.word_len()],
        );
        Some(flat)
    } else {
        None
    };
    let ntt_bfly8_spec = if p_cfg.ntt_bfly8 {
        Some(ntt_bfly8_coproc_spec_cached())
    } else {
        None
    };
    let ntt_bfly8_flat: Option<Vec<u64>> = if let (Some(nl), Some(cid), Some(ref sp)) = (
        coproc_layout.ntt_bfly8_log_rows,
        comp_ntt_bfly8,
        ntt_bfly8_spec.as_deref(),
    ) {
        let flat = pack_ntt_bfly8_rows(&trace.ntt_bfly8_events, nl);
        let lspec = &layout.components[cid];
        pack_coproc_component(
            sp,
            &flat,
            nl,
            &mut packed_g[lspec.word_offset..lspec.word_offset + lspec.word_len()],
        );
        Some(flat)
    } else {
        None
    };
    let blake3_spec = if p_cfg.blake3 {
        Some(blake3_coproc_spec_cached())
    } else {
        None
    };
    let blake3_flat: Option<Vec<u64>> = if let (Some(bl), Some(cid), Some(ref sp)) = (
        coproc_layout.blake3_log_rows,
        comp_blake3,
        blake3_spec.as_deref(),
    ) {
        let flat = pack_blake3_rows(&trace.blake3_events, bl);
        let lspec = &layout.components[cid];
        pack_coproc_component(
            sp,
            &flat,
            bl,
            &mut packed_g[lspec.word_offset..lspec.word_offset + lspec.word_len()],
        );
        Some(flat)
    } else {
        None
    };
    let uint256_spec = if p_cfg.uint256 {
        Some(uint256_coproc_spec_cached())
    } else {
        None
    };
    let uint256_flat: Option<Vec<u64>> = if let (Some(ul), Some(cid), Some(ref sp)) = (
        coproc_layout.uint256_log_rows,
        comp_uint256,
        uint256_spec.as_deref(),
    ) {
        let flat = pack_uint256_rows(&trace.uint256_events, ul);
        let lspec = &layout.components[cid];
        pack_coproc_component(
            sp,
            &flat,
            ul,
            &mut packed_g[lspec.word_offset..lspec.word_offset + lspec.word_len()],
        );
        Some(flat)
    } else {
        None
    };
    let m31_mul8_spec = if p_cfg.m31_mul8 {
        Some(m31_mul8_coproc_spec_cached())
    } else {
        None
    };
    let m31_mul8_flat: Option<Vec<u64>> = if let (Some(m31l), Some(cid), Some(ref sp)) = (
        coproc_layout.m31_mul8_log_rows,
        comp_m31_mul8,
        m31_mul8_spec.as_deref(),
    ) {
        let flat = pack_m31_mul8_rows(&trace.m31_mul8_events, m31l);
        let lspec = &layout.components[cid];
        pack_coproc_component(
            sp,
            &flat,
            m31l,
            &mut packed_g[lspec.word_offset..lspec.word_offset + lspec.word_len()],
        );
        Some(flat)
    } else {
        None
    };
    let gfb254_mul_spec = if p_cfg.gfb254_mul {
        Some(gfb254_mul_coproc_spec_cached())
    } else {
        None
    };
    let gfb254_mul_flat: Option<Vec<u64>> = if let (Some(gbl), Some(cid), Some(ref sp)) = (
        coproc_layout.gfb254_mul_log_rows,
        comp_gfb254_mul,
        gfb254_mul_spec.as_deref(),
    ) {
        let flat = pack_gfb254_mul_rows(&trace.gfb254_mul_events, gbl);
        let lspec = &layout.components[cid];
        pack_coproc_component(
            sp,
            &flat,
            gbl,
            &mut packed_g[lspec.word_offset..lspec.word_offset + lspec.word_len()],
        );
        Some(flat)
    } else {
        None
    };
    let mut custom_ccs_flats: Vec<(u8, Vec<u64>)> = Vec::new();
    for sp in &rom.custom_ccs_specs {
        let slot = sp.tag.saturating_sub(TAG_CUSTOM_CCS_BASE) as usize;
        if slot >= MAX_CUSTOM_CCS_SLOTS {
            continue;
        }
        if let (Some((log_rows, _)), Some(cid)) =
            (coproc_layout.custom_ccs[slot], comp_custom_ccs[slot])
        {
            let row_words = sp.row_u64_words();
            let target_len = (1usize << log_rows) * row_words;
            let mut flat = trace
                .custom_ccs_rows
                .iter()
                .find(|(s, _)| *s as usize == slot)
                .map(|(_, b)| b.clone())
                .unwrap_or_default();
            if flat.len() > target_len || !flat.len().is_multiple_of(row_words) {
                return Err(MagnetarError::InvalidParams(
                    "custom CCS witness rows size mismatch",
                ));
            }
            flat.resize(target_len, 0u64);
            let packed_ccs = pack_ccs_component(&flat);
            let lspec = &layout.components[cid];
            packed_g[lspec.word_offset..lspec.word_offset + packed_ccs.len()]
                .copy_from_slice(&packed_ccs);
            custom_ccs_flats.push((slot as u8, flat));
        }
    }
    if let (Some(mw), Some(cw), Some(coh)) = (mem_cont, comp_mem_words, comp_mem_oh_base) {
        mw.pack_into_components(cw, coh, &layout, &mut packed_g);
    }
    timings.pack_ms = t_pack.elapsed().as_secs_f64() * 1e3;

    // Single Ligerito commitment over `P_G`!
    let t_commit = Instant::now();
    let committed = if let Some(rng) = zk_rng {
        commit_mosaic_zk(layout.clone(), packed_g, rng)?
    } else {
        commit_mosaic(layout.clone(), packed_g)?
    };
    let commitment = committed.commitment().clone();
    timings.commit_ms = t_commit.elapsed().as_secs_f64() * 1e3;

    Ok(MagnetarCommittedSegment {
        log_cycles: n,
        ram_addr_bits,
        bc_addr_bits,
        coproc_layout,
        comp_bus_aux,
        comp_muldiv,
        comp_sha256,
        comp_keccak,
        comp_gf128,
        comp_gf128_dot,
        comp_gf128_mul16,
        comp_mul32_8,
        comp_ntt_bfly8,
        comp_blake3,
        comp_uint256,
        comp_m31_mul8,
        comp_gfb254_mul,
        comp_custom_ccs,
        comp_mem_words,
        comp_mem_oh_base,
        t_start: t_total,
        timings,
        trace,
        layout,
        committed,
        commitment,
        md_rows,
        sha_spec,
        sha_flat,
        kec_spec,
        kec_flat,
        gf_spec,
        gf_flat,
        gf_dot_spec,
        gf_dot_flat,
        gf_mul16_spec,
        gf_mul16_flat,
        mul32_8_spec,
        mul32_8_flat,
        ntt_bfly8_spec,
        ntt_bfly8_flat,
        blake3_spec,
        blake3_flat,
        uint256_spec,
        uint256_flat,
        m31_mul8_spec,
        m31_mul8_flat,
        gfb254_mul_spec,
        gfb254_mul_flat,
        custom_ccs_flats,
    })
}

/// Pass 2 of Magnetar prover: run Steps 2..6 against already-committed `MagnetarCommittedSegment`.
pub(crate) fn prove_magnetar_committed(
    rom: &PreprocessedRom,
    seg: MagnetarCommittedSegment,
    vs_boundaries: VirtualSpartanBoundaries,
    initial_regs_sparse: &SparseInitialRam,
    public_init_ram_digest: &[u8; 32],
    segment_ctx_digest: Option<&[u8; 32]>,
    ram_init_override: Option<&SparseInitialRam>,
    keep_continuation_data: bool,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<MagnetarSegmentPrepared, MagnetarError> {
    prove_magnetar_committed_with_rom_commitment(
        rom,
        None,
        seg,
        vs_boundaries,
        initial_regs_sparse,
        public_init_ram_digest,
        segment_ctx_digest,
        ram_init_override,
        keep_continuation_data,
        r1cs,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_magnetar_committed_with_rom_commitment(
    rom: &PreprocessedRom,
    committed_rom: Option<&CommittedRom>,
    seg: MagnetarCommittedSegment,
    vs_boundaries: VirtualSpartanBoundaries,
    initial_regs_sparse: &SparseInitialRam,
    public_init_ram_digest: &[u8; 32],
    segment_ctx_digest: Option<&[u8; 32]>,
    ram_init_override: Option<&SparseInitialRam>,
    keep_continuation_data: bool,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<MagnetarSegmentPrepared, MagnetarError> {
    let owned_r1cs;
    let r1cs = match r1cs {
        Some(r) => r,
        None => {
            owned_r1cs = cached_dual_cpu_r1cs(rom.rom_base, rom.ram_base);
            owned_r1cs.as_ref()
        }
    };
    let MagnetarCommittedSegment {
        log_cycles: n,
        ram_addr_bits,
        bc_addr_bits,
        coproc_layout,
        comp_bus_aux,
        comp_muldiv,
        comp_sha256,
        comp_keccak,
        comp_gf128,
        comp_gf128_dot,
        comp_gf128_mul16,
        comp_mul32_8,
        comp_ntt_bfly8,
        comp_blake3,
        comp_uint256,
        comp_m31_mul8,
        comp_gfb254_mul,
        comp_custom_ccs,
        comp_mem_words,
        comp_mem_oh_base,
        t_start: t_total,
        mut timings,
        mut trace,
        layout,
        committed,
        commitment,
        md_rows,
        sha_spec,
        sha_flat,
        kec_spec,
        kec_flat,
        gf_spec,
        gf_flat,
        gf_dot_spec,
        gf_dot_flat,
        gf_mul16_spec,
        gf_mul16_flat,
        mul32_8_spec,
        mul32_8_flat,
        ntt_bfly8_spec,
        ntt_bfly8_flat,
        blake3_spec,
        blake3_flat,
        uint256_spec,
        uint256_flat,
        m31_mul8_spec,
        m31_mul8_flat,
        gfb254_mul_spec,
        gfb254_mul_flat,
        custom_ccs_flats,
    } = seg;
    let t = trace.num_cycles;
    let ram_d = ram_addr_bits / 4;
    let bc_d = bc_addr_bits / 4;
    let has_muldiv = rom.uses_muldiv();
    let has_precompiles = rom.uses_precompiles();
    let _p_cfg = rom.precompile_cfg;

    let rom_d = match committed_rom {
        Some(crom) => {
            crom.header
                .validate()
                .map_err(MagnetarError::InvalidParams)?;
            if crom.header.rom_addr_bits != rom.rom_addr_bits
                || crom.header.ram_addr_bits != rom.ram_addr_bits
                || crom.header.rom_base != rom.rom_base
                || crom.header.ram_base != rom.ram_base
                || crom.header.entry_mpc != rom.entry_mpc
                || crom.header.halt_mpc != rom.halt_mpc
                || crom.header.trap_mpc != rom.trap_mpc
                || crom.header.uses_muldiv != has_muldiv
                || crom.header.precompile_cfg != _p_cfg
                || crom.header.ccs_specs_digest != rom.ccs_specs_digest
            {
                return Err(MagnetarError::InvalidParams(
                    "CommittedRom header mismatch with PreprocessedRom",
                ));
            }
            committed_rom_digest(&crom.header)
        }
        None => rom_digest(rom),
    };
    let mut transcript = init_magnetar_transcript(
        &rom_d,
        public_init_ram_digest,
        n,
        bc_addr_bits,
        coproc_layout,
        segment_ctx_digest,
    );
    transcript.absorb_bytes(b"mosaic-root", &commitment.root);

    // Zero-copy borrow of the 8 Direct CPU segments, `reg_inc`, `ram_inc`, and optional `bus_aux`
    // directly out of `committed.packed`!
    let direct_segs: [&[u64]; 8] = core::array::from_fn(|s| {
        let spec = &layout.components[s];
        bytemuck::cast_slice(
            &committed.packed[spec.word_offset..spec.word_offset + spec.word_len()],
        )
    });
    let reg_inc_slice: &[u64] = {
        let spec = &layout.components[8];
        bytemuck::cast_slice(
            &committed.packed[spec.word_offset..spec.word_offset + spec.word_len()],
        )
    };
    let ram_inc_slice: &[u64] = {
        let spec = &layout.components[9];
        bytemuck::cast_slice(
            &committed.packed[spec.word_offset..spec.word_offset + spec.word_len()],
        )
    };
    let bus_aux_slice: Option<&[u64]> = if coproc_layout.has_bus_aux {
        let spec = &layout.components[comp_bus_aux];
        Some(bytemuck::cast_slice(
            &committed.packed[spec.word_offset..spec.word_offset + spec.word_len()],
        ))
    } else {
        None
    };

    let mut mosaic_claims: Vec<BitClaim> = Vec::with_capacity(96);

    // =========================================================================
    // Step 2: Virtual Spartan (Dual SIMD R1CS) + Cross-Step PC Continuity
    // =========================================================================
    let t_vs = Instant::now();
    let (vs_proof, vs_claims) = prove_virtual_spartan_with_boundaries(
        rom,
        &trace,
        &direct_segs,
        bus_aux_slice,
        vs_boundaries,
        r1cs,
        &mut transcript,
    );
    if let Some(ba_eval) = vs_claims.bus_aux {
        push_word_claim(
            &mut mosaic_claims,
            comp_bus_aux,
            &vs_claims.r_bit,
            &vs_claims.r_cyc,
            ba_eval,
        );
    }
    for s in 0..8 {
        push_word_claim(
            &mut mosaic_claims,
            s,
            &vs_claims.r_bit,
            &vs_claims.r_cyc,
            vs_claims.direct_seg_evals[s],
        );
    }
    let (r_p32, _) = pack32_point_and_scale();
    let mut pt_next_mpc = r_p32.to_vec();
    pt_next_mpc.push(Gf128::ZERO);
    push_word_claim(
        &mut mosaic_claims,
        7,
        &pt_next_mpc,
        &vs_claims.r_pc,
        vs_claims.ctrl_next_mpc_claim,
    );
    let mut pt_jalr_tgt = r_p32.to_vec();
    pt_jalr_tgt.push(Gf128::ONE);
    push_word_claim(
        &mut mosaic_claims,
        7,
        &pt_jalr_tgt,
        &vs_claims.r_pc,
        vs_claims.ctrl_jalr_tgt_claim,
    );
    timings.virtual_spartan_ms = t_vs.elapsed().as_secs_f64() * 1e3;

    // =========================================================================
    // Step 3: Register BinaryTwist + Register Index-Bit Consistency
    // =========================================================================
    let t_reg = Instant::now();
    let reg_cfg = TwistConfig {
        addr_bits: REG_ADDR_BITS,
        d: 2,
        c_bits: 3,
        num_addr_ports: 3,
        has_write_val_claim: true,
    };
    let mut ra1_u16: Vec<u16> = Vec::with_capacity(t);
    let mut ra2_u16: Vec<u16> = Vec::with_capacity(t);
    let mut wa_reg_u16: Vec<u16> = Vec::with_capacity(t);
    let mut reg_wa_old: Vec<u64> = Vec::with_capacity(t);
    unsafe {
        ra1_u16.set_len(t);
        ra2_u16.set_len(t);
        wa_reg_u16.set_len(t);
        reg_wa_old.set_len(t);
    }
    (
        ra1_u16.par_chunks_mut(16384),
        ra2_u16.par_chunks_mut(16384),
        wa_reg_u16.par_chunks_mut(16384),
        reg_wa_old.par_chunks_mut(16384),
        trace.mpc.par_chunks(16384),
    )
        .into_par_iter()
        .enumerate()
        .for_each(|(blk, (c1, c2, cw, cold, cmpc))| {
            let base = blk * 16384;
            for k in 0..cmpc.len() {
                let e = &rom.entries[cmpc[k] as usize];
                c1[k] = e.rs1 as u16;
                c2[k] = e.rs2 as u16;
                cw[k] = e.rd as u16;
                cold[k] = trace.rd_val[base + k] ^ reg_inc_slice[base + k];
            }
        });
    let mut reg_digits = split_addr_digits(&ra1_u16, 2, 3);
    reg_digits.extend(split_addr_digits(&ra2_u16, 2, 3));
    reg_digits.extend(split_addr_digits(&wa_reg_u16, 2, 3));
    let reg_drefs: Vec<&[u8]> = reg_digits.iter().map(|v| v.as_slice()).collect();
    let (reg_twist_proof, reg_twist_claims) = prove_binary_twist(
        reg_cfg,
        &[
            PortAddrs::U16(&ra1_u16),
            PortAddrs::U16(&ra2_u16),
            PortAddrs::U16(&wa_reg_u16),
        ],
        &reg_drefs,
        &[&trace.rs1_val, &trace.rs2_val],
        &reg_wa_old,
        reg_inc_slice,
        initial_regs_sparse,
        &vs_claims.r_bit,
        &vs_claims.r_cyc,
        &[vs_claims.reg_rs1, vs_claims.reg_rs2, vs_claims.reg_rd],
        &mut transcript,
    );
    drop(reg_wa_old);
    push_onehot_claims(&mut mosaic_claims, 10, &reg_twist_claims.onehot_claims);
    for cl in &reg_twist_claims.inc_claims {
        push_word_claim(&mut mosaic_claims, 8, &cl.r_bit, &cl.r_j, cl.value);
    }

    // Bind Reg Twist's `(ra1, ra2, wa)` to Bytecode Shout's `(rs1, rs2, rd)`!
    let r_reg_idx_bit = transcript.challenge_vec(3);
    let r_reg_idx_cyc = transcript.challenge_vec(n);
    let eq_idx_b = eq_table(&r_reg_idx_bit);
    let eq_idx_c = eq_table(&r_reg_idx_cyc);
    let eval_reg_idx = |addrs: &[u16]| -> Gf128 {
        let mut bit_sums = [Gf128::ZERO; 6];
        let sums = (0..t)
            .into_par_iter()
            .fold(
                || [Gf128::ZERO; 6],
                |mut acc, j| {
                    let a = addrs[j];
                    let w = eq_idx_c[j];
                    for b in 0..6 {
                        if ((a >> b) & 1) != 0 {
                            acc[b] += w;
                        }
                    }
                    acc
                },
            )
            .reduce(
                || [Gf128::ZERO; 6],
                |mut a, b| {
                    for i in 0..6 {
                        a[i] += b[i];
                    }
                    a
                },
            );
        bit_sums.copy_from_slice(&sums);
        let mut out = Gf128::ZERO;
        for b in 0..6 {
            out += eq_idx_b[b] * bit_sums[b];
        }
        out
    };
    let reg_idx_evals = [
        eval_reg_idx(&ra1_u16),
        eval_reg_idx(&ra2_u16),
        eval_reg_idx(&wa_reg_u16),
    ];
    drop(eq_idx_c);
    transcript.absorb_gf128_slice(b"reg-idx-evals", &reg_idx_evals);
    let reg_idx_eta = transcript.challenge_gf128();

    let (reg_idx_bits_proof, reg_idx_oh_claims) = prove_addr_bits_consistency(
        &reg_drefs,
        3,
        2,
        3,
        REG_ADDR_BITS,
        &r_reg_idx_bit,
        &r_reg_idx_cyc,
        &[Gf128::ONE, reg_idx_eta, reg_idx_eta.square()],
        &mut transcript,
    );
    push_onehot_claims(&mut mosaic_claims, 10, &reg_idx_oh_claims);
    drop(ra1_u16);
    drop(ra2_u16);
    drop(wa_reg_u16);
    let reg_wa_digits = if keep_continuation_data {
        reg_digits.split_off(4)
    } else {
        Vec::new()
    };
    drop(reg_digits);
    timings.reg_twist_ms = t_reg.elapsed().as_secs_f64() * 1e3;

    // =========================================================================
    // Step 4: RAM BinaryTwist + RAM Address-Bit Consistency
    // =========================================================================
    let t_ram = Instant::now();
    let ram_cfg = TwistConfig {
        addr_bits: ram_addr_bits,
        d: ram_d,
        c_bits: 4,
        num_addr_ports: 1,
        has_write_val_claim: false,
    };
    let ram_digits = split_addr_digits_u32(&trace.ram_addr, ram_d, 4);
    let ram_drefs: Vec<&[u8]> = ram_digits.iter().map(|v| v.as_slice()).collect();
    let twist_init_ram = ram_init_override.unwrap_or(&trace.initial_ram);
    let (ram_twist_proof, ram_twist_claims) = prove_binary_twist(
        ram_cfg,
        &[PortAddrs::U32(&trace.ram_addr)],
        &ram_drefs,
        &[],
        &trace.ram_old,
        ram_inc_slice,
        twist_init_ram,
        &vs_claims.r_bit,
        &vs_claims.r_cyc,
        &[vs_claims.ram_old],
        &mut transcript,
    );
    let ram_m0_eval = if ram_init_override.is_some() && !twist_init_ram.is_empty() {
        let eq_b = eq_table(&vs_claims.r_bit);
        let lut = ByteBitLut::from_weights(&eq_b);
        twist_init_ram.eval_mle(&lut, &ram_twist_claims.r_k)
    } else {
        Gf128::ZERO
    };
    push_onehot_claims(&mut mosaic_claims, 16, &ram_twist_claims.onehot_claims);
    for cl in &ram_twist_claims.inc_claims {
        push_word_claim(&mut mosaic_claims, 9, &cl.r_bit, &cl.r_j, cl.value);
    }

    let (ram_addr_bits_proof, ram_ab_claims) = prove_addr_bits_consistency(
        &ram_drefs,
        1,
        ram_d,
        4,
        ram_addr_bits,
        &vs_claims.r_bit[0..5],
        &vs_claims.r_cyc,
        &[Gf128::ONE],
        &mut transcript,
    );
    push_onehot_claims(&mut mosaic_claims, 16, &ram_ab_claims);
    let ram_digits_kept = if keep_continuation_data {
        ram_digits
    } else {
        drop(ram_digits);
        Vec::new()
    };
    timings.ram_twist_ms = t_ram.elapsed().as_secs_f64() * 1e3;

    // =========================================================================
    // Step 5: Shift BinaryRouter + Sub-Word Store BinaryRouter
    // =========================================================================
    let t_rt = Instant::now();
    let (shift_router_proof, shift_claims) = prove_shift_router(
        rom,
        &trace.mpc,
        direct_segs[0],
        &vs_claims.r_bit,
        &vs_claims.r_cyc,
        &mut transcript,
    );
    push_word_claim(
        &mut mosaic_claims,
        0,
        &shift_claims.r_u,
        &shift_claims.r_shift_cyc,
        shift_claims.alu_a_claim,
    );

    let (store_router_proof, store_claims) = prove_store_router(
        rom,
        &trace.mpc,
        ram_inc_slice,
        direct_segs[4],
        direct_segs[5],
        direct_segs[6],
        &mut transcript,
    );
    push_word_claim(
        &mut mosaic_claims,
        9,
        &store_claims.r_st_bit,
        &store_claims.r_st_cyc,
        store_claims.inc_ram_claim,
    );
    push_word_claim(
        &mut mosaic_claims,
        4,
        &store_claims.r_u,
        &store_claims.r_st_cyc_out,
        store_claims.mem_old_claim,
    );
    push_word_claim(
        &mut mosaic_claims,
        5,
        &store_claims.r_u,
        &store_claims.r_st_cyc_out,
        store_claims.rs2_claim,
    );
    for k in 0..3 {
        let bits6: Vec<Gf128> = (0..6)
            .map(|b| Gf128::from_bool((((56 + k) >> b) & 1) != 0))
            .collect();
        push_word_claim(
            &mut mosaic_claims,
            6,
            &bits6,
            &store_claims.r_st_cyc_out,
            store_claims.low_addr_bit_claims[k],
        );
    }
    timings.routers_ms = t_rt.elapsed().as_secs_f64() * 1e3;

    // =========================================================================
    // Step 5b: Optional GKR Grand-Product Bus + RV64M MulDiv Coprocessor
    // =========================================================================
    let mut md_shout: Option<(Vec<Gf128>, Gf128, Gf128)> = None;
    let muldiv_proof_bundle = if has_muldiv {
        let ba = bus_aux_slice.unwrap();
        let md_r = md_rows.as_ref().unwrap();
        let md_log = coproc_layout.muldiv_log_rows.unwrap();
        let md_cid = comp_muldiv.unwrap();
        let r_bus_bit = transcript.challenge_vec(6);
        let beta_v = transcript.challenge_vec(5);
        let beta_bus: [Gf128; 5] = beta_v.try_into().unwrap();
        let gamma_bus = transcript.challenge_gf128();
        let eq_bus6 = eq_table(&r_bus_bit);
        let bus_lut = ByteBitLut::from_weights(&eq_bus6);

        let leaves: Vec<Gf128> = (0..t)
            .into_par_iter()
            .map(|cyc| {
                let mpc = trace.mpc[cyc];
                let e = &rom.entries[mpc as usize];
                if ((e.flags >> F_RD_MULDIV) & 1) != 0 && rom.dma_op(mpc) == 0 {
                    let op_u8 = (e.branch_mpc & 0xf) as u64;
                    gamma_bus
                        + beta_bus[0].mul_u64(TAG_MULDIV)
                        + beta_bus[1].mul_u64(op_u8)
                        + beta_bus[2] * bus_lut.eval_u64(direct_segs[0][cyc])
                        + beta_bus[3] * bus_lut.eval_u64(direct_segs[1][cyc])
                        + beta_bus[4] * bus_lut.eval_u64(ba[cyc])
                } else {
                    Gf128::ONE
                }
            })
            .collect();
        let (cpu_gp_proof, r_gp_leaf, v_gp_leaf) = prove_grand_product(leaves, &mut transcript);

        let mut en_bits = vec![0u8; t];
        let mut h_vals = vec![Gf128::ZERO; t];
        en_bits
            .par_chunks_mut(4096)
            .zip(h_vals.par_chunks_mut(4096))
            .enumerate()
            .for_each(|(ci, (ec, hc))| {
                let base = ci * 4096;
                for k in 0..ec.len() {
                    let cyc = base + k;
                    let mpc = trace.mpc[cyc];
                    let e = &rom.entries[mpc as usize];
                    ec[k] = if ((e.flags >> F_RD_MULDIV) & 1) != 0 && rom.dma_op(mpc) == 0 {
                        1u8
                    } else {
                        0u8
                    };
                    let op_u8 = (e.branch_mpc & 0xf) as u64;
                    hc[k] = gamma_bus
                        + beta_bus[0].mul_u64(TAG_MULDIV)
                        + beta_bus[1].mul_u64(op_u8)
                        + beta_bus[2] * bus_lut.eval_u64(direct_segs[0][cyc])
                        + beta_bus[3] * bus_lut.eval_u64(direct_segs[1][cyc])
                        + beta_bus[4] * bus_lut.eval_u64(ba[cyc]);
                }
            });
        let (cpu_leaf_proof, r_cpu_leaf_prime) =
            prove_bus_leaf(&en_bits, &h_vals, &r_gp_leaf, v_gp_leaf, &mut transcript);
        drop(en_bits);
        drop(h_vals);

        let eq_leaf_cyc = eq_table(&r_cpu_leaf_prime);
        let cpu_words = [
            eval_word_slice_at(direct_segs[0], &bus_lut, &eq_leaf_cyc),
            eval_word_slice_at(direct_segs[1], &bus_lut, &eq_leaf_cyc),
            eval_word_slice_at(ba, &bus_lut, &eq_leaf_cyc),
        ];
        let cpu_op_eval: Gf128 = trace
            .mpc
            .par_iter()
            .zip(eq_leaf_cyc.par_iter())
            .map(|(&mpc, &ew)| {
                let op = (rom.entries[mpc as usize].branch_mpc & 0xf) as u64;
                if op != 0 {
                    ew.mul_u64(op)
                } else {
                    Gf128::ZERO
                }
            })
            .reduce(|| Gf128::ZERO, |a, b| a + b);
        drop(eq_leaf_cyc);

        transcript.absorb_gf128_slice(b"cpu-bus-words", &cpu_words);
        transcript.absorb_gf128(b"cpu-bus-op", cpu_op_eval);
        push_word_claim(
            &mut mosaic_claims,
            0,
            &r_bus_bit,
            &r_cpu_leaf_prime,
            cpu_words[0],
        );
        push_word_claim(
            &mut mosaic_claims,
            1,
            &r_bus_bit,
            &r_cpu_leaf_prime,
            cpu_words[1],
        );
        push_word_claim(
            &mut mosaic_claims,
            comp_bus_aux,
            &r_bus_bit,
            &r_cpu_leaf_prime,
            cpu_words[2],
        );

        let md_r1cs = universal_muldiv_r1cs();
        let (muldiv_proof, md_claims) = prove_muldiv(
            md_cid,
            md_r,
            md_log,
            &r_bus_bit,
            &beta_bus,
            gamma_bus,
            &md_r1cs,
            &mut transcript,
        );
        assert_eq!(cpu_gp_proof.root_prod, muldiv_proof.gp_proof.root_prod);
        mosaic_claims.extend(md_claims);
        md_shout = Some((r_cpu_leaf_prime, cpu_leaf_proof.en_eval, cpu_op_eval));
        Some(MagnetarMulDivProof {
            cpu_gp_proof,
            cpu_leaf_proof,
            cpu_words,
            cpu_op_eval,
            muldiv_proof,
        })
    } else {
        None
    };

    // =========================================================================
    // Step 5c: Optional Split (IN/OUT) GKR Grand-Product Bus + Precompiles
    // =========================================================================
    let mut precompile_shout_owned: Option<(
        Vec<Gf128>,
        Gf128,
        Gf128,
        Gf128,
        Vec<Gf128>,
        Gf128,
        Gf128,
        Gf128,
    )> = None;
    let precompiles_bundle = if has_precompiles {
        let ba = bus_aux_slice.unwrap();
        let r_in_bit = transcript.challenge_vec(6);
        let beta_in: [Gf128; 4] = transcript.challenge_vec(4).try_into().unwrap();
        let gamma_in = transcript.challenge_gf128();
        let r_out_bit = transcript.challenge_vec(6);
        let beta_out: [Gf128; 4] = transcript.challenge_vec(4).try_into().unwrap();
        let gamma_out = transcript.challenge_gf128();

        let eq_in6 = eq_table(&r_in_bit);
        let in_lut = ByteBitLut::from_weights(&eq_in6);
        let eq_out6 = eq_table(&r_out_bit);
        let out_lut = ByteBitLut::from_weights(&eq_out6);

        // Stream IN bus completely and drop all IN buffers BEFORE allocating OUT bus!
        // Cuts peak RAM of Step 5c from ~14 GiB to ~1.1 GiB at 2^26 (~7 GiB -> 550 MiB at 2^25).
        let leaves_in: Vec<Gf128> = (0..t)
            .into_par_iter()
            .map(|cyc| {
                if let Some((tag, false, beat)) = decode_dma_op(rom.dma_op(trace.mpc[cyc])) {
                    if tag != crate::bus::TAG_HINT {
                        return gamma_in
                            + beta_in[0].mul_u64(tag)
                            + beta_in[1].mul_u64(beat as u64)
                            + beta_in[2] * in_lut.eval_u64(direct_segs[5][cyc])
                            + beta_in[3] * in_lut.eval_u64(direct_segs[4][cyc]);
                    }
                }
                Gf128::ONE
            })
            .collect();
        let (cpu_in_gp, r_in_gp, v_in_gp) = prove_grand_product(leaves_in, &mut transcript);

        let mut en_in_b = vec![0u8; t];
        let mut h_in_v = vec![Gf128::ZERO; t];
        en_in_b
            .par_chunks_mut(4096)
            .zip(h_in_v.par_chunks_mut(4096))
            .enumerate()
            .for_each(|(ci, (ec, hc))| {
                let base = ci * 4096;
                for k in 0..ec.len() {
                    let cyc = base + k;
                    let (en, tag, beat) = match decode_dma_op(rom.dma_op(trace.mpc[cyc])) {
                        Some((tag, false, beat)) if tag != crate::bus::TAG_HINT => {
                            (1u8, tag, beat as u64)
                        }
                        _ => (0u8, 0u64, 0u64),
                    };
                    ec[k] = en;
                    hc[k] = gamma_in
                        + beta_in[0].mul_u64(tag)
                        + beta_in[1].mul_u64(beat)
                        + beta_in[2] * in_lut.eval_u64(direct_segs[5][cyc])
                        + beta_in[3] * in_lut.eval_u64(direct_segs[4][cyc]);
                }
            });
        let (cpu_in_leaf, r_in_leaf) =
            prove_bus_leaf(&en_in_b, &h_in_v, &r_in_gp, v_in_gp, &mut transcript);
        drop(en_in_b);
        drop(h_in_v);

        let eq_in_cyc = eq_table(&r_in_leaf);
        let cpu_in_words = [
            eval_word_slice_at(direct_segs[5], &in_lut, &eq_in_cyc),
            eval_word_slice_at(direct_segs[4], &in_lut, &eq_in_cyc),
        ];
        let (cpu_in_tag_eval, cpu_in_beat_eval) = trace
            .mpc
            .par_iter()
            .zip(eq_in_cyc.par_iter())
            .map(|(&mpc, &ew)| match decode_dma_op(rom.dma_op(mpc)) {
                Some((tag, false, beat)) if tag != crate::bus::TAG_HINT => {
                    (ew.mul_u64(tag), ew.mul_u64(beat as u64))
                }
                _ => (Gf128::ZERO, Gf128::ZERO),
            })
            .reduce(
                || (Gf128::ZERO, Gf128::ZERO),
                |(a0, a1), (b0, b1)| (a0 + b0, a1 + b1),
            );
        drop(eq_in_cyc);
        transcript.absorb_gf128_slice(b"pc-in-words", &cpu_in_words);
        transcript.absorb_gf128(b"pc-in-tag", cpu_in_tag_eval);
        transcript.absorb_gf128(b"pc-in-beat", cpu_in_beat_eval);
        push_word_claim(
            &mut mosaic_claims,
            5,
            &r_in_bit,
            &r_in_leaf,
            cpu_in_words[0],
        );
        push_word_claim(
            &mut mosaic_claims,
            4,
            &r_in_bit,
            &r_in_leaf,
            cpu_in_words[1],
        );

        // Now stream OUT bus cleanly!
        let leaves_out: Vec<Gf128> = (0..t)
            .into_par_iter()
            .map(|cyc| {
                if let Some((tag, true, beat)) = decode_dma_op(rom.dma_op(trace.mpc[cyc])) {
                    if tag != crate::bus::TAG_HINT {
                        return gamma_out
                            + beta_out[0].mul_u64(tag)
                            + beta_out[1].mul_u64(beat as u64)
                            + beta_out[2] * out_lut.eval_u64(direct_segs[5][cyc])
                            + beta_out[3] * out_lut.eval_u64(ba[cyc]);
                    }
                }
                Gf128::ONE
            })
            .collect();
        let (cpu_out_gp, r_out_gp, v_out_gp) = prove_grand_product(leaves_out, &mut transcript);

        let mut en_out_b = vec![0u8; t];
        let mut h_out_v = vec![Gf128::ZERO; t];
        en_out_b
            .par_chunks_mut(4096)
            .zip(h_out_v.par_chunks_mut(4096))
            .enumerate()
            .for_each(|(ci, (ec, hc))| {
                let base = ci * 4096;
                for k in 0..ec.len() {
                    let cyc = base + k;
                    let (en, tag, beat) = match decode_dma_op(rom.dma_op(trace.mpc[cyc])) {
                        Some((tag, true, beat)) if tag != crate::bus::TAG_HINT => {
                            (1u8, tag, beat as u64)
                        }
                        _ => (0u8, 0u64, 0u64),
                    };
                    ec[k] = en;
                    hc[k] = gamma_out
                        + beta_out[0].mul_u64(tag)
                        + beta_out[1].mul_u64(beat)
                        + beta_out[2] * out_lut.eval_u64(direct_segs[5][cyc])
                        + beta_out[3] * out_lut.eval_u64(ba[cyc]);
                }
            });
        let (cpu_out_leaf, r_out_leaf) =
            prove_bus_leaf(&en_out_b, &h_out_v, &r_out_gp, v_out_gp, &mut transcript);
        drop(en_out_b);
        drop(h_out_v);

        let eq_out_cyc = eq_table(&r_out_leaf);
        let cpu_out_words = [
            eval_word_slice_at(direct_segs[5], &out_lut, &eq_out_cyc),
            eval_word_slice_at(ba, &out_lut, &eq_out_cyc),
        ];
        let (cpu_out_tag_eval, cpu_out_beat_eval) = trace
            .mpc
            .par_iter()
            .zip(eq_out_cyc.par_iter())
            .map(|(&mpc, &ew)| match decode_dma_op(rom.dma_op(mpc)) {
                Some((tag, true, beat)) if tag != crate::bus::TAG_HINT => {
                    (ew.mul_u64(tag), ew.mul_u64(beat as u64))
                }
                _ => (Gf128::ZERO, Gf128::ZERO),
            })
            .reduce(
                || (Gf128::ZERO, Gf128::ZERO),
                |(a0, a1), (b0, b1)| (a0 + b0, a1 + b1),
            );
        drop(eq_out_cyc);
        transcript.absorb_gf128_slice(b"pc-out-words", &cpu_out_words);
        transcript.absorb_gf128(b"pc-out-tag", cpu_out_tag_eval);
        transcript.absorb_gf128(b"pc-out-beat", cpu_out_beat_eval);
        push_word_claim(
            &mut mosaic_claims,
            5,
            &r_out_bit,
            &r_out_leaf,
            cpu_out_words[0],
        );
        push_word_claim(
            &mut mosaic_claims,
            comp_bus_aux,
            &r_out_bit,
            &r_out_leaf,
            cpu_out_words[1],
        );

        let mut expected_in_root = Gf128::ONE;
        let mut expected_out_root = Gf128::ONE;

        let sha256_proof = if let (Some(ref sp), Some(ref flat), Some(sl), Some(cid)) = (
            sha_spec.as_deref(),
            sha_flat.as_ref(),
            coproc_layout.sha256_log_rows,
            comp_sha256,
        ) {
            let (cp, cls) = prove_coproc_bus(
                sp,
                cid,
                flat,
                sl,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                &mut transcript,
            );
            expected_in_root *= cp.in_bus.gp_proof.root_prod;
            expected_out_root *= cp.out_bus.gp_proof.root_prod;
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };
        let keccak_proof = if let (Some(ref sp), Some(ref flat), Some(kl), Some(cid)) = (
            kec_spec.as_deref(),
            kec_flat.as_ref(),
            coproc_layout.keccak_log_rows,
            comp_keccak,
        ) {
            let (cp, cls) = prove_coproc_bus(
                sp,
                cid,
                flat,
                kl,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                &mut transcript,
            );
            expected_in_root *= cp.in_bus.gp_proof.root_prod;
            expected_out_root *= cp.out_bus.gp_proof.root_prod;
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };
        let gf128_proof = if let (Some(ref sp), Some(ref flat), Some(gl), Some(cid)) = (
            gf_spec.as_deref(),
            gf_flat.as_ref(),
            coproc_layout.gf128_log_rows,
            comp_gf128,
        ) {
            let (cp, cls) = prove_coproc_bus(
                sp,
                cid,
                flat,
                gl,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                &mut transcript,
            );
            expected_in_root *= cp.in_bus.gp_proof.root_prod;
            expected_out_root *= cp.out_bus.gp_proof.root_prod;
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };
        let gf128_dot_proof = if let (Some(ref sp), Some(ref flat), Some(dl), Some(cid)) = (
            gf_dot_spec.as_deref(),
            gf_dot_flat.as_ref(),
            coproc_layout.gf128_dot_log_rows,
            comp_gf128_dot,
        ) {
            let (cp, cls) = prove_coproc_bus(
                sp,
                cid,
                flat,
                dl,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                &mut transcript,
            );
            expected_in_root *= cp.in_bus.gp_proof.root_prod;
            expected_out_root *= cp.out_bus.gp_proof.root_prod;
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };
        let gf128_mul16_proof = if let (Some(ref sp), Some(ref flat), Some(ml), Some(cid)) = (
            gf_mul16_spec.as_deref(),
            gf_mul16_flat.as_ref(),
            coproc_layout.gf128_mul16_log_rows,
            comp_gf128_mul16,
        ) {
            let (cp, cls) = prove_coproc_bus(
                sp,
                cid,
                flat,
                ml,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                &mut transcript,
            );
            expected_in_root *= cp.in_bus.gp_proof.root_prod;
            expected_out_root *= cp.out_bus.gp_proof.root_prod;
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };
        let mul32_8_proof = if let (Some(ref sp), Some(ref flat), Some(ml), Some(cid)) = (
            mul32_8_spec.as_deref(),
            mul32_8_flat.as_ref(),
            coproc_layout.mul32_8_log_rows,
            comp_mul32_8,
        ) {
            let (cp, cls) = prove_coproc_bus(
                sp,
                cid,
                flat,
                ml,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                &mut transcript,
            );
            expected_in_root *= cp.in_bus.gp_proof.root_prod;
            expected_out_root *= cp.out_bus.gp_proof.root_prod;
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };
        let ntt_bfly8_proof = if let (Some(ref sp), Some(ref flat), Some(nl), Some(cid)) = (
            ntt_bfly8_spec.as_deref(),
            ntt_bfly8_flat.as_ref(),
            coproc_layout.ntt_bfly8_log_rows,
            comp_ntt_bfly8,
        ) {
            let (cp, cls) = prove_coproc_bus(
                sp,
                cid,
                flat,
                nl,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                &mut transcript,
            );
            expected_in_root *= cp.in_bus.gp_proof.root_prod;
            expected_out_root *= cp.out_bus.gp_proof.root_prod;
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };
        let blake3_proof = if let (Some(ref sp), Some(ref flat), Some(bl), Some(cid)) = (
            blake3_spec.as_deref(),
            blake3_flat.as_ref(),
            coproc_layout.blake3_log_rows,
            comp_blake3,
        ) {
            let (cp, cls) = prove_coproc_bus(
                sp,
                cid,
                flat,
                bl,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                &mut transcript,
            );
            expected_in_root *= cp.in_bus.gp_proof.root_prod;
            expected_out_root *= cp.out_bus.gp_proof.root_prod;
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };
        let uint256_proof = if let (Some(ref sp), Some(ref flat), Some(ul), Some(cid)) = (
            uint256_spec.as_deref(),
            uint256_flat.as_ref(),
            coproc_layout.uint256_log_rows,
            comp_uint256,
        ) {
            let (cp, cls) = prove_coproc_bus(
                sp,
                cid,
                flat,
                ul,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                &mut transcript,
            );
            expected_in_root *= cp.in_bus.gp_proof.root_prod;
            expected_out_root *= cp.out_bus.gp_proof.root_prod;
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };
        let m31_mul8_proof = if let (Some(ref sp), Some(ref flat), Some(m31l), Some(cid)) = (
            m31_mul8_spec.as_deref(),
            m31_mul8_flat.as_ref(),
            coproc_layout.m31_mul8_log_rows,
            comp_m31_mul8,
        ) {
            let (cp, cls) = prove_coproc_bus(
                sp,
                cid,
                flat,
                m31l,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                &mut transcript,
            );
            expected_in_root *= cp.in_bus.gp_proof.root_prod;
            expected_out_root *= cp.out_bus.gp_proof.root_prod;
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };
        let gfb254_mul_proof = if let (Some(ref sp), Some(ref flat), Some(gbl), Some(cid)) = (
            gfb254_mul_spec.as_deref(),
            gfb254_mul_flat.as_ref(),
            coproc_layout.gfb254_mul_log_rows,
            comp_gfb254_mul,
        ) {
            let (cp, cls) = prove_coproc_bus(
                sp,
                cid,
                flat,
                gbl,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                &mut transcript,
            );
            expected_in_root *= cp.in_bus.gp_proof.root_prod;
            expected_out_root *= cp.out_bus.gp_proof.root_prod;
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };

        let mut custom_ccs_proofs: Vec<(u8, CcsCoprocProof)> =
            Vec::with_capacity(custom_ccs_flats.len());
        for (slot, ref flat) in &custom_ccs_flats {
            let slot_usize = *slot as usize;
            let tag = TAG_CUSTOM_CCS_BASE + *slot as u64;
            let sp = rom
                .custom_ccs_specs
                .iter()
                .find(|s| s.tag == tag)
                .ok_or(MagnetarError::InvalidParams("missing custom CCS spec"))?;
            let (log_rows, _) = coproc_layout.custom_ccs[slot_usize]
                .ok_or(MagnetarError::InvalidParams("missing custom CCS layout"))?;
            let cid = comp_custom_ccs[slot_usize]
                .ok_or(MagnetarError::InvalidParams("missing custom CCS comp_id"))?;
            let (cp, cls, _) = prove_ccs_coproc_bus_inner(
                sp,
                cid,
                flat,
                log_rows,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                None,
                &mut transcript,
            );
            expected_in_root *= cp.in_bus.gp_proof.root_prod;
            expected_out_root *= cp.out_bus.gp_proof.root_prod;
            mosaic_claims.extend(cls);
            custom_ccs_proofs.push((*slot, cp));
        }

        assert_eq!(cpu_in_gp.root_prod, expected_in_root);
        assert_eq!(cpu_out_gp.root_prod, expected_out_root);

        precompile_shout_owned = Some((
            r_in_leaf,
            cpu_in_leaf.en_eval,
            cpu_in_tag_eval,
            cpu_in_beat_eval,
            r_out_leaf,
            cpu_out_leaf.en_eval,
            cpu_out_tag_eval,
            cpu_out_beat_eval,
        ));
        Some(MagnetarPrecompilesProof {
            cpu_in_gp,
            cpu_in_leaf,
            cpu_in_words,
            cpu_in_tag_eval,
            cpu_in_beat_eval,
            cpu_out_gp,
            cpu_out_leaf,
            cpu_out_words,
            cpu_out_tag_eval,
            cpu_out_beat_eval,
            sha256_proof,
            keccak_proof,
            gf128_proof,
            gf128_dot_proof,
            gf128_mul16_proof,
            mul32_8_proof,
            ntt_bfly8_proof,
            blake3_proof,
            uint256_proof,
            m31_mul8_proof,
            gfb254_mul_proof,
            custom_ccs_proofs,
        })
    } else {
        None
    };
    drop(md_rows);
    drop(sha_flat);
    drop(kec_flat);
    drop(gf_flat);
    drop(gf_dot_flat);
    drop(gf_mul16_flat);
    drop(mul32_8_flat);
    drop(ntt_bfly8_flat);
    drop(blake3_flat);
    drop(uint256_flat);
    drop(m31_mul8_flat);
    drop(gfb254_mul_flat);
    drop(custom_ccs_flats);

    // =========================================================================
    // Step 6: Batched Bytecode BinaryShout (8 groups + optional bus views!)
    // =========================================================================
    let t_sh = Instant::now();
    let shout_spec = derive_shout_challenges(
        n,
        &vs_claims,
        &r_reg_idx_bit,
        &r_reg_idx_cyc,
        &reg_idx_evals,
        &shift_claims,
        &store_claims,
        md_shout
            .as_ref()
            .map(|(r, en, op)| (r.as_slice(), *en, *op)),
        precompile_shout_owned
            .as_ref()
            .map(|t| (t.0.as_slice(), t.1, t.2, t.3, t.4.as_slice(), t.5, t.6, t.7)),
        &mut transcript,
    );
    let shout_groups =
        build_shout_groups(rom, bc_addr_bits, &shout_spec, has_muldiv, has_precompiles);
    let bc_digits = split_addr_digits_u32(&trace.mpc, bc_d, 4);
    let bc_drefs: Vec<&[u8]> = bc_digits.iter().map(|v| v.as_slice()).collect();
    let (bytecode_shout_proof, bc_claims, shout_lams, shout_r_k) = prove_binary_shout_ext(
        &trace.mpc,
        &bc_drefs,
        bc_addr_bits,
        4,
        &shout_groups,
        &mut transcript,
    );
    push_onehot_claims(&mut mosaic_claims, 16 + ram_d, &bc_claims);
    let rom_opening = if let Some(crom) = committed_rom {
        let mut w = build_rom_col_weights(
            &shout_spec,
            &shout_lams,
            &bytecode_shout_proof.group_fetch_evals,
        );
        let eq_k = eq_table(&shout_r_k);
        let mut col_evals = compute_rom_col_evals(&crom.committed.packed, &eq_k);
        let (col_rounds, r_b) =
            prove_product2_rounds(&mut w, &mut col_evals, ROM_ROW_LOG_BITS, &mut transcript);
        let rom_point_eval = col_evals[0];
        transcript.absorb_gf128(b"rom-point-eval", rom_point_eval);
        let mut point = Vec::with_capacity(ROM_ROW_LOG_BITS + bc_addr_bits);
        point.extend_from_slice(&r_b);
        point.extend_from_slice(&shout_r_k);
        let mut rom_claims = vec![BitClaim {
            comp_id: 0,
            point,
            value: rom_point_eval,
        }];
        append_next_arch_first_rom_claim(
            &mut rom_claims,
            bc_addr_bits,
            vs_boundaries.next_after_end,
            &mut transcript,
        );
        let mosaic_proof = open_mosaic_ref(&crom.committed, &rom_claims, &mut transcript)?;
        Some(RomOpeningProof {
            col_sumcheck: SumcheckProof { rounds: col_rounds },
            rom_point_eval,
            mosaic_proof,
        })
    } else {
        None
    };
    drop(bc_digits);
    let kept_reg_inc = if keep_continuation_data {
        reg_inc_slice.to_vec()
    } else {
        Vec::new()
    };
    let kept_ram_inc = if keep_continuation_data {
        ram_inc_slice.to_vec()
    } else {
        Vec::new()
    };
    let kept_ram_addr = if keep_continuation_data {
        std::mem::take(&mut trace.ram_addr)
    } else {
        Vec::new()
    };
    // Drop `trace` BEFORE `open_mosaic` to keep peak RSS minimal!
    drop(trace);
    timings.bytecode_shout_ms = t_sh.elapsed().as_secs_f64() * 1e3;

    Ok(MagnetarSegmentPrepared {
        log_cycles: n,
        t_start: t_total,
        timings,
        committed,
        commitment,
        mosaic_claims,
        transcript,
        ram_r_bit: vs_claims.r_bit,
        ram_r_k: ram_twist_claims.r_k,
        ram_m0_eval,
        comp_mem_words,
        comp_mem_oh_base,
        reg_wa_digits,
        ram_digits: ram_digits_kept,
        ram_addr: kept_ram_addr,
        reg_inc: kept_reg_inc,
        ram_inc: kept_ram_inc,
        vs_proof,
        reg_twist: reg_twist_proof,
        reg_idx_evals,
        reg_idx_bits_proof,
        ram_twist: ram_twist_proof,
        ram_addr_bits_proof,
        shift_router: shift_router_proof,
        store_router: store_router_proof,
        muldiv: muldiv_proof_bundle,
        precompiles: precompiles_bundle,
        bytecode_shout: bytecode_shout_proof,
        rom_opening,
    })
}

pub(crate) struct MagnetarVerifyPrepared {
    pub layout: MosaicLayout,
    pub mosaic_claims: Vec<BitClaim>,
    pub transcript: Transcript,
    pub ram_r_bit: Vec<Gf128>,
    pub ram_r_k: Vec<Gf128>,
    pub comp_mem_words: Option<usize>,
    pub comp_mem_oh_base: Option<usize>,
}

/// Statement-Only Magnetar RV64I Verifier (Paper §5.5)!
///
/// Takes ONLY the public preprocessed ROM, public initial RAM, and `MagnetarProof`.
/// Touches ZERO witness or execution trace!
pub fn verify_magnetar(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    proof: &MagnetarProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<(), MagnetarError> {
    initial_ram
        .validate(rom.ram_addr_bits)
        .map_err(MagnetarError::InvalidParams)?;
    let init_ram_digest = initial_ram.digest(rom.ram_addr_bits);
    let empty_regs = SparseInitialRam::new();
    let bounds = VirtualSpartanBoundaries {
        init_mpc: rom.entry_mpc,
        final_mpc: rom.halt_mpc,
        next_after_end: None,
        active_pad: None,
    };
    let mut prep = verify_magnetar_before_open(
        rom,
        &init_ram_digest,
        Some(initial_ram),
        None,
        &empty_regs,
        bounds,
        None,
        None,
        proof,
        r1cs,
    )?;
    verify_mosaic(
        &prep.layout,
        &proof.commitment,
        &prep.mosaic_claims,
        &proof.mosaic_proof,
        &mut prep.transcript,
    )?;
    Ok(())
}

/// Statement-Only Magnetar verifier against a succinct [`CommittedRomHeader`].
pub fn verify_magnetar_committed_rom(
    rom_hdr: &CommittedRomHeader,
    initial_ram: &SparseInitialRam,
    proof: &MagnetarProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<(), MagnetarError> {
    verify_magnetar_committed_rom_with_ccs(rom_hdr, &[], initial_ram, proof, r1cs)
}

/// Statement-Only Magnetar verifier against a succinct [`CommittedRomHeader`] with custom CCS specs.
pub fn verify_magnetar_committed_rom_with_ccs(
    rom_hdr: &CommittedRomHeader,
    ccs_specs: &[DualCcsSpec],
    initial_ram: &SparseInitialRam,
    proof: &MagnetarProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<(), MagnetarError> {
    initial_ram
        .validate(rom_hdr.ram_addr_bits)
        .map_err(MagnetarError::InvalidParams)?;
    let init_ram_digest = initial_ram.digest(rom_hdr.ram_addr_bits);
    let empty_regs = SparseInitialRam::new();
    let bounds = VirtualSpartanBoundaries {
        init_mpc: rom_hdr.entry_mpc,
        final_mpc: rom_hdr.halt_mpc,
        next_after_end: None,
        active_pad: None,
    };
    let mut prep = verify_magnetar_before_open_committed_rom_with_ccs(
        rom_hdr,
        ccs_specs,
        &init_ram_digest,
        Some(initial_ram),
        None,
        &empty_regs,
        bounds,
        None,
        None,
        proof,
        r1cs,
    )?;
    verify_mosaic(
        &prep.layout,
        &proof.commitment,
        &prep.mosaic_claims,
        &proof.mosaic_proof,
        &mut prep.transcript,
    )?;
    Ok(())
}

enum RomOracle<'a> {
    Inline(&'a PreprocessedRom),
    Committed(&'a CommittedRomHeader),
}

struct RomMeta {
    rom_base: u64,
    ram_base: u64,
    ram_addr_bits: usize,
    rom_addr_bits: usize,
    precompile_cfg: PrecompileConfig,
    uses_muldiv: bool,
    uses_precompiles: bool,
    uses_bus_aux: bool,
    digest: [u8; 32],
}

pub(crate) fn verify_magnetar_before_open(
    rom: &PreprocessedRom,
    initial_ram_digest: &[u8; 32],
    initial_ram: Option<&SparseInitialRam>,
    m0_resolver: Option<&mut dyn FnMut(&[Gf128], &[Gf128]) -> Result<Gf128, TwistShoutError>>,
    initial_regs_sparse: &SparseInitialRam,
    vs_boundaries: VirtualSpartanBoundaries,
    segment_ctx_digest: Option<&[u8; 32]>,
    mem_cont_log_rows: Option<usize>,
    proof: &MagnetarProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<MagnetarVerifyPrepared, MagnetarError> {
    verify_magnetar_before_open_inner(
        RomOracle::Inline(rom),
        &rom.custom_ccs_specs,
        initial_ram_digest,
        initial_ram,
        m0_resolver,
        initial_regs_sparse,
        vs_boundaries,
        segment_ctx_digest,
        mem_cont_log_rows,
        proof,
        r1cs,
    )
}

#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn verify_magnetar_before_open_committed_rom(
    rom_hdr: &CommittedRomHeader,
    initial_ram_digest: &[u8; 32],
    initial_ram: Option<&SparseInitialRam>,
    m0_resolver: Option<&mut dyn FnMut(&[Gf128], &[Gf128]) -> Result<Gf128, TwistShoutError>>,
    initial_regs_sparse: &SparseInitialRam,
    vs_boundaries: VirtualSpartanBoundaries,
    segment_ctx_digest: Option<&[u8; 32]>,
    mem_cont_log_rows: Option<usize>,
    proof: &MagnetarProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<MagnetarVerifyPrepared, MagnetarError> {
    verify_magnetar_before_open_committed_rom_with_ccs(
        rom_hdr,
        &[],
        initial_ram_digest,
        initial_ram,
        m0_resolver,
        initial_regs_sparse,
        vs_boundaries,
        segment_ctx_digest,
        mem_cont_log_rows,
        proof,
        r1cs,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_magnetar_before_open_committed_rom_with_ccs(
    rom_hdr: &CommittedRomHeader,
    ccs_specs: &[DualCcsSpec],
    initial_ram_digest: &[u8; 32],
    initial_ram: Option<&SparseInitialRam>,
    m0_resolver: Option<&mut dyn FnMut(&[Gf128], &[Gf128]) -> Result<Gf128, TwistShoutError>>,
    initial_regs_sparse: &SparseInitialRam,
    vs_boundaries: VirtualSpartanBoundaries,
    segment_ctx_digest: Option<&[u8; 32]>,
    mem_cont_log_rows: Option<usize>,
    proof: &MagnetarProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<MagnetarVerifyPrepared, MagnetarError> {
    verify_magnetar_before_open_inner(
        RomOracle::Committed(rom_hdr),
        ccs_specs,
        initial_ram_digest,
        initial_ram,
        m0_resolver,
        initial_regs_sparse,
        vs_boundaries,
        segment_ctx_digest,
        mem_cont_log_rows,
        proof,
        r1cs,
    )
}

#[allow(clippy::too_many_arguments)]
fn verify_magnetar_before_open_inner(
    rom_oracle: RomOracle<'_>,
    ccs_specs: &[DualCcsSpec],
    initial_ram_digest: &[u8; 32],
    initial_ram: Option<&SparseInitialRam>,
    m0_resolver: Option<&mut dyn FnMut(&[Gf128], &[Gf128]) -> Result<Gf128, TwistShoutError>>,
    initial_regs_sparse: &SparseInitialRam,
    vs_boundaries: VirtualSpartanBoundaries,
    segment_ctx_digest: Option<&[u8; 32]>,
    mem_cont_log_rows: Option<usize>,
    proof: &MagnetarProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<MagnetarVerifyPrepared, MagnetarError> {
    warm_up_ring_switch();
    let meta = match rom_oracle {
        RomOracle::Inline(rom) => {
            if proof.rom_opening.is_some() {
                return Err(MagnetarError::InvalidParams(
                    "unexpected rom_opening for inline ROM",
                ));
            }
            rom.validate().map_err(MagnetarError::InvalidParams)?;
            RomMeta {
                rom_base: rom.rom_base,
                ram_base: rom.ram_base,
                ram_addr_bits: rom.ram_addr_bits,
                rom_addr_bits: rom.rom_addr_bits,
                precompile_cfg: rom.precompile_cfg,
                uses_muldiv: rom.uses_muldiv(),
                uses_precompiles: rom.uses_precompiles(),
                uses_bus_aux: rom.uses_bus_aux(),
                digest: rom_digest(rom),
            }
        }
        RomOracle::Committed(hdr) => {
            if proof.rom_opening.is_none() {
                return Err(MagnetarError::InvalidParams(
                    "missing rom_opening for committed ROM",
                ));
            }
            hdr.validate().map_err(MagnetarError::InvalidParams)?;
            RomMeta {
                rom_base: hdr.rom_base,
                ram_base: hdr.ram_base,
                ram_addr_bits: hdr.ram_addr_bits,
                rom_addr_bits: hdr.rom_addr_bits,
                precompile_cfg: hdr.precompile_cfg,
                uses_muldiv: hdr.uses_muldiv,
                uses_precompiles: hdr.uses_precompiles(),
                uses_bus_aux: hdr.uses_bus_aux(),
                digest: committed_rom_digest(hdr),
            }
        }
    };
    if let Some(mem) = initial_ram {
        mem.validate(meta.ram_addr_bits)
            .map_err(MagnetarError::InvalidParams)?;
    }
    initial_regs_sparse
        .validate(REG_ADDR_BITS)
        .map_err(MagnetarError::InvalidParams)?;
    let n = proof.log_cycles;
    let ram_addr_bits = meta.ram_addr_bits;
    let bc_addr_bits = padded_bc_addr_bits(meta.rom_addr_bits);
    let ram_d = ram_addr_bits / 4;
    let bc_d = bc_addr_bits / 4;
    let has_muldiv = meta.uses_muldiv;
    let has_precompiles = meta.uses_precompiles;
    let p_cfg = meta.precompile_cfg;
    if proof.muldiv.is_some() != has_muldiv {
        return Err(MagnetarError::InvalidParams(
            "muldiv proof presence mismatch with public ROM",
        ));
    }
    if proof.precompiles.is_some() != has_precompiles {
        return Err(MagnetarError::InvalidParams(
            "precompiles proof presence mismatch with public ROM",
        ));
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
            return Err(MagnetarError::InvalidParams(
                "precompile subproof presence mismatch with public ROM",
            ));
        }
        // Validate custom CCS mask & digest match supplied specs and proofs 1-to-1 ascending.
        let mut proof_mask = 0u16;
        let mut prev_slot: Option<u8> = None;
        for (slot, _) in &pre.custom_ccs_proofs {
            if (*slot as usize) >= MAX_CUSTOM_CCS_SLOTS {
                return Err(MagnetarError::InvalidParams(
                    "custom CCS slot out of bounds",
                ));
            }
            if prev_slot.is_some_and(|p| *slot <= p) {
                return Err(MagnetarError::InvalidParams(
                    "custom CCS proofs must be sorted strictly ascending by slot",
                ));
            }
            prev_slot = Some(*slot);
            proof_mask |= 1u16 << *slot;
        }
        if proof_mask != p_cfg.custom_ccs_mask {
            return Err(MagnetarError::InvalidParams(
                "custom CCS proof slots mismatch with public ROM mask",
            ));
        }
        let expected_ccs_digest = match rom_oracle {
            RomOracle::Inline(rom) => rom.ccs_specs_digest,
            RomOracle::Committed(hdr) => hdr.ccs_specs_digest,
        };
        if CcsPluginRegistry::digest_for_specs(p_cfg.custom_ccs_mask, ccs_specs)
            != expected_ccs_digest
        {
            return Err(MagnetarError::InvalidParams(
                "custom CCS specs digest mismatch with public ROM",
            ));
        }
    } else if p_cfg.custom_ccs_mask != 0 {
        return Err(MagnetarError::InvalidParams(
            "missing precompiles bundle for active custom CCS mask",
        ));
    }
    let coproc_layout = MagnetarCoprocLayout {
        has_bus_aux: meta.uses_bus_aux,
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
            let mut arr = [None; MAX_CUSTOM_CCS_SLOTS];
            if let Some(ref pre) = proof.precompiles {
                for (slot, cp) in &pre.custom_ccs_proofs {
                    let tag = TAG_CUSTOM_CCS_BASE + *slot as u64;
                    let sp = ccs_specs
                        .iter()
                        .find(|s| s.tag == tag)
                        .ok_or(MagnetarError::InvalidParams("missing custom CCS spec"))?;
                    arr[*slot as usize] = Some((cp.ccs_proof.log_rows, sp.row_log_bits));
                }
            }
            arr
        },
        mem_cont_log_rows,
    };
    let ids = compute_coproc_comp_ids(coproc_layout, ram_d, bc_d);
    let comp_bus_aux = ids.bus_aux;
    let comp_muldiv = ids.muldiv;
    let comp_sha256 = ids.sha256;
    let comp_keccak = ids.keccak;
    let comp_gf128 = ids.gf128;
    let comp_gf128_dot = ids.gf128_dot;
    let comp_gf128_mul16 = ids.gf128_mul16;
    let comp_mul32_8 = ids.mul32_8;
    let comp_ntt_bfly8 = ids.ntt_bfly8;
    let comp_blake3 = ids.blake3;
    let comp_uint256 = ids.uint256;
    let comp_m31_mul8 = ids.m31_mul8;
    let comp_gfb254_mul = ids.gfb254_mul;
    let comp_custom_ccs = ids.custom_ccs;
    let comp_mem_words = ids.mem_words;
    let comp_mem_oh_base = ids.mem_oh_base;

    let layout = magnetar_mosaic_layout(n, ram_addr_bits, bc_addr_bits, coproc_layout)?;
    if proof.commitment.log_size != layout.packed_log_len {
        return Err(MagnetarError::InvalidParams(
            "commitment log_size does not match layout",
        ));
    }
    let mut transcript = init_magnetar_transcript(
        &meta.digest,
        initial_ram_digest,
        n,
        bc_addr_bits,
        coproc_layout,
        segment_ctx_digest,
    );
    transcript.absorb_bytes(b"mosaic-root", &proof.commitment.root);

    let mut mosaic_claims: Vec<BitClaim> = Vec::with_capacity(96);

    // Step 2: Virtual Spartan + Cross-Step PC Continuity
    let vs_claims = verify_virtual_spartan_with_boundaries(
        meta.rom_base,
        meta.ram_base,
        vs_boundaries,
        n,
        meta.uses_bus_aux,
        r1cs,
        &proof.virtual_spartan,
        &mut transcript,
    )?;
    if let Some(ba_eval) = vs_claims.bus_aux {
        push_word_claim(
            &mut mosaic_claims,
            comp_bus_aux,
            &vs_claims.r_bit,
            &vs_claims.r_cyc,
            ba_eval,
        );
    }
    for s in 0..8 {
        push_word_claim(
            &mut mosaic_claims,
            s,
            &vs_claims.r_bit,
            &vs_claims.r_cyc,
            vs_claims.direct_seg_evals[s],
        );
    }
    let (r_p32, _) = pack32_point_and_scale();
    let mut pt_next_mpc = r_p32.to_vec();
    pt_next_mpc.push(Gf128::ZERO);
    push_word_claim(
        &mut mosaic_claims,
        7,
        &pt_next_mpc,
        &vs_claims.r_pc,
        vs_claims.ctrl_next_mpc_claim,
    );
    let mut pt_jalr_tgt = r_p32.to_vec();
    pt_jalr_tgt.push(Gf128::ONE);
    push_word_claim(
        &mut mosaic_claims,
        7,
        &pt_jalr_tgt,
        &vs_claims.r_pc,
        vs_claims.ctrl_jalr_tgt_claim,
    );

    // Step 3: Register BinaryTwist + Register Index-Bit Consistency
    let reg_cfg = TwistConfig {
        addr_bits: REG_ADDR_BITS,
        d: 2,
        c_bits: 3,
        num_addr_ports: 3,
        has_write_val_claim: true,
    };
    let reg_twist_claims = verify_binary_twist_with_m0_eval(
        reg_cfg,
        Some(initial_regs_sparse),
        None,
        &vs_claims.r_bit,
        &vs_claims.r_cyc,
        &[vs_claims.reg_rs1, vs_claims.reg_rs2, vs_claims.reg_rd],
        &proof.reg_twist,
        &mut transcript,
    )?;
    push_onehot_claims(&mut mosaic_claims, 10, &reg_twist_claims.onehot_claims);
    for cl in &reg_twist_claims.inc_claims {
        push_word_claim(&mut mosaic_claims, 8, &cl.r_bit, &cl.r_j, cl.value);
    }

    let r_reg_idx_bit = transcript.challenge_vec(3);
    let r_reg_idx_cyc = transcript.challenge_vec(n);
    transcript.absorb_gf128_slice(b"reg-idx-evals", &proof.reg_idx_evals);
    let reg_idx_eta = transcript.challenge_gf128();
    let reg_idx_comb = proof.reg_idx_evals[0]
        + reg_idx_eta * proof.reg_idx_evals[1]
        + reg_idx_eta.square() * proof.reg_idx_evals[2];
    let reg_idx_oh_claims = verify_addr_bits_consistency(
        3,
        2,
        3,
        REG_ADDR_BITS,
        &r_reg_idx_bit,
        &r_reg_idx_cyc,
        &[Gf128::ONE, reg_idx_eta, reg_idx_eta.square()],
        reg_idx_comb,
        &proof.reg_idx_bits_proof,
        &mut transcript,
    )?;
    push_onehot_claims(&mut mosaic_claims, 10, &reg_idx_oh_claims);

    // Step 4: RAM BinaryTwist + RAM Address-Bit Consistency
    let ram_cfg = TwistConfig {
        addr_bits: ram_addr_bits,
        d: ram_d,
        c_bits: 4,
        num_addr_ports: 1,
        has_write_val_claim: false,
    };
    let ram_twist_claims = verify_binary_twist_with_m0_eval(
        ram_cfg,
        initial_ram,
        m0_resolver,
        &vs_claims.r_bit,
        &vs_claims.r_cyc,
        &[vs_claims.ram_old],
        &proof.ram_twist,
        &mut transcript,
    )?;
    push_onehot_claims(&mut mosaic_claims, 16, &ram_twist_claims.onehot_claims);
    for cl in &ram_twist_claims.inc_claims {
        push_word_claim(&mut mosaic_claims, 9, &cl.r_bit, &cl.r_j, cl.value);
    }

    let ram_ab_claims = verify_addr_bits_consistency(
        1,
        ram_d,
        4,
        ram_addr_bits,
        &vs_claims.r_bit[0..5],
        &vs_claims.r_cyc,
        &[Gf128::ONE],
        vs_claims.ram_addr,
        &proof.ram_addr_bits_proof,
        &mut transcript,
    )?;
    push_onehot_claims(&mut mosaic_claims, 16, &ram_ab_claims);

    // Step 5: Shift & Store BinaryRouters
    let shift_claims = verify_shift_router(
        &vs_claims.r_bit,
        &vs_claims.r_cyc,
        vs_claims.shift_out,
        &proof.shift_router,
        &mut transcript,
    )?;
    push_word_claim(
        &mut mosaic_claims,
        0,
        &shift_claims.r_u,
        &shift_claims.r_shift_cyc,
        shift_claims.alu_a_claim,
    );

    let store_claims = verify_store_router(n, &proof.store_router, &mut transcript)?;
    push_word_claim(
        &mut mosaic_claims,
        9,
        &store_claims.r_st_bit,
        &store_claims.r_st_cyc,
        store_claims.inc_ram_claim,
    );
    push_word_claim(
        &mut mosaic_claims,
        4,
        &store_claims.r_u,
        &store_claims.r_st_cyc_out,
        store_claims.mem_old_claim,
    );
    push_word_claim(
        &mut mosaic_claims,
        5,
        &store_claims.r_u,
        &store_claims.r_st_cyc_out,
        store_claims.rs2_claim,
    );
    for k in 0..3 {
        let bits6: Vec<Gf128> = (0..6)
            .map(|b| Gf128::from_bool((((56 + k) >> b) & 1) != 0))
            .collect();
        push_word_claim(
            &mut mosaic_claims,
            6,
            &bits6,
            &store_claims.r_st_cyc_out,
            store_claims.low_addr_bit_claims[k],
        );
    }

    // Step 5b: Optional GKR Grand-Product Bus + RV64M MulDiv Coprocessor
    let mut md_shout: Option<(Vec<Gf128>, Gf128, Gf128)> = None;
    if let Some(ref md) = proof.muldiv {
        let r_bus_bit = transcript.challenge_vec(6);
        let beta_v = transcript.challenge_vec(5);
        let beta_bus: [Gf128; 5] = beta_v.try_into().unwrap();
        let gamma_bus = transcript.challenge_gf128();

        let (r_gp_leaf, v_gp_leaf) = verify_grand_product(n, &md.cpu_gp_proof, &mut transcript)?;
        let r_cpu_leaf_prime =
            verify_bus_leaf(&r_gp_leaf, v_gp_leaf, &md.cpu_leaf_proof, &mut transcript)?;

        let expected_h = gamma_bus
            + beta_bus[0].mul_u64(TAG_MULDIV)
            + beta_bus[1] * md.cpu_op_eval
            + beta_bus[2] * md.cpu_words[0]
            + beta_bus[3] * md.cpu_words[1]
            + beta_bus[4] * md.cpu_words[2];
        if md.cpu_leaf_proof.h_eval != expected_h {
            return Err(MagnetarError::InvalidParams(
                "CPU bus leaf hash evaluation mismatch",
            ));
        }

        transcript.absorb_gf128_slice(b"cpu-bus-words", &md.cpu_words);
        transcript.absorb_gf128(b"cpu-bus-op", md.cpu_op_eval);
        push_word_claim(
            &mut mosaic_claims,
            0,
            &r_bus_bit,
            &r_cpu_leaf_prime,
            md.cpu_words[0],
        );
        push_word_claim(
            &mut mosaic_claims,
            1,
            &r_bus_bit,
            &r_cpu_leaf_prime,
            md.cpu_words[1],
        );
        push_word_claim(
            &mut mosaic_claims,
            comp_bus_aux,
            &r_bus_bit,
            &r_cpu_leaf_prime,
            md.cpu_words[2],
        );

        let md_r1cs = universal_muldiv_r1cs();
        let (md_root_prod, md_claims) = verify_muldiv(
            comp_muldiv.unwrap(),
            &r_bus_bit,
            &beta_bus,
            gamma_bus,
            &md_r1cs,
            &md.muldiv_proof,
            &mut transcript,
        )?;
        if md.cpu_gp_proof.root_prod != md_root_prod {
            return Err(MagnetarError::InvalidParams(
                "CPU/MulDiv GKR Grand-Product root mismatch",
            ));
        }
        mosaic_claims.extend(md_claims);
        md_shout = Some((r_cpu_leaf_prime, md.cpu_leaf_proof.en_eval, md.cpu_op_eval));
    }

    // Step 5c: Optional Split (IN/OUT) GKR Grand-Product Bus + Precompiles
    let mut precompile_shout_owned: Option<(
        Vec<Gf128>,
        Gf128,
        Gf128,
        Gf128,
        Vec<Gf128>,
        Gf128,
        Gf128,
        Gf128,
    )> = None;
    if let Some(ref pre) = proof.precompiles {
        let r_in_bit = transcript.challenge_vec(6);
        let beta_in: [Gf128; 4] = transcript.challenge_vec(4).try_into().unwrap();
        let gamma_in = transcript.challenge_gf128();
        let r_out_bit = transcript.challenge_vec(6);
        let beta_out: [Gf128; 4] = transcript.challenge_vec(4).try_into().unwrap();
        let gamma_out = transcript.challenge_gf128();

        let (r_in_gp, v_in_gp) = verify_grand_product(n, &pre.cpu_in_gp, &mut transcript)?;
        let r_in_leaf = verify_bus_leaf(&r_in_gp, v_in_gp, &pre.cpu_in_leaf, &mut transcript)?;
        let expected_h_in = gamma_in
            + beta_in[0] * pre.cpu_in_tag_eval
            + beta_in[1] * pre.cpu_in_beat_eval
            + beta_in[2] * pre.cpu_in_words[0]
            + beta_in[3] * pre.cpu_in_words[1];
        if pre.cpu_in_leaf.h_eval != expected_h_in {
            return Err(MagnetarError::InvalidParams(
                "CPU precompile IN leaf hash mismatch",
            ));
        }
        transcript.absorb_gf128_slice(b"pc-in-words", &pre.cpu_in_words);
        transcript.absorb_gf128(b"pc-in-tag", pre.cpu_in_tag_eval);
        transcript.absorb_gf128(b"pc-in-beat", pre.cpu_in_beat_eval);
        push_word_claim(
            &mut mosaic_claims,
            5,
            &r_in_bit,
            &r_in_leaf,
            pre.cpu_in_words[0],
        );
        push_word_claim(
            &mut mosaic_claims,
            4,
            &r_in_bit,
            &r_in_leaf,
            pre.cpu_in_words[1],
        );

        let (r_out_gp, v_out_gp) = verify_grand_product(n, &pre.cpu_out_gp, &mut transcript)?;
        let r_out_leaf = verify_bus_leaf(&r_out_gp, v_out_gp, &pre.cpu_out_leaf, &mut transcript)?;
        let expected_h_out = gamma_out
            + beta_out[0] * pre.cpu_out_tag_eval
            + beta_out[1] * pre.cpu_out_beat_eval
            + beta_out[2] * pre.cpu_out_words[0]
            + beta_out[3] * pre.cpu_out_words[1];
        if pre.cpu_out_leaf.h_eval != expected_h_out {
            return Err(MagnetarError::InvalidParams(
                "CPU precompile OUT leaf hash mismatch",
            ));
        }
        transcript.absorb_gf128_slice(b"pc-out-words", &pre.cpu_out_words);
        transcript.absorb_gf128(b"pc-out-tag", pre.cpu_out_tag_eval);
        transcript.absorb_gf128(b"pc-out-beat", pre.cpu_out_beat_eval);
        push_word_claim(
            &mut mosaic_claims,
            5,
            &r_out_bit,
            &r_out_leaf,
            pre.cpu_out_words[0],
        );
        push_word_claim(
            &mut mosaic_claims,
            comp_bus_aux,
            &r_out_bit,
            &r_out_leaf,
            pre.cpu_out_words[1],
        );

        let mut expected_in_root = Gf128::ONE;
        let mut expected_out_root = Gf128::ONE;

        if let (Some(ref cp), Some(cid)) = (pre.sha256_proof.as_ref(), comp_sha256) {
            let sp = sha256_coproc_spec_cached();
            let (in_r, out_r, cls) = verify_coproc_bus(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                &mut transcript,
            )?;
            expected_in_root *= in_r;
            expected_out_root *= out_r;
            mosaic_claims.extend(cls);
        }
        if let (Some(ref cp), Some(cid)) = (pre.keccak_proof.as_ref(), comp_keccak) {
            let sp = keccak_coproc_spec_cached();
            let (in_r, out_r, cls) = verify_coproc_bus(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                &mut transcript,
            )?;
            expected_in_root *= in_r;
            expected_out_root *= out_r;
            mosaic_claims.extend(cls);
        }
        if let (Some(ref cp), Some(cid)) = (pre.gf128_proof.as_ref(), comp_gf128) {
            let sp = gf128_coproc_spec_cached();
            let (in_r, out_r, cls) = verify_coproc_bus(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                &mut transcript,
            )?;
            expected_in_root *= in_r;
            expected_out_root *= out_r;
            mosaic_claims.extend(cls);
        }
        if let (Some(ref cp), Some(cid)) = (pre.gf128_dot_proof.as_ref(), comp_gf128_dot) {
            let sp = gf128_dot_coproc_spec_cached();
            let (in_r, out_r, cls) = verify_coproc_bus(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                &mut transcript,
            )?;
            expected_in_root *= in_r;
            expected_out_root *= out_r;
            mosaic_claims.extend(cls);
        }
        if let (Some(ref cp), Some(cid)) = (pre.gf128_mul16_proof.as_ref(), comp_gf128_mul16) {
            let sp = gf128_mul16_coproc_spec_cached();
            let (in_r, out_r, cls) = verify_coproc_bus(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                &mut transcript,
            )?;
            expected_in_root *= in_r;
            expected_out_root *= out_r;
            mosaic_claims.extend(cls);
        }
        if let (Some(ref cp), Some(cid)) = (pre.mul32_8_proof.as_ref(), comp_mul32_8) {
            let sp = mul32_8_coproc_spec_cached();
            let (in_r, out_r, cls) = verify_coproc_bus(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                &mut transcript,
            )?;
            expected_in_root *= in_r;
            expected_out_root *= out_r;
            mosaic_claims.extend(cls);
        }
        if let (Some(ref cp), Some(cid)) = (pre.ntt_bfly8_proof.as_ref(), comp_ntt_bfly8) {
            let sp = ntt_bfly8_coproc_spec_cached();
            let (in_r, out_r, cls) = verify_coproc_bus(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                &mut transcript,
            )?;
            expected_in_root *= in_r;
            expected_out_root *= out_r;
            mosaic_claims.extend(cls);
        }
        if let (Some(ref cp), Some(cid)) = (pre.blake3_proof.as_ref(), comp_blake3) {
            let sp = blake3_coproc_spec_cached();
            let (in_r, out_r, cls) = verify_coproc_bus(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                &mut transcript,
            )?;
            expected_in_root *= in_r;
            expected_out_root *= out_r;
            mosaic_claims.extend(cls);
        }
        if let (Some(ref cp), Some(cid)) = (pre.uint256_proof.as_ref(), comp_uint256) {
            let sp = uint256_coproc_spec_cached();
            let (in_r, out_r, cls) = verify_coproc_bus(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                &mut transcript,
            )?;
            expected_in_root *= in_r;
            expected_out_root *= out_r;
            mosaic_claims.extend(cls);
        }
        if let (Some(ref cp), Some(cid)) = (pre.m31_mul8_proof.as_ref(), comp_m31_mul8) {
            let sp = m31_mul8_coproc_spec_cached();
            let (in_r, out_r, cls) = verify_coproc_bus(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                &mut transcript,
            )?;
            expected_in_root *= in_r;
            expected_out_root *= out_r;
            mosaic_claims.extend(cls);
        }
        if let (Some(ref cp), Some(cid)) = (pre.gfb254_mul_proof.as_ref(), comp_gfb254_mul) {
            let sp = gfb254_mul_coproc_spec_cached();
            let (in_r, out_r, cls) = verify_coproc_bus(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                &mut transcript,
            )?;
            expected_in_root *= in_r;
            expected_out_root *= out_r;
            mosaic_claims.extend(cls);
        }
        for (slot, cp) in &pre.custom_ccs_proofs {
            let tag = TAG_CUSTOM_CCS_BASE + *slot as u64;
            let sp = ccs_specs
                .iter()
                .find(|s| s.tag == tag)
                .ok_or(MagnetarError::InvalidParams("missing custom CCS spec"))?;
            let cid = comp_custom_ccs[*slot as usize]
                .ok_or(MagnetarError::InvalidParams("missing custom CCS comp_id"))?;
            let (in_r, out_r, cls, _) = verify_ccs_coproc_bus_inner(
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
                None,
                &mut transcript,
            )?;
            expected_in_root *= in_r;
            expected_out_root *= out_r;
            mosaic_claims.extend(cls);
        }

        if pre.cpu_in_gp.root_prod != expected_in_root {
            return Err(MagnetarError::InvalidParams(
                "CPU/Precompile IN GKR Grand-Product root mismatch",
            ));
        }
        if pre.cpu_out_gp.root_prod != expected_out_root {
            return Err(MagnetarError::InvalidParams(
                "CPU/Precompile OUT GKR Grand-Product root mismatch",
            ));
        }
        precompile_shout_owned = Some((
            r_in_leaf,
            pre.cpu_in_leaf.en_eval,
            pre.cpu_in_tag_eval,
            pre.cpu_in_beat_eval,
            r_out_leaf,
            pre.cpu_out_leaf.en_eval,
            pre.cpu_out_tag_eval,
            pre.cpu_out_beat_eval,
        ));
    }

    // Step 6: Batched Bytecode BinaryShout
    let shout_spec = derive_shout_challenges(
        n,
        &vs_claims,
        &r_reg_idx_bit,
        &r_reg_idx_cyc,
        &proof.reg_idx_evals,
        &shift_claims,
        &store_claims,
        md_shout
            .as_ref()
            .map(|(r, en, op)| (r.as_slice(), *en, *op)),
        precompile_shout_owned
            .as_ref()
            .map(|t| (t.0.as_slice(), t.1, t.2, t.3, t.4.as_slice(), t.5, t.6, t.7)),
        &mut transcript,
    );
    let bc_claims = match rom_oracle {
        RomOracle::Inline(inline_rom) => {
            let shout_groups = build_shout_groups(
                inline_rom,
                bc_addr_bits,
                &shout_spec,
                has_muldiv,
                has_precompiles,
            );
            verify_binary_shout(
                bc_addr_bits,
                bc_d,
                4,
                n,
                &shout_groups,
                &proof.bytecode_shout,
                &mut transcript,
            )?
        }
        RomOracle::Committed(hdr) => {
            let rom_open = proof
                .rom_opening
                .as_ref()
                .ok_or(MagnetarError::InvalidParams("missing rom_opening"))?;
            let r_js_ref: Vec<&[Gf128]> = shout_spec.r_js.iter().map(|v| v.as_slice()).collect();
            let (claims, lams, r_k, read_final) = verify_binary_shout_deferred(
                bc_addr_bits,
                bc_d,
                4,
                n,
                &shout_spec.group_claims,
                &r_js_ref,
                &proof.bytecode_shout,
                &mut transcript,
            )?;
            let w =
                build_rom_col_weights(&shout_spec, &lams, &proof.bytecode_shout.group_fetch_evals);
            let (r_b, col_final) = verify_sumcheck(
                &rom_open.col_sumcheck,
                read_final,
                ROM_ROW_LOG_BITS,
                2,
                &mut transcript,
            )
            .ok_or(MagnetarError::InvalidParams(
                "committed ROM column sumcheck failed",
            ))?;
            if col_final != mle_eval(&w, &r_b) * rom_open.rom_point_eval {
                return Err(MagnetarError::InvalidParams(
                    "committed ROM column sumcheck terminal mismatch",
                ));
            }
            transcript.absorb_gf128(b"rom-point-eval", rom_open.rom_point_eval);
            let rom_layout = MosaicLayout::from_log_bits(&[bc_addr_bits + ROM_ROW_LOG_BITS])?;
            let mut point = Vec::with_capacity(ROM_ROW_LOG_BITS + bc_addr_bits);
            point.extend_from_slice(&r_b);
            point.extend_from_slice(&r_k);
            let mut rom_claims = vec![BitClaim {
                comp_id: 0,
                point,
                value: rom_open.rom_point_eval,
            }];
            append_next_arch_first_rom_claim(
                &mut rom_claims,
                bc_addr_bits,
                vs_boundaries.next_after_end,
                &mut transcript,
            );
            verify_mosaic(
                &rom_layout,
                &hdr.rom_commitment,
                &rom_claims,
                &rom_open.mosaic_proof,
                &mut transcript,
            )?;
            claims
        }
    };
    push_onehot_claims(&mut mosaic_claims, 16 + ram_d, &bc_claims);

    Ok(MagnetarVerifyPrepared {
        layout,
        mosaic_claims,
        transcript,
        ram_r_bit: vs_claims.r_bit,
        ram_r_k: ram_twist_claims.r_k,
        comp_mem_words,
        comp_mem_oh_base,
    })
}

#[allow(clippy::too_many_arguments)]
fn derive_shout_challenges_lins(
    spec: &ShoutChallengeSpec,
    vs: &VirtualSpartanZkClaims,
    reg_idx_lins: &[ZkLinear; 3],
    q_lo_lin: &ZkLinear,
    q_hi_lin: &ZkLinear,
    q_st_lin: &ZkLinear,
    muldiv_lins: Option<(&ZkLinear, &ZkLinear)>,
    precompile_lins: Option<(
        &ZkLinear,
        &ZkLinear,
        &ZkLinear,
        &ZkLinear,
        &ZkLinear,
        &ZkLinear,
    )>,
) -> Vec<ZkLinear> {
    let mut g0_lin = vs.bc_imm.clone();
    let g0_2 = spec.g0.square();
    let g0_3 = g0_2 * spec.g0;
    g0_lin.add_scaled_in_place(&vs.bc_meta_lo, spec.g0);
    g0_lin.add_scaled_in_place(&vs.bc_meta_hi, g0_2);
    g0_lin.add_scaled_in_place(&vs.bc_flags, g0_3);

    let mut g2_lin = vs.sh_micro_pc_claim.clone();
    g2_lin.add_scaled_in_place(&vs.sh_arch_first_claim, spec.g2);

    let mut g5_lin = reg_idx_lins[0].clone();
    g5_lin.add_scaled_in_place(&reg_idx_lins[1], spec.g5);
    g5_lin.add_scaled_in_place(&reg_idx_lins[2], spec.g5.square());

    let mut g6_lin = q_lo_lin.clone();
    g6_lin.add_scaled_in_place(q_hi_lin, spec.g6);

    let mut out = vec![
        g0_lin,
        vs.pc_is_jalr_claim.clone(),
        g2_lin,
        vs.init_mpc_claim.clone(),
        vs.final_mpc_claim.clone(),
        g5_lin,
        g6_lin,
        q_st_lin.clone(),
    ];
    if let (Some(g8), Some((en_lin, op_lin))) = (spec.g8_opt, muldiv_lins) {
        let mut l = en_lin.clone();
        l.add_scaled_in_place(op_lin, g8);
        out.push(l);
    }
    if let (Some((g_in, g_out)), Some((en_in, tag_in, beat_in, en_out, tag_out, beat_out))) =
        (spec.pc_g_opt, precompile_lins)
    {
        let mut lin_in = en_in.clone();
        lin_in.add_scaled_in_place(tag_in, g_in);
        lin_in.add_scaled_in_place(beat_in, g_in.square());
        out.push(lin_in);

        let mut lin_out = en_out.clone();
        lin_out.add_scaled_in_place(tag_out, g_out);
        lin_out.add_scaled_in_place(beat_out, g_out.square());
        out.push(lin_out);
    }
    if let Some((_, ref pad_lin)) = vs.pad_mpc_claim {
        out.push(pad_lin.clone());
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_magnetar_committed_zk(
    rom: &PreprocessedRom,
    seg: MagnetarCommittedSegment,
    vs_boundaries: VirtualSpartanBoundaries,
    initial_regs_sparse: &SparseInitialRam,
    public_init_ram_digest: &[u8; 32],
    segment_ctx_digest: Option<&[u8; 32]>,
    ram_init_override: Option<&SparseInitialRam>,
    keep_continuation_data: bool,
    r1cs: Option<&DualCpuR1cs>,
    rng: &mut ZkRng,
) -> Result<MagnetarZkPrepared, MagnetarError> {
    prove_magnetar_committed_zk_with_rom_commitment(
        rom,
        None,
        seg,
        vs_boundaries,
        initial_regs_sparse,
        public_init_ram_digest,
        segment_ctx_digest,
        ram_init_override,
        keep_continuation_data,
        r1cs,
        rng,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_magnetar_committed_zk_with_rom_commitment(
    rom: &PreprocessedRom,
    committed_rom: Option<&CommittedRom>,
    seg: MagnetarCommittedSegment,
    vs_boundaries: VirtualSpartanBoundaries,
    initial_regs_sparse: &SparseInitialRam,
    public_init_ram_digest: &[u8; 32],
    segment_ctx_digest: Option<&[u8; 32]>,
    ram_init_override: Option<&SparseInitialRam>,
    keep_continuation_data: bool,
    r1cs: Option<&DualCpuR1cs>,
    rng: &mut ZkRng,
) -> Result<MagnetarZkPrepared, MagnetarError> {
    let owned_r1cs;
    let r1cs = match r1cs {
        Some(r) => r,
        None => {
            owned_r1cs = cached_dual_cpu_r1cs(rom.rom_base, rom.ram_base);
            owned_r1cs.as_ref()
        }
    };
    let MagnetarCommittedSegment {
        log_cycles: n,
        ram_addr_bits,
        bc_addr_bits,
        coproc_layout,
        comp_bus_aux,
        comp_muldiv,
        comp_sha256,
        comp_keccak,
        comp_gf128,
        comp_gf128_dot,
        comp_gf128_mul16,
        comp_mul32_8,
        comp_ntt_bfly8,
        comp_blake3,
        comp_uint256,
        comp_m31_mul8,
        comp_gfb254_mul,
        comp_custom_ccs,
        comp_mem_words,
        comp_mem_oh_base,
        t_start: t_total,
        mut timings,
        mut trace,
        layout,
        committed,
        commitment,
        md_rows,
        sha_spec,
        sha_flat,
        kec_spec,
        kec_flat,
        gf_spec,
        gf_flat,
        gf_dot_spec,
        gf_dot_flat,
        gf_mul16_spec,
        gf_mul16_flat,
        mul32_8_spec,
        mul32_8_flat,
        ntt_bfly8_spec,
        ntt_bfly8_flat,
        blake3_spec,
        blake3_flat,
        uint256_spec,
        uint256_flat,
        m31_mul8_spec,
        m31_mul8_flat,
        gfb254_mul_spec,
        gfb254_mul_flat,
        custom_ccs_flats,
    } = seg;
    let t = trace.num_cycles;
    let ram_d = ram_addr_bits / 4;
    let bc_d = bc_addr_bits / 4;
    let has_muldiv = rom.uses_muldiv();
    let has_precompiles = rom.uses_precompiles();
    let _p_cfg = rom.precompile_cfg;

    let rom_d = match committed_rom {
        Some(crom) => {
            crom.header
                .validate()
                .map_err(MagnetarError::InvalidParams)?;
            if crom.header.rom_addr_bits != rom.rom_addr_bits
                || crom.header.ram_addr_bits != rom.ram_addr_bits
                || crom.header.rom_base != rom.rom_base
                || crom.header.ram_base != rom.ram_base
                || crom.header.entry_mpc != rom.entry_mpc
                || crom.header.halt_mpc != rom.halt_mpc
                || crom.header.trap_mpc != rom.trap_mpc
                || crom.header.uses_muldiv != has_muldiv
                || crom.header.precompile_cfg != _p_cfg
                || crom.header.ccs_specs_digest != rom.ccs_specs_digest
            {
                return Err(MagnetarError::InvalidParams(
                    "CommittedRom header mismatch with PreprocessedRom",
                ));
            }
            committed_rom_digest(&crom.header)
        }
        None => rom_digest(rom),
    };

    let (zk_num_rand_slots, zk_num_prods) = zk_aux_budget_with_ccs(
        n,
        ram_addr_bits,
        bc_addr_bits,
        coproc_layout,
        &rom.custom_ccs_specs,
        &layout,
    );
    let mut zk_rng = rng.fork_child();
    let mut zk = ZkProverCtx::new(zk_num_rand_slots, zk_num_prods, &mut zk_rng);
    let cm_zk_aux = zk.commitment();
    let zk_aux_log_m = zk.log_m();

    let mut transcript = init_magnetar_transcript(
        &rom_d,
        public_init_ram_digest,
        n,
        bc_addr_bits,
        coproc_layout,
        segment_ctx_digest,
    );
    transcript.absorb_bytes(b"mosaic-root", &commitment.root);
    transcript.absorb_hash(b"zk-aux-cm", &cm_zk_aux);
    transcript.absorb_u64(b"zk-aux-log-m", zk_aux_log_m as u64);
    transcript.absorb_u64(b"zk-aux-rand", zk_num_rand_slots as u64);
    transcript.absorb_u64(b"zk-aux-prod", zk_num_prods as u64);

    let direct_segs: [&[u64]; 8] = core::array::from_fn(|s| {
        let spec = &layout.components[s];
        bytemuck::cast_slice(
            &committed.packed[spec.word_offset..spec.word_offset + spec.word_len()],
        )
    });
    let reg_inc_slice: &[u64] = {
        let spec = &layout.components[8];
        bytemuck::cast_slice(
            &committed.packed[spec.word_offset..spec.word_offset + spec.word_len()],
        )
    };
    let ram_inc_slice: &[u64] = {
        let spec = &layout.components[9];
        bytemuck::cast_slice(
            &committed.packed[spec.word_offset..spec.word_offset + spec.word_len()],
        )
    };
    let bus_aux_slice: Option<&[u64]> = if coproc_layout.has_bus_aux {
        let spec = &layout.components[comp_bus_aux];
        Some(bytemuck::cast_slice(
            &committed.packed[spec.word_offset..spec.word_offset + spec.word_len()],
        ))
    } else {
        None
    };

    let mut mosaic_claims: Vec<ZkBitClaim> = Vec::with_capacity(96);

    // Step 2: Virtual Spartan (ZK)
    let t_vs = Instant::now();
    let (vs_proof, vs_claims, vs_zk) = prove_virtual_spartan_with_boundaries_zk(
        rom,
        &trace,
        &direct_segs,
        bus_aux_slice,
        vs_boundaries,
        r1cs,
        &mut zk,
        &mut transcript,
    );
    if let (Some(ba_eval), Some(ba_lin)) = (vs_claims.bus_aux, vs_zk.bus_aux.as_ref()) {
        push_zk_word_claim(
            &mut mosaic_claims,
            comp_bus_aux,
            &vs_claims.r_bit,
            &vs_claims.r_cyc,
            ZkVal {
                val: ba_eval,
                lin: ba_lin.clone(),
            },
        );
    }
    for s in 0..8 {
        push_zk_word_claim(
            &mut mosaic_claims,
            s,
            &vs_claims.r_bit,
            &vs_claims.r_cyc,
            ZkVal {
                val: vs_claims.direct_seg_evals[s],
                lin: vs_zk.direct_seg_evals[s].clone(),
            },
        );
    }
    let (r_p32, _) = pack32_point_and_scale();
    let mut pt_next_mpc = r_p32.to_vec();
    pt_next_mpc.push(Gf128::ZERO);
    push_zk_word_claim(
        &mut mosaic_claims,
        7,
        &pt_next_mpc,
        &vs_claims.r_pc,
        ZkVal {
            val: vs_claims.ctrl_next_mpc_claim,
            lin: vs_zk.ctrl_next_mpc_claim.clone(),
        },
    );
    let mut pt_jalr_tgt = r_p32.to_vec();
    pt_jalr_tgt.push(Gf128::ONE);
    push_zk_word_claim(
        &mut mosaic_claims,
        7,
        &pt_jalr_tgt,
        &vs_claims.r_pc,
        ZkVal {
            val: vs_claims.ctrl_jalr_tgt_claim,
            lin: vs_zk.ctrl_jalr_tgt_claim.clone(),
        },
    );
    timings.virtual_spartan_ms = t_vs.elapsed().as_secs_f64() * 1e3;

    // Step 3: Register BinaryTwist + Index Consistency (ZK)
    let t_reg = Instant::now();
    let reg_cfg = TwistConfig {
        addr_bits: REG_ADDR_BITS,
        d: 2,
        c_bits: 3,
        num_addr_ports: 3,
        has_write_val_claim: true,
    };
    let mut ra1_u16: Vec<u16> = Vec::with_capacity(t);
    let mut ra2_u16: Vec<u16> = Vec::with_capacity(t);
    let mut wa_reg_u16: Vec<u16> = Vec::with_capacity(t);
    let mut reg_wa_old: Vec<u64> = Vec::with_capacity(t);
    unsafe {
        ra1_u16.set_len(t);
        ra2_u16.set_len(t);
        wa_reg_u16.set_len(t);
        reg_wa_old.set_len(t);
    }
    (
        ra1_u16.par_chunks_mut(16384),
        ra2_u16.par_chunks_mut(16384),
        wa_reg_u16.par_chunks_mut(16384),
        reg_wa_old.par_chunks_mut(16384),
        trace.mpc.par_chunks(16384),
    )
        .into_par_iter()
        .enumerate()
        .for_each(|(blk, (c1, c2, cw, cold, cmpc))| {
            let base = blk * 16384;
            for k in 0..cmpc.len() {
                let e = &rom.entries[cmpc[k] as usize];
                c1[k] = e.rs1 as u16;
                c2[k] = e.rs2 as u16;
                cw[k] = e.rd as u16;
                cold[k] = trace.rd_val[base + k] ^ reg_inc_slice[base + k];
            }
        });
    let mut reg_digits = split_addr_digits(&ra1_u16, 2, 3);
    reg_digits.extend(split_addr_digits(&ra2_u16, 2, 3));
    reg_digits.extend(split_addr_digits(&wa_reg_u16, 2, 3));
    let reg_drefs: Vec<&[u8]> = reg_digits.iter().map(|v| v.as_slice()).collect();
    let (reg_twist_proof, _, reg_twist_zk) = prove_binary_twist_inner(
        reg_cfg,
        &[
            PortAddrs::U16(&ra1_u16),
            PortAddrs::U16(&ra2_u16),
            PortAddrs::U16(&wa_reg_u16),
        ],
        &reg_drefs,
        &[&trace.rs1_val, &trace.rs2_val],
        &reg_wa_old,
        reg_inc_slice,
        initial_regs_sparse,
        &vs_claims.r_bit,
        &vs_claims.r_cyc,
        &[vs_claims.reg_rs1, vs_claims.reg_rs2, vs_claims.reg_rd],
        Some(&[
            vs_zk.reg_rs1.clone(),
            vs_zk.reg_rs2.clone(),
            vs_zk.reg_rd.clone(),
        ]),
        false,
        Some(&mut zk),
        &mut transcript,
    );
    drop(reg_wa_old);
    let reg_twist_zk = reg_twist_zk.unwrap();
    push_zk_onehot_claims(&mut mosaic_claims, 10, &reg_twist_zk.onehot_claims);
    for cl in &reg_twist_zk.inc_claims {
        push_zk_word_claim(&mut mosaic_claims, 8, &cl.r_bit, &cl.r_j, cl.value.clone());
    }

    let r_reg_idx_bit = transcript.challenge_vec(3);
    let r_reg_idx_cyc = transcript.challenge_vec(n);
    let eq_idx_b = eq_table(&r_reg_idx_bit);
    let eq_idx_c = eq_table(&r_reg_idx_cyc);
    let eval_reg_idx = |addrs: &[u16]| -> Gf128 {
        let mut bit_sums = [Gf128::ZERO; 6];
        let sums = (0..t)
            .into_par_iter()
            .fold(
                || [Gf128::ZERO; 6],
                |mut acc, j| {
                    let a = addrs[j];
                    let w = eq_idx_c[j];
                    for b in 0..6 {
                        if ((a >> b) & 1) != 0 {
                            acc[b] += w;
                        }
                    }
                    acc
                },
            )
            .reduce(
                || [Gf128::ZERO; 6],
                |mut a, b| {
                    for i in 0..6 {
                        a[i] += b[i];
                    }
                    a
                },
            );
        bit_sums.copy_from_slice(&sums);
        let mut out = Gf128::ZERO;
        for b in 0..6 {
            out += eq_idx_b[b] * bit_sums[b];
        }
        out
    };
    let reg_idx_evals_plain = [
        eval_reg_idx(&ra1_u16),
        eval_reg_idx(&ra2_u16),
        eval_reg_idx(&wa_reg_u16),
    ];
    drop(eq_idx_c);
    let (sent_reg_idx_vec, reg_idx_zvs) =
        zk.blind_wires(&reg_idx_evals_plain, b"reg-idx-evals", &mut transcript);
    let reg_idx_evals: [Gf128; 3] = [
        sent_reg_idx_vec[0],
        sent_reg_idx_vec[1],
        sent_reg_idx_vec[2],
    ];
    let reg_idx_eta = transcript.challenge_gf128();
    let mut reg_idx_comb_lin = reg_idx_zvs[0].lin.clone();
    reg_idx_comb_lin.add_scaled_in_place(&reg_idx_zvs[1].lin, reg_idx_eta);
    reg_idx_comb_lin.add_scaled_in_place(&reg_idx_zvs[2].lin, reg_idx_eta.square());

    let (reg_idx_bits_proof, _, reg_idx_zk_oh) = prove_addr_bits_consistency_inner(
        &reg_drefs,
        3,
        2,
        3,
        REG_ADDR_BITS,
        &r_reg_idx_bit,
        &r_reg_idx_cyc,
        &[Gf128::ONE, reg_idx_eta, reg_idx_eta.square()],
        Some(&reg_idx_comb_lin),
        Some(&mut zk),
        &mut transcript,
    );
    push_zk_onehot_claims(&mut mosaic_claims, 10, &reg_idx_zk_oh.unwrap());
    drop(ra1_u16);
    drop(ra2_u16);
    drop(wa_reg_u16);
    let reg_wa_digits = if keep_continuation_data {
        reg_digits.split_off(4)
    } else {
        Vec::new()
    };
    drop(reg_digits);
    timings.reg_twist_ms = t_reg.elapsed().as_secs_f64() * 1e3;

    // Step 4: RAM BinaryTwist + Address-Bit Consistency (ZK)
    let t_ram = Instant::now();
    let ram_cfg = TwistConfig {
        addr_bits: ram_addr_bits,
        d: ram_d,
        c_bits: 4,
        num_addr_ports: 1,
        has_write_val_claim: false,
    };
    let ram_digits = split_addr_digits_u32(&trace.ram_addr, ram_d, 4);
    let ram_drefs: Vec<&[u8]> = ram_digits.iter().map(|v| v.as_slice()).collect();
    let twist_init_ram = ram_init_override.unwrap_or(&trace.initial_ram);
    let (ram_twist_proof, _, ram_twist_zk) = prove_binary_twist_inner(
        ram_cfg,
        &[PortAddrs::U32(&trace.ram_addr)],
        &ram_drefs,
        &[],
        &trace.ram_old,
        ram_inc_slice,
        twist_init_ram,
        &vs_claims.r_bit,
        &vs_claims.r_cyc,
        &[vs_claims.ram_old],
        Some(&[vs_zk.ram_old.clone()]),
        ram_init_override.is_some(),
        Some(&mut zk),
        &mut transcript,
    );
    let ram_twist_zk = ram_twist_zk.unwrap();
    let ram_m0_blinded = ram_twist_zk.m0_blinded.clone();
    let ram_m0_eval = if ram_init_override.is_some() && !twist_init_ram.is_empty() {
        let eq_b = eq_table(&vs_claims.r_bit);
        let lut = ByteBitLut::from_weights(&eq_b);
        twist_init_ram.eval_mle(&lut, &ram_twist_zk.r_k)
    } else {
        Gf128::ZERO
    };
    push_zk_onehot_claims(&mut mosaic_claims, 16, &ram_twist_zk.onehot_claims);
    for cl in &ram_twist_zk.inc_claims {
        push_zk_word_claim(&mut mosaic_claims, 9, &cl.r_bit, &cl.r_j, cl.value.clone());
    }

    let (ram_addr_bits_proof, _, ram_ab_zk) = prove_addr_bits_consistency_inner(
        &ram_drefs,
        1,
        ram_d,
        4,
        ram_addr_bits,
        &vs_claims.r_bit[0..5],
        &vs_claims.r_cyc,
        &[Gf128::ONE],
        Some(&vs_zk.ram_addr),
        Some(&mut zk),
        &mut transcript,
    );
    push_zk_onehot_claims(&mut mosaic_claims, 16, &ram_ab_zk.unwrap());
    let ram_digits_kept = if keep_continuation_data {
        ram_digits
    } else {
        drop(ram_digits);
        Vec::new()
    };
    timings.ram_twist_ms = t_ram.elapsed().as_secs_f64() * 1e3;

    // Step 5: Shift & Store BinaryRouters (ZK)
    let t_rt = Instant::now();
    let (shift_router_proof, shift_claims, shift_zk) = prove_shift_router_inner(
        rom,
        &trace.mpc,
        direct_segs[0],
        &vs_claims.r_bit,
        &vs_claims.r_cyc,
        vs_claims.shift_out,
        Some(&vs_zk.shift_out),
        Some(&mut zk),
        &mut transcript,
    );
    let shift_zk = shift_zk.unwrap();
    push_zk_word_claim(
        &mut mosaic_claims,
        0,
        &shift_zk.r_u,
        &shift_zk.r_shift_cyc,
        shift_zk.alu_a_zv.clone(),
    );

    let (store_router_proof, store_claims, store_zk) = prove_store_router_inner(
        rom,
        &trace.mpc,
        ram_inc_slice,
        direct_segs[4],
        direct_segs[5],
        direct_segs[6],
        Some(&mut zk),
        &mut transcript,
    );
    let store_zk = store_zk.unwrap();
    push_zk_word_claim(
        &mut mosaic_claims,
        9,
        &store_zk.r_st_bit,
        &store_zk.r_st_cyc,
        store_zk.inc_ram_zv.clone(),
    );
    push_zk_word_claim(
        &mut mosaic_claims,
        4,
        &store_zk.r_u,
        &store_zk.r_st_cyc_out,
        store_zk.mem_old_zv.clone(),
    );
    push_zk_word_claim(
        &mut mosaic_claims,
        5,
        &store_zk.r_u,
        &store_zk.r_st_cyc_out,
        store_zk.rs2_zv.clone(),
    );
    for k in 0..3 {
        let bits6: Vec<Gf128> = (0..6)
            .map(|b| Gf128::from_bool((((56 + k) >> b) & 1) != 0))
            .collect();
        push_zk_word_claim(
            &mut mosaic_claims,
            6,
            &bits6,
            &store_zk.r_st_cyc_out,
            store_zk.low_addr_bit_zvs[k].clone(),
        );
    }
    timings.routers_ms = t_rt.elapsed().as_secs_f64() * 1e3;

    // Step 5b: Optional GKR Grand-Product Bus + RV64M MulDiv (ZK)
    let t_md = Instant::now();
    let mut md_shout: Option<(Vec<Gf128>, Gf128, Gf128)> = None;
    let mut md_shout_lins: Option<(ZkLinear, ZkLinear)> = None;
    let muldiv_proof_bundle = if has_muldiv {
        let ba = bus_aux_slice.unwrap();
        let md_r = md_rows.as_ref().unwrap();
        let md_log = coproc_layout.muldiv_log_rows.unwrap();
        let md_cid = comp_muldiv.unwrap();
        let r_bus_bit = transcript.challenge_vec(6);
        let beta_v = transcript.challenge_vec(5);
        let beta_bus: [Gf128; 5] = beta_v.try_into().unwrap();
        let gamma_bus = transcript.challenge_gf128();
        let eq_bus6 = eq_table(&r_bus_bit);
        let bus_lut = ByteBitLut::from_weights(&eq_bus6);

        let leaves: Vec<Gf128> = (0..t)
            .into_par_iter()
            .map(|cyc| {
                let mpc = trace.mpc[cyc];
                let e = &rom.entries[mpc as usize];
                if ((e.flags >> F_RD_MULDIV) & 1) != 0 && rom.dma_op(mpc) == 0 {
                    let op_u8 = (e.branch_mpc & 0xf) as u64;
                    gamma_bus
                        + beta_bus[0].mul_u64(TAG_MULDIV)
                        + beta_bus[1].mul_u64(op_u8)
                        + beta_bus[2] * bus_lut.eval_u64(direct_segs[0][cyc])
                        + beta_bus[3] * bus_lut.eval_u64(direct_segs[1][cyc])
                        + beta_bus[4] * bus_lut.eval_u64(ba[cyc])
                } else {
                    Gf128::ONE
                }
            })
            .collect();
        let (cpu_gp_proof, r_gp_leaf, v_gp_leaf, gp_zk) =
            prove_grand_product_inner(leaves, Some(&mut zk), &mut transcript);
        let (v_gp_leaf_zv, cpu_root_zv) = gp_zk.unwrap();

        let mut en_bits = vec![0u8; t];
        let mut h_vals = vec![Gf128::ZERO; t];
        en_bits
            .par_chunks_mut(4096)
            .zip(h_vals.par_chunks_mut(4096))
            .enumerate()
            .for_each(|(ci, (ec, hc))| {
                let base = ci * 4096;
                for k in 0..ec.len() {
                    let cyc = base + k;
                    let mpc = trace.mpc[cyc];
                    let e = &rom.entries[mpc as usize];
                    ec[k] = if ((e.flags >> F_RD_MULDIV) & 1) != 0 && rom.dma_op(mpc) == 0 {
                        1u8
                    } else {
                        0u8
                    };
                    let op_u8 = (e.branch_mpc & 0xf) as u64;
                    hc[k] = gamma_bus
                        + beta_bus[0].mul_u64(TAG_MULDIV)
                        + beta_bus[1].mul_u64(op_u8)
                        + beta_bus[2] * bus_lut.eval_u64(direct_segs[0][cyc])
                        + beta_bus[3] * bus_lut.eval_u64(direct_segs[1][cyc])
                        + beta_bus[4] * bus_lut.eval_u64(ba[cyc]);
                }
            });
        let (cpu_leaf_proof, r_cpu_leaf_prime, leaf_zk) = prove_bus_leaf_inner(
            &en_bits,
            &h_vals,
            &r_gp_leaf,
            v_gp_leaf,
            Some(&v_gp_leaf_zv.lin),
            Some(&mut zk),
            &mut transcript,
        );
        drop(en_bits);
        drop(h_vals);
        let (cpu_en_zv, cpu_h_zv) = leaf_zk.unwrap();
        let eq_leaf_cyc = eq_table(&r_cpu_leaf_prime);
        let cpu_words_plain = [
            eval_word_slice_at(direct_segs[0], &bus_lut, &eq_leaf_cyc),
            eval_word_slice_at(direct_segs[1], &bus_lut, &eq_leaf_cyc),
            eval_word_slice_at(ba, &bus_lut, &eq_leaf_cyc),
        ];
        let cpu_op_plain: Gf128 = trace
            .mpc
            .par_iter()
            .zip(eq_leaf_cyc.par_iter())
            .map(|(&mpc, &ew)| {
                let op = (rom.entries[mpc as usize].branch_mpc & 0xf) as u64;
                if op != 0 {
                    ew.mul_u64(op)
                } else {
                    Gf128::ZERO
                }
            })
            .reduce(|| Gf128::ZERO, |a, b| a + b);
        drop(eq_leaf_cyc);

        let (sent_cw, cw_zvs) = zk.blind_wires(&cpu_words_plain, b"cpu-bus-words", &mut transcript);
        let cpu_words = [sent_cw[0], sent_cw[1], sent_cw[2]];
        let (cpu_op_eval, op_zv) = zk.blind_wire(cpu_op_plain, b"cpu-bus-op", &mut transcript);

        let mut exp_h_lin = ZkLinear::public(gamma_bus + beta_bus[0].mul_u64(TAG_MULDIV));
        exp_h_lin.add_scaled_in_place(&op_zv.lin, beta_bus[1]);
        exp_h_lin.add_scaled_in_place(&cw_zvs[0].lin, beta_bus[2]);
        exp_h_lin.add_scaled_in_place(&cw_zvs[1].lin, beta_bus[3]);
        exp_h_lin.add_scaled_in_place(&cw_zvs[2].lin, beta_bus[4]);
        zk.assert_eq(&cpu_h_zv.lin, &exp_h_lin);

        push_zk_word_claim(
            &mut mosaic_claims,
            0,
            &r_bus_bit,
            &r_cpu_leaf_prime,
            cw_zvs[0].clone(),
        );
        push_zk_word_claim(
            &mut mosaic_claims,
            1,
            &r_bus_bit,
            &r_cpu_leaf_prime,
            cw_zvs[1].clone(),
        );
        push_zk_word_claim(
            &mut mosaic_claims,
            comp_bus_aux,
            &r_bus_bit,
            &r_cpu_leaf_prime,
            cw_zvs[2].clone(),
        );

        let md_r1cs = universal_muldiv_r1cs();
        let (muldiv_proof, _, md_zk) = prove_muldiv_inner(
            md_cid,
            md_r,
            md_log,
            &r_bus_bit,
            &beta_bus,
            gamma_bus,
            &md_r1cs,
            Some(&mut zk),
            &mut transcript,
        );
        let (md_root_zv, md_zk_claims) = md_zk.unwrap();
        zk.assert_eq(&cpu_root_zv.lin, &md_root_zv.lin);
        mosaic_claims.extend(md_zk_claims);
        md_shout = Some((r_cpu_leaf_prime, cpu_en_zv.val, cpu_op_plain));
        md_shout_lins = Some((cpu_en_zv.lin, op_zv.lin));
        Some(MagnetarMulDivProof {
            cpu_gp_proof,
            cpu_leaf_proof,
            cpu_words,
            cpu_op_eval,
            muldiv_proof,
        })
    } else {
        None
    };
    timings.muldiv_ms = t_md.elapsed().as_secs_f64() * 1e3;

    // Step 5c: Optional Split (IN/OUT) GKR Grand-Product Bus + Precompiles (ZK)
    let t_pc = Instant::now();
    let mut precompile_shout_owned: Option<(
        Vec<Gf128>,
        Gf128,
        Gf128,
        Gf128,
        Vec<Gf128>,
        Gf128,
        Gf128,
        Gf128,
    )> = None;
    let mut precompile_shout_lins: Option<(
        ZkLinear,
        ZkLinear,
        ZkLinear,
        ZkLinear,
        ZkLinear,
        ZkLinear,
    )> = None;
    let precompiles_bundle = if has_precompiles {
        let ba = bus_aux_slice.unwrap();
        let r_in_bit = transcript.challenge_vec(6);
        let beta_in: [Gf128; 4] = transcript.challenge_vec(4).try_into().unwrap();
        let gamma_in = transcript.challenge_gf128();
        let r_out_bit = transcript.challenge_vec(6);
        let beta_out: [Gf128; 4] = transcript.challenge_vec(4).try_into().unwrap();
        let gamma_out = transcript.challenge_gf128();

        let eq_in6 = eq_table(&r_in_bit);
        let in_lut = ByteBitLut::from_weights(&eq_in6);
        let eq_out6 = eq_table(&r_out_bit);
        let out_lut = ByteBitLut::from_weights(&eq_out6);

        // Stream IN bus completely and drop all IN buffers BEFORE allocating OUT bus!
        let leaves_in: Vec<Gf128> = (0..t)
            .into_par_iter()
            .map(|cyc| {
                if let Some((tag, false, beat)) = decode_dma_op(rom.dma_op(trace.mpc[cyc])) {
                    if tag != crate::bus::TAG_HINT {
                        return gamma_in
                            + beta_in[0].mul_u64(tag)
                            + beta_in[1].mul_u64(beat as u64)
                            + beta_in[2] * in_lut.eval_u64(direct_segs[5][cyc])
                            + beta_in[3] * in_lut.eval_u64(direct_segs[4][cyc]);
                    }
                }
                Gf128::ONE
            })
            .collect();
        let (cpu_in_gp, r_in_gp, v_in_gp, in_gp_zk) =
            prove_grand_product_inner(leaves_in, Some(&mut zk), &mut transcript);
        let (v_in_gp_zv, cpu_in_root_zv) = in_gp_zk.unwrap();

        let mut en_in_b = vec![0u8; t];
        let mut h_in_v = vec![Gf128::ZERO; t];
        en_in_b
            .par_chunks_mut(4096)
            .zip(h_in_v.par_chunks_mut(4096))
            .enumerate()
            .for_each(|(ci, (ec, hc))| {
                let base = ci * 4096;
                for k in 0..ec.len() {
                    let cyc = base + k;
                    let (en, tag, beat) = match decode_dma_op(rom.dma_op(trace.mpc[cyc])) {
                        Some((tag, false, beat)) if tag != crate::bus::TAG_HINT => {
                            (1u8, tag, beat as u64)
                        }
                        _ => (0u8, 0u64, 0u64),
                    };
                    ec[k] = en;
                    hc[k] = gamma_in
                        + beta_in[0].mul_u64(tag)
                        + beta_in[1].mul_u64(beat)
                        + beta_in[2] * in_lut.eval_u64(direct_segs[5][cyc])
                        + beta_in[3] * in_lut.eval_u64(direct_segs[4][cyc]);
                }
            });
        let (cpu_in_leaf, r_in_leaf, in_leaf_zk) = prove_bus_leaf_inner(
            &en_in_b,
            &h_in_v,
            &r_in_gp,
            v_in_gp,
            Some(&v_in_gp_zv.lin),
            Some(&mut zk),
            &mut transcript,
        );
        drop(en_in_b);
        drop(h_in_v);
        let (in_en_zv, in_h_zv) = in_leaf_zk.unwrap();
        let eq_in_cyc = eq_table(&r_in_leaf);
        let cpu_in_words_plain = [
            eval_word_slice_at(direct_segs[5], &in_lut, &eq_in_cyc),
            eval_word_slice_at(direct_segs[4], &in_lut, &eq_in_cyc),
        ];
        let (cpu_in_tag_plain, cpu_in_beat_plain) = trace
            .mpc
            .par_iter()
            .zip(eq_in_cyc.par_iter())
            .map(|(&mpc, &ew)| match decode_dma_op(rom.dma_op(mpc)) {
                Some((tag, false, beat)) if tag != crate::bus::TAG_HINT => {
                    (ew.mul_u64(tag), ew.mul_u64(beat as u64))
                }
                _ => (Gf128::ZERO, Gf128::ZERO),
            })
            .reduce(
                || (Gf128::ZERO, Gf128::ZERO),
                |(a0, a1), (b0, b1)| (a0 + b0, a1 + b1),
            );
        drop(eq_in_cyc);
        let (sent_iw, iw_zvs) =
            zk.blind_wires(&cpu_in_words_plain, b"pc-in-words", &mut transcript);
        let cpu_in_words = [sent_iw[0], sent_iw[1]];
        let (cpu_in_tag_eval, in_tag_zv) =
            zk.blind_wire(cpu_in_tag_plain, b"pc-in-tag", &mut transcript);
        let (cpu_in_beat_eval, in_beat_zv) =
            zk.blind_wire(cpu_in_beat_plain, b"pc-in-beat", &mut transcript);

        let mut exp_h_in = ZkLinear::public(gamma_in);
        exp_h_in.add_scaled_in_place(&in_tag_zv.lin, beta_in[0]);
        exp_h_in.add_scaled_in_place(&in_beat_zv.lin, beta_in[1]);
        exp_h_in.add_scaled_in_place(&iw_zvs[0].lin, beta_in[2]);
        exp_h_in.add_scaled_in_place(&iw_zvs[1].lin, beta_in[3]);
        zk.assert_eq(&in_h_zv.lin, &exp_h_in);
        push_zk_word_claim(
            &mut mosaic_claims,
            5,
            &r_in_bit,
            &r_in_leaf,
            iw_zvs[0].clone(),
        );
        push_zk_word_claim(
            &mut mosaic_claims,
            4,
            &r_in_bit,
            &r_in_leaf,
            iw_zvs[1].clone(),
        );

        // Now stream OUT bus cleanly!
        let leaves_out: Vec<Gf128> = (0..t)
            .into_par_iter()
            .map(|cyc| {
                if let Some((tag, true, beat)) = decode_dma_op(rom.dma_op(trace.mpc[cyc])) {
                    if tag != crate::bus::TAG_HINT {
                        return gamma_out
                            + beta_out[0].mul_u64(tag)
                            + beta_out[1].mul_u64(beat as u64)
                            + beta_out[2] * out_lut.eval_u64(direct_segs[5][cyc])
                            + beta_out[3] * out_lut.eval_u64(ba[cyc]);
                    }
                }
                Gf128::ONE
            })
            .collect();
        let (cpu_out_gp, r_out_gp, v_out_gp, out_gp_zk) =
            prove_grand_product_inner(leaves_out, Some(&mut zk), &mut transcript);
        let (v_out_gp_zv, cpu_out_root_zv) = out_gp_zk.unwrap();

        let mut en_out_b = vec![0u8; t];
        let mut h_out_v = vec![Gf128::ZERO; t];
        en_out_b
            .par_chunks_mut(4096)
            .zip(h_out_v.par_chunks_mut(4096))
            .enumerate()
            .for_each(|(ci, (ec, hc))| {
                let base = ci * 4096;
                for k in 0..ec.len() {
                    let cyc = base + k;
                    let (en, tag, beat) = match decode_dma_op(rom.dma_op(trace.mpc[cyc])) {
                        Some((tag, true, beat)) if tag != crate::bus::TAG_HINT => {
                            (1u8, tag, beat as u64)
                        }
                        _ => (0u8, 0u64, 0u64),
                    };
                    ec[k] = en;
                    hc[k] = gamma_out
                        + beta_out[0].mul_u64(tag)
                        + beta_out[1].mul_u64(beat)
                        + beta_out[2] * out_lut.eval_u64(direct_segs[5][cyc])
                        + beta_out[3] * out_lut.eval_u64(ba[cyc]);
                }
            });
        let (cpu_out_leaf, r_out_leaf, out_leaf_zk) = prove_bus_leaf_inner(
            &en_out_b,
            &h_out_v,
            &r_out_gp,
            v_out_gp,
            Some(&v_out_gp_zv.lin),
            Some(&mut zk),
            &mut transcript,
        );
        drop(en_out_b);
        drop(h_out_v);
        let (out_en_zv, out_h_zv) = out_leaf_zk.unwrap();
        let eq_out_cyc = eq_table(&r_out_leaf);
        let cpu_out_words_plain = [
            eval_word_slice_at(direct_segs[5], &out_lut, &eq_out_cyc),
            eval_word_slice_at(ba, &out_lut, &eq_out_cyc),
        ];
        let (cpu_out_tag_plain, cpu_out_beat_plain) = trace
            .mpc
            .par_iter()
            .zip(eq_out_cyc.par_iter())
            .map(|(&mpc, &ew)| match decode_dma_op(rom.dma_op(mpc)) {
                Some((tag, true, beat)) if tag != crate::bus::TAG_HINT => {
                    (ew.mul_u64(tag), ew.mul_u64(beat as u64))
                }
                _ => (Gf128::ZERO, Gf128::ZERO),
            })
            .reduce(
                || (Gf128::ZERO, Gf128::ZERO),
                |(a0, a1), (b0, b1)| (a0 + b0, a1 + b1),
            );
        drop(eq_out_cyc);
        let (sent_ow, ow_zvs) =
            zk.blind_wires(&cpu_out_words_plain, b"pc-out-words", &mut transcript);
        let cpu_out_words = [sent_ow[0], sent_ow[1]];
        let (cpu_out_tag_eval, out_tag_zv) =
            zk.blind_wire(cpu_out_tag_plain, b"pc-out-tag", &mut transcript);
        let (cpu_out_beat_eval, out_beat_zv) =
            zk.blind_wire(cpu_out_beat_plain, b"pc-out-beat", &mut transcript);

        let mut exp_h_out = ZkLinear::public(gamma_out);
        exp_h_out.add_scaled_in_place(&out_tag_zv.lin, beta_out[0]);
        exp_h_out.add_scaled_in_place(&out_beat_zv.lin, beta_out[1]);
        exp_h_out.add_scaled_in_place(&ow_zvs[0].lin, beta_out[2]);
        exp_h_out.add_scaled_in_place(&ow_zvs[1].lin, beta_out[3]);
        zk.assert_eq(&out_h_zv.lin, &exp_h_out);
        push_zk_word_claim(
            &mut mosaic_claims,
            5,
            &r_out_bit,
            &r_out_leaf,
            ow_zvs[0].clone(),
        );
        push_zk_word_claim(
            &mut mosaic_claims,
            comp_bus_aux,
            &r_out_bit,
            &r_out_leaf,
            ow_zvs[1].clone(),
        );

        let mut in_roots = Vec::with_capacity(4);
        let mut out_roots = Vec::with_capacity(4);

        let sha256_proof = if let (Some(ref sp), Some(ref flat), Some(sl), Some(cid)) = (
            sha_spec.as_deref(),
            sha_flat.as_ref(),
            coproc_layout.sha256_log_rows,
            comp_sha256,
        ) {
            let (cp, _, cp_zk) = prove_coproc_bus_inner(
                sp,
                cid,
                flat,
                sl,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                Some(&mut zk),
                &mut transcript,
            );
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };
        let keccak_proof = if let (Some(ref sp), Some(ref flat), Some(kl), Some(cid)) = (
            kec_spec.as_deref(),
            kec_flat.as_ref(),
            coproc_layout.keccak_log_rows,
            comp_keccak,
        ) {
            let (cp, _, cp_zk) = prove_coproc_bus_inner(
                sp,
                cid,
                flat,
                kl,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                Some(&mut zk),
                &mut transcript,
            );
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };
        let gf128_proof = if let (Some(ref sp), Some(ref flat), Some(gl), Some(cid)) = (
            gf_spec.as_deref(),
            gf_flat.as_ref(),
            coproc_layout.gf128_log_rows,
            comp_gf128,
        ) {
            let (cp, _, cp_zk) = prove_coproc_bus_inner(
                sp,
                cid,
                flat,
                gl,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                Some(&mut zk),
                &mut transcript,
            );
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };
        let gf128_dot_proof = if let (Some(ref sp), Some(ref flat), Some(dl), Some(cid)) = (
            gf_dot_spec.as_deref(),
            gf_dot_flat.as_ref(),
            coproc_layout.gf128_dot_log_rows,
            comp_gf128_dot,
        ) {
            let (cp, _, cp_zk) = prove_coproc_bus_inner(
                sp,
                cid,
                flat,
                dl,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                Some(&mut zk),
                &mut transcript,
            );
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };
        let gf128_mul16_proof = if let (Some(ref sp), Some(ref flat), Some(ml), Some(cid)) = (
            gf_mul16_spec.as_deref(),
            gf_mul16_flat.as_ref(),
            coproc_layout.gf128_mul16_log_rows,
            comp_gf128_mul16,
        ) {
            let (cp, _, cp_zk) = prove_coproc_bus_inner(
                sp,
                cid,
                flat,
                ml,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                Some(&mut zk),
                &mut transcript,
            );
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };
        let mul32_8_proof = if let (Some(ref sp), Some(ref flat), Some(ml), Some(cid)) = (
            mul32_8_spec.as_deref(),
            mul32_8_flat.as_ref(),
            coproc_layout.mul32_8_log_rows,
            comp_mul32_8,
        ) {
            let (cp, _, cp_zk) = prove_coproc_bus_inner(
                sp,
                cid,
                flat,
                ml,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                Some(&mut zk),
                &mut transcript,
            );
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };
        let ntt_bfly8_proof = if let (Some(ref sp), Some(ref flat), Some(nl), Some(cid)) = (
            ntt_bfly8_spec.as_deref(),
            ntt_bfly8_flat.as_ref(),
            coproc_layout.ntt_bfly8_log_rows,
            comp_ntt_bfly8,
        ) {
            let (cp, _, cp_zk) = prove_coproc_bus_inner(
                sp,
                cid,
                flat,
                nl,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                Some(&mut zk),
                &mut transcript,
            );
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };
        let blake3_proof = if let (Some(ref sp), Some(ref flat), Some(bl), Some(cid)) = (
            blake3_spec.as_deref(),
            blake3_flat.as_ref(),
            coproc_layout.blake3_log_rows,
            comp_blake3,
        ) {
            let (cp, _, cp_zk) = prove_coproc_bus_inner(
                sp,
                cid,
                flat,
                bl,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                Some(&mut zk),
                &mut transcript,
            );
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };
        let uint256_proof = if let (Some(ref sp), Some(ref flat), Some(ul), Some(cid)) = (
            uint256_spec.as_deref(),
            uint256_flat.as_ref(),
            coproc_layout.uint256_log_rows,
            comp_uint256,
        ) {
            let (cp, _, cp_zk) = prove_coproc_bus_inner(
                sp,
                cid,
                flat,
                ul,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                Some(&mut zk),
                &mut transcript,
            );
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };
        let m31_mul8_proof = if let (Some(ref sp), Some(ref flat), Some(m31l), Some(cid)) = (
            m31_mul8_spec.as_deref(),
            m31_mul8_flat.as_ref(),
            coproc_layout.m31_mul8_log_rows,
            comp_m31_mul8,
        ) {
            let (cp, _, cp_zk) = prove_coproc_bus_inner(
                sp,
                cid,
                flat,
                m31l,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                Some(&mut zk),
                &mut transcript,
            );
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };
        let gfb254_mul_proof = if let (Some(ref sp), Some(ref flat), Some(gbl), Some(cid)) = (
            gfb254_mul_spec.as_deref(),
            gfb254_mul_flat.as_ref(),
            coproc_layout.gfb254_mul_log_rows,
            comp_gfb254_mul,
        ) {
            let (cp, _, cp_zk) = prove_coproc_bus_inner(
                sp,
                cid,
                flat,
                gbl,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                Some(&mut zk),
                &mut transcript,
            );
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };

        let mut custom_ccs_proofs: Vec<(u8, CcsCoprocProof)> =
            Vec::with_capacity(custom_ccs_flats.len());
        for (slot, ref flat) in &custom_ccs_flats {
            let slot_usize = *slot as usize;
            let tag = TAG_CUSTOM_CCS_BASE + *slot as u64;
            let sp = rom
                .custom_ccs_specs
                .iter()
                .find(|s| s.tag == tag)
                .ok_or(MagnetarError::InvalidParams("missing custom CCS spec"))?;
            let (log_rows, _) = coproc_layout.custom_ccs[slot_usize]
                .ok_or(MagnetarError::InvalidParams("missing custom CCS layout"))?;
            let cid = comp_custom_ccs[slot_usize]
                .ok_or(MagnetarError::InvalidParams("missing custom CCS comp_id"))?;
            let (cp, _, cp_zk) = prove_ccs_coproc_bus_inner(
                sp,
                cid,
                flat,
                log_rows,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                Some(&mut zk),
                &mut transcript,
            );
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
            custom_ccs_proofs.push((*slot, cp));
        }

        let mut acc_in = in_roots[0].clone();
        for r in &in_roots[1..] {
            acc_in = zk.prove_product(&acc_in, r, &mut transcript);
        }
        zk.assert_eq(&cpu_in_root_zv.lin, &acc_in.lin);

        let mut acc_out = out_roots[0].clone();
        for r in &out_roots[1..] {
            acc_out = zk.prove_product(&acc_out, r, &mut transcript);
        }
        zk.assert_eq(&cpu_out_root_zv.lin, &acc_out.lin);

        precompile_shout_owned = Some((
            r_in_leaf,
            in_en_zv.val,
            cpu_in_tag_plain,
            cpu_in_beat_plain,
            r_out_leaf,
            out_en_zv.val,
            cpu_out_tag_plain,
            cpu_out_beat_plain,
        ));
        precompile_shout_lins = Some((
            in_en_zv.lin,
            in_tag_zv.lin,
            in_beat_zv.lin,
            out_en_zv.lin,
            out_tag_zv.lin,
            out_beat_zv.lin,
        ));
        Some(MagnetarPrecompilesProof {
            cpu_in_gp,
            cpu_in_leaf,
            cpu_in_words,
            cpu_in_tag_eval,
            cpu_in_beat_eval,
            cpu_out_gp,
            cpu_out_leaf,
            cpu_out_words,
            cpu_out_tag_eval,
            cpu_out_beat_eval,
            sha256_proof,
            keccak_proof,
            gf128_proof,
            gf128_dot_proof,
            gf128_mul16_proof,
            mul32_8_proof,
            ntt_bfly8_proof,
            blake3_proof,
            uint256_proof,
            m31_mul8_proof,
            gfb254_mul_proof,
            custom_ccs_proofs,
        })
    } else {
        None
    };
    drop(md_rows);
    drop(sha_flat);
    drop(kec_flat);
    drop(gf_flat);
    drop(gf_dot_flat);
    drop(gf_mul16_flat);
    drop(mul32_8_flat);
    drop(ntt_bfly8_flat);
    drop(blake3_flat);
    drop(uint256_flat);
    drop(m31_mul8_flat);
    drop(gfb254_mul_flat);
    drop(custom_ccs_flats);
    timings.precompiles_ms = t_pc.elapsed().as_secs_f64() * 1e3;

    // Step 6: Batched Bytecode BinaryShout + optional CommittedRom (ZK)
    let t_sh = Instant::now();
    let shout_spec = derive_shout_challenges(
        n,
        &vs_claims,
        &r_reg_idx_bit,
        &r_reg_idx_cyc,
        &reg_idx_evals_plain,
        &shift_claims,
        &store_claims,
        md_shout
            .as_ref()
            .map(|(r, en, op)| (r.as_slice(), *en, *op)),
        precompile_shout_owned
            .as_ref()
            .map(|t| (t.0.as_slice(), t.1, t.2, t.3, t.4.as_slice(), t.5, t.6, t.7)),
        &mut transcript,
    );
    let shout_group_lins = derive_shout_challenges_lins(
        &shout_spec,
        &vs_zk,
        &[
            reg_idx_zvs[0].lin.clone(),
            reg_idx_zvs[1].lin.clone(),
            reg_idx_zvs[2].lin.clone(),
        ],
        &shift_zk.q_lo_zv.lin,
        &shift_zk.q_hi_zv.lin,
        &store_zk.q_st_zv.lin,
        md_shout_lins.as_ref().map(|(a, b)| (a, b)),
        precompile_shout_lins
            .as_ref()
            .map(|t| (&t.0, &t.1, &t.2, &t.3, &t.4, &t.5)),
    );
    let shout_groups =
        build_shout_groups(rom, bc_addr_bits, &shout_spec, has_muldiv, has_precompiles);
    let bc_digits = split_addr_digits_u32(&trace.mpc, bc_d, 4);
    let bc_drefs: Vec<&[u8]> = bc_digits.iter().map(|v| v.as_slice()).collect();
    let (bytecode_shout_proof, _, shout_lams, shout_r_k, shout_zk) = prove_binary_shout_ext_inner(
        &trace.mpc,
        &bc_drefs,
        bc_addr_bits,
        4,
        &shout_groups,
        Some(&shout_group_lins),
        committed_rom.is_none(),
        Some(&mut zk),
        &mut transcript,
    );
    let (bc_zk_oh, read_final_zv, fetch_zvs) = shout_zk.unwrap();
    push_zk_onehot_claims(&mut mosaic_claims, 16 + ram_d, &bc_zk_oh);

    let rom_opening = if let Some(crom) = committed_rom {
        let fetch_unblinded: Vec<Gf128> = fetch_zvs.iter().map(|z| z.val).collect();
        let mut w = build_rom_col_weights(&shout_spec, &shout_lams, &fetch_unblinded);
        let eq_k = eq_table(&shout_r_k);
        let mut col_evals = compute_rom_col_evals(&crom.committed.packed, &eq_k);
        let (col_rounds, r_b, col_final_zv) = prove_product2_rounds_opt(
            &mut w,
            &mut col_evals,
            ROM_ROW_LOG_BITS,
            Some(read_final_zv.val),
            Some(&read_final_zv.lin),
            Some(&mut zk),
            &mut transcript,
        );
        let rom_point_eval = col_evals[0];
        let g_cnt = shout_spec.group_claims.len();
        let eq_rb = eq_table(&r_b);
        let mut w_lin = ZkLinear::zero();
        let mut unit = vec![Gf128::ZERO; g_cnt];
        for g in 0..g_cnt {
            unit[g] = Gf128::ONE;
            let wg = build_rom_col_weights(&shout_spec, &shout_lams, &unit);
            unit[g] = Gf128::ZERO;
            let coeff = Gf128::dot(&wg, &eq_rb);
            w_lin.add_scaled_in_place(&fetch_zvs[g].lin, coeff);
        }
        zk.assert_eq(&col_final_zv.unwrap().lin, &w_lin.scale(rom_point_eval));
        transcript.absorb_gf128(b"rom-point-eval", rom_point_eval);
        let mut point = Vec::with_capacity(ROM_ROW_LOG_BITS + bc_addr_bits);
        point.extend_from_slice(&r_b);
        point.extend_from_slice(&shout_r_k);
        let mut rom_claims = vec![BitClaim {
            comp_id: 0,
            point,
            value: rom_point_eval,
        }];
        append_next_arch_first_rom_claim(
            &mut rom_claims,
            bc_addr_bits,
            vs_boundaries.next_after_end,
            &mut transcript,
        );
        let mosaic_proof = open_mosaic_ref(&crom.committed, &rom_claims, &mut transcript)?;
        Some(RomOpeningProof {
            col_sumcheck: SumcheckProof { rounds: col_rounds },
            rom_point_eval,
            mosaic_proof,
        })
    } else {
        None
    };
    drop(bc_digits);
    let kept_reg_inc = if keep_continuation_data {
        reg_inc_slice.to_vec()
    } else {
        Vec::new()
    };
    let kept_ram_inc = if keep_continuation_data {
        ram_inc_slice.to_vec()
    } else {
        Vec::new()
    };
    let kept_ram_addr = if keep_continuation_data {
        std::mem::take(&mut trace.ram_addr)
    } else {
        Vec::new()
    };
    drop(trace);
    timings.bytecode_shout_ms = t_sh.elapsed().as_secs_f64() * 1e3;

    Ok(MagnetarZkPrepared {
        log_cycles: n,
        t_start: t_total,
        timings,
        committed,
        commitment,
        cm_zk_aux,
        zk_aux_log_m,
        zk_num_rand_slots,
        zk_num_prods,
        zk,
        rng: zk_rng,
        mosaic_claims,
        transcript,
        ram_r_bit: vs_claims.r_bit,
        ram_r_k: ram_twist_zk.r_k,
        ram_m0_eval,
        ram_m0_blinded,
        comp_mem_words,
        comp_mem_oh_base,
        reg_wa_digits,
        ram_digits: ram_digits_kept,
        ram_addr: kept_ram_addr,
        reg_inc: kept_reg_inc,
        ram_inc: kept_ram_inc,
        vs_proof,
        reg_twist: reg_twist_proof,
        reg_idx_evals,
        reg_idx_bits_proof,
        ram_twist: ram_twist_proof,
        ram_addr_bits_proof,
        shift_router: shift_router_proof,
        store_router: store_router_proof,
        muldiv: muldiv_proof_bundle,
        precompiles: precompiles_bundle,
        bytecode_shout: bytecode_shout_proof,
        rom_opening,
    })
}

pub(crate) struct MagnetarZkVerifyPrepared<'a> {
    pub layout: MosaicLayout,
    pub mosaic_claims: Vec<ZkVerifyBitClaim>,
    pub transcript: Transcript,
    pub zk: ZkVerifierCtx<'a>,
    #[allow(dead_code)]
    pub ram_r_bit: Vec<Gf128>,
    #[allow(dead_code)]
    pub ram_r_k: Vec<Gf128>,
    #[allow(dead_code)]
    pub ram_m0_lin: Option<ZkLinear>,
    #[allow(dead_code)]
    pub comp_mem_words: Option<usize>,
    #[allow(dead_code)]
    pub comp_mem_oh_base: Option<usize>,
}

/// Statement-only 120-bit Zero-Knowledge Magnetar Verifier (inline ROM).
pub fn verify_magnetar_zk(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    proof: &MagnetarZkProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<(), MagnetarError> {
    initial_ram
        .validate(rom.ram_addr_bits)
        .map_err(MagnetarError::InvalidParams)?;
    let init_ram_digest = initial_ram.digest(rom.ram_addr_bits);
    let empty_regs = SparseInitialRam::new();
    let bounds = VirtualSpartanBoundaries {
        init_mpc: rom.entry_mpc,
        final_mpc: rom.halt_mpc,
        next_after_end: None,
        active_pad: None,
    };
    let mut prep = verify_magnetar_zk_before_open(
        rom,
        &init_ram_digest,
        Some(initial_ram),
        None,
        &empty_regs,
        bounds,
        None,
        None,
        proof,
        r1cs,
    )?;
    verify_mosaic_zk_with_ctx(
        &prep.layout,
        &proof.commitment,
        &prep.mosaic_claims,
        &proof.mosaic_zk_proof,
        &mut prep.zk,
        &mut prep.transcript,
    )?;
    prep.zk
        .finish(&proof.zk_aux_proof, &mut prep.transcript)
        .map_err(MagnetarError::InvalidParams)?;
    Ok(())
}

/// Statement-only 120-bit Zero-Knowledge Magnetar Verifier against a succinct [`CommittedRomHeader`].
pub fn verify_magnetar_zk_committed_rom(
    rom_hdr: &CommittedRomHeader,
    initial_ram: &SparseInitialRam,
    proof: &MagnetarZkProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<(), MagnetarError> {
    verify_magnetar_zk_committed_rom_with_ccs(rom_hdr, &[], initial_ram, proof, r1cs)
}

/// Statement-only 120-bit Zero-Knowledge Magnetar Verifier against a succinct [`CommittedRomHeader`]
/// with custom CCS specs.
pub fn verify_magnetar_zk_committed_rom_with_ccs(
    rom_hdr: &CommittedRomHeader,
    ccs_specs: &[DualCcsSpec],
    initial_ram: &SparseInitialRam,
    proof: &MagnetarZkProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<(), MagnetarError> {
    initial_ram
        .validate(rom_hdr.ram_addr_bits)
        .map_err(MagnetarError::InvalidParams)?;
    let init_ram_digest = initial_ram.digest(rom_hdr.ram_addr_bits);
    let empty_regs = SparseInitialRam::new();
    let bounds = VirtualSpartanBoundaries {
        init_mpc: rom_hdr.entry_mpc,
        final_mpc: rom_hdr.halt_mpc,
        next_after_end: None,
        active_pad: None,
    };
    let mut prep = verify_magnetar_zk_before_open_committed_rom_with_ccs(
        rom_hdr,
        ccs_specs,
        &init_ram_digest,
        Some(initial_ram),
        None,
        &empty_regs,
        bounds,
        None,
        None,
        proof,
        r1cs,
    )?;
    verify_mosaic_zk_with_ctx(
        &prep.layout,
        &proof.commitment,
        &prep.mosaic_claims,
        &proof.mosaic_zk_proof,
        &mut prep.zk,
        &mut prep.transcript,
    )?;
    prep.zk
        .finish(&proof.zk_aux_proof, &mut prep.transcript)
        .map_err(MagnetarError::InvalidParams)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_magnetar_zk_before_open<'a>(
    rom: &PreprocessedRom,
    initial_ram_digest: &[u8; 32],
    initial_ram: Option<&SparseInitialRam>,
    m0_resolver: Option<&mut dyn FnMut(&[Gf128], &[Gf128]) -> Result<Gf128, TwistShoutError>>,
    initial_regs_sparse: &SparseInitialRam,
    vs_boundaries: VirtualSpartanBoundaries,
    segment_ctx_digest: Option<&[u8; 32]>,
    mem_cont_log_rows: Option<usize>,
    proof: &'a MagnetarZkProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<MagnetarZkVerifyPrepared<'a>, MagnetarError> {
    verify_magnetar_zk_before_open_inner(
        RomOracle::Inline(rom),
        &rom.custom_ccs_specs,
        initial_ram_digest,
        initial_ram,
        m0_resolver,
        initial_regs_sparse,
        vs_boundaries,
        segment_ctx_digest,
        mem_cont_log_rows,
        proof,
        r1cs,
    )
}

#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn verify_magnetar_zk_before_open_committed_rom<'a>(
    rom_hdr: &CommittedRomHeader,
    initial_ram_digest: &[u8; 32],
    initial_ram: Option<&SparseInitialRam>,
    m0_resolver: Option<&mut dyn FnMut(&[Gf128], &[Gf128]) -> Result<Gf128, TwistShoutError>>,
    initial_regs_sparse: &SparseInitialRam,
    vs_boundaries: VirtualSpartanBoundaries,
    segment_ctx_digest: Option<&[u8; 32]>,
    mem_cont_log_rows: Option<usize>,
    proof: &'a MagnetarZkProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<MagnetarZkVerifyPrepared<'a>, MagnetarError> {
    verify_magnetar_zk_before_open_committed_rom_with_ccs(
        rom_hdr,
        &[],
        initial_ram_digest,
        initial_ram,
        m0_resolver,
        initial_regs_sparse,
        vs_boundaries,
        segment_ctx_digest,
        mem_cont_log_rows,
        proof,
        r1cs,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_magnetar_zk_before_open_committed_rom_with_ccs<'a>(
    rom_hdr: &CommittedRomHeader,
    ccs_specs: &[DualCcsSpec],
    initial_ram_digest: &[u8; 32],
    initial_ram: Option<&SparseInitialRam>,
    m0_resolver: Option<&mut dyn FnMut(&[Gf128], &[Gf128]) -> Result<Gf128, TwistShoutError>>,
    initial_regs_sparse: &SparseInitialRam,
    vs_boundaries: VirtualSpartanBoundaries,
    segment_ctx_digest: Option<&[u8; 32]>,
    mem_cont_log_rows: Option<usize>,
    proof: &'a MagnetarZkProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<MagnetarZkVerifyPrepared<'a>, MagnetarError> {
    verify_magnetar_zk_before_open_inner(
        RomOracle::Committed(rom_hdr),
        ccs_specs,
        initial_ram_digest,
        initial_ram,
        m0_resolver,
        initial_regs_sparse,
        vs_boundaries,
        segment_ctx_digest,
        mem_cont_log_rows,
        proof,
        r1cs,
    )
}

#[allow(clippy::too_many_arguments)]
fn verify_magnetar_zk_before_open_inner<'a>(
    rom_oracle: RomOracle<'_>,
    ccs_specs: &[DualCcsSpec],
    initial_ram_digest: &[u8; 32],
    initial_ram: Option<&SparseInitialRam>,
    m0_resolver: Option<&mut dyn FnMut(&[Gf128], &[Gf128]) -> Result<Gf128, TwistShoutError>>,
    initial_regs_sparse: &SparseInitialRam,
    vs_boundaries: VirtualSpartanBoundaries,
    segment_ctx_digest: Option<&[u8; 32]>,
    mem_cont_log_rows: Option<usize>,
    proof: &'a MagnetarZkProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<MagnetarZkVerifyPrepared<'a>, MagnetarError> {
    warm_up_ring_switch();
    let meta = match rom_oracle {
        RomOracle::Inline(rom) => {
            if proof.rom_opening.is_some() {
                return Err(MagnetarError::InvalidParams(
                    "unexpected rom_opening for inline ROM",
                ));
            }
            rom.validate().map_err(MagnetarError::InvalidParams)?;
            RomMeta {
                rom_base: rom.rom_base,
                ram_base: rom.ram_base,
                ram_addr_bits: rom.ram_addr_bits,
                rom_addr_bits: rom.rom_addr_bits,
                precompile_cfg: rom.precompile_cfg,
                uses_muldiv: rom.uses_muldiv(),
                uses_precompiles: rom.uses_precompiles(),
                uses_bus_aux: rom.uses_bus_aux(),
                digest: rom_digest(rom),
            }
        }
        RomOracle::Committed(hdr) => {
            if proof.rom_opening.is_none() {
                return Err(MagnetarError::InvalidParams(
                    "missing rom_opening for committed ROM",
                ));
            }
            hdr.validate().map_err(MagnetarError::InvalidParams)?;
            RomMeta {
                rom_base: hdr.rom_base,
                ram_base: hdr.ram_base,
                ram_addr_bits: hdr.ram_addr_bits,
                rom_addr_bits: hdr.rom_addr_bits,
                precompile_cfg: hdr.precompile_cfg,
                uses_muldiv: hdr.uses_muldiv,
                uses_precompiles: hdr.uses_precompiles(),
                uses_bus_aux: hdr.uses_bus_aux(),
                digest: committed_rom_digest(hdr),
            }
        }
    };
    if let Some(mem) = initial_ram {
        mem.validate(meta.ram_addr_bits)
            .map_err(MagnetarError::InvalidParams)?;
    }
    initial_regs_sparse
        .validate(REG_ADDR_BITS)
        .map_err(MagnetarError::InvalidParams)?;
    let n = proof.log_cycles;
    let ram_addr_bits = meta.ram_addr_bits;
    let bc_addr_bits = padded_bc_addr_bits(meta.rom_addr_bits);
    let ram_d = ram_addr_bits / 4;
    let bc_d = bc_addr_bits / 4;
    let has_muldiv = meta.uses_muldiv;
    let has_precompiles = meta.uses_precompiles;
    let p_cfg = meta.precompile_cfg;
    if proof.muldiv.is_some() != has_muldiv {
        return Err(MagnetarError::InvalidParams(
            "muldiv proof presence mismatch with public ROM",
        ));
    }
    if proof.precompiles.is_some() != has_precompiles {
        return Err(MagnetarError::InvalidParams(
            "precompiles proof presence mismatch with public ROM",
        ));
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
            return Err(MagnetarError::InvalidParams(
                "precompile subproof presence mismatch with public ROM",
            ));
        }
        // Validate custom CCS mask & digest match supplied specs and proofs 1-to-1 ascending.
        let mut proof_mask = 0u16;
        let mut prev_slot: Option<u8> = None;
        for (slot, _) in &pre.custom_ccs_proofs {
            if (*slot as usize) >= MAX_CUSTOM_CCS_SLOTS {
                return Err(MagnetarError::InvalidParams(
                    "custom CCS slot out of bounds",
                ));
            }
            if prev_slot.is_some_and(|p| *slot <= p) {
                return Err(MagnetarError::InvalidParams(
                    "custom CCS proofs must be sorted strictly ascending by slot",
                ));
            }
            prev_slot = Some(*slot);
            proof_mask |= 1u16 << *slot;
        }
        if proof_mask != p_cfg.custom_ccs_mask {
            return Err(MagnetarError::InvalidParams(
                "custom CCS proof slots mismatch with public ROM mask",
            ));
        }
        let expected_ccs_digest = match rom_oracle {
            RomOracle::Inline(rom) => rom.ccs_specs_digest,
            RomOracle::Committed(hdr) => hdr.ccs_specs_digest,
        };
        if CcsPluginRegistry::digest_for_specs(p_cfg.custom_ccs_mask, ccs_specs)
            != expected_ccs_digest
        {
            return Err(MagnetarError::InvalidParams(
                "custom CCS specs digest mismatch with public ROM",
            ));
        }
    } else if p_cfg.custom_ccs_mask != 0 {
        return Err(MagnetarError::InvalidParams(
            "missing precompiles bundle for active custom CCS mask",
        ));
    }
    let coproc_layout = MagnetarCoprocLayout {
        has_bus_aux: meta.uses_bus_aux,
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
            let mut arr = [None; MAX_CUSTOM_CCS_SLOTS];
            if let Some(ref pre) = proof.precompiles {
                for (slot, cp) in &pre.custom_ccs_proofs {
                    let tag = TAG_CUSTOM_CCS_BASE + *slot as u64;
                    let sp = ccs_specs
                        .iter()
                        .find(|s| s.tag == tag)
                        .ok_or(MagnetarError::InvalidParams("missing custom CCS spec"))?;
                    arr[*slot as usize] = Some((cp.ccs_proof.log_rows, sp.row_log_bits));
                }
            }
            arr
        },
        mem_cont_log_rows,
    };
    let ids = compute_coproc_comp_ids(coproc_layout, ram_d, bc_d);
    let comp_bus_aux = ids.bus_aux;
    let comp_muldiv = ids.muldiv;
    let comp_sha256 = ids.sha256;
    let comp_keccak = ids.keccak;
    let comp_gf128 = ids.gf128;
    let comp_gf128_dot = ids.gf128_dot;
    let comp_gf128_mul16 = ids.gf128_mul16;
    let comp_mul32_8 = ids.mul32_8;
    let comp_ntt_bfly8 = ids.ntt_bfly8;
    let comp_blake3 = ids.blake3;
    let comp_uint256 = ids.uint256;
    let comp_m31_mul8 = ids.m31_mul8;
    let comp_gfb254_mul = ids.gfb254_mul;
    let comp_custom_ccs = ids.custom_ccs;
    let comp_mem_words = ids.mem_words;
    let comp_mem_oh_base = ids.mem_oh_base;

    let layout = magnetar_mosaic_layout_zk(n, ram_addr_bits, bc_addr_bits, coproc_layout)?;
    if proof.commitment.log_size != layout.packed_log_len {
        return Err(MagnetarError::InvalidParams(
            "commitment log_size does not match ZK layout",
        ));
    }

    let (expected_rand, expected_prods) = zk_aux_budget_with_ccs(
        n,
        ram_addr_bits,
        bc_addr_bits,
        coproc_layout,
        ccs_specs,
        &layout,
    );
    if proof.zk_num_rand_slots != expected_rand || proof.zk_num_prods != expected_prods {
        return Err(MagnetarError::InvalidParams(
            "zk_aux budget does not match public shape",
        ));
    }
    let mut zk = ZkVerifierCtx::new(
        proof.cm_zk_aux,
        proof.zk_aux_log_m,
        proof.zk_num_rand_slots,
        proof.zk_num_prods,
        &proof.sc_masked_inits,
        &proof.zk_products,
    )
    .map_err(MagnetarError::InvalidParams)?;

    let owned_r1cs;
    let r1cs = match r1cs {
        Some(r) => r,
        None => {
            owned_r1cs = cached_dual_cpu_r1cs(meta.rom_base, meta.ram_base);
            owned_r1cs.as_ref()
        }
    };

    let mut transcript = init_magnetar_transcript(
        &meta.digest,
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

    let mut mosaic_claims: Vec<ZkVerifyBitClaim> = Vec::with_capacity(96);

    // Step 2: Virtual Spartan (ZK)
    let vs_zk = verify_virtual_spartan_with_boundaries_zk(
        meta.rom_base,
        meta.ram_base,
        vs_boundaries,
        n,
        meta.uses_bus_aux,
        Some(r1cs),
        &proof.virtual_spartan,
        &mut zk,
        &mut transcript,
    )?;
    if let Some(ref ba_lin) = vs_zk.bus_aux {
        push_zk_verify_word_claim(
            &mut mosaic_claims,
            comp_bus_aux,
            &vs_zk.r_bit,
            &vs_zk.r_cyc,
            ba_lin.clone(),
        );
    }
    for s in 0..8 {
        push_zk_verify_word_claim(
            &mut mosaic_claims,
            s,
            &vs_zk.r_bit,
            &vs_zk.r_cyc,
            vs_zk.direct_seg_evals[s].clone(),
        );
    }
    let (r_p32, _) = pack32_point_and_scale();
    let mut pt_next_mpc = r_p32.to_vec();
    pt_next_mpc.push(Gf128::ZERO);
    push_zk_verify_word_claim(
        &mut mosaic_claims,
        7,
        &pt_next_mpc,
        &vs_zk.r_pc,
        vs_zk.ctrl_next_mpc_claim.clone(),
    );
    let mut pt_jalr_tgt = r_p32.to_vec();
    pt_jalr_tgt.push(Gf128::ONE);
    push_zk_verify_word_claim(
        &mut mosaic_claims,
        7,
        &pt_jalr_tgt,
        &vs_zk.r_pc,
        vs_zk.ctrl_jalr_tgt_claim.clone(),
    );

    // Step 3: Register BinaryTwist + Index Consistency (ZK)
    let reg_cfg = TwistConfig {
        addr_bits: REG_ADDR_BITS,
        d: 2,
        c_bits: 3,
        num_addr_ports: 3,
        has_write_val_claim: true,
    };
    let (_, reg_twist_zk) = verify_binary_twist_with_m0_eval_inner(
        reg_cfg,
        Some(initial_regs_sparse),
        None,
        &vs_zk.r_bit,
        &vs_zk.r_cyc,
        &[Gf128::ZERO; 3],
        Some(&[
            vs_zk.reg_rs1.clone(),
            vs_zk.reg_rs2.clone(),
            vs_zk.reg_rd.clone(),
        ]),
        &proof.reg_twist,
        Some(&mut zk),
        &mut transcript,
    )?;
    let reg_twist_zk = reg_twist_zk.unwrap();
    push_zk_verify_onehot_claims(&mut mosaic_claims, 10, &reg_twist_zk.onehot_claims);
    for cl in &reg_twist_zk.inc_claims {
        push_zk_verify_word_claim(
            &mut mosaic_claims,
            8,
            &cl.r_bit,
            &cl.r_j,
            cl.value_lin.clone(),
        );
    }

    let r_reg_idx_bit = transcript.challenge_vec(3);
    let r_reg_idx_cyc = transcript.challenge_vec(n);
    let reg_idx_lins = zk
        .unblind_wires(&proof.reg_idx_evals, b"reg-idx-evals", &mut transcript)
        .map_err(MagnetarError::InvalidParams)?;
    let reg_idx_eta = transcript.challenge_gf128();
    let mut reg_idx_comb_lin = reg_idx_lins[0].clone();
    reg_idx_comb_lin.add_scaled_in_place(&reg_idx_lins[1], reg_idx_eta);
    reg_idx_comb_lin.add_scaled_in_place(&reg_idx_lins[2], reg_idx_eta.square());
    let (_, reg_idx_zk_oh) = verify_addr_bits_consistency_inner(
        3,
        2,
        3,
        REG_ADDR_BITS,
        &r_reg_idx_bit,
        &r_reg_idx_cyc,
        &[Gf128::ONE, reg_idx_eta, reg_idx_eta.square()],
        Gf128::ZERO,
        Some(&reg_idx_comb_lin),
        &proof.reg_idx_bits_proof,
        Some(&mut zk),
        &mut transcript,
    )?;
    push_zk_verify_onehot_claims(&mut mosaic_claims, 10, &reg_idx_zk_oh.unwrap());

    // Step 4: RAM BinaryTwist + Address-Bit Consistency (ZK)
    let ram_cfg = TwistConfig {
        addr_bits: ram_addr_bits,
        d: ram_d,
        c_bits: 4,
        num_addr_ports: 1,
        has_write_val_claim: false,
    };
    let (_, ram_twist_zk) = verify_binary_twist_with_m0_eval_inner(
        ram_cfg,
        initial_ram,
        m0_resolver,
        &vs_zk.r_bit,
        &vs_zk.r_cyc,
        &[Gf128::ZERO],
        Some(core::slice::from_ref(&vs_zk.ram_old)),
        &proof.ram_twist,
        Some(&mut zk),
        &mut transcript,
    )?;
    let ram_twist_zk = ram_twist_zk.unwrap();
    push_zk_verify_onehot_claims(&mut mosaic_claims, 16, &ram_twist_zk.onehot_claims);
    for cl in &ram_twist_zk.inc_claims {
        push_zk_verify_word_claim(
            &mut mosaic_claims,
            9,
            &cl.r_bit,
            &cl.r_j,
            cl.value_lin.clone(),
        );
    }

    let (_, ram_ab_zk) = verify_addr_bits_consistency_inner(
        1,
        ram_d,
        4,
        ram_addr_bits,
        &vs_zk.r_bit[0..5],
        &vs_zk.r_cyc,
        &[Gf128::ONE],
        Gf128::ZERO,
        Some(&vs_zk.ram_addr),
        &proof.ram_addr_bits_proof,
        Some(&mut zk),
        &mut transcript,
    )?;
    push_zk_verify_onehot_claims(&mut mosaic_claims, 16, &ram_ab_zk.unwrap());

    // Step 5: Shift & Store BinaryRouters (ZK)
    let (_, shift_zk) = verify_shift_router_inner(
        &vs_zk.r_bit,
        &vs_zk.r_cyc,
        Gf128::ZERO,
        Some(&vs_zk.shift_out),
        &proof.shift_router,
        Some(&mut zk),
        &mut transcript,
    )?;
    let shift_zk = shift_zk.unwrap();
    push_zk_verify_word_claim(
        &mut mosaic_claims,
        0,
        &shift_zk.r_u,
        &shift_zk.r_shift_cyc,
        shift_zk.alu_a_lin.clone(),
    );

    let (_, store_zk) =
        verify_store_router_inner(n, &proof.store_router, Some(&mut zk), &mut transcript)?;
    let store_zk = store_zk.unwrap();
    push_zk_verify_word_claim(
        &mut mosaic_claims,
        9,
        &store_zk.r_st_bit,
        &store_zk.r_st_cyc,
        store_zk.inc_ram_lin.clone(),
    );
    push_zk_verify_word_claim(
        &mut mosaic_claims,
        4,
        &store_zk.r_u,
        &store_zk.r_st_cyc_out,
        store_zk.mem_old_lin.clone(),
    );
    push_zk_verify_word_claim(
        &mut mosaic_claims,
        5,
        &store_zk.r_u,
        &store_zk.r_st_cyc_out,
        store_zk.rs2_lin.clone(),
    );
    for k in 0..3 {
        let bits6: Vec<Gf128> = (0..6)
            .map(|b| Gf128::from_bool((((56 + k) >> b) & 1) != 0))
            .collect();
        push_zk_verify_word_claim(
            &mut mosaic_claims,
            6,
            &bits6,
            &store_zk.r_st_cyc_out,
            store_zk.low_addr_bit_lins[k].clone(),
        );
    }

    // Step 5b: Optional MulDiv (ZK)
    let mut md_shout_r: Option<Vec<Gf128>> = None;
    let mut md_shout_lins: Option<(ZkLinear, ZkLinear)> = None;
    if let Some(ref md) = proof.muldiv {
        let r_bus_bit = transcript.challenge_vec(6);
        let beta_v = transcript.challenge_vec(5);
        let beta_bus: [Gf128; 5] = beta_v.try_into().unwrap();
        let gamma_bus = transcript.challenge_gf128();

        let (r_gp_leaf, _, gp_zk) =
            verify_grand_product_inner(n, &md.cpu_gp_proof, Some(&mut zk), &mut transcript)?;
        let (v_gp_leaf_lin, cpu_root_lin) = gp_zk.unwrap();
        let (r_cpu_leaf_prime, leaf_zk) = verify_bus_leaf_inner(
            &r_gp_leaf,
            Gf128::ZERO,
            Some(&v_gp_leaf_lin),
            &md.cpu_leaf_proof,
            Some(&mut zk),
            &mut transcript,
        )?;
        let (cpu_en_lin, cpu_h_lin) = leaf_zk.unwrap();
        let cw_lins = zk
            .unblind_wires(&md.cpu_words, b"cpu-bus-words", &mut transcript)
            .map_err(MagnetarError::InvalidParams)?;
        let op_lin = zk
            .unblind_wire(md.cpu_op_eval, b"cpu-bus-op", &mut transcript)
            .map_err(MagnetarError::InvalidParams)?;

        let mut exp_h_lin = ZkLinear::public(gamma_bus + beta_bus[0].mul_u64(TAG_MULDIV));
        exp_h_lin.add_scaled_in_place(&op_lin, beta_bus[1]);
        exp_h_lin.add_scaled_in_place(&cw_lins[0], beta_bus[2]);
        exp_h_lin.add_scaled_in_place(&cw_lins[1], beta_bus[3]);
        exp_h_lin.add_scaled_in_place(&cw_lins[2], beta_bus[4]);
        zk.assert_eq(&cpu_h_lin, &exp_h_lin);

        push_zk_verify_word_claim(
            &mut mosaic_claims,
            0,
            &r_bus_bit,
            &r_cpu_leaf_prime,
            cw_lins[0].clone(),
        );
        push_zk_verify_word_claim(
            &mut mosaic_claims,
            1,
            &r_bus_bit,
            &r_cpu_leaf_prime,
            cw_lins[1].clone(),
        );
        push_zk_verify_word_claim(
            &mut mosaic_claims,
            comp_bus_aux,
            &r_bus_bit,
            &r_cpu_leaf_prime,
            cw_lins[2].clone(),
        );

        let md_r1cs = universal_muldiv_r1cs();
        let (_, _, md_zk) = verify_muldiv_inner(
            comp_muldiv.unwrap(),
            &r_bus_bit,
            &beta_bus,
            gamma_bus,
            &md_r1cs,
            &md.muldiv_proof,
            Some(&mut zk),
            &mut transcript,
        )?;
        let (md_root_lin, md_zk_claims) = md_zk.unwrap();
        zk.assert_eq(&cpu_root_lin, &md_root_lin);
        mosaic_claims.extend(md_zk_claims);
        md_shout_r = Some(r_cpu_leaf_prime);
        md_shout_lins = Some((cpu_en_lin, op_lin));
    }

    // Step 5c: Optional Split (IN/OUT) Precompiles (ZK)
    let mut pre_shout_r: Option<(Vec<Gf128>, Vec<Gf128>)> = None;
    let mut pre_shout_lins: Option<(ZkLinear, ZkLinear, ZkLinear, ZkLinear, ZkLinear, ZkLinear)> =
        None;
    if let Some(ref pre) = proof.precompiles {
        let r_in_bit = transcript.challenge_vec(6);
        let beta_in: [Gf128; 4] = transcript.challenge_vec(4).try_into().unwrap();
        let gamma_in = transcript.challenge_gf128();
        let r_out_bit = transcript.challenge_vec(6);
        let beta_out: [Gf128; 4] = transcript.challenge_vec(4).try_into().unwrap();
        let gamma_out = transcript.challenge_gf128();

        let (r_in_gp, _, in_gp_zk) =
            verify_grand_product_inner(n, &pre.cpu_in_gp, Some(&mut zk), &mut transcript)?;
        let (v_in_gp_lin, cpu_in_root_lin) = in_gp_zk.unwrap();
        let (r_in_leaf, in_leaf_zk) = verify_bus_leaf_inner(
            &r_in_gp,
            Gf128::ZERO,
            Some(&v_in_gp_lin),
            &pre.cpu_in_leaf,
            Some(&mut zk),
            &mut transcript,
        )?;
        let (in_en_lin, in_h_lin) = in_leaf_zk.unwrap();
        let iw_lins = zk
            .unblind_wires(&pre.cpu_in_words, b"pc-in-words", &mut transcript)
            .map_err(MagnetarError::InvalidParams)?;
        let in_tag_lin = zk
            .unblind_wire(pre.cpu_in_tag_eval, b"pc-in-tag", &mut transcript)
            .map_err(MagnetarError::InvalidParams)?;
        let in_beat_lin = zk
            .unblind_wire(pre.cpu_in_beat_eval, b"pc-in-beat", &mut transcript)
            .map_err(MagnetarError::InvalidParams)?;
        let mut exp_h_in = ZkLinear::public(gamma_in);
        exp_h_in.add_scaled_in_place(&in_tag_lin, beta_in[0]);
        exp_h_in.add_scaled_in_place(&in_beat_lin, beta_in[1]);
        exp_h_in.add_scaled_in_place(&iw_lins[0], beta_in[2]);
        exp_h_in.add_scaled_in_place(&iw_lins[1], beta_in[3]);
        zk.assert_eq(&in_h_lin, &exp_h_in);
        push_zk_verify_word_claim(
            &mut mosaic_claims,
            5,
            &r_in_bit,
            &r_in_leaf,
            iw_lins[0].clone(),
        );
        push_zk_verify_word_claim(
            &mut mosaic_claims,
            4,
            &r_in_bit,
            &r_in_leaf,
            iw_lins[1].clone(),
        );

        let (r_out_gp, _, out_gp_zk) =
            verify_grand_product_inner(n, &pre.cpu_out_gp, Some(&mut zk), &mut transcript)?;
        let (v_out_gp_lin, cpu_out_root_lin) = out_gp_zk.unwrap();
        let (r_out_leaf, out_leaf_zk) = verify_bus_leaf_inner(
            &r_out_gp,
            Gf128::ZERO,
            Some(&v_out_gp_lin),
            &pre.cpu_out_leaf,
            Some(&mut zk),
            &mut transcript,
        )?;
        let (out_en_lin, out_h_lin) = out_leaf_zk.unwrap();
        let ow_lins = zk
            .unblind_wires(&pre.cpu_out_words, b"pc-out-words", &mut transcript)
            .map_err(MagnetarError::InvalidParams)?;
        let out_tag_lin = zk
            .unblind_wire(pre.cpu_out_tag_eval, b"pc-out-tag", &mut transcript)
            .map_err(MagnetarError::InvalidParams)?;
        let out_beat_lin = zk
            .unblind_wire(pre.cpu_out_beat_eval, b"pc-out-beat", &mut transcript)
            .map_err(MagnetarError::InvalidParams)?;
        let mut exp_h_out = ZkLinear::public(gamma_out);
        exp_h_out.add_scaled_in_place(&out_tag_lin, beta_out[0]);
        exp_h_out.add_scaled_in_place(&out_beat_lin, beta_out[1]);
        exp_h_out.add_scaled_in_place(&ow_lins[0], beta_out[2]);
        exp_h_out.add_scaled_in_place(&ow_lins[1], beta_out[3]);
        zk.assert_eq(&out_h_lin, &exp_h_out);
        push_zk_verify_word_claim(
            &mut mosaic_claims,
            5,
            &r_out_bit,
            &r_out_leaf,
            ow_lins[0].clone(),
        );
        push_zk_verify_word_claim(
            &mut mosaic_claims,
            comp_bus_aux,
            &r_out_bit,
            &r_out_leaf,
            ow_lins[1].clone(),
        );

        let mut in_roots = Vec::with_capacity(4);
        let mut out_roots = Vec::with_capacity(4);

        if let (Some(ref cp), Some(cid)) = (pre.sha256_proof.as_ref(), comp_sha256) {
            let sp = sha256_coproc_spec_cached();
            let (_, _, _, cp_zk) = verify_coproc_bus_inner(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                Some(&mut zk),
                &mut transcript,
            )?;
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
        }
        if let (Some(ref cp), Some(cid)) = (pre.keccak_proof.as_ref(), comp_keccak) {
            let sp = keccak_coproc_spec_cached();
            let (_, _, _, cp_zk) = verify_coproc_bus_inner(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                Some(&mut zk),
                &mut transcript,
            )?;
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
        }
        if let (Some(ref cp), Some(cid)) = (pre.gf128_proof.as_ref(), comp_gf128) {
            let sp = gf128_coproc_spec_cached();
            let (_, _, _, cp_zk) = verify_coproc_bus_inner(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                Some(&mut zk),
                &mut transcript,
            )?;
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
        }
        if let (Some(ref cp), Some(cid)) = (pre.gf128_dot_proof.as_ref(), comp_gf128_dot) {
            let sp = gf128_dot_coproc_spec_cached();
            let (_, _, _, cp_zk) = verify_coproc_bus_inner(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                Some(&mut zk),
                &mut transcript,
            )?;
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
        }
        if let (Some(ref cp), Some(cid)) = (pre.gf128_mul16_proof.as_ref(), comp_gf128_mul16) {
            let sp = gf128_mul16_coproc_spec_cached();
            let (_, _, _, cp_zk) = verify_coproc_bus_inner(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                Some(&mut zk),
                &mut transcript,
            )?;
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
        }
        if let (Some(ref cp), Some(cid)) = (pre.mul32_8_proof.as_ref(), comp_mul32_8) {
            let sp = mul32_8_coproc_spec_cached();
            let (_, _, _, cp_zk) = verify_coproc_bus_inner(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                Some(&mut zk),
                &mut transcript,
            )?;
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
        }
        if let (Some(ref cp), Some(cid)) = (pre.ntt_bfly8_proof.as_ref(), comp_ntt_bfly8) {
            let sp = ntt_bfly8_coproc_spec_cached();
            let (_, _, _, cp_zk) = verify_coproc_bus_inner(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                Some(&mut zk),
                &mut transcript,
            )?;
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
        }
        if let (Some(ref cp), Some(cid)) = (pre.blake3_proof.as_ref(), comp_blake3) {
            let sp = blake3_coproc_spec_cached();
            let (_, _, _, cp_zk) = verify_coproc_bus_inner(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                Some(&mut zk),
                &mut transcript,
            )?;
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
        }
        if let (Some(ref cp), Some(cid)) = (pre.uint256_proof.as_ref(), comp_uint256) {
            let sp = uint256_coproc_spec_cached();
            let (_, _, _, cp_zk) = verify_coproc_bus_inner(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                Some(&mut zk),
                &mut transcript,
            )?;
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
        }
        if let (Some(ref cp), Some(cid)) = (pre.m31_mul8_proof.as_ref(), comp_m31_mul8) {
            let sp = m31_mul8_coproc_spec_cached();
            let (_, _, _, cp_zk) = verify_coproc_bus_inner(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                Some(&mut zk),
                &mut transcript,
            )?;
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
        }
        if let (Some(ref cp), Some(cid)) = (pre.gfb254_mul_proof.as_ref(), comp_gfb254_mul) {
            let sp = gfb254_mul_coproc_spec_cached();
            let (_, _, _, cp_zk) = verify_coproc_bus_inner(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                Some(&mut zk),
                &mut transcript,
            )?;
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
        }
        for (slot, cp) in &pre.custom_ccs_proofs {
            let tag = TAG_CUSTOM_CCS_BASE + *slot as u64;
            let sp = ccs_specs
                .iter()
                .find(|s| s.tag == tag)
                .ok_or(MagnetarError::InvalidParams("missing custom CCS spec"))?;
            let cid = comp_custom_ccs[*slot as usize]
                .ok_or(MagnetarError::InvalidParams("missing custom CCS comp_id"))?;
            let (_, _, _, cp_zk) = verify_ccs_coproc_bus_inner(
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
                Some(&mut zk),
                &mut transcript,
            )?;
            let (ir, or, cls) = cp_zk.unwrap();
            in_roots.push(ir);
            out_roots.push(or);
            mosaic_claims.extend(cls);
        }

        if in_roots.is_empty() {
            return Err(MagnetarError::InvalidParams(
                "missing active precompile proof",
            ));
        }
        let mut acc_in = in_roots[0].clone();
        for r in &in_roots[1..] {
            acc_in = zk
                .verify_product(&acc_in, r, &mut transcript)
                .map_err(MagnetarError::InvalidParams)?;
        }
        zk.assert_eq(&cpu_in_root_lin, &acc_in);

        let mut acc_out = out_roots[0].clone();
        for r in &out_roots[1..] {
            acc_out = zk
                .verify_product(&acc_out, r, &mut transcript)
                .map_err(MagnetarError::InvalidParams)?;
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

    // Step 6: Batched Bytecode BinaryShout (ZK)
    let vs_dummy_claims = VirtualSpartanClaims {
        r_bit: vs_zk.r_bit.clone(),
        r_cyc: vs_zk.r_cyc.clone(),
        direct_seg_evals: [Gf128::ZERO; 8],
        reg_rs1: Gf128::ZERO,
        reg_rs2: Gf128::ZERO,
        reg_rd: Gf128::ZERO,
        ram_old: Gf128::ZERO,
        shift_out: Gf128::ZERO,
        bc_imm: Gf128::ZERO,
        bc_meta_lo: Gf128::ZERO,
        bc_meta_hi: Gf128::ZERO,
        bc_flags: Gf128::ZERO,
        ram_addr: Gf128::ZERO,
        bus_aux: None,
        r_pc: vs_zk.r_pc.clone(),
        ctrl_next_mpc_claim: Gf128::ZERO,
        ctrl_jalr_tgt_claim: Gf128::ZERO,
        pc_is_jalr_claim: Gf128::ZERO,
        r_sh: vs_zk.r_sh.clone(),
        sh_micro_pc_claim: Gf128::ZERO,
        sh_arch_first_claim: Gf128::ZERO,
        r_boundary_bit: vs_zk.r_boundary_bit.clone(),
        init_mpc_claim: Gf128::ZERO,
        final_mpc_cycle: vs_zk.final_mpc_cycle,
        final_mpc_claim: Gf128::ZERO,
        pad_mpc_claim: vs_zk.pad_mpc_claim.as_ref().map(|(a, _)| (*a, Gf128::ZERO)),
    };
    let sh_dummy_claims = ShiftRouterClaims {
        r_u: shift_zk.r_u.clone(),
        r_hlo: shift_zk.r_hlo.clone(),
        r_hhi: shift_zk.r_hhi.clone(),
        r_shift_cyc: shift_zk.r_shift_cyc.clone(),
        alu_a_claim: Gf128::ZERO,
        q_lo_claim: Gf128::ZERO,
        q_hi_claim: Gf128::ZERO,
    };
    let st_dummy_claims = StoreRouterClaims {
        r_st_bit: store_zk.r_st_bit.clone(),
        r_st_cyc: store_zk.r_st_cyc.clone(),
        inc_ram_claim: Gf128::ZERO,
        r_u: store_zk.r_u.clone(),
        r_h: store_zk.r_h.clone(),
        r_st_cyc_out: store_zk.r_st_cyc_out.clone(),
        mem_old_claim: Gf128::ZERO,
        rs2_claim: Gf128::ZERO,
        low_addr_bit_claims: [Gf128::ZERO; 3],
        q_st_claim: Gf128::ZERO,
    };
    let shout_spec = derive_shout_challenges(
        n,
        &vs_dummy_claims,
        &r_reg_idx_bit,
        &r_reg_idx_cyc,
        &[Gf128::ZERO; 3],
        &sh_dummy_claims,
        &st_dummy_claims,
        md_shout_r
            .as_ref()
            .map(|r| (r.as_slice(), Gf128::ZERO, Gf128::ZERO)),
        pre_shout_r.as_ref().map(|(ri, ro)| {
            (
                ri.as_slice(),
                Gf128::ZERO,
                Gf128::ZERO,
                Gf128::ZERO,
                ro.as_slice(),
                Gf128::ZERO,
                Gf128::ZERO,
                Gf128::ZERO,
            )
        }),
        &mut transcript,
    );
    let shout_group_lins = derive_shout_challenges_lins(
        &shout_spec,
        &vs_zk,
        &[
            reg_idx_lins[0].clone(),
            reg_idx_lins[1].clone(),
            reg_idx_lins[2].clone(),
        ],
        &shift_zk.q_lo_lin,
        &shift_zk.q_hi_lin,
        &store_zk.q_st_lin,
        md_shout_lins.as_ref().map(|(a, b)| (a, b)),
        pre_shout_lins
            .as_ref()
            .map(|t| (&t.0, &t.1, &t.2, &t.3, &t.4, &t.5)),
    );
    let bc_zk_oh = match rom_oracle {
        RomOracle::Inline(inline_rom) => {
            let shout_groups = build_shout_groups(
                inline_rom,
                bc_addr_bits,
                &shout_spec,
                has_muldiv,
                has_precompiles,
            );
            let (_, oh_zk) = verify_binary_shout_inner(
                bc_addr_bits,
                bc_d,
                4,
                n,
                &shout_groups,
                Some(&shout_group_lins),
                &proof.bytecode_shout,
                Some(&mut zk),
                &mut transcript,
            )?;
            oh_zk.unwrap()
        }
        RomOracle::Committed(hdr) => {
            let rom_open = proof
                .rom_opening
                .as_ref()
                .ok_or(MagnetarError::InvalidParams("missing rom_opening"))?;
            let r_js_ref: Vec<&[Gf128]> = shout_spec.r_js.iter().map(|v| v.as_slice()).collect();
            let (claims, lams, r_k, read_final_lin, fetch_lins) = verify_binary_shout_deferred_zk(
                bc_addr_bits,
                bc_d,
                4,
                n,
                &shout_group_lins,
                &r_js_ref,
                &proof.bytecode_shout,
                &mut zk,
                &mut transcript,
            )?;
            let (r_b, col_final_lin) = zk
                .verify_sumcheck(
                    &rom_open.col_sumcheck,
                    &read_final_lin,
                    ROM_ROW_LOG_BITS,
                    2,
                    &mut transcript,
                )
                .map_err(|_| {
                    MagnetarError::InvalidParams("committed ROM column sumcheck failed")
                })?;
            let g_cnt = shout_spec.group_claims.len();
            let eq_rb = eq_table(&r_b);
            let mut w_lin = ZkLinear::zero();
            let mut unit = vec![Gf128::ZERO; g_cnt];
            for g in 0..g_cnt {
                unit[g] = Gf128::ONE;
                let wg = build_rom_col_weights(&shout_spec, &lams, &unit);
                unit[g] = Gf128::ZERO;
                let coeff = Gf128::dot(&wg, &eq_rb);
                w_lin.add_scaled_in_place(&fetch_lins[g], coeff);
            }
            zk.assert_eq(&col_final_lin, &w_lin.scale(rom_open.rom_point_eval));
            transcript.absorb_gf128(b"rom-point-eval", rom_open.rom_point_eval);
            let rom_layout = MosaicLayout::from_log_bits(&[bc_addr_bits + ROM_ROW_LOG_BITS])?;
            let mut point = Vec::with_capacity(ROM_ROW_LOG_BITS + bc_addr_bits);
            point.extend_from_slice(&r_b);
            point.extend_from_slice(&r_k);
            let mut rom_claims = vec![BitClaim {
                comp_id: 0,
                point,
                value: rom_open.rom_point_eval,
            }];
            append_next_arch_first_rom_claim(
                &mut rom_claims,
                bc_addr_bits,
                vs_boundaries.next_after_end,
                &mut transcript,
            );
            verify_mosaic(
                &rom_layout,
                &hdr.rom_commitment,
                &rom_claims,
                &rom_open.mosaic_proof,
                &mut transcript,
            )?;
            claims
        }
    };
    push_zk_verify_onehot_claims(&mut mosaic_claims, 16 + ram_d, &bc_zk_oh);

    Ok(MagnetarZkVerifyPrepared {
        layout,
        mosaic_claims,
        transcript,
        zk,
        ram_r_bit: vs_zk.r_bit,
        ram_r_k: ram_twist_zk.r_k,
        ram_m0_lin: ram_twist_zk.m0_lin,
        comp_mem_words,
        comp_mem_oh_base,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rv64i::{execute_compact, preprocess_rv64i};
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

    #[test]
    fn magnetar_end_to_end_full_rv64i_prove_verify_and_tamper() {
        let ram_base = 0x1000_0000u64;
        let rom_base = 0x1000u64;
        let prog = vec![
            // Setup base address x10 = 0x1000_0000, read initial RAM word 0!
            enc(Op::Lui, 10, 0, 0, 0x1000_0000, 0),
            enc(Op::Ld, 1, 10, 0, 0, 0), // x1 = init_ram[0] = 0x12345678
            enc(Op::Addi, 2, 0, 0, 17, 0),
            enc(Op::Add, 3, 1, 2, 0, 0),
            enc(Op::Sub, 4, 3, 1, 0, 0),     // 17
            enc(Op::Addiw, 5, 4, 0, -50, 0), // -33
            enc(Op::And, 6, 1, 5, 0, 0),
            enc(Op::Or, 7, 1, 5, 0, 0),
            enc(Op::Xor, 8, 6, 7, 0, 0),
            enc(Op::Slli, 9, 2, 0, 0, 5),
            enc(Op::Sll, 11, 2, 4, 0, 0),  // 6-uop register shift!
            enc(Op::Sraw, 12, 5, 2, 0, 0), // 8-uop 32-bit arith shift!
            // Sub-word stores + loads
            enc(Op::Sd, 0, 10, 3, 8, 0),
            enc(Op::Sb, 0, 10, 2, 11, 0),
            enc(Op::Sh, 0, 10, 4, 12, 0),
            enc(Op::Sw, 0, 10, 8, 16, 0),
            enc(Op::Lb, 13, 10, 0, 11, 0),
            enc(Op::Lhu, 14, 10, 0, 12, 0),
            enc(Op::Lw, 15, 10, 0, 16, 0),
            // Loop + JAL + 2-uop JALR + 1-uop JALR
            enc(Op::Addi, 16, 0, 0, 4, 0),
            enc(Op::Addi, 16, 16, 0, -1, 0),
            enc(Op::Bne, 0, 16, 0, -4, 0),
            enc(Op::Jal, 20, 0, 0, 8, 0),
            enc(Op::Addi, 30, 0, 0, 999, 0),
            enc(Op::Auipc, 31, 0, 0, 0, 0),
            enc(Op::Jalr, 31, 31, 0, 12, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Addi, 30, 0, 0, 42, 0),
            enc(Op::Jalr, 0, 31, 0, 0, 0),
        ];

        let image = ProgramImage::new(rom_base, prog);
        let config = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1 << 19,
            stack_top: ram_base + (1 << 19),
            max_cycles: 512,
        };
        let rom = preprocess_rv64i(&image, &config, 16).unwrap();
        let init_bytes = 0x1234_5678u64.to_le_bytes();
        let trace = execute_compact(&rom, &init_bytes, 128).unwrap();
        assert_eq!(trace.final_regs[1], 0x1234_5678);
        assert_eq!(trace.final_regs[13], 17);
        assert_eq!(trace.final_regs[14], 17);
        assert_eq!(trace.final_regs[30], 42);
        let initial_ram = trace.initial_ram.clone();
        let r1cs = build_dual_cpu_r1cs(rom.rom_base, rom.ram_base);

        let (proof, _timings) = prove_magnetar(&rom, trace, Some(&r1cs)).expect("proving failed");
        verify_magnetar(&rom, &initial_ram, &proof, Some(&r1cs))
            .expect("honest Magnetar proof MUST verify!");

        // Tamper 1: wrong initial RAM must fail verification!
        let bad_init = SparseInitialRam::from_pairs([(0u32, initial_ram.get(0) ^ 1)]);
        assert!(verify_magnetar(&rom, &bad_init, &proof, Some(&r1cs)).is_err());

        // Tamper 2: corrupted MosaicPCS commitment root must fail!
        let mut bad_proof = proof.clone();
        bad_proof.commitment.root[0] ^= 1;
        assert!(verify_magnetar(&rom, &initial_ram, &bad_proof, Some(&r1cs)).is_err());

        // Tamper 3: corrupted Virtual Spartan evaluation must fail!
        let mut bad_proof2 = proof.clone();
        bad_proof2.virtual_spartan.seg_evals[0] += Gf128::ONE;
        assert!(verify_magnetar(&rom, &initial_ram, &bad_proof2, Some(&r1cs)).is_err());

        // Tamper 4: corrupted Register Twist evaluation must fail!
        let mut bad_proof3 = proof.clone();
        bad_proof3.reg_twist.rw_val_eval += Gf128::ONE;
        assert!(verify_magnetar(&rom, &initial_ram, &bad_proof3, Some(&r1cs)).is_err());

        // Tamper 5: corrupted Store Router evaluation must fail!
        let mut bad_proof4 = proof.clone();
        bad_proof4.store_router.inc_ram_eval += Gf128::ONE;
        assert!(verify_magnetar(&rom, &initial_ram, &bad_proof4, Some(&r1cs)).is_err());

        // Tamper 6: corrupted Bytecode Shout evaluation must fail!
        let mut bad_proof5 = proof.clone();
        bad_proof5.bytecode_shout.group_fetch_evals[0] += Gf128::ONE;
        assert!(verify_magnetar(&rom, &initial_ram, &bad_proof5, Some(&r1cs)).is_err());

        // Adversarial F-1: forged LigeritoConfig (`num_queries = 1`) must fail!
        let mut bad_proof6 = proof.clone();
        bad_proof6.mosaic_proof.ligerito_proof.config.num_queries = 1;
        assert!(verify_magnetar(&rom, &initial_ram, &bad_proof6, Some(&r1cs)).is_err());

        // Adversarial F-4: out-of-range `proof.log_cycles`, oversized `initial_ram`,
        // and mismatched cached `DualCpuR1cs` must return Err cleanly (ZERO panics)!
        for bad_log in [0usize, 3, 29, 64, 100] {
            let mut bad_lc = proof.clone();
            bad_lc.log_cycles = bad_log;
            assert!(verify_magnetar(&rom, &initial_ram, &bad_lc, Some(&r1cs)).is_err());
        }
        let oversized_ram = SparseInitialRam::from_pairs([((1u32 << rom.ram_addr_bits), 1u64)]);
        assert!(verify_magnetar(&rom, &oversized_ram, &proof, Some(&r1cs)).is_err());
        let wrong_r1cs = build_dual_cpu_r1cs(rom.rom_base + 4, rom.ram_base);
        assert!(verify_magnetar(&rom, &initial_ram, &proof, Some(&wrong_r1cs)).is_err());
    }

    #[test]
    fn adversarial_misaligned_memory_traps_and_illegal_shift_rejected() {
        use crate::rv64i::{eval_s2_cycle_fast, eval_sparse_row, Rv64Error, S2_NUM_ROWS};

        let ram_base = 0x1000_0000u64;
        let rom_base = 0x1000u64;
        let make_cfg = || MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1 << 19,
            stack_top: ram_base + (1 << 19),
            max_cycles: 64,
        };

        // 1. F-2: Misaligned loads & stores (`LH/SH` off 1, `LW/SW` off 2, `LD/SD` off 4)
        // MUST fail both execution AND s2 R1CS alignment rows!
        let bad_mem_ops = [
            (Op::Lh, 1i64, 2u64),
            (Op::Lhu, 3, 2),
            (Op::Sh, 1, 2),
            (Op::Lw, 2, 4),
            (Op::Lwu, 1, 4),
            (Op::Sw, 3, 4),
            (Op::Ld, 4, 8),
            (Op::Sd, 2, 8),
        ];
        for (op, off, expected_align) in bad_mem_ops {
            let prog = vec![
                enc(Op::Lui, 10, 0, 0, 0x1000_0000, 0),
                enc(op, 1, 10, 2, off, 0),
                enc(Op::Ecall, 0, 0, 0, 0, 0),
            ];
            let rom =
                preprocess_rv64i(&ProgramImage::new(rom_base, prog), &make_cfg(), 16).unwrap();
            let err = execute_compact(&rom, &[], 16).unwrap_err();
            match err {
                Rv64Error::MisalignedMemoryAccess { align, .. } => {
                    assert_eq!(align, expected_align)
                }
                other => {
                    panic!("expected MisalignedMemoryAccess for {op:?} off={off}, got {other:?}")
                }
            }

            // Also verify directly that a malicious prover crafting a misaligned witness violates s2 R1CS!
            let e = rom.entries[1];
            let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);
            let mut w = [0u64; 18];
            w[0] = ram_base; // alu_a
            w[1] = off as u64; // alu_b
            let (_sum, carries) = crate::rv64i::compute_adder(w[0], w[1], false);
            w[2] = carries;
            w[6] = ((off as u64) & 7) << 56; // low_addr = off & 7
            let align_mask = (e.branch_mpc & 7) as u64;
            w[7] = (e.fallthrough_mpc as u64) | (align_mask << 61);
            w[14] = e.meta_lo_word();
            w[15] = e.flags as u64;
            w[17] = e.meta_hi_word();
            let mut s2a = [Gf128::ZERO; S2_NUM_ROWS];
            let mut s2b = [Gf128::ZERO; S2_NUM_ROWS];
            let mut s2c = [Gf128::ZERO; S2_NUM_ROWS];
            eval_s2_cycle_fast(&w, 0, rom_base, ram_base, &mut s2a, &mut s2b, &mut s2c);
            let align_violated = (54..57).any(|r| {
                let (sa, sb, sc) = eval_sparse_row(&r1cs.s2_rows[r], &w);
                assert_eq!((sa, sb, sc), (s2a[r], s2b[r], s2c[r]));
                sa * sb != sc
            });
            assert!(
                align_violated,
                "s2 alignment rows MUST reject misaligned {op:?} at off={off}"
            );
        }

        // 2. F-4: EBREAK and ROM fall-through MUST trap (never halt cleanly at `halt_mpc`)!
        let ebreak_prog = vec![enc(Op::Ebreak, 0, 0, 0, 0, 0)];
        let rom_eb =
            preprocess_rv64i(&ProgramImage::new(rom_base, ebreak_prog), &make_cfg(), 16).unwrap();
        assert!(matches!(
            execute_compact(&rom_eb, &[], 16),
            Err(Rv64Error::Trap(_))
        ));
        assert_eq!(rom_eb.entries[0].fallthrough_mpc, rom_eb.trap_mpc);
        assert_ne!(rom_eb.trap_mpc, rom_eb.halt_mpc);

        let fallthrough_prog = vec![enc(Op::Addi, 1, 0, 0, 5, 0)];
        let rom_ft = preprocess_rv64i(
            &ProgramImage::new(rom_base, fallthrough_prog),
            &make_cfg(),
            16,
        )
        .unwrap();
        assert!(matches!(
            execute_compact(&rom_ft, &[], 16),
            Err(Rv64Error::Trap(_))
        ));

        // 3. F-5: Illegal 32-bit shift-imm encoding with bit 25 set MUST fail decode!
        let legal_slliw = enc(Op::Slliw, 1, 2, 0, 0, 5);
        assert!(magnetar_spec::decode(legal_slliw).is_ok());
        assert!(magnetar_spec::decode(legal_slliw | (1u32 << 25)).is_err());
    }

    #[test]
    fn magnetar_28bit_2gib_sparse_ram_end_to_end_and_bounds() {
        use crate::rv64i::execute_compact_sparse;

        // 28-bit word RAM = 2 GiB starting at `0x8000_0000` (`[0x8000_0000 .. 0x1_0000_0000)`).
        // Program accesses word 0 (heap at 0x8000_0000) AND top-of-stack at 0xffff_fff8!
        let rom_base = 0x1000u64;
        let ram_base = 0x8000_0000u64;
        let top_word = (1u32 << 28) - 1;
        let prog = vec![
            // x10 = 0x8000_0000 (heap base) via lui 0x8000_0000
            enc(Op::Lui, 10, 0, 0, -0x8000_0000i64, 0),
            // Wait: 32-bit LUI sign-extends bit 31 to 64-bit; zero upper 32 bits with SLLI+SRLI:
            enc(Op::Slli, 10, 10, 0, 0, 32),
            enc(Op::Srli, 10, 10, 0, 0, 32),
            // x2 (sp) = 0x1_0000_0000 - 8 = 0x8000_0000 + 2GiB - 8: build (1 << 32) - 8
            enc(Op::Addi, 2, 0, 0, 1, 0),
            enc(Op::Slli, 2, 2, 0, 0, 32),
            enc(Op::Addi, 2, 2, 0, -8, 0),
            // Load initial word from heap[0], store modified to stack top (0xffff_fff8), load back!
            enc(Op::Ld, 11, 10, 0, 0, 0),
            enc(Op::Addi, 12, 11, 0, 100, 0),
            enc(Op::Sd, 0, 2, 12, 0, 0),
            enc(Op::Ld, 13, 2, 0, 0, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];

        for ram_addr_bits in [24usize, 28usize] {
            let ram_bytes = 1u64 << (ram_addr_bits + 3);
            let stack_addr = ram_base + ram_bytes - 8;
            let cfg = MachineConfig {
                entry: rom_base,
                rom_base,
                ram_base,
                ram_size: usize::try_from(ram_bytes).unwrap(),
                stack_top: ram_base + ram_bytes,
                max_cycles: 64,
            };
            let prog_bits = if ram_addr_bits == 24 {
                // 24-bit = 128 MiB: stack_top = 0x8800_0000 - 8
                let mut p = prog.clone();
                // x2 = x10 + (1 << 27) - 8
                p[3] = enc(Op::Addi, 2, 0, 0, 1, 0);
                p[4] = enc(Op::Slli, 2, 2, 0, 0, 27);
                p[5] = enc(Op::Add, 2, 10, 2, 0, 0);
                p.insert(6, enc(Op::Addi, 2, 2, 0, -8, 0));
                p
            } else {
                prog.clone()
            };
            let _ = (top_word, stack_addr);
            let rom =
                preprocess_rv64i(&ProgramImage::new(rom_base, prog_bits), &cfg, ram_addr_bits)
                    .unwrap();
            let init = SparseInitialRam::from_pairs([(0u32, 777u64)]);
            let trace = execute_compact_sparse(&rom, &init, 32).unwrap();
            assert_eq!(trace.final_regs[11], 777);
            assert_eq!(trace.final_regs[13], 877);
            assert_eq!(
                *trace.ram_addr.iter().max().unwrap(),
                ((ram_bytes >> 3) - 1) as u32
            );

            let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);
            let (proof, _) =
                prove_magnetar(&rom, trace, Some(&r1cs)).expect("24/28-bit prove failed");
            verify_magnetar(&rom, &init, &proof, Some(&r1cs)).expect("24/28-bit verify MUST pass!");
        }

        // Adversarial: accessing `ram_base + ram_bytes` (out of 24-bit 128 MiB bounds) MUST fail execution!
        let ram_bytes_24 = 1u64 << (24 + 3);
        let cfg24 = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: ram_bytes_24 as usize,
            stack_top: ram_base + ram_bytes_24,
            max_cycles: 32,
        };
        let oob_prog = vec![
            enc(Op::Lui, 10, 0, 0, -0x8000_0000i64, 0),
            enc(Op::Slli, 10, 10, 0, 0, 32),
            enc(Op::Srli, 10, 10, 0, 0, 32),
            enc(Op::Addi, 2, 0, 0, 1, 0),
            enc(Op::Slli, 2, 2, 0, 0, 27), // 128 MiB offset = first OOB byte!
            enc(Op::Add, 2, 10, 2, 0, 0),
            enc(Op::Ld, 1, 2, 0, 0, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];
        let rom_oob = preprocess_rv64i(&ProgramImage::new(rom_base, oob_prog), &cfg24, 24).unwrap();
        assert!(execute_compact_sparse(&rom_oob, &SparseInitialRam::new(), 32).is_err());
    }

    #[test]
    fn magnetar_rv64im_end_to_end_prove_verify_and_tamper() {
        let rom_base = 0x1000u64;
        let ram_base = 0x1000_0000u64;
        let prog = vec![
            enc(Op::Addi, 1, 0, 0, -25, 0),
            enc(Op::Addi, 2, 0, 0, 7, 0),
            enc(Op::Mul, 3, 1, 2, 0, 0),    // -175
            enc(Op::Mulh, 4, 1, 2, 0, 0),   // -1
            enc(Op::Mulhsu, 5, 1, 2, 0, 0), // -1
            enc(Op::Mulhu, 6, 1, 2, 0, 0),  // 6
            enc(Op::Div, 7, 1, 2, 0, 0),    // -3
            enc(Op::Divu, 8, 1, 2, 0, 0),
            enc(Op::Rem, 9, 1, 2, 0, 0), // -4
            enc(Op::Remu, 10, 1, 2, 0, 0),
            enc(Op::Mulw, 11, 1, 2, 0, 0),
            enc(Op::Divw, 12, 1, 2, 0, 0),
            enc(Op::Divuw, 13, 1, 2, 0, 0),
            enc(Op::Remw, 14, 1, 2, 0, 0),
            enc(Op::Remuw, 15, 1, 2, 0, 0),
            enc(Op::Div, 16, 1, 0, 0, 0), // div by zero -> -1
            enc(Op::Rem, 17, 1, 0, 0, 0), // rem by zero -> -25
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];
        let image = ProgramImage::new(rom_base, prog);
        let cfg = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1 << 19,
            stack_top: ram_base + (1 << 19),
            max_cycles: 64,
        };
        let rom = preprocess_rv64i(&image, &cfg, 16).unwrap();
        assert!(rom.uses_muldiv());
        let init = SparseInitialRam::new();
        let trace = execute_compact(&rom, &[], 32).unwrap();
        assert_eq!(trace.muldiv_events.len(), 15);
        assert_eq!(trace.final_regs[3], (-175i64) as u64);

        let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);
        let (proof, _) = prove_magnetar(&rom, trace, Some(&r1cs)).expect("rv64im prove failed");
        assert!(proof.muldiv.is_some());
        verify_magnetar(&rom, &init, &proof, Some(&r1cs)).expect("rv64im verify MUST pass");

        // Adversarial 1: omitting MulDiv bundle MUST be rejected!
        let mut p_none = proof.clone();
        p_none.muldiv = None;
        assert!(verify_magnetar(&rom, &init, &p_none, Some(&r1cs)).is_err());

        // Adversarial 2: corrupting CPU bus word / Grand-Product root / leaf en_eval MUST fail!
        let mut p_bad_word = proof.clone();
        p_bad_word.muldiv.as_mut().unwrap().cpu_words[2] += Gf128::ONE;
        assert!(verify_magnetar(&rom, &init, &p_bad_word, Some(&r1cs)).is_err());

        let mut p_bad_root = proof.clone();
        p_bad_root.muldiv.as_mut().unwrap().cpu_gp_proof.root_prod += Gf128::ONE;
        assert!(verify_magnetar(&rom, &init, &p_bad_root, Some(&r1cs)).is_err());

        let mut p_bad_vs = proof;
        *p_bad_vs.virtual_spartan.bus_aux_eval.as_mut().unwrap() += Gf128::ONE;
        assert!(verify_magnetar(&rom, &init, &p_bad_vs, Some(&r1cs)).is_err());
    }

    #[test]
    fn magnetar_precompiles_sha256_keccak_gf128_end_to_end_and_tamper() {
        use crate::rv64i::{check_dual_r1cs, execute_compact_sparse};
        use magnetar_spec::syscall::{SYS_GF128_MUL, SYS_KECCAK_PERMUTE, SYS_SHA256_COMPRESS};

        let rom_base = 0x1000u64;
        let ram_base = 0x1000_0000u64;

        // Initial RAM layout (word indices = byte offset / 8):
        // [0..4)  (bytes 0..32)    = SHA-256 initial IV (h0..h7)
        // [4..12) (bytes 32..96)   = SHA-256 "abc" block
        // [12..37)(bytes 96..296)  = Keccak-f[1600] all-zero state (25 u64s)
        // [38..40)(bytes 304..320) = GF(2^128) operand A
        // [40..42)(bytes 320..336) = GF(2^128) operand B
        const IV: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        let mut msg = [0u8; 64];
        msg[0..3].copy_from_slice(b"abc");
        msg[3] = 0x80;
        msg[62..64].copy_from_slice(&24u16.to_be_bytes());

        let mut init_pairs: Vec<(u32, u64)> = Vec::new();
        for i in 0..4u32 {
            init_pairs.push((
                i,
                (IV[2 * i as usize] as u64) | ((IV[2 * i as usize + 1] as u64) << 32),
            ));
        }
        for i in 0..8u32 {
            init_pairs.push((
                4 + i,
                u64::from_le_bytes(
                    msg[(i as usize) * 8..(i as usize + 1) * 8]
                        .try_into()
                        .unwrap(),
                ),
            ));
        }
        let gf_a = Gf128(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128);
        let gf_b = Gf128(0xa1b2_c3d4_e5f6_0718_192a_3b4c_5d6e_7f80u128);
        let gf_expected = gf_a * gf_b;
        init_pairs.push((38, gf_a.0 as u64));
        init_pairs.push((39, (gf_a.0 >> 64) as u64));
        init_pairs.push((40, gf_b.0 as u64));
        init_pairs.push((41, (gf_b.0 >> 64) as u64));
        let init = SparseInitialRam::from_pairs(init_pairs);

        let prog = vec![
            // Mix in an RV64M Mul op too so MulDiv + all 3 precompiles co-exist in ONE trace!
            enc(Op::Addi, 1, 0, 0, 7, 0),
            enc(Op::Addi, 2, 0, 0, 13, 0),
            enc(Op::Mul, 3, 1, 2, 0, 0), // x3 = 91
            // x5 = ram_base
            enc(Op::Lui, 5, 0, 0, 0x1000_0000, 0),
            // 1) SHA-256 compress: a0 = x5 + 0, a1 = x5 + 32, a7 = SYS_SHA256_COMPRESS
            enc(Op::Add, 10, 5, 0, 0, 0),
            enc(Op::Addi, 11, 5, 0, 32, 0),
            enc(Op::Addi, 17, 0, 0, SYS_SHA256_COMPRESS as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Lw, 20, 5, 0, 0, 0), // x20 = 0xba7816bf (zero/sign extended 32b)
            // 2) Keccak-f[1600]: a0 = x5 + 96, a7 = SYS_KECCAK_PERMUTE
            enc(Op::Addi, 10, 5, 0, 96, 0),
            enc(Op::Addi, 17, 0, 0, SYS_KECCAK_PERMUTE as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Ld, 21, 5, 0, 96, 0), // x21 = lane[0] = 0xf1258f7940e1dde7
            // 3) GF(2^128) mul: a0 = x5 + 304, a1 = x5 + 320, a7 = SYS_GF128_MUL
            enc(Op::Addi, 10, 5, 0, 304, 0),
            enc(Op::Addi, 11, 5, 0, 320, 0),
            enc(Op::Addi, 17, 0, 0, SYS_GF128_MUL as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Ld, 22, 5, 0, 304, 0), // c_lo
            enc(Op::Ld, 23, 5, 0, 312, 0), // c_hi
            // Clean exit (a7 = 93 = SYS_EXIT)
            enc(Op::Addi, 17, 0, 0, 93, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];

        let cfg = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1 << 19,
            stack_top: ram_base + (1 << 19),
            max_cycles: 512,
        };
        let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, 16).unwrap();
        assert!(rom.uses_muldiv());
        assert!(rom.precompile_cfg.sha256);
        assert!(rom.precompile_cfg.keccak);
        assert!(rom.precompile_cfg.gf128);

        let trace = execute_compact_sparse(&rom, &init, 256).unwrap();
        check_dual_r1cs(&rom, &trace).unwrap();
        assert_eq!(trace.final_regs[3], 91);
        assert_eq!(trace.final_regs[20] as u32, 0xba7816bf);
        assert_eq!(trace.final_regs[21], 0xf125_8f79_40e1_dde7u64);
        assert_eq!(trace.final_regs[22], gf_expected.0 as u64);
        assert_eq!(trace.final_regs[23], (gf_expected.0 >> 64) as u64);
        assert_eq!(trace.muldiv_events.len(), 1);
        assert_eq!(trace.sha256_events.len(), 1);
        assert_eq!(trace.keccak_events.len(), 1);
        assert_eq!(trace.gf128_events.len(), 1);

        let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);
        let (proof, _) =
            prove_magnetar(&rom, trace, Some(&r1cs)).expect("all-precompile prove failed");
        verify_magnetar(&rom, &init, &proof, Some(&r1cs)).expect("all-precompile verify MUST pass");

        // Adversarial 1: omitting precompiles bundle MUST be rejected!
        let mut p_no_pre = proof.clone();
        p_no_pre.precompiles = None;
        assert!(verify_magnetar(&rom, &init, &p_no_pre, Some(&r1cs)).is_err());

        // Adversarial 2: corrupting CPU IN word / OUT root MUST be rejected!
        let mut p_bad_in = proof.clone();
        p_bad_in.precompiles.as_mut().unwrap().cpu_in_words[1] += Gf128::ONE;
        assert!(verify_magnetar(&rom, &init, &p_bad_in, Some(&r1cs)).is_err());

        let mut p_bad_out_root = proof;
        p_bad_out_root
            .precompiles
            .as_mut()
            .unwrap()
            .cpu_out_gp
            .root_prod += Gf128::ONE;
        assert!(verify_magnetar(&rom, &init, &p_bad_out_root, Some(&r1cs)).is_err());
    }

    #[test]
    fn magnetar_gf128_dot16_end_to_end_and_tamper() {
        use crate::rv64i::{check_dual_r1cs, execute_compact_sparse};
        use magnetar_spec::syscall::SYS_GF128_DOT16;

        let rom_base = 0x1000u64;
        let ram_base = 0x8000_0000u64;

        // words 0..2: acc_in
        // words 2..34: a[0..16]
        // words 34..66: b[0..16]
        let acc_in = Gf128(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128);
        let mut pairs = vec![(0u32, acc_in.0 as u64), (1u32, (acc_in.0 >> 64) as u64)];
        let mut a_vec = Vec::with_capacity(16);
        let mut b_vec = Vec::with_capacity(16);
        for i in 0..16u128 {
            let av = Gf128(0x1000_0000_0000_0001u128 * (i + 1) ^ (i << 70));
            let bv = Gf128(0x00ff_00ff_1234_5678u128 + (i << 64) + i * 97);
            a_vec.push(av);
            b_vec.push(bv);
            pairs.push((2 + 2 * i as u32, av.0 as u64));
            pairs.push((3 + 2 * i as u32, (av.0 >> 64) as u64));
            pairs.push((34 + 2 * i as u32, bv.0 as u64));
            pairs.push((35 + 2 * i as u32, (bv.0 >> 64) as u64));
        }
        let expected_acc = acc_in + Gf128::dot(&a_vec, &b_vec);
        let init = SparseInitialRam::from_pairs(pairs);

        let prog = vec![
            enc(Op::Lui, 5, 0, 0, -0x8000_0000i64, 0),
            enc(Op::Slli, 5, 5, 0, 0, 32),
            enc(Op::Srli, 5, 5, 0, 0, 32),   // x5 = ram_base
            enc(Op::Add, 10, 5, 0, 0, 0),    // a0 = acc ptr
            enc(Op::Addi, 11, 5, 0, 16, 0),  // a1 = a ptr (word 2)
            enc(Op::Addi, 12, 5, 0, 272, 0), // a2 = b ptr (word 34)
            enc(Op::Addi, 17, 0, 0, SYS_GF128_DOT16 as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Ld, 20, 5, 0, 0, 0),
            enc(Op::Ld, 21, 5, 0, 8, 0),
            enc(Op::Addi, 17, 0, 0, 93, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];

        let cfg = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1 << 19,
            stack_top: ram_base + (1 << 19),
            max_cycles: 512,
        };
        let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, 16).unwrap();
        assert!(rom.precompile_cfg.gf128_dot);

        let trace = execute_compact_sparse(&rom, &init, 256).unwrap();
        check_dual_r1cs(&rom, &trace).unwrap();
        assert_eq!(trace.gf128_dot_events.len(), 1);
        assert_eq!(trace.final_regs[20], expected_acc.0 as u64);
        assert_eq!(trace.final_regs[21], (expected_acc.0 >> 64) as u64);

        let (proof, _) = prove_magnetar(&rom, trace, None).unwrap();
        verify_magnetar(&rom, &init, &proof, None).expect("gf128_dot16 VM verify MUST pass");

        let mut bad = proof;
        bad.precompiles
            .as_mut()
            .unwrap()
            .gf128_dot_proof
            .as_mut()
            .unwrap()
            .row_w_eval += Gf128::ONE;
        assert!(verify_magnetar(&rom, &init, &bad, None).is_err());
    }

    #[test]
    fn magnetar_gf128_mul16_end_to_end_and_tamper() {
        use crate::rv64i::{check_dual_r1cs, execute_compact_sparse};
        use magnetar_spec::syscall::SYS_GF128_MUL16;

        let rom_base = 0x1000u64;
        let ram_base = 0x8000_0000u64;

        // words 0..32: a[0..16] (also aliased as dst in call 2)
        // words 32..64: b[0..16]
        // words 64..96: dst[0..16] (non-aliased in call 1)
        let mut pairs = Vec::new();
        let mut a_vec = Vec::with_capacity(16);
        let mut b_vec = Vec::with_capacity(16);
        for i in 0..16u128 {
            let av = Gf128(0x1000_0000_0000_0001u128 * (i + 1) ^ (i << 70));
            let bv = Gf128(0x00ff_00ff_1234_5678u128 + (i << 64) + i * 97);
            a_vec.push(av);
            b_vec.push(bv);
            pairs.push((2 * i as u32, av.0 as u64));
            pairs.push((2 * i as u32 + 1, (av.0 >> 64) as u64));
            pairs.push((32 + 2 * i as u32, bv.0 as u64));
            pairs.push((32 + 2 * i as u32 + 1, (bv.0 >> 64) as u64));
        }
        let exp0 = a_vec[0] * b_vec[0];
        let exp15 = a_vec[15] * b_vec[15];
        let exp15_sq = exp15 * b_vec[15];
        let init = SparseInitialRam::from_pairs(pairs);

        let prog = vec![
            enc(Op::Lui, 5, 0, 0, -0x8000_0000i64, 0),
            enc(Op::Slli, 5, 5, 0, 0, 32),
            enc(Op::Srli, 5, 5, 0, 0, 32), // x5 = ram_base
            // Call 1: dst = ram_base + 512, a = ram_base, b = ram_base + 256
            enc(Op::Addi, 10, 5, 0, 512, 0),
            enc(Op::Add, 11, 5, 0, 0, 0),
            enc(Op::Addi, 12, 5, 0, 256, 0),
            enc(Op::Addi, 17, 0, 0, SYS_GF128_MUL16 as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Ld, 20, 5, 0, 512, 0),
            enc(Op::Ld, 21, 5, 0, 520, 0),
            enc(Op::Ld, 22, 5, 0, 752, 0),
            enc(Op::Ld, 23, 5, 0, 760, 0),
            // Call 2 (in-place aliasing dst == a): dst = dst * b
            enc(Op::Addi, 10, 5, 0, 512, 0),
            enc(Op::Addi, 11, 5, 0, 512, 0),
            enc(Op::Addi, 12, 5, 0, 256, 0),
            enc(Op::Addi, 17, 0, 0, SYS_GF128_MUL16 as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Ld, 24, 5, 0, 752, 0),
            enc(Op::Ld, 25, 5, 0, 760, 0),
            enc(Op::Addi, 17, 0, 0, 93, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];

        let cfg = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1 << 19,
            stack_top: ram_base + (1 << 19),
            max_cycles: 1024,
        };
        let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, 16).unwrap();
        assert!(rom.precompile_cfg.gf128_mul16);

        let trace = execute_compact_sparse(&rom, &init, 512).unwrap();
        check_dual_r1cs(&rom, &trace).unwrap();
        assert_eq!(trace.gf128_mul16_events.len(), 2);
        assert_eq!(trace.final_regs[20], exp0.0 as u64);
        assert_eq!(trace.final_regs[21], (exp0.0 >> 64) as u64);
        assert_eq!(trace.final_regs[22], exp15.0 as u64);
        assert_eq!(trace.final_regs[23], (exp15.0 >> 64) as u64);
        assert_eq!(trace.final_regs[24], exp15_sq.0 as u64);
        assert_eq!(trace.final_regs[25], (exp15_sq.0 >> 64) as u64);

        let (proof, _) = prove_magnetar(&rom, trace, None).unwrap();
        verify_magnetar(&rom, &init, &proof, None).expect("gf128_mul16 VM verify MUST pass");

        let mut bad = proof;
        bad.precompiles
            .as_mut()
            .unwrap()
            .gf128_mul16_proof
            .as_mut()
            .unwrap()
            .row_w_eval += Gf128::ONE;
        assert!(verify_magnetar(&rom, &init, &bad, None).is_err());
    }

    #[test]
    fn committed_rom_roundtrip_and_tamper() {
        use crate::rv64i::execute_compact_sparse;
        use magnetar_spec::syscall::{SYS_GF128_DOT16, SYS_GF128_MUL, SYS_SHA256_COMPRESS};
        use magnetar_spec::{MachineConfig, Op, ProgramImage};

        let rom_base = 0x1000u64;
        let ram_base = 0x8000_0000u64;
        let mut pairs = Vec::new();
        for i in 0..36u32 {
            pairs.push((i, 0x1111_2222_0000_0001u64 + i as u64));
        }
        let init = SparseInitialRam::from_pairs(pairs);
        let prog = vec![
            enc(Op::Lui, 5, 0, 0, -0x8000_0000i64, 0),
            enc(Op::Slli, 5, 5, 0, 0, 32),
            enc(Op::Srli, 5, 5, 0, 0, 32),
            enc(Op::Addi, 6, 0, 0, 7, 0),
            enc(Op::Mul, 7, 6, 6, 0, 0),
            // GF128_MUL
            enc(Op::Add, 10, 5, 0, 0, 0),
            enc(Op::Addi, 11, 5, 0, 16, 0),
            enc(Op::Addi, 17, 0, 0, SYS_GF128_MUL as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            // GF128_DOT16
            enc(Op::Add, 10, 5, 0, 0, 0),
            enc(Op::Addi, 11, 5, 0, 16, 0),
            enc(Op::Addi, 12, 5, 0, 144, 0),
            enc(Op::Addi, 17, 0, 0, SYS_GF128_DOT16 as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            // SHA256_COMPRESS
            enc(Op::Add, 10, 5, 0, 0, 0),
            enc(Op::Addi, 11, 5, 0, 32, 0),
            enc(Op::Addi, 17, 0, 0, SYS_SHA256_COMPRESS as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Addi, 17, 0, 0, 93, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];
        let cfg = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1 << 19,
            stack_top: ram_base + (1 << 19),
            max_cycles: 512,
        };
        let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, 16).unwrap();
        let crom = CommittedRom::from_rom(&rom).unwrap();
        let trace = execute_compact_sparse(&rom, &init, 256).unwrap();
        let (proof, _) = prove_magnetar_with_rom(&rom, &crom, trace, None).unwrap();
        assert!(proof.rom_opening.is_some());
        verify_magnetar_committed_rom(&crom.header, &init, &proof, None)
            .expect("committed ROM verify MUST pass");

        // Inline verifier rejects committed ROM proof
        assert!(verify_magnetar(&rom, &init, &proof, None).is_err());

        // Tamper rom_point_eval
        let mut bad1 = proof.clone();
        bad1.rom_opening.as_mut().unwrap().rom_point_eval += Gf128::ONE;
        assert!(verify_magnetar_committed_rom(&crom.header, &init, &bad1, None).is_err());

        // Tamper col_sumcheck
        let mut bad2 = proof.clone();
        bad2.rom_opening.as_mut().unwrap().col_sumcheck.rounds[0].coeffs[0] += Gf128::ONE;
        assert!(verify_magnetar_committed_rom(&crom.header, &init, &bad2, None).is_err());

        // Tamper rom_commitment.root
        let mut bad_hdr = crom.header.clone();
        bad_hdr.rom_commitment.root[0] ^= 1;
        assert!(verify_magnetar_committed_rom(&bad_hdr, &init, &proof, None).is_err());

        // Tamper uses_muldiv
        let mut bad_hdr2 = crom.header.clone();
        bad_hdr2.uses_muldiv = false;
        assert!(verify_magnetar_committed_rom(&bad_hdr2, &init, &proof, None).is_err());
    }

    #[test]
    fn magnetar_zk_rv64im_and_committed_rom_roundtrip_and_tamper() {
        use crate::rv64i::execute_compact_sparse;
        use magnetar_spec::syscall::{SYS_GF128_DOT16, SYS_GF128_MUL, SYS_SHA256_COMPRESS};
        let ram_base = 0x8000_0000u64;
        let rom_base = 0x1000u64;
        let mut pairs = Vec::new();
        for i in 0..36u32 {
            pairs.push((i, 0x1111_2222_0000_0001u64 + i as u64));
        }
        let init = SparseInitialRam::from_pairs(pairs);
        let prog = vec![
            enc(Op::Lui, 5, 0, 0, -0x8000_0000i64, 0),
            enc(Op::Slli, 5, 5, 0, 0, 32),
            enc(Op::Srli, 5, 5, 0, 0, 32),
            enc(Op::Addi, 6, 0, 0, 7, 0),
            enc(Op::Mul, 7, 6, 6, 0, 0),
            enc(Op::Div, 8, 7, 6, 0, 0),
            enc(Op::Slli, 9, 8, 0, 0, 4),
            enc(Op::Sd, 0, 5, 9, 64, 0),
            enc(Op::Sb, 0, 5, 6, 75, 0),
            // GF128_MUL
            enc(Op::Add, 10, 5, 0, 0, 0),
            enc(Op::Addi, 11, 5, 0, 16, 0),
            enc(Op::Addi, 17, 0, 0, SYS_GF128_MUL as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            // GF128_DOT16
            enc(Op::Add, 10, 5, 0, 0, 0),
            enc(Op::Addi, 11, 5, 0, 16, 0),
            enc(Op::Addi, 12, 5, 0, 144, 0),
            enc(Op::Addi, 17, 0, 0, SYS_GF128_DOT16 as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            // SHA256_COMPRESS
            enc(Op::Add, 10, 5, 0, 0, 0),
            enc(Op::Addi, 11, 5, 0, 32, 0),
            enc(Op::Addi, 17, 0, 0, SYS_SHA256_COMPRESS as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Addi, 17, 0, 0, 93, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];
        let cfg = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1 << 19,
            stack_top: ram_base + (1 << 19),
            max_cycles: 512,
        };
        let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, 16).unwrap();

        // 1. Inline ROM ZK
        let mut rng1 = ZkRng::from_seed([0xA1u8; 32]);
        let trace1 = execute_compact_sparse(&rom, &init, 256).unwrap();
        let (zk_proof_inline, _) = prove_magnetar_zk(&rom, trace1, None, &mut rng1).unwrap();
        verify_magnetar_zk(&rom, &init, &zk_proof_inline, None)
            .expect("ZK inline ROM Magnetar proof MUST verify");

        // Tamper blinded reg_idx_evals & zk_products
        let mut bad_inline = zk_proof_inline.clone();
        bad_inline.reg_idx_evals[0] += Gf128::ONE;
        assert!(verify_magnetar_zk(&rom, &init, &bad_inline, None).is_err());

        let mut bad_prod = zk_proof_inline.clone();
        bad_prod.zk_products[0].c_blind += Gf128::ONE;
        assert!(verify_magnetar_zk(&rom, &init, &bad_prod, None).is_err());

        // 2. CommittedRom ZK
        let crom = CommittedRom::from_rom(&rom).unwrap();
        let mut rng2 = ZkRng::from_seed([0xB2u8; 32]);
        let trace2 = execute_compact_sparse(&rom, &init, 256).unwrap();
        let (zk_proof_crom, _) =
            prove_magnetar_zk_with_rom(&rom, &crom, trace2, None, &mut rng2).unwrap();
        assert!(zk_proof_crom.rom_opening.is_some());
        verify_magnetar_zk_committed_rom(&crom.header, &init, &zk_proof_crom, None)
            .expect("ZK committed ROM Magnetar proof MUST verify");

        let mut bad_crom = zk_proof_crom.clone();
        bad_crom.rom_opening.as_mut().unwrap().col_sumcheck.rounds[0].coeffs[0] += Gf128::ONE;
        assert!(verify_magnetar_zk_committed_rom(&crom.header, &init, &bad_crom, None).is_err());
    }
}
