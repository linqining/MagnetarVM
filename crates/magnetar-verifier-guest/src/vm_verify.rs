//! Complete `#![no_std]` Magnetar RV64IM zkVM verifier (`verify_magnetar_guest`).
//!
//! Mirrors `magnetar_fast::magnetar::{verify_magnetar, verify_magnetar_before_open}`
//! statement-by-statement with ZERO witness access and zero external crate dependencies.

#[cfg(feature = "nonzk")]
use alloc::vec;
#[cfg(feature = "nonzk")]
use alloc::vec::Vec;

use crate::bus::TAG_HINT;
#[cfg(feature = "nonzk")]
use crate::bus::{verify_bus_leaf, verify_grand_product, TAG_MULDIV};
use crate::field::{eq_table, eval_u64_with_eq6};
#[cfg(feature = "nonzk")]
use crate::field::{
    eq_eval, eq_eval_bool, fold_lsb_in_place, frobenius_r_prime_and_c, inc_eval, lt_eval,
    mle_eval, mle_u32_bits, pack32_point_and_scale,
};
#[cfg(feature = "nonzk")]
use crate::ligerito::LIGERITO_MIN_LOG_SIZE;
#[cfg(feature = "nonzk")]
use crate::mosaic::{verify_mosaic, GuestBitClaim, GuestMosaicLayout};
use crate::proof_types::{
    GuestBytecodeEntry, GuestCommittedRomHeader, GuestPrecompileConfig, GuestPreprocessedRom,
    GuestSparseInitialRam, RecursionInput, RecursionStatement,
};
#[cfg(feature = "nonzk")]
use crate::proof_types::{
    GuestAddrBitsProof, GuestAddrVirtProof, GuestBinaryShoutProof, GuestBinaryTwistProof,
    GuestCommittedProof, GuestCoprocBusHalfProof, GuestCoprocProof, GuestDeltaLinkProof,
    GuestMagnetarMulDivProof, GuestMagnetarPrecompilesProof, GuestMagnetarProof, GuestMulDivProof,
    GuestOneHotProof, GuestRomOpeningProof, GuestShiftRouterProof, GuestStoreRouterProof,
    GuestVirtualSpartanProof,
};
#[cfg(feature = "nonzk")]
use crate::r1cs::{
    build_muldiv_bus_col_weights, eval_dual_cpu_matrices_with_weights, eval_muldiv_matrices_comb,
    eval_sha256_at, eval_shift_table_at, eval_store_table_at, CoprocMatrixEval, GuestCoprocKind,
    MULDIV_BIT_EN, MULDIV_ROW_LOG_BITS, MULDIV_S1_LOG_ROWS, MULDIV_S2_LOG_ROWS, REG_ADDR_BITS,
    W_COPROC_CID,
};
#[cfg(all(feature = "nonzk", not(feature = "verifier_core_only")))]
use crate::r1cs::{eval_blake3_at, eval_keccak_at, eval_uint256_at};
use crate::r1cs::{decode_dma_op, F_IS_JALR, F_RD_MULDIV};
#[cfg(feature = "nonzk")]
use crate::transcript::{
    univariate_skip_row_weights, verify_sumcheck, verify_univariate_skip_sumcheck, S1_REM_LOG_ROWS,
    S1_SKIP_K, S2_REM_LOG_ROWS, S2_SKIP_K,
};
use crate::{GuestGf128, GuestSha256, GuestTranscript};

pub const MAX_LOG_CYCLES: usize = 28;
pub const MEM_CONT_ROW_LOG_BITS: usize = 9;
pub const MEM_CONT_MIN_LOG_ROWS: usize = 3;
pub(crate) const MAX_AV_D: usize = 8;

#[inline]
pub fn padded_bc_addr_bits(rom_addr_bits: usize) -> usize {
    ((rom_addr_bits.max(4) + 3) / 4) * 4
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuestCoprocLayout {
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
    pub custom_ccs: [Option<(usize, usize)>; crate::ccs::MAX_CUSTOM_CCS_SLOTS],
    pub mem_cont_log_rows: Option<usize>,
}

impl GuestCoprocLayout {
    #[inline]
    pub fn has_custom_ccs(self) -> bool {
        self.custom_ccs.iter().any(|x| x.is_some())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestVirtualSpartanBoundaries {
    pub init_mpc: u32,
    pub final_mpc: u32,
    pub next_after_end: Option<(u32, u32)>,
    pub active_pad: Option<(usize, u32)>,
}

#[cfg(feature = "nonzk")]
pub struct GuestPreparedVerification {
    pub layout: GuestMosaicLayout,
    pub mosaic_claims: Vec<GuestBitClaim>,
    pub transcript: GuestTranscript,
    pub comp_mem_words: Option<usize>,
    pub comp_mem_oh_base: Option<usize>,
}

// ============================================================================
// Public Statement Digests & Layout
// ============================================================================

#[inline(never)]
pub fn rom_digest(rom: &GuestPreprocessedRom) -> [u8; 32] {
    let mut h = GuestSha256::new();
    let full_len = 1usize << rom.rom_addr_bits;

    h.update(b"magnetar-rom-v2");
    h.update(&rom.rom_base.to_le_bytes());
    h.update(&rom.ram_base.to_le_bytes());
    h.update(&(rom.ram_addr_bits as u64).to_le_bytes());
    h.update(&rom.entry_mpc.to_le_bytes());
    h.update(&rom.halt_mpc.to_le_bytes());
    h.update(&rom.trap_mpc.to_le_bytes());
    h.update(&(full_len as u64).to_le_bytes());

    for k in 0..full_len {
        let e = rom.rom_entry_padded(k);
        let mut rec = [0u8; 34];
        rec[0..8].copy_from_slice(&e.meta_lo_word().to_le_bytes());
        rec[8..16].copy_from_slice(&e.meta_hi_word().to_le_bytes());
        rec[16..24].copy_from_slice(&e.imm.to_le_bytes());
        rec[24..28].copy_from_slice(&e.flags.to_le_bytes());
        rec[28] = e.rs1;
        rec[29] = e.rs2;
        rec[30] = e.rd;
        rec[31] = e.shift_op as u8;
        rec[32] = e.shift_amt;
        rec[33] = e.store_kind as u8;
        h.update(&rec);
    }
    if rom.has_dma_ops {
        for k in 0..full_len {
            h.update(&rom.dma_op(k as u32).to_le_bytes());
        }
    }
    let cfg_bytes = [
        rom.precompile_cfg.sha256 as u8,
        rom.precompile_cfg.keccak as u8,
        rom.precompile_cfg.gf128 as u8,
        rom.precompile_cfg.gf128_dot as u8,
        rom.precompile_cfg.hint as u8,
    ];
    h.update(&cfg_bytes);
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
        h.update(&rom.precompile_cfg.custom_ccs_mask.to_le_bytes());
        h.update(&rom.ccs_specs_digest);
    }
    h.finalize()
}

pub const ROM_ROW_LOG_BITS: usize = 9;

#[derive(Clone, Copy)]
pub enum GuestRomOracle<'a> {
    Inline(&'a GuestPreprocessedRom),
    #[cfg(not(feature = "inline_rom_only"))]
    Committed(&'a GuestCommittedRomHeader),
}

impl<'a> GuestRomOracle<'a> {
    #[inline]
    pub(crate) fn validate(self) -> Result<(), &'static str> {
        match self {
            Self::Inline(rom) => rom.validate(),
            #[cfg(not(feature = "inline_rom_only"))]
            Self::Committed(hdr) => hdr.validate(),
        }
    }

    #[inline]
    pub(crate) fn rom_base(self) -> u64 {
        match self {
            Self::Inline(rom) => rom.rom_base,
            #[cfg(not(feature = "inline_rom_only"))]
            Self::Committed(hdr) => hdr.rom_base,
        }
    }

    #[inline]
    pub(crate) fn ram_base(self) -> u64 {
        match self {
            Self::Inline(rom) => rom.ram_base,
            #[cfg(not(feature = "inline_rom_only"))]
            Self::Committed(hdr) => hdr.ram_base,
        }
    }

    #[inline]
    pub(crate) fn ram_addr_bits(self) -> usize {
        match self {
            Self::Inline(rom) => rom.ram_addr_bits,
            #[cfg(not(feature = "inline_rom_only"))]
            Self::Committed(hdr) => hdr.ram_addr_bits,
        }
    }

    #[inline]
    pub(crate) fn entry_mpc(self) -> u32 {
        match self {
            Self::Inline(rom) => rom.entry_mpc,
            #[cfg(not(feature = "inline_rom_only"))]
            Self::Committed(hdr) => hdr.entry_mpc,
        }
    }

    #[inline]
    pub(crate) fn halt_mpc(self) -> u32 {
        match self {
            Self::Inline(rom) => rom.halt_mpc,
            #[cfg(not(feature = "inline_rom_only"))]
            Self::Committed(hdr) => hdr.halt_mpc,
        }
    }

    #[inline]
    pub(crate) fn rom_addr_bits(self) -> usize {
        match self {
            Self::Inline(rom) => rom.rom_addr_bits,
            #[cfg(not(feature = "inline_rom_only"))]
            Self::Committed(hdr) => hdr.rom_addr_bits,
        }
    }

    #[inline]
    pub(crate) fn precompile_cfg(self) -> GuestPrecompileConfig {
        match self {
            Self::Inline(rom) => rom.precompile_cfg,
            #[cfg(not(feature = "inline_rom_only"))]
            Self::Committed(hdr) => hdr.precompile_cfg,
        }
    }

    #[inline]
    pub(crate) fn uses_muldiv(self) -> bool {
        match self {
            Self::Inline(rom) => rom.uses_muldiv(),
            #[cfg(not(feature = "inline_rom_only"))]
            Self::Committed(hdr) => hdr.uses_muldiv,
        }
    }

    #[inline]
    pub(crate) fn uses_precompiles(self) -> bool {
        match self {
            Self::Inline(rom) => rom.uses_precompiles(),
            #[cfg(not(feature = "inline_rom_only"))]
            Self::Committed(hdr) => hdr.uses_precompiles(),
        }
    }

    #[inline]
    pub(crate) fn uses_bus_aux(self) -> bool {
        match self {
            Self::Inline(rom) => rom.uses_bus_aux(),
            #[cfg(not(feature = "inline_rom_only"))]
            Self::Committed(hdr) => hdr.uses_bus_aux(),
        }
    }

    #[inline]
    pub(crate) fn digest(self) -> [u8; 32] {
        match self {
            Self::Inline(rom) => rom_digest(rom),
            #[cfg(not(feature = "inline_rom_only"))]
            Self::Committed(hdr) => committed_rom_digest(hdr),
        }
    }

    #[inline]
    pub(crate) fn ccs_specs(self) -> &'a [crate::ccs::GuestDualCcsSpec] {
        match self {
            Self::Inline(rom) => &rom.custom_ccs_specs,
            #[cfg(not(feature = "inline_rom_only"))]
            Self::Committed(hdr) => &hdr.custom_ccs_specs,
        }
    }

    #[inline]
    pub(crate) fn ccs_specs_digest(self) -> [u8; 32] {
        match self {
            Self::Inline(rom) => rom.ccs_specs_digest,
            #[cfg(not(feature = "inline_rom_only"))]
            Self::Committed(hdr) => hdr.ccs_specs_digest,
        }
    }
}

#[cfg(not(feature = "inline_rom_only"))]
enum OwnedGuestRom {
    Inline(alloc::boxed::Box<GuestPreprocessedRom>),
    Committed(GuestCommittedRomHeader),
}

#[cfg(not(feature = "inline_rom_only"))]
impl OwnedGuestRom {
    #[inline]
    fn as_oracle(&self) -> GuestRomOracle<'_> {
        match self {
            Self::Inline(rom) => GuestRomOracle::Inline(rom),
            Self::Committed(hdr) => GuestRomOracle::Committed(hdr),
        }
    }
}

#[inline(never)]
pub fn committed_rom_digest(hdr: &GuestCommittedRomHeader) -> [u8; 32] {
    let mut h = GuestSha256::new();
    h.update(b"magnetar-committed-rom-v2");
    h.update(&hdr.rom_base.to_le_bytes());
    h.update(&hdr.ram_base.to_le_bytes());
    h.update(&(hdr.ram_addr_bits as u64).to_le_bytes());
    h.update(&hdr.entry_mpc.to_le_bytes());
    h.update(&hdr.halt_mpc.to_le_bytes());
    h.update(&hdr.trap_mpc.to_le_bytes());
    h.update(&(hdr.rom_addr_bits as u64).to_le_bytes());
    h.update(&[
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
        h.update(&hdr.precompile_cfg.custom_ccs_mask.to_le_bytes());
        h.update(&hdr.ccs_specs_digest);
    }
    h.update(&[hdr.uses_muldiv as u8]);
    h.update(&(hdr.rom_commitment.log_size as u64).to_le_bytes());
    h.update(&hdr.rom_commitment.root);
    h.finalize()
}

#[inline(never)]
pub fn sparse_initial_ram_digest(ram: &GuestSparseInitialRam, ram_addr_bits: usize) -> [u8; 32] {
    let mut h = GuestSha256::new();
    h.update(b"magnetar-sparse-init-ram-v2");
    h.update(&(ram_addr_bits as u64).to_le_bytes());
    h.update(&(ram.entries.len() as u64).to_le_bytes());
    for &(idx, w) in &ram.entries {
        h.update(&(idx as u64).to_le_bytes());
        h.update(&w.to_le_bytes());
    }
    h.finalize()
}

/// Evaluate `M_0(r_bit, r_k)` in `O(|entries|)` time and `O(2^(a/2))` memory.
pub fn eval_sparse_initial_ram_mle(
    ram: &GuestSparseInitialRam,
    r_bit: &[GuestGf128],
    r_k: &[GuestGf128],
) -> GuestGf128 {
    if ram.entries.is_empty() {
        return GuestGf128::ZERO;
    }
    let eq6 = eq_table(r_bit);
    let mut acc = GuestGf128::ZERO;
    if r_k.len() <= 14 {
        let eq_k = eq_table(r_k);
        for &(idx, w) in &ram.entries {
            acc += eq_k[idx as usize] * eval_u64_with_eq6(w, &eq6);
        }
    } else {
        let mid = r_k.len() / 2;
        let eq_lo = eq_table(&r_k[..mid]);
        let eq_hi = eq_table(&r_k[mid..]);
        let lo_mask = (1usize << mid) - 1;
        for &(idx, w) in &ram.entries {
            let u = idx as usize;
            let e = eq_lo[u & lo_mask] * eq_hi[u >> mid];
            acc += e * eval_u64_with_eq6(w, &eq6);
        }
    }
    acc
}

#[cfg(feature = "nonzk")]
pub fn magnetar_mosaic_layout(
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
    if let Some(l) = coproc.gf128_mul16_log_rows {
        log_bits.push(l + GuestCoprocKind::Gf128Mul16.row_log_bits());
    }
    if let Some(l) = coproc.mul32_8_log_rows {
        log_bits.push(l + GuestCoprocKind::Mul32x8.row_log_bits());
    }
    if let Some(l) = coproc.ntt_bfly8_log_rows {
        log_bits.push(l + GuestCoprocKind::NttBfly8.row_log_bits());
    }
    if let Some(l) = coproc.blake3_log_rows {
        log_bits.push(l + GuestCoprocKind::Blake3.row_log_bits());
    }
    if let Some(l) = coproc.uint256_log_rows {
        log_bits.push(l + GuestCoprocKind::Uint256.row_log_bits());
    }
    if let Some(l) = coproc.m31_mul8_log_rows {
        log_bits.push(l + GuestCoprocKind::M31Mul8.row_log_bits());
    }
    if let Some(l) = coproc.gfb254_mul_log_rows {
        log_bits.push(l + GuestCoprocKind::Gfb254Mul.row_log_bits());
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
    let layout = GuestMosaicLayout::from_log_bits(&log_bits)?;
    if layout.packed_log_len < LIGERITO_MIN_LOG_SIZE {
        return Err("packed_log_len below minimum");
    }
    Ok(layout)
}

#[cfg_attr(not(feature = "nonzk"), allow(dead_code))]
pub(crate) struct CompIds {
    pub(crate) bus_aux: usize,
    pub(crate) muldiv: Option<usize>,
    pub(crate) sha256: Option<usize>,
    pub(crate) keccak: Option<usize>,
    pub(crate) gf128: Option<usize>,
    pub(crate) gf128_dot: Option<usize>,
    pub(crate) gf128_mul16: Option<usize>,
    pub(crate) mul32_8: Option<usize>,
    pub(crate) ntt_bfly8: Option<usize>,
    pub(crate) blake3: Option<usize>,
    pub(crate) uint256: Option<usize>,
    pub(crate) m31_mul8: Option<usize>,
    pub(crate) gfb254_mul: Option<usize>,
    pub(crate) custom_ccs: [Option<usize>; crate::ccs::MAX_CUSTOM_CCS_SLOTS],
    pub(crate) mem_words: Option<usize>,
    pub(crate) mem_oh_base: Option<usize>,
}

#[inline(never)]
pub(crate) fn compute_coproc_comp_ids(coproc: GuestCoprocLayout, ram_d: usize, bc_d: usize) -> CompIds {
    let mut next = 16 + ram_d + bc_d;
    let mut alloc = || {
        let id = next;
        next += 1;
        id
    };
    let bus_aux = if coproc.has_bus_aux { alloc() } else { 0 };
    let muldiv = coproc.muldiv_log_rows.map(|_| alloc());
    let sha256 = coproc.sha256_log_rows.map(|_| alloc());
    let keccak = coproc.keccak_log_rows.map(|_| alloc());
    let gf128 = coproc.gf128_log_rows.map(|_| alloc());
    let gf128_dot = coproc.gf128_dot_log_rows.map(|_| alloc());
    let gf128_mul16 = coproc.gf128_mul16_log_rows.map(|_| alloc());
    let mul32_8 = coproc.mul32_8_log_rows.map(|_| alloc());
    let ntt_bfly8 = coproc.ntt_bfly8_log_rows.map(|_| alloc());
    let blake3 = coproc.blake3_log_rows.map(|_| alloc());
    let uint256 = coproc.uint256_log_rows.map(|_| alloc());
    let m31_mul8 = coproc.m31_mul8_log_rows.map(|_| alloc());
    let gfb254_mul = coproc.gfb254_mul_log_rows.map(|_| alloc());
    let mut custom_ccs = [None; crate::ccs::MAX_CUSTOM_CCS_SLOTS];
    for (slot, entry) in coproc.custom_ccs.iter().enumerate() {
        if entry.is_some() {
            custom_ccs[slot] = Some(alloc());
        }
    }
    let mem_words = coproc.mem_cont_log_rows.map(|_| alloc());
    let mem_oh_base = coproc.mem_cont_log_rows.map(|_| {
        let base = next;
        next += ram_d;
        base
    });
    CompIds {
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

#[inline(never)]
pub(crate) fn init_magnetar_transcript(
    rom_digest_bytes: &[u8; 32],
    initial_ram_digest: &[u8; 32],
    log_cycles: usize,
    bc_addr_bits: usize,
    coproc: GuestCoprocLayout,
    segment_ctx_digest: Option<&[u8; 32]>,
) -> GuestTranscript {
    let mut t = GuestTranscript::new(b"magnetar-rv64i-v1");
    t.absorb_bytes(b"rom-digest", rom_digest_bytes);
    t.absorb_bytes(b"init-ram-digest", initial_ram_digest);
    t.absorb_u64(b"log-cycles", log_cycles as u64);
    t.absorb_u64(b"bc-addr-bits", bc_addr_bits as u64);
    for &(label, opt, always) in &[
        (b"muldiv-log-rows".as_slice(), coproc.muldiv_log_rows, true),
        (b"sha256-log-rows".as_slice(), coproc.sha256_log_rows, true),
        (b"keccak-log-rows".as_slice(), coproc.keccak_log_rows, true),
        (b"gf128-log-rows".as_slice(), coproc.gf128_log_rows, true),
        (b"gf128-dot-log-rows".as_slice(), coproc.gf128_dot_log_rows, true),
        (b"gf128-mul16-log-rows".as_slice(), coproc.gf128_mul16_log_rows, false),
        (b"mul32-8-log-rows".as_slice(), coproc.mul32_8_log_rows, false),
        (b"ntt-bfly8-log-rows".as_slice(), coproc.ntt_bfly8_log_rows, false),
        (b"blake3-log-rows".as_slice(), coproc.blake3_log_rows, false),
        (b"uint256-log-rows".as_slice(), coproc.uint256_log_rows, false),
        (b"m31-mul8-log-rows".as_slice(), coproc.m31_mul8_log_rows, false),
        (b"gfb254-mul-log-rows".as_slice(), coproc.gfb254_mul_log_rows, false),
    ] {
        if let Some(v) = opt {
            t.absorb_u64(label, v as u64);
        } else if always {
            t.absorb_u64(label, u64::MAX);
        }
    }
    for (slot, entry) in coproc.custom_ccs.iter().enumerate() {
        if let Some((log_rows, row_log_bits)) = entry {
            t.absorb_u64(b"ccs-slot", slot as u64);
            t.absorb_u64(b"ccs-log-rows", *log_rows as u64);
            t.absorb_u64(b"ccs-row-log-bits", *row_log_bits as u64);
        }
    }
    if let Some(v) = coproc.mem_cont_log_rows {
        t.absorb_u64(b"mem-cont-log-rows", v as u64);
    } else {
        t.absorb_u64(b"mem-cont-log-rows", u64::MAX);
    }
    if let Some(ctx) = segment_ctx_digest {
        t.absorb_bytes(b"seg-ctx", ctx);
    }
    t
}

#[cfg(feature = "nonzk")]
#[inline(never)]
pub(crate) fn push_word_claim(
    claims: &mut Vec<GuestBitClaim>,
    comp_id: usize,
    r_bit: &[GuestGf128],
    r_j: &[GuestGf128],
    value: GuestGf128,
) {
    let mut pt = Vec::with_capacity(r_bit.len() + r_j.len());
    pt.extend_from_slice(r_bit);
    pt.extend_from_slice(r_j);
    claims.push(GuestBitClaim {
        comp_id,
        point: pt,
        value,
    });
}

#[cfg(feature = "nonzk")]
#[derive(Clone, Debug)]
pub(crate) struct OneHotClaim {
    pub(crate) comp_idx: usize,
    pub(crate) r_u: Vec<GuestGf128>,
    pub(crate) r_j: Vec<GuestGf128>,
    pub(crate) value: GuestGf128,
}

#[cfg(feature = "nonzk")]
#[inline(never)]
pub(crate) fn push_onehot_claims(
    claims: &mut Vec<GuestBitClaim>,
    base_comp_id: usize,
    oh: &[OneHotClaim],
) {
    for cl in oh {
        let mut pt = Vec::with_capacity(cl.r_u.len() + cl.r_j.len());
        pt.extend_from_slice(&cl.r_u);
        pt.extend_from_slice(&cl.r_j);
        claims.push(GuestBitClaim {
            comp_id: base_comp_id + cl.comp_idx,
            point: pt,
            value: cl.value,
        });
    }
}

// ============================================================================
// Step 2: Virtual Spartan + Cross-Step PC Continuity
// ============================================================================

#[cfg(feature = "nonzk")]
struct VirtualSpartanClaims {
    r_bit: Vec<GuestGf128>,
    r_cyc: Vec<GuestGf128>,
    direct_seg_evals: [GuestGf128; 8],
    reg_rs1: GuestGf128,
    reg_rs2: GuestGf128,
    reg_rd: GuestGf128,
    ram_old: GuestGf128,
    shift_out: GuestGf128,
    bc_imm: GuestGf128,
    bc_meta_lo: GuestGf128,
    bc_meta_hi: GuestGf128,
    bc_flags: GuestGf128,
    ram_addr: GuestGf128,
    bus_aux: Option<GuestGf128>,
    r_pc: Vec<GuestGf128>,
    ctrl_next_mpc_claim: GuestGf128,
    ctrl_jalr_tgt_claim: GuestGf128,
    pc_is_jalr_claim: GuestGf128,
    r_sh: Vec<GuestGf128>,
    sh_micro_pc_claim: GuestGf128,
    sh_arch_first_claim: GuestGf128,
    r_boundary_bit: Vec<GuestGf128>,
    init_mpc_claim: GuestGf128,
    final_mpc_cycle: usize,
    final_mpc_claim: GuestGf128,
    pad_mpc_claim: Option<(usize, GuestGf128)>,
}

#[cfg(feature = "nonzk")]
#[inline(never)]
fn verify_virtual_spartan_with_boundaries(
    rom_base: u64,
    ram_base: u64,
    boundaries: GuestVirtualSpartanBoundaries,
    log_cycles: usize,
    expect_bus_aux: bool,
    proof: &GuestVirtualSpartanProof,
    transcript: &mut GuestTranscript,
) -> Result<VirtualSpartanClaims, &'static str> {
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
    let tau_cyc = transcript.challenge_vec(n);
    let tau_hi_1 = transcript.challenge_vec(S1_REM_LOG_ROWS);
    let tau_hi_2 = transcript.challenge_vec(S2_REM_LOG_ROWS);

    let (r_uni_1, r_hi_1, s1_final) = verify_univariate_skip_sumcheck(
        &proof.s1_row_proof,
        S1_SKIP_K,
        S1_REM_LOG_ROWS,
        3,
        transcript,
    )
    .ok_or("s1 row sumcheck failed")?;
    let eq1_inv = eq_eval(&tau_hi_1, &r_hi_1)
        .inv()
        .ok_or("zero eq(tau_hi_1, r_hi_1)")?;
    let claim_1 = s1_final * eq1_inv;

    let (r_uni_2, r_hi_2, s2_final) = verify_univariate_skip_sumcheck(
        &proof.s2_row_proof,
        S2_SKIP_K,
        S2_REM_LOG_ROWS,
        3,
        transcript,
    )
    .ok_or("s2 row sumcheck failed")?;
    let eq2_inv = eq_eval(&tau_hi_2, &r_hi_2)
        .inv()
        .ok_or("zero eq(tau_hi_2, r_hi_2)")?;
    let claim_2 = s2_final * eq2_inv;

    let gamma = transcript.challenge_gf128();
    let comb_claim = claim_1 + gamma * claim_2;
    let (r_cyc, cyc_final) = verify_sumcheck(&proof.cyc_proof, comb_claim, n, 3, transcript)
        .ok_or("cycle sumcheck failed")?;
    let [va1, vb1, va2, vb2, vc_comb] = proof.cyc_evals;
    let expected_cyc =
        eq_eval(&tau_cyc, &r_cyc) * (va1 * vb1 + gamma * (va2 * vb2) + vc_comb);
    if cyc_final != expected_cyc {
        return Err("cycle sumcheck final mismatch");
    }
    transcript.absorb_gf128_slice(b"vs-cyc-evals", &proof.cyc_evals);

    let alpha_v = transcript.challenge_vec(5);
    let alpha: [GuestGf128; 5] = [alpha_v[0], alpha_v[1], alpha_v[2], alpha_v[3], alpha_v[4]];
    let s1_weights = univariate_skip_row_weights(S1_SKIP_K, r_uni_1, &r_hi_1);
    let s2_weights = univariate_skip_row_weights(S2_SKIP_K, r_uni_2, &r_hi_2);
    let (mut m_comb, c_const) = eval_dual_cpu_matrices_with_weights(
        rom_base,
        ram_base,
        s1_weights,
        s2_weights,
        &alpha,
        gamma,
        expect_bus_aux,
    );

    let mut inner_claim = c_const;
    for i in 0..5 {
        inner_claim += alpha[i] * proof.cyc_evals[i];
    }
    let (r_bit, inner_final) =
        verify_sumcheck(&proof.inner_bit_proof, inner_claim, 6, 2, transcript)
            .ok_or("inner bit sumcheck failed")?;

    for &r in &r_bit {
        fold_lsb_in_place(&mut m_comb, r);
    }

    let seg15_eval =
        (GuestGf128::ONE + r_bit[5]) * proof.bc_flags_eval + r_bit[5] * proof.ram_addr_eval;
    let mut expected_inner = m_comb[15] * seg15_eval;
    for s in 0..15 {
        expected_inner += m_comb[s] * proof.seg_evals[s];
    }
    if let Some(ba) = proof.bus_aux_eval {
        expected_inner += m_comb[16] * ba;
    }
    expected_inner += m_comb[17] * proof.bc_meta_hi_eval;
    if inner_final != expected_inner {
        return Err("inner bit sumcheck final mismatch");
    }

    transcript.absorb_gf128_slice(b"vs-seg-evals", &proof.seg_evals);
    transcript.absorb_gf128(b"vs-bc-flags", proof.bc_flags_eval);
    transcript.absorb_gf128(b"vs-ram-addr", proof.ram_addr_eval);
    if let Some(ba) = proof.bus_aux_eval {
        transcript.absorb_gf128(b"vs-bus-aux", ba);
    }
    transcript.absorb_gf128(b"vs-bc-meta-hi", proof.bc_meta_hi_eval);

    let tau_pc = transcript.challenge_vec(n);
    let (r_pc, pc_final) =
        verify_sumcheck(&proof.pc_cont_proof, GuestGf128::ZERO, n, 3, transcript)
            .ok_or("pc continuity sumcheck failed")?;
    let [v_is_jalr, v_next_mpc, v_jalr_tgt, v_sh_mpc, v_sh_af] = proof.pc_cont_evals;
    let (w_pc_eval, end_sm_term, end_sa_term) =
        if let Some((end_sm, end_sa)) = boundaries.next_after_end {
            let eq_last = eq_eval_bool(&r_pc, t - 1);
            if let Some((a, halt_mpc)) = boundaries.active_pad {
                let eq_cut = eq_eval_bool(&r_pc, a - 1);
                (
                    eq_eval(&tau_pc, &r_pc),
                    eq_cut.mul_u64((end_sm ^ halt_mpc) as u64) + eq_last.mul_u64(halt_mpc as u64),
                    eq_cut.mul_u64(end_sa as u64),
                )
            } else {
                (
                    eq_eval(&tau_pc, &r_pc),
                    eq_last.mul_u64(end_sm as u64),
                    eq_last.mul_u64(end_sa as u64),
                )
            }
        } else {
            (
                eq_eval(&tau_pc, &r_pc)
                    + eq_eval_bool(&tau_pc, t - 1) * eq_eval_bool(&r_pc, t - 1),
                GuestGf128::ZERO,
                GuestGf128::ZERO,
            )
        };
    let d0_eval = v_next_mpc + v_sh_mpc + end_sm_term;
    let d1_eval = v_jalr_tgt + GuestGf128::from_u128(1u128 << 31) + v_sh_af + end_sa_term;
    let expected_pc = w_pc_eval * (d0_eval + v_is_jalr * (d0_eval + d1_eval));
    if pc_final != expected_pc {
        return Err("pc continuity final check failed");
    }
    transcript.absorb_gf128_slice(b"pc-cont-evals", &proof.pc_cont_evals);

    let beta_sh = transcript.challenge_gf128();
    let shift_claim = v_sh_mpc + beta_sh * v_sh_af;
    let (r_sh, shift_final) =
        verify_sumcheck(&proof.pc_shift_proof, shift_claim, n, 2, transcript)
            .ok_or("pc shift sumcheck failed")?;
    let [v_micro_pc_sh, v_arch_first_sh] = proof.pc_shift_evals;
    let expected_shift = inc_eval(&r_pc, &r_sh) * (v_micro_pc_sh + beta_sh * v_arch_first_sh);
    if shift_final != expected_shift {
        return Err("pc shift final check failed");
    }
    transcript.absorb_gf128_slice(b"pc-shift-evals", &proof.pc_shift_evals);

    let r_boundary_bit = transcript.challenge_vec(5);
    let (_, c32) = pack32_point_and_scale();
    let c32_inv = c32.inv().unwrap();
    let final_mpc_cycle = boundaries.active_pad.map_or(t - 1, |(a, _)| a - 1);
    let pad_mpc_claim = boundaries
        .active_pad
        .map(|(a, hm)| (a, mle_u32_bits(hm, &r_boundary_bit)));

    Ok(VirtualSpartanClaims {
        r_bit,
        r_cyc,
        direct_seg_evals: [
            proof.seg_evals[0],
            proof.seg_evals[1],
            proof.seg_evals[2],
            proof.seg_evals[3],
            proof.seg_evals[4],
            proof.seg_evals[5],
            proof.seg_evals[6],
            proof.seg_evals[7],
        ],
        reg_rs1: proof.seg_evals[8],
        reg_rs2: proof.seg_evals[9],
        reg_rd: proof.seg_evals[10],
        ram_old: proof.seg_evals[11],
        shift_out: proof.seg_evals[12],
        bc_imm: proof.seg_evals[13],
        bc_meta_lo: proof.seg_evals[14],
        bc_meta_hi: proof.bc_meta_hi_eval,
        bc_flags: proof.bc_flags_eval,
        ram_addr: proof.ram_addr_eval,
        bus_aux: proof.bus_aux_eval,
        r_pc,
        ctrl_next_mpc_claim: v_next_mpc * c32_inv,
        ctrl_jalr_tgt_claim: v_jalr_tgt * c32_inv,
        pc_is_jalr_claim: v_is_jalr,
        r_sh,
        sh_micro_pc_claim: v_micro_pc_sh * c32_inv,
        sh_arch_first_claim: v_arch_first_sh * c32_inv,
        init_mpc_claim: mle_u32_bits(boundaries.init_mpc, &r_boundary_bit),
        final_mpc_cycle,
        final_mpc_claim: mle_u32_bits(boundaries.final_mpc, &r_boundary_bit),
        pad_mpc_claim,
        r_boundary_bit,
    })
}

// ============================================================================
// Steps 3, 4, 6: BinaryTwist, BinaryShout, Address Virtualization, OneHot
// ============================================================================

#[cfg(feature = "nonzk")]
#[inline(never)]
fn verify_onehot_batch(
    num_components: usize,
    c_bits: usize,
    log_cycles: usize,
    proof: &GuestOneHotProof,
    transcript: &mut GuestTranscript,
) -> Result<Vec<OneHotClaim>, &'static str> {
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

    let (r_coll, coll_final) =
        verify_sumcheck(&proof.collision_proof, GuestGf128::ZERO, log_cycles, 4, transcript)
            .ok_or("onehot collision sumcheck failed")?;

    let mut rhs = GuestGf128::ZERO;
    for comp in 0..m {
        let vr = proof.evals_at_r[comp];
        let vrp = proof.evals_at_r_prime[comp];
        rhs += lam[comp] * (vr.square() * vr + c_r * vrp);
    }
    if coll_final != eq_eval(&tau, &r_coll) * rhs {
        return Err("onehot collision final check failed");
    }
    transcript.absorb_gf128_slice(b"oh-evals-r", &proof.evals_at_r);
    transcript.absorb_gf128_slice(b"oh-evals-rp", &proof.evals_at_r_prime);

    let rho = transcript.challenge_vec(log_cycles);
    let mu = transcript.challenge_vec(m);
    let mut init_sum = GuestGf128::ZERO;
    for &mv in &mu {
        init_sum += mv;
    }
    let (r_u, rs_final) =
        verify_sumcheck(&proof.row_sum_proof, init_sum, c_bits, 1, transcript)
            .ok_or("onehot row-sum-1 sumcheck failed")?;
    let mut rs_rhs = GuestGf128::ZERO;
    for comp in 0..m {
        rs_rhs += mu[comp] * proof.evals_at_rho[comp];
    }
    if rs_final != rs_rhs {
        return Err("onehot row-sum-1 final check failed");
    }
    transcript.absorb_gf128_slice(b"oh-evals-rho", &proof.evals_at_rho);

    let mut claims = Vec::with_capacity(3 * m);
    for comp in 0..m {
        claims.push(OneHotClaim {
            comp_idx: comp,
            r_u: r.clone(),
            r_j: r_coll.clone(),
            value: proof.evals_at_r[comp],
        });
        claims.push(OneHotClaim {
            comp_idx: comp,
            r_u: r_prime.clone(),
            r_j: r_coll.clone(),
            value: proof.evals_at_r_prime[comp],
        });
        claims.push(OneHotClaim {
            comp_idx: comp,
            r_u: r_u.clone(),
            r_j: rho.clone(),
            value: proof.evals_at_rho[comp],
        });
    }
    Ok(claims)
}

#[cfg(feature = "nonzk")]
#[inline(never)]
fn verify_multi_port_virt(
    p_cnt: usize,
    d: usize,
    c_bits: usize,
    r_k: &[GuestGf128],
    r_j: &[GuestGf128],
    r_jp: &[GuestGf128],
    port_lams: &[GuestGf128],
    mu_wa: GuestGf128,
    initial_claim: GuestGf128,
    proof: &GuestAddrVirtProof,
    transcript: &mut GuestTranscript,
) -> Result<Vec<OneHotClaim>, &'static str> {
    let total_comps = p_cnt * d;
    let wa_port = p_cnt - 1;
    if proof.comp_evals.len() != total_comps {
        return Err("mpv comp_evals len mismatch");
    }
    let n = r_j.len();
    let (r_out, final_claim) =
        verify_sumcheck(&proof.sumcheck, initial_claim, n, d + 1, transcript)
            .ok_or("mpv sumcheck failed")?;

    let w_rj = eq_eval(r_j, &r_out);
    let w_wa = port_lams[wa_port] * w_rj + mu_wa * eq_eval(r_jp, &r_out);
    let mut rhs = GuestGf128::ZERO;
    for p in 0..p_cnt {
        let mut prod = if p == wa_port {
            w_wa
        } else {
            port_lams[p] * w_rj
        };
        for c in 0..d {
            prod *= proof.comp_evals[p * d + c];
        }
        rhs += prod;
    }
    if final_claim != rhs {
        return Err("mpv final check failed");
    }
    transcript.absorb_gf128_slice(b"mpv-comp-evals", &proof.comp_evals);

    Ok((0..total_comps)
        .map(|idx| {
            let c = idx % d;
            OneHotClaim {
                comp_idx: idx,
                r_u: r_k[c * c_bits..(c + 1) * c_bits].to_vec(),
                r_j: r_out.clone(),
                value: proof.comp_evals[idx],
            }
        })
        .collect())
}

#[cfg(feature = "nonzk")]
#[inline(never)]
pub(crate) fn verify_addr_virtualization(
    d: usize,
    c_bits: usize,
    r_k: &[GuestGf128],
    r_js: &[&[GuestGf128]],
    mus: &[GuestGf128],
    initial_claim: GuestGf128,
    proof: &GuestAddrVirtProof,
    transcript: &mut GuestTranscript,
) -> Result<Vec<OneHotClaim>, &'static str> {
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
        return Ok(vec![OneHotClaim {
            comp_idx: 0,
            r_u: r_k.to_vec(),
            r_j: r_js[0].to_vec(),
            value: initial_claim * mus[0].inv().ok_or("zero mu")?,
        }]);
    }

    if proof.comp_evals.len() != d {
        return Err("addr virt comp_evals len mismatch");
    }
    let (r_jp, final_claim) =
        verify_sumcheck(&proof.sumcheck, initial_claim, n, d + 1, transcript)
            .ok_or("addr virt sumcheck failed")?;

    let mut w_eval = GuestGf128::ZERO;
    for (rj, &mu) in r_js.iter().zip(mus.iter()) {
        w_eval += mu * eq_eval(rj, &r_jp);
    }
    let mut prod = w_eval;
    for &ev in &proof.comp_evals {
        prod *= ev;
    }
    if final_claim != prod {
        return Err("addr virt final check failed");
    }
    transcript.absorb_gf128_slice(b"av-comp-evals", &proof.comp_evals);

    Ok((0..d)
        .map(|c| OneHotClaim {
            comp_idx: c,
            r_u: r_k[c * c_bits..(c + 1) * c_bits].to_vec(),
            r_j: r_jp.clone(),
            value: proof.comp_evals[c],
        })
        .collect())
}

#[cfg(feature = "nonzk")]
#[inline(never)]
fn verify_addr_bits_consistency(
    num_ports: usize,
    d: usize,
    c_bits: usize,
    active_addr_bits: usize,
    r_bit: &[GuestGf128],
    r_cyc: &[GuestGf128],
    port_etas: &[GuestGf128],
    initial_claim: GuestGf128,
    proof: &GuestAddrBitsProof,
    transcript: &mut GuestTranscript,
) -> Result<Vec<OneHotClaim>, &'static str> {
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
    let (r_u, final_claim) =
        verify_sumcheck(&proof.sumcheck, initial_claim, c_bits, 2, transcript)
            .ok_or("addr bits sumcheck failed")?;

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

    let mut rhs = GuestGf128::ZERO;
    for p in 0..num_ports {
        let eta = port_etas[p];
        for m in 0..d {
            let wm_ru = mle_eval(&weights[m], &r_u);
            rhs += eta * wm_ru * proof.comp_evals[p * d + m];
        }
    }
    if final_claim != rhs {
        return Err("addr bits final check failed");
    }
    transcript.absorb_gf128_slice(b"ab-comp-evals", &proof.comp_evals);

    Ok((0..total_comps)
        .map(|c| OneHotClaim {
            comp_idx: c,
            r_u: r_u.clone(),
            r_j: r_cyc.to_vec(),
            value: proof.comp_evals[c],
        })
        .collect())
}

#[derive(Clone, Copy)]
pub(crate) struct TwistConfig {
    pub(crate) addr_bits: usize,
    pub(crate) d: usize,
    pub(crate) c_bits: usize,
    pub(crate) num_addr_ports: usize,
    pub(crate) has_write_val_claim: bool,
}

#[cfg(feature = "nonzk")]
struct WordClaim {
    r_bit: Vec<GuestGf128>,
    r_j: Vec<GuestGf128>,
    value: GuestGf128,
}

#[cfg(feature = "nonzk")]
struct BinaryTwistClaims {
    onehot_claims: Vec<OneHotClaim>,
    inc_claims: Vec<WordClaim>,
}

#[cfg(feature = "nonzk")]
#[inline(never)]
fn verify_binary_twist_with_m0_eval(
    cfg: TwistConfig,
    initial_mem: Option<&GuestSparseInitialRam>,
    mut m0_resolver: Option<&mut dyn FnMut(&[GuestGf128], &[GuestGf128]) -> Result<GuestGf128, &'static str>>,
    r_bit: &[GuestGf128],
    r_cyc: &[GuestGf128],
    port_claims: &[GuestGf128],
    proof: &GuestBinaryTwistProof,
    transcript: &mut GuestTranscript,
) -> Result<BinaryTwistClaims, &'static str> {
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
    if m0_resolver.is_none() {
        let mem = initial_mem.ok_or("missing initial_mem")?;
        mem.validate(cfg.addr_bits)?;
    }
    let n = r_cyc.len();
    let p_cnt = cfg.num_addr_ports;
    let wa_port = p_cnt - 1;
    if port_claims.len() != p_cnt || proof.rw_port_evals.len() != p_cnt {
        return Err("twist port count mismatch");
    }

    let mut inc_claims = Vec::with_capacity(2);
    let mut adj_port_claims = port_claims.to_vec();

    if cfg.has_write_val_claim {
        let v_inc = proof.inc_at_rcyc.ok_or("missing inc_at_rcyc")?;
        transcript.absorb_gf128(b"twist-inc-rcyc", v_inc);
        adj_port_claims[wa_port] += v_inc;
        inc_claims.push(WordClaim {
            r_bit: r_bit.to_vec(),
            r_j: r_cyc.to_vec(),
            value: v_inc,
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

    let mut rw_claim = GuestGf128::ZERO;
    for m in 0..p_cnt {
        rw_claim += port_betas[m] * adj_port_claims[m];
    }

    let (r_j, cyc_final) = verify_sumcheck(&proof.rw_cyc_proof, rw_claim, n, 3, transcript)
        .ok_or("twist rw cycle sumcheck failed")?;
    let eq_inv = eq_eval(r_cyc, &r_j).inv().ok_or("zero eq(r_cyc, r_j)")?;
    let addr_claim = cyc_final * eq_inv;

    let (r_k, addr_final) =
        verify_sumcheck(&proof.rw_addr_proof, addr_claim, cfg.addr_bits, 2, transcript)
            .ok_or("twist rw addr sumcheck failed")?;

    let mut r_comb = GuestGf128::ZERO;
    for m in 0..p_cnt {
        r_comb += port_betas[m] * proof.rw_port_evals[m];
    }
    if addr_final != r_comb * proof.rw_val_eval {
        return Err("twist rw final check failed");
    }
    transcript.absorb_gf128_slice(b"twist-rw-ports", &proof.rw_port_evals);
    transcript.absorb_gf128(b"twist-rw-val", proof.rw_val_eval);

    let m0_eval = if let Some(resolver) = m0_resolver.as_deref_mut() {
        resolver(r_bit, &r_k)?
    } else {
        eval_sparse_initial_ram_mle(initial_mem.unwrap(), r_bit, &r_k)
    };
    let val_sc_claim = proof.rw_val_eval + m0_eval;
    let (r_jp, val_final) = verify_sumcheck(&proof.val_eval_proof, val_sc_claim, n, 3, transcript)
        .ok_or("twist val-eval sumcheck failed")?;
    let expected_val = lt_eval(&r_jp, &r_j) * proof.val_wa_eval * proof.val_inc_eval;
    if val_final != expected_val {
        return Err("twist val-eval final check failed");
    }
    transcript.absorb_gf128(b"twist-val-wa", proof.val_wa_eval);
    transcript.absorb_gf128(b"twist-val-inc", proof.val_inc_eval);

    inc_claims.push(WordClaim {
        r_bit: r_bit.to_vec(),
        r_j: r_jp.clone(),
        value: proof.val_inc_eval,
    });

    let mut onehot_claims = if p_cnt == 1 {
        let mu_wa = transcript.challenge_gf128();
        let wa_comb = proof.rw_port_evals[0] + mu_wa * proof.val_wa_eval;
        verify_addr_virtualization(
            cfg.d,
            cfg.c_bits,
            &r_k,
            &[&r_j, &r_jp],
            &[GuestGf128::ONE, mu_wa],
            wa_comb,
            &proof.port_virt_proof,
            transcript,
        )?
    } else {
        let port_lams = transcript.challenge_vec(p_cnt);
        let mu_wa = transcript.challenge_gf128();
        let mut mpv_claim = mu_wa * proof.val_wa_eval;
        for p in 0..p_cnt {
            mpv_claim += port_lams[p] * proof.rw_port_evals[p];
        }
        verify_multi_port_virt(
            p_cnt,
            cfg.d,
            cfg.c_bits,
            &r_k,
            &r_j,
            &r_jp,
            &port_lams,
            mu_wa,
            mpv_claim,
            &proof.port_virt_proof,
            transcript,
        )?
    };

    let oh_claims = verify_onehot_batch(
        p_cnt * cfg.d,
        cfg.c_bits,
        n,
        &proof.onehot_proof,
        transcript,
    )?;
    onehot_claims.extend(oh_claims);

    Ok(BinaryTwistClaims {
        onehot_claims,
        inc_claims,
    })
}

// ============================================================================
// Step 5: Shift & Store BinaryRouters + MulDiv + Split Coproc Bus
// ============================================================================

#[cfg(feature = "nonzk")]
struct ShiftRouterClaims {
    r_u: Vec<GuestGf128>,
    r_hlo: Vec<GuestGf128>,
    r_hhi: Vec<GuestGf128>,
    r_shift_cyc: Vec<GuestGf128>,
    alu_a_claim: GuestGf128,
    q_lo_claim: GuestGf128,
    q_hi_claim: GuestGf128,
}

#[cfg(feature = "nonzk")]
#[inline(never)]
fn verify_shift_router(
    r_bit: &[GuestGf128],
    r_cyc: &[GuestGf128],
    shift_out_claim: GuestGf128,
    proof: &GuestShiftRouterProof,
    transcript: &mut GuestTranscript,
) -> Result<ShiftRouterClaims, &'static str> {
    if r_bit.len() != 6 {
        return Err("shift r_bit length must be 6");
    }
    let n = r_cyc.len();
    let (stage1_r, s1_final) = verify_sumcheck(&proof.stage1_proof, shift_out_claim, 15, 2, transcript)
        .ok_or("shift stage1 sumcheck failed")?;
    let r_u = stage1_r[0..6].to_vec();
    let r_hlo = stage1_r[6..10].to_vec();
    let r_hhi = stage1_r[10..15].to_vec();

    let m_eval = eval_shift_table_at(r_bit, &r_u, &r_hlo, &r_hhi);
    if s1_final != m_eval * proof.stage1_a_eval {
        return Err("shift stage1 final mismatch");
    }
    transcript.absorb_gf128(b"shift-s1-a", proof.stage1_a_eval);

    let (r_shift_cyc, s2_final) =
        verify_sumcheck(&proof.stage2_proof, proof.stage1_a_eval, n, 4, transcript)
            .ok_or("shift stage2 sumcheck failed")?;
    let [v_a, v_lo, v_hi] = proof.stage2_evals;
    if s2_final != eq_eval(r_cyc, &r_shift_cyc) * v_a * v_lo * v_hi {
        return Err("shift stage2 final mismatch");
    }
    transcript.absorb_gf128_slice(b"shift-s2-evals", &proof.stage2_evals);

    Ok(ShiftRouterClaims {
        r_u,
        r_hlo,
        r_hhi,
        r_shift_cyc,
        alu_a_claim: v_a,
        q_lo_claim: v_lo,
        q_hi_claim: v_hi,
    })
}

#[cfg(feature = "nonzk")]
struct StoreRouterClaims {
    r_st_bit: Vec<GuestGf128>,
    r_st_cyc: Vec<GuestGf128>,
    inc_ram_claim: GuestGf128,
    r_u: Vec<GuestGf128>,
    r_h: Vec<GuestGf128>,
    r_st_cyc_out: Vec<GuestGf128>,
    mem_old_claim: GuestGf128,
    rs2_claim: GuestGf128,
    low_addr_bit_claims: [GuestGf128; 3],
    q_st_claim: GuestGf128,
}

#[cfg(feature = "nonzk")]
#[inline(never)]
fn verify_store_router(
    log_cycles: usize,
    proof: &GuestStoreRouterProof,
    transcript: &mut GuestTranscript,
) -> Result<StoreRouterClaims, &'static str> {
    let r_st_bit = transcript.challenge_vec(6);
    let r_st_cyc = transcript.challenge_vec(log_cycles);
    transcript.absorb_gf128(b"store-inc-eval", proof.inc_ram_eval);

    let (stage1_r, s1_final) =
        verify_sumcheck(&proof.stage1_proof, proof.inc_ram_eval, 12, 2, transcript)
            .ok_or("store stage1 sumcheck failed")?;
    let r_u = stage1_r[0..6].to_vec();
    let r_sel = stage1_r[6];
    let r_h = stage1_r[7..9].to_vec();
    let r_off = stage1_r[9..12].to_vec();

    let t_eval = eval_store_table_at(&r_st_bit, &r_u, r_sel, &r_h, &r_off);
    if s1_final != t_eval * proof.stage1_a_eval {
        return Err("store stage1 final mismatch");
    }
    transcript.absorb_gf128(b"store-s1-a", proof.stage1_a_eval);

    let (r_st_cyc_out, s2_final) =
        verify_sumcheck(&proof.stage2_proof, proof.stage1_a_eval, log_cycles, 6, transcript)
            .ok_or("store stage2 sumcheck failed")?;
    let [v_mem_old, v_rs2, v_q_st, v_b0, v_b1, v_b2] = proof.stage2_evals;
    let v_s = (GuestGf128::ONE + r_sel) * v_mem_old + r_sel * v_rs2;
    let v_off = (GuestGf128::ONE + r_off[0] + v_b0)
        * (GuestGf128::ONE + r_off[1] + v_b1)
        * (GuestGf128::ONE + r_off[2] + v_b2);
    let expected = eq_eval(&r_st_cyc, &r_st_cyc_out) * v_s * v_q_st * v_off;
    if s2_final != expected {
        return Err("store stage2 final mismatch");
    }
    transcript.absorb_gf128_slice(b"store-s2-evals", &proof.stage2_evals);

    Ok(StoreRouterClaims {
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
    })
}

#[cfg(feature = "nonzk")]
#[inline(never)]
fn verify_muldiv(
    comp_id: usize,
    r_bus_bit: &[GuestGf128],
    beta_bus: &[GuestGf128; 5],
    gamma_bus: GuestGf128,
    proof: &GuestMulDivProof,
    transcript: &mut GuestTranscript,
) -> Result<(GuestGf128, Vec<GuestBitClaim>), &'static str> {
    let log_rows = proof.log_rows;
    if log_rows < 4 || log_rows > 27 || r_bus_bit.len() != 6 {
        return Err("invalid MulDiv log_rows or r_bus_bit");
    }
    let tau_cyc = transcript.challenge_vec(log_rows);
    let tau_row_1 = transcript.challenge_vec(MULDIV_S1_LOG_ROWS);
    let tau_row_2 = transcript.challenge_vec(MULDIV_S2_LOG_ROWS);

    let (r_row_1, s1_final) = verify_sumcheck(
        &proof.s1_row_proof,
        GuestGf128::ZERO,
        MULDIV_S1_LOG_ROWS,
        3,
        transcript,
    )
    .ok_or("s1 row sumcheck failed")?;
    let eq1_inv = eq_eval(&tau_row_1, &r_row_1).inv().ok_or("zero eq1")?;
    let claim_1_cyc = s1_final * eq1_inv;

    let (r_row_2, s2_final) = verify_sumcheck(
        &proof.s2_row_proof,
        GuestGf128::ZERO,
        MULDIV_S2_LOG_ROWS,
        3,
        transcript,
    )
    .ok_or("s2 row sumcheck failed")?;
    let eq2_inv = eq_eval(&tau_row_2, &r_row_2).inv().ok_or("zero eq2")?;
    let claim_2_cyc = s2_final * eq2_inv;

    let gamma_sc = transcript.challenge_gf128();
    let comb_claim = claim_1_cyc + gamma_sc * claim_2_cyc;
    let (r_cyc, cyc_final) = verify_sumcheck(&proof.cyc_proof, comb_claim, log_rows, 3, transcript)
        .ok_or("cyc sumcheck failed")?;
    let [va1, vb1, va2, vb2, vc_comb] = proof.cyc_evals;
    let expected_cyc =
        eq_eval(&tau_cyc, &r_cyc) * (va1 * vb1 + gamma_sc * (va2 * vb2) + vc_comb);
    if cyc_final != expected_cyc {
        return Err("cyc final mismatch");
    }
    transcript.absorb_gf128_slice(b"md-cyc-evals", &proof.cyc_evals);

    let alpha_v = transcript.challenge_vec(5);
    let alpha: [GuestGf128; 5] = [alpha_v[0], alpha_v[1], alpha_v[2], alpha_v[3], alpha_v[4]];
    let comb = eval_muldiv_matrices_comb(&r_row_1, &r_row_2, &alpha, gamma_sc);
    let mut inner_claim = comb.c_const;
    for i in 0..5 {
        inner_claim += alpha[i] * proof.cyc_evals[i];
    }
    let (r_col, inner_final) =
        verify_sumcheck(&proof.inner_col_proof, inner_claim, MULDIV_ROW_LOG_BITS, 2, transcript)
            .ok_or("inner col sumcheck failed")?;
    if inner_final != comb.eval_at(&r_col) * proof.row_w_eval {
        return Err("inner col final mismatch");
    }
    transcript.absorb_gf128(b"md-row-w", proof.row_w_eval);

    let (r_gp_leaf, v_gp_leaf) = verify_grand_product(log_rows, &proof.gp_proof, transcript)?;
    let r_leaf_prime = verify_bus_leaf(&r_gp_leaf, v_gp_leaf, &proof.leaf_proof, transcript)?;

    let w_col_bus = build_muldiv_bus_col_weights(r_bus_bit, beta_bus);
    let bus_claim = proof.leaf_proof.h_eval + gamma_bus + beta_bus[0].mul_u64(TAG_MULDIV);
    let (r_col_bus, bus_final) = verify_sumcheck(&proof.bus_col_proof, bus_claim, 8, 2, transcript)
        .ok_or("bus col sumcheck failed")?;
    if bus_final != mle_eval(&w_col_bus, &r_col_bus) * proof.bus_col_eval {
        return Err("bus col final mismatch");
    }
    transcript.absorb_gf128(b"md-bus-col", proof.bus_col_eval);

    let mut claims = Vec::with_capacity(3);
    let mut pt1 = Vec::with_capacity(MULDIV_ROW_LOG_BITS + log_rows);
    pt1.extend_from_slice(&r_col);
    pt1.extend_from_slice(&r_cyc);
    claims.push(GuestBitClaim {
        comp_id,
        point: pt1,
        value: proof.row_w_eval,
    });
    let mut pt2 = Vec::with_capacity(MULDIV_ROW_LOG_BITS + log_rows);
    for b in 0..MULDIV_ROW_LOG_BITS {
        pt2.push(GuestGf128::from_bool(((MULDIV_BIT_EN >> b) & 1) != 0));
    }
    pt2.extend_from_slice(&r_leaf_prime);
    claims.push(GuestBitClaim {
        comp_id,
        point: pt2,
        value: proof.leaf_proof.en_eval,
    });
    let mut pt3 = Vec::with_capacity(MULDIV_ROW_LOG_BITS + log_rows);
    pt3.extend_from_slice(&r_col_bus);
    pt3.resize(MULDIV_ROW_LOG_BITS, GuestGf128::ZERO);
    pt3.extend_from_slice(&r_leaf_prime);
    claims.push(GuestBitClaim {
        comp_id,
        point: pt3,
        value: proof.bus_col_eval,
    });

    Ok((proof.gp_proof.root_prod, claims))
}

#[cfg(feature = "nonzk")]
#[inline(never)]
fn verify_coproc_half_bus(
    kind: GuestCoprocKind,
    comp_id: usize,
    log_rows: usize,
    is_out: bool,
    r_bus_bit: &[GuestGf128],
    beta_bus: &[GuestGf128; 4],
    gamma_bus: GuestGf128,
    half: &GuestCoprocBusHalfProof,
    transcript: &mut GuestTranscript,
) -> Result<(GuestGf128, [GuestBitClaim; 2]), &'static str> {
    let log_beats = if is_out {
        kind.out_log_beats()
    } else {
        kind.in_log_beats()
    };
    let (r_gp_leaf, v_gp_leaf) =
        verify_grand_product(log_beats + log_rows, &half.gp_proof, transcript)?;
    let r_leaf_prime = verify_bus_leaf(&r_gp_leaf, v_gp_leaf, &half.leaf_proof, transcript)?;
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
    let en_row_eval = half.leaf_proof.en_eval * bv_inv;

    let expected_bus_sc_claim = half.leaf_proof.h_eval + const_term;
    let (r_col_bus, bus_final) = verify_sumcheck(
        &half.bus_col_proof,
        expected_bus_sc_claim,
        kind.bus_col_log_bits(),
        2,
        transcript,
    )
    .ok_or("coproc bus col sumcheck failed")?;
    if bus_final != mle_eval(&w_col_bus, &r_col_bus) * half.bus_col_eval {
        return Err("coproc bus col final mismatch");
    }
    transcript.absorb_gf128(b"cp-bus-col", half.bus_col_eval);

    let row_log_bits = kind.row_log_bits();
    let mut pt_en = vec![GuestGf128::ZERO; row_log_bits];
    pt_en.extend_from_slice(r_row);
    let mut pt_col = Vec::with_capacity(row_log_bits + log_rows);
    pt_col.extend_from_slice(&r_col_bus);
    pt_col.resize(row_log_bits, GuestGf128::ZERO);
    pt_col.extend_from_slice(r_row);

    Ok((
        half.gp_proof.root_prod,
        [
            GuestBitClaim {
                comp_id,
                point: pt_en,
                value: en_row_eval,
            },
            GuestBitClaim {
                comp_id,
                point: pt_col,
                value: half.bus_col_eval,
            },
        ],
    ))
}

#[cfg(feature = "nonzk")]
#[inline(never)]
fn verify_coproc_bus(
    kind: GuestCoprocKind,
    comp_id: usize,
    r_in_bit: &[GuestGf128],
    beta_in: &[GuestGf128; 4],
    gamma_in: GuestGf128,
    r_out_bit: &[GuestGf128],
    beta_out: &[GuestGf128; 4],
    gamma_out: GuestGf128,
    proof: &GuestCoprocProof,
    transcript: &mut GuestTranscript,
) -> Result<(GuestGf128, GuestGf128, Vec<GuestBitClaim>), &'static str> {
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
    let (r_row_1, claim_1_cyc) = if let Some(ref s1p) = proof.s1_row_proof {
        let tau_row_1 = transcript.challenge_vec(kind.s1_log_rows());
        let (r1, f1) = verify_sumcheck(s1p, GuestGf128::ZERO, kind.s1_log_rows(), 3, transcript)
            .ok_or("coproc s1 row sumcheck failed")?;
        let inv1 = eq_eval(&tau_row_1, &r1).inv().ok_or("zero eq1")?;
        (r1, f1 * inv1)
    } else {
        (Vec::new(), GuestGf128::ZERO)
    };

    let (r_row_2, claim_2_cyc) = if let Some(ref s2p) = proof.s2_row_proof {
        let tau_row_2 = transcript.challenge_vec(kind.s2_log_rows());
        let (r2, f2) = verify_sumcheck(s2p, GuestGf128::ZERO, kind.s2_log_rows(), 3, transcript)
            .ok_or("coproc s2 row sumcheck failed")?;
        let inv2 = eq_eval(&tau_row_2, &r2).inv().ok_or("zero eq2")?;
        (r2, f2 * inv2)
    } else {
        (Vec::new(), GuestGf128::ZERO)
    };

    let gamma_sc = transcript.challenge_gf128();
    let comb_claim = claim_1_cyc + gamma_sc * claim_2_cyc;
    let (r_cyc, cyc_final) = verify_sumcheck(&proof.cyc_proof, comb_claim, n, 3, transcript)
        .ok_or("coproc cyc sumcheck failed")?;
    let [va1, vb1, va2, vb2, vc_comb] = proof.cyc_evals;
    let expected_cyc =
        eq_eval(&tau_cyc, &r_cyc) * (va1 * vb1 + gamma_sc * (va2 * vb2) + vc_comb);
    if cyc_final != expected_cyc {
        return Err("coproc cyc final mismatch");
    }
    transcript.absorb_gf128_slice(b"cp-cyc-evals", &proof.cyc_evals);

    let alpha_v = transcript.challenge_vec(5);
    let alpha: [GuestGf128; 5] = [alpha_v[0], alpha_v[1], alpha_v[2], alpha_v[3], alpha_v[4]];
    let eval_mode = kind.eval_combined_matrices_comb(&r_row_1, &r_row_2, &alpha, gamma_sc);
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
    let mut inner_claim = c_const;
    for i in 0..5 {
        inner_claim += alpha[i] * proof.cyc_evals[i];
    }
    let row_log_bits = kind.row_log_bits();
    let (r_col, inner_final) =
        verify_sumcheck(&proof.inner_col_proof, inner_claim, row_log_bits, 2, transcript)
            .ok_or("coproc inner col sumcheck failed")?;
    let m_eval = match eval_mode {
        CoprocMatrixEval::Sha256 { .. } => eval_sha256_at(&r_row_1, &r_row_2, &r_col, &alpha),
        #[cfg(not(feature = "verifier_core_only"))]
        CoprocMatrixEval::Keccak { .. } => eval_keccak_at(&r_row_1, &r_col, &alpha),
        #[cfg(not(feature = "verifier_core_only"))]
        CoprocMatrixEval::Blake3 { .. } => eval_blake3_at(&r_row_1, &r_row_2, &r_col, &alpha),
        #[cfg(not(feature = "verifier_core_only"))]
        CoprocMatrixEval::Uint256 { gamma, .. } => {
            eval_uint256_at(&r_row_1, &r_row_2, &r_col, &alpha, gamma)
        }
        CoprocMatrixEval::Comb(comb) => comb.eval_at(&r_col),
    };
    if inner_final != m_eval * proof.row_w_eval {
        return Err("coproc inner col final mismatch");
    }
    transcript.absorb_gf128(b"cp-row-w", proof.row_w_eval);

    let mut r1cs_pt = Vec::with_capacity(row_log_bits + n);
    r1cs_pt.extend_from_slice(&r_col);
    r1cs_pt.extend_from_slice(&r_cyc);

    let (in_root, in_cls) = verify_coproc_half_bus(
        kind,
        comp_id,
        n,
        false,
        r_in_bit,
        beta_in,
        gamma_in,
        &proof.in_bus,
        transcript,
    )?;
    let (out_root, out_cls) = verify_coproc_half_bus(
        kind,
        comp_id,
        n,
        true,
        r_out_bit,
        beta_out,
        gamma_out,
        &proof.out_bus,
        transcript,
    )?;

    Ok((
        in_root,
        out_root,
        vec![
            GuestBitClaim {
                comp_id,
                point: r1cs_pt,
                value: proof.row_w_eval,
            },
            in_cls[0].clone(),
            in_cls[1].clone(),
            out_cls[0].clone(),
            out_cls[1].clone(),
        ],
    ))
}

// ============================================================================
// Step 7: Bytecode BinaryShout (Inline ROM + Succinct CommittedRom)
// ============================================================================

pub(crate) fn pack_rom_row_bits(e: &GuestBytecodeEntry, raw_dma: u16) -> [u64; 6] {
    let w0 = (e.imm as u128) | ((e.meta_lo_word() as u128) << 64);
    let mut w1 = (e.meta_hi_word() as u128) | ((e.flags as u128) << 64);
    w1 |= ((e.rs1 & 0x3f) as u128) << 96;
    w1 |= ((e.rs2 & 0x3f) as u128) << 102;
    w1 |= ((e.rd & 0x3f) as u128) << 108;
    if let Some(h) = e.store_kind.active_idx() {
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
        if tag != TAG_HINT && tag < 32 {
            let base = if !is_out { 48usize } else { 61usize };
            w2 |= 1u128 << base;
            w2 |= (tag as u128) << (base + 1);
            w2 |= ((beat & 0x7f) as u128) << (base + 6);
        }
    }
    [
        w0 as u64,
        (w0 >> 64) as u64,
        w1 as u64,
        (w1 >> 64) as u64,
        w2 as u64,
        (w2 >> 64) as u64,
    ]
}

#[inline(never)]
fn acc_scaled_slice(dst: &mut [GuestGf128], src: &[GuestGf128], scale: GuestGf128) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += scale * s;
    }
}

#[inline(never)]
fn acc_pow2_slice(dst: &mut [GuestGf128], scale: GuestGf128) {
    for (j, d) in dst.iter_mut().enumerate() {
        *d += scale.mul_u64(1u64 << j);
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_rom_col_weights_into(
    w: &mut [GuestGf128],
    c: &[GuestGf128],
    g0: GuestGf128,
    g2: GuestGf128,
    g5: GuestGf128,
    g6: GuestGf128,
    g8_opt: Option<GuestGf128>,
    pc_g_opt: Option<(GuestGf128, GuestGf128)>,
    has_pad_mpc: bool,
    eq6: &[GuestGf128],
    eq5: &[GuestGf128],
    eq3: &[GuestGf128],
    eq_p32: &[GuestGf128],
    eq_bnd: &[GuestGf128],
    eq_hlo: &[GuestGf128],
    eq_hhi: &[GuestGf128],
    eq_hst: &[GuestGf128],
) {
    w.fill(GuestGf128::ZERO);
    let c0 = c[0];
    let g0_2 = g0.square();
    let g0_3 = g0_2 * g0;
    acc_scaled_slice(&mut w[0..64], eq6, c0);
    acc_scaled_slice(&mut w[64..128], eq6, c0 * g0);
    acc_scaled_slice(&mut w[128..192], eq6, c0 * g0_2);
    acc_scaled_slice(&mut w[192..224], eq5, c0 * g0_3);

    w[192 + F_IS_JALR] += c[1];

    acc_scaled_slice(&mut w[64..96], eq_p32, c[2]);
    acc_scaled_slice(&mut w[160..192], eq_p32, c[2] * g2);
    let mut c_bnd = c[3] + c[4];

    let c5 = c[5];
    acc_scaled_slice(&mut w[224..230], eq3, c5);
    acc_scaled_slice(&mut w[230..236], eq3, c5 * g5);
    acc_scaled_slice(&mut w[236..242], eq3, c5 * g5.square());

    acc_scaled_slice(&mut w[256..272], eq_hlo, c[6]);
    acc_scaled_slice(&mut w[272..304], eq_hhi, c[6] * g6);
    acc_scaled_slice(&mut w[242..246], eq_hst, c[7]);

    let mut next_g = 8usize;
    if let Some(g8) = g8_opt {
        let c8 = c[next_g];
        next_g += 1;
        w[246] += c8;
        acc_pow2_slice(&mut w[128..132], c8 * g8);
    }
    if let Some((g_in, g_out)) = pc_g_opt {
        for (base, cp, g) in [
            (304usize, c[next_g], g_in),
            (317usize, c[next_g + 1], g_out),
        ] {
            w[base] += cp;
            acc_pow2_slice(&mut w[base + 1..base + 6], cp * g);
            acc_pow2_slice(&mut w[base + 6..base + 13], cp * g.square());
        }
        next_g += 2;
    }
    if has_pad_mpc {
        c_bnd += c[next_g];
    }
    acc_scaled_slice(&mut w[64..96], eq_bnd, c_bnd);
}

#[cfg(feature = "nonzk")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_rom_col_weights(
    c: &[GuestGf128],
    g0: GuestGf128,
    g2: GuestGf128,
    g5: GuestGf128,
    g6: GuestGf128,
    g8_opt: Option<GuestGf128>,
    pc_g_opt: Option<(GuestGf128, GuestGf128)>,
    has_pad_mpc: bool,
    eq6: &[GuestGf128],
    eq5: &[GuestGf128],
    eq3: &[GuestGf128],
    eq_p32: &[GuestGf128],
    eq_bnd: &[GuestGf128],
    eq_hlo: &[GuestGf128],
    eq_hhi: &[GuestGf128],
    eq_hst: &[GuestGf128],
) -> Vec<GuestGf128> {
    let mut w = vec![GuestGf128::ZERO; 1usize << ROM_ROW_LOG_BITS];
    build_rom_col_weights_into(
        &mut w,
        c,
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
    );
    w
}

#[inline(never)]
pub(crate) fn acc_inline_rom_bits(
    inline_rom: &GuestPreprocessedRom,
    k_rom: usize,
    eq_k: &[GuestGf128],
) -> alloc::vec::Vec<GuestGf128> {
    let mut bit_acc = alloc::vec![GuestGf128::ZERO; 1usize << ROM_ROW_LOG_BITS];
    for k in 0..k_rom {
        let ek = eq_k[k];
        if ek.is_zero() {
            continue;
        }
        let e = inline_rom.rom_entry_padded(k);
        let words = pack_rom_row_bits(&e, inline_rom.dma_op(k as u32));
        for (chunk, &bits) in words.iter().enumerate() {
            let mut m = bits;
            let mut base = chunk << 6;
            while m != 0 {
                let nib = (m & 0xf) as usize;
                if nib != 0 {
                    if (nib & 1) != 0 {
                        bit_acc[base] += ek;
                    }
                    if (nib & 2) != 0 {
                        bit_acc[base + 1] += ek;
                    }
                    if (nib & 4) != 0 {
                        bit_acc[base + 2] += ek;
                    }
                    if (nib & 8) != 0 {
                        bit_acc[base + 3] += ek;
                    }
                }
                m >>= 4;
                base += 4;
            }
        }
    }
    bit_acc
}

#[inline]
pub(crate) fn cycle_bits_vec(idx: usize, log_cycles: usize) -> alloc::vec::Vec<GuestGf128> {
    (0..log_cycles)
        .map(|b| GuestGf128::from_bool(((idx >> b) & 1) != 0))
        .collect()
}

#[allow(dead_code)]
pub(crate) fn append_next_arch_first_rom_claim(
    claims: &mut alloc::vec::Vec<crate::mosaic::GuestBitClaim>,
    bc_addr_bits: usize,
    next_after_end: Option<(u32, u32)>,
    transcript: &mut GuestTranscript,
) {
    if let Some((next_mpc, next_arch_first_u32)) = next_after_end {
        let mut r_next = [GuestGf128::ZERO; 5];
        transcript.challenge_fill(&mut r_next);
        let mut pt = alloc::vec::Vec::with_capacity(ROM_ROW_LOG_BITS + bc_addr_bits);
        pt.extend_from_slice(&r_next);
        // `arch_first_u32` sits at bits 160..192 = 0b0101_00000 inside each 512-bit ROM row.
        pt.push(GuestGf128::ONE);
        pt.push(GuestGf128::ZERO);
        pt.push(GuestGf128::ONE);
        pt.push(GuestGf128::ZERO);
        for i in 0..bc_addr_bits {
            pt.push(GuestGf128::from_bool(((next_mpc >> i) & 1) != 0));
        }
        let val = crate::field::mle_u32_bits(next_arch_first_u32, &r_next);
        claims.push(crate::mosaic::GuestBitClaim {
            comp_id: 0,
            point: pt,
            value: val,
        });
    }
}

#[cfg(feature = "nonzk")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verify_binary_shout(
    rom: GuestRomOracle<'_>,
    bc_addr_bits: usize,
    c_bits: usize,
    log_cycles: usize,
    vs: &VirtualSpartanClaims,
    r_reg_idx_bit: &[GuestGf128],
    r_reg_idx_cyc: &[GuestGf128],
    reg_idx_evals: &[GuestGf128; 3],
    sh: &ShiftRouterClaims,
    st: &StoreRouterClaims,
    muldiv_shout: Option<(&[GuestGf128], GuestGf128, GuestGf128)>,
    precompile_shout: Option<(
        &[GuestGf128],
        GuestGf128,
        GuestGf128,
        GuestGf128,
        &[GuestGf128],
        GuestGf128,
        GuestGf128,
        GuestGf128,
    )>,
    next_after_end: Option<(u32, u32)>,
    proof: &GuestBinaryShoutProof,
    rom_opening: Option<&GuestRomOpeningProof>,
    transcript: &mut GuestTranscript,
) -> Result<Vec<OneHotClaim>, &'static str> {
    if c_bits == 0 || bc_addr_bits % c_bits != 0 {
        return Err("rom_addr_bits must be divisible by c_bits");
    }
    let d = bc_addr_bits / c_bits;
    let k_rom = 1usize << bc_addr_bits;

    let g0 = transcript.challenge_gf128();
    let g2 = transcript.challenge_gf128();
    let g5 = transcript.challenge_gf128();
    let g6 = transcript.challenge_gf128();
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
    let mut r_js: Vec<Vec<GuestGf128>> = vec![
        vs.r_cyc.clone(),
        vs.r_pc.clone(),
        vs.r_sh.clone(),
        vec![GuestGf128::ZERO; log_cycles],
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

    let g_cnt = group_claims.len();
    if proof.group_fetch_evals.len() != g_cnt {
        return Err("shout group count mismatch");
    }
    for r_j in &r_js {
        if r_j.len() != log_cycles {
            return Err("invalid shout group dimensions");
        }
    }

    let lams = transcript.challenge_vec(g_cnt);
    let mut init_claim = GuestGf128::ZERO;
    for g in 0..g_cnt {
        init_claim += lams[g] * group_claims[g];
    }

    let (r_k, read_final) =
        verify_sumcheck(&proof.read_proof, init_claim, bc_addr_bits, 2, transcript)
            .ok_or("shout read sumcheck failed")?;

    let mut c_g = Vec::with_capacity(g_cnt);
    for g in 0..g_cnt {
        c_g.push(lams[g] * proof.group_fetch_evals[g]);
    }
    let eq6 = eq_table(&vs.r_bit);
    let eq5 = eq_table(&vs.r_bit[0..5]);
    let eq3 = eq_table(r_reg_idx_bit);
    let (r_p32, _) = pack32_point_and_scale();
    let eq_p32 = eq_table(&r_p32);
    let eq_bnd = eq_table(&vs.r_boundary_bit);
    let eq_hlo = eq_table(&sh.r_hlo);
    let eq_hhi = eq_table(&sh.r_hhi);
    let eq_hst = eq_table(&st.r_h);

    let w = build_rom_col_weights(
        &c_g,
        g0,
        g2,
        g5,
        g6,
        g8_opt,
        pc_g_opt,
        has_pad_mpc,
        &eq6,
        &eq5,
        &eq3,
        &eq_p32,
        &eq_bnd,
        &eq_hlo,
        &eq_hhi,
        &eq_hst,
    );

    if let GuestRomOracle::Inline(inline_rom) = rom {
        if rom_opening.is_some() {
            return Err("unexpected rom_opening for inline ROM");
        }
        let eq_k = eq_table(&r_k);
        let bit_acc = acc_inline_rom_bits(inline_rom, k_rom, &eq_k);
        let rhs = crate::field::dot(&bit_acc, &w);
        if read_final != rhs {
            return Err("shout read final check failed");
        }
    }

    transcript.absorb_gf128_slice(b"shout-fetch-evals", &proof.group_fetch_evals);

    let mus = transcript.challenge_vec(g_cnt);
    let mut virt_claim = GuestGf128::ZERO;
    for g in 0..g_cnt {
        virt_claim += mus[g] * proof.group_fetch_evals[g];
    }
    let r_js_ref: Vec<&[GuestGf128]> = r_js.iter().map(|v| v.as_slice()).collect();
    let mut claims = verify_addr_virtualization(
        d,
        c_bits,
        &r_k,
        &r_js_ref,
        &mus,
        virt_claim,
        &proof.addr_virt_proof,
        transcript,
    )?;

    let oh_claims = verify_onehot_batch(d, c_bits, log_cycles, &proof.onehot_proof, transcript)?;
    claims.extend(oh_claims);

    if let GuestRomOracle::Committed(hdr) = rom {
        let rom_open = rom_opening.ok_or("missing rom_opening for committed ROM")?;
        let (r_b, col_final) = verify_sumcheck(
            &rom_open.col_sumcheck,
            read_final,
            ROM_ROW_LOG_BITS,
            2,
            transcript,
        )
        .ok_or("committed ROM col sumcheck failed")?;
        if col_final != mle_eval(&w, &r_b) * rom_open.rom_point_eval {
            return Err("committed ROM col final mismatch");
        }
        transcript.absorb_gf128(b"rom-point-eval", rom_open.rom_point_eval);
        let rom_layout = GuestMosaicLayout::from_log_bits(&[bc_addr_bits + ROM_ROW_LOG_BITS])?;
        let mut point = Vec::with_capacity(ROM_ROW_LOG_BITS + bc_addr_bits);
        point.extend_from_slice(&r_b);
        point.extend_from_slice(&r_k);
        let mut rom_claims = vec![GuestBitClaim {
            comp_id: 0,
            point,
            value: rom_open.rom_point_eval,
        }];
        append_next_arch_first_rom_claim(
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
        )?;
    }

    Ok(claims)
}

// ============================================================================
// Top-Level Magnetar Verifiers
// ============================================================================

#[cfg(feature = "nonzk")]
#[inline(never)]
fn verify_cpu_muldiv_step(
    n: usize,
    bus_aux_id: usize,
    muldiv_id: usize,
    md: &GuestMagnetarMulDivProof,
    mosaic_claims: &mut Vec<GuestBitClaim>,
    transcript: &mut GuestTranscript,
) -> Result<(Vec<GuestGf128>, GuestGf128, GuestGf128), &'static str> {
    let r_bus_bit = transcript.challenge_vec(6);
    let beta_v = transcript.challenge_vec(5);
    let beta_bus: [GuestGf128; 5] = [beta_v[0], beta_v[1], beta_v[2], beta_v[3], beta_v[4]];
    let gamma_bus = transcript.challenge_gf128();

    let (r_gp_leaf, v_gp_leaf) = verify_grand_product(n, &md.cpu_gp_proof, transcript)?;
    let r_cpu_leaf_prime = verify_bus_leaf(&r_gp_leaf, v_gp_leaf, &md.cpu_leaf_proof, transcript)?;

    let expected_h = gamma_bus
        + beta_bus[0].mul_u64(TAG_MULDIV)
        + beta_bus[1] * md.cpu_op_eval
        + beta_bus[2] * md.cpu_words[0]
        + beta_bus[3] * md.cpu_words[1]
        + beta_bus[4] * md.cpu_words[2];
    if md.cpu_leaf_proof.h_eval != expected_h {
        return Err("CPU bus leaf hash evaluation mismatch");
    }
    transcript.absorb_gf128_slice(b"cpu-bus-words", &md.cpu_words);
    transcript.absorb_gf128(b"cpu-bus-op", md.cpu_op_eval);
    push_word_claim(mosaic_claims, 0, &r_bus_bit, &r_cpu_leaf_prime, md.cpu_words[0]);
    push_word_claim(mosaic_claims, 1, &r_bus_bit, &r_cpu_leaf_prime, md.cpu_words[1]);
    push_word_claim(
        mosaic_claims,
        bus_aux_id,
        &r_bus_bit,
        &r_cpu_leaf_prime,
        md.cpu_words[2],
    );

    #[cfg(feature = "verifier_core_only")]
    {
        let _ = (muldiv_id, r_bus_bit, beta_bus, gamma_bus, md, mosaic_claims, transcript);
        return Err("muldiv disabled in core-only verifier");
    }
    #[cfg(not(feature = "verifier_core_only"))]
    let (md_root_prod, md_claims) = verify_muldiv(
        muldiv_id,
        &r_bus_bit,
        &beta_bus,
        gamma_bus,
        &md.muldiv_proof,
        transcript,
    )?;
    #[cfg(not(feature = "verifier_core_only"))]
    {
        if md.cpu_gp_proof.root_prod != md_root_prod {
            return Err("CPU/MulDiv GKR Grand-Product root mismatch");
        }
        mosaic_claims.extend(md_claims);
        Ok((r_cpu_leaf_prime, md.cpu_leaf_proof.en_eval, md.cpu_op_eval))
    }
}

#[cfg(feature = "nonzk")]
#[inline(never)]
fn verify_cpu_precompile_step(
    n: usize,
    ccs_specs: &[crate::ccs::GuestDualCcsSpec],
    ids: &CompIds,
    pre: &GuestMagnetarPrecompilesProof,
    mosaic_claims: &mut Vec<GuestBitClaim>,
    transcript: &mut GuestTranscript,
) -> Result<
    (
        Vec<GuestGf128>,
        GuestGf128,
        GuestGf128,
        GuestGf128,
        Vec<GuestGf128>,
        GuestGf128,
        GuestGf128,
        GuestGf128,
    ),
    &'static str,
> {
    let r_in_bit = transcript.challenge_vec(6);
    let bi = transcript.challenge_vec(4);
    let beta_in: [GuestGf128; 4] = [bi[0], bi[1], bi[2], bi[3]];
    let gamma_in = transcript.challenge_gf128();
    let r_out_bit = transcript.challenge_vec(6);
    let bo = transcript.challenge_vec(4);
    let beta_out: [GuestGf128; 4] = [bo[0], bo[1], bo[2], bo[3]];
    let gamma_out = transcript.challenge_gf128();

    let (r_in_gp, v_in_gp) = verify_grand_product(n, &pre.cpu_in_gp, transcript)?;
    let r_in_leaf = verify_bus_leaf(&r_in_gp, v_in_gp, &pre.cpu_in_leaf, transcript)?;
    let expected_h_in = gamma_in
        + beta_in[0] * pre.cpu_in_tag_eval
        + beta_in[1] * pre.cpu_in_beat_eval
        + beta_in[2] * pre.cpu_in_words[0]
        + beta_in[3] * pre.cpu_in_words[1];
    if pre.cpu_in_leaf.h_eval != expected_h_in {
        return Err("CPU precompile IN leaf hash mismatch");
    }
    transcript.absorb_gf128_slice(b"pc-in-words", &pre.cpu_in_words);
    transcript.absorb_gf128(b"pc-in-tag", pre.cpu_in_tag_eval);
    transcript.absorb_gf128(b"pc-in-beat", pre.cpu_in_beat_eval);
    push_word_claim(mosaic_claims, 5, &r_in_bit, &r_in_leaf, pre.cpu_in_words[0]);
    push_word_claim(mosaic_claims, 4, &r_in_bit, &r_in_leaf, pre.cpu_in_words[1]);

    let (r_out_gp, v_out_gp) = verify_grand_product(n, &pre.cpu_out_gp, transcript)?;
    let r_out_leaf = verify_bus_leaf(&r_out_gp, v_out_gp, &pre.cpu_out_leaf, transcript)?;
    let expected_h_out = gamma_out
        + beta_out[0] * pre.cpu_out_tag_eval
        + beta_out[1] * pre.cpu_out_beat_eval
        + beta_out[2] * pre.cpu_out_words[0]
        + beta_out[3] * pre.cpu_out_words[1];
    if pre.cpu_out_leaf.h_eval != expected_h_out {
        return Err("CPU precompile OUT leaf hash mismatch");
    }
    transcript.absorb_gf128_slice(b"pc-out-words", &pre.cpu_out_words);
    transcript.absorb_gf128(b"pc-out-tag", pre.cpu_out_tag_eval);
    transcript.absorb_gf128(b"pc-out-beat", pre.cpu_out_beat_eval);
    push_word_claim(mosaic_claims, 5, &r_out_bit, &r_out_leaf, pre.cpu_out_words[0]);
    push_word_claim(
        mosaic_claims,
        ids.bus_aux,
        &r_out_bit,
        &r_out_leaf,
        pre.cpu_out_words[1],
    );

    let mut expected_in_root = GuestGf128::ONE;
    let mut expected_out_root = GuestGf128::ONE;
    for (kind, cp_opt, cid_opt) in [
        (GuestCoprocKind::Sha256, &pre.sha256_proof, ids.sha256),
        (GuestCoprocKind::Keccak, &pre.keccak_proof, ids.keccak),
        (GuestCoprocKind::Gf128, &pre.gf128_proof, ids.gf128),
        (GuestCoprocKind::Gf128Dot, &pre.gf128_dot_proof, ids.gf128_dot),
        (GuestCoprocKind::Gf128Mul16, &pre.gf128_mul16_proof, ids.gf128_mul16),
        (GuestCoprocKind::Mul32x8, &pre.mul32_8_proof, ids.mul32_8),
        (GuestCoprocKind::NttBfly8, &pre.ntt_bfly8_proof, ids.ntt_bfly8),
        (GuestCoprocKind::Blake3, &pre.blake3_proof, ids.blake3),
        (GuestCoprocKind::Uint256, &pre.uint256_proof, ids.uint256),
        (GuestCoprocKind::M31Mul8, &pre.m31_mul8_proof, ids.m31_mul8),
        (GuestCoprocKind::Gfb254Mul, &pre.gfb254_mul_proof, ids.gfb254_mul),
    ] {
        if let (Some(ref cp), Some(cid)) = (cp_opt.as_ref(), cid_opt) {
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
            let (in_r, out_r, cls) = verify_coproc_bus(
                kind,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                transcript,
            )?;
            expected_in_root *= in_r;
            expected_out_root *= out_r;
            mosaic_claims.extend(cls);
        }
    }
    for (slot, cp) in &pre.custom_ccs_proofs {
        let tag = crate::ccs::TAG_CUSTOM_CCS_BASE + *slot as u64;
        let sp = ccs_specs
            .iter()
            .find(|s| s.tag == tag)
            .ok_or("missing custom CCS spec")?;
        let cid = ids.custom_ccs[*slot as usize].ok_or("missing custom CCS comp_id")?;
        let (in_r, out_r, cls) = crate::ccs::verify_ccs_coproc_bus_guest(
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
            transcript,
        )?;
        expected_in_root *= in_r;
        expected_out_root *= out_r;
        mosaic_claims.extend(cls);
    }

    if pre.cpu_in_gp.root_prod != expected_in_root {
        return Err("CPU/Precompile IN GKR Grand-Product root mismatch");
    }
    if pre.cpu_out_gp.root_prod != expected_out_root {
        return Err("CPU/Precompile OUT GKR Grand-Product root mismatch");
    }
    Ok((
        r_in_leaf,
        pre.cpu_in_leaf.en_eval,
        pre.cpu_in_tag_eval,
        pre.cpu_in_beat_eval,
        r_out_leaf,
        pre.cpu_out_leaf.en_eval,
        pre.cpu_out_tag_eval,
        pre.cpu_out_beat_eval,
    ))
}

#[cfg(feature = "nonzk")]
#[inline(never)]
pub fn verify_magnetar_guest_before_open(
    rom: &GuestPreprocessedRom,
    initial_ram_digest: &[u8; 32],
    initial_ram: Option<&GuestSparseInitialRam>,
    m0_resolver: Option<&mut dyn FnMut(&[GuestGf128], &[GuestGf128]) -> Result<GuestGf128, &'static str>>,
    initial_regs_sparse: &GuestSparseInitialRam,
    vs_boundaries: GuestVirtualSpartanBoundaries,
    segment_ctx_digest: Option<&[u8; 32]>,
    mem_cont_log_rows: Option<usize>,
    proof: &GuestMagnetarProof,
) -> Result<GuestPreparedVerification, &'static str> {
    rom.validate()?;
    let rom_d = rom_digest(rom);
    verify_magnetar_guest_before_open_with_rom_digest(
        GuestRomOracle::Inline(rom),
        &rom_d,
        initial_ram_digest,
        initial_ram,
        m0_resolver,
        initial_regs_sparse,
        vs_boundaries,
        segment_ctx_digest,
        mem_cont_log_rows,
        proof,
    )
}

#[cfg(feature = "nonzk")]
#[inline(never)]
pub(crate) fn verify_magnetar_guest_before_open_with_rom_digest(
    rom: GuestRomOracle<'_>,
    rom_digest_bytes: &[u8; 32],
    initial_ram_digest: &[u8; 32],
    initial_ram: Option<&GuestSparseInitialRam>,
    m0_resolver: Option<&mut dyn FnMut(&[GuestGf128], &[GuestGf128]) -> Result<GuestGf128, &'static str>>,
    initial_regs_sparse: &GuestSparseInitialRam,
    vs_boundaries: GuestVirtualSpartanBoundaries,
    segment_ctx_digest: Option<&[u8; 32]>,
    mem_cont_log_rows: Option<usize>,
    proof: &GuestMagnetarProof,
) -> Result<GuestPreparedVerification, &'static str> {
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

    if proof.muldiv.is_some() != has_muldiv {
        return Err("muldiv proof presence mismatch with public ROM");
    }
    if proof.precompiles.is_some() != has_precompiles {
        return Err("precompiles proof presence mismatch with public ROM");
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
    };
    let ids = compute_coproc_comp_ids(coproc_layout, ram_d, bc_d);
    let layout = magnetar_mosaic_layout(n, ram_addr_bits, bc_addr_bits, coproc_layout)?;
    if proof.commitment.log_size != layout.packed_log_len {
        return Err("commitment log_size does not match layout");
    }

    let mut transcript = init_magnetar_transcript(
        rom_digest_bytes,
        initial_ram_digest,
        n,
        bc_addr_bits,
        coproc_layout,
        segment_ctx_digest,
    );
    transcript.absorb_bytes(b"mosaic-root", &proof.commitment.root);

    let mut mosaic_claims: Vec<GuestBitClaim> = Vec::with_capacity(96);

    // Step 2: Virtual Spartan
    let vs_claims = verify_virtual_spartan_with_boundaries(
        rom.rom_base(),
        rom.ram_base(),
        vs_boundaries,
        n,
        rom.uses_bus_aux(),
        &proof.virtual_spartan,
        &mut transcript,
    )?;
    if let Some(ba_eval) = vs_claims.bus_aux {
        push_word_claim(
            &mut mosaic_claims,
            ids.bus_aux,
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
    pt_next_mpc.push(GuestGf128::ZERO);
    push_word_claim(
        &mut mosaic_claims,
        7,
        &pt_next_mpc,
        &vs_claims.r_pc,
        vs_claims.ctrl_next_mpc_claim,
    );
    let mut pt_jalr_tgt = r_p32.to_vec();
    pt_jalr_tgt.push(GuestGf128::ONE);
    push_word_claim(
        &mut mosaic_claims,
        7,
        &pt_jalr_tgt,
        &vs_claims.r_pc,
        vs_claims.ctrl_jalr_tgt_claim,
    );

    // Step 3: Register BinaryTwist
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
        &[GuestGf128::ONE, reg_idx_eta, reg_idx_eta.square()],
        reg_idx_comb,
        &proof.reg_idx_bits_proof,
        &mut transcript,
    )?;
    push_onehot_claims(&mut mosaic_claims, 10, &reg_idx_oh_claims);

    // Step 4: RAM BinaryTwist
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
        &[GuestGf128::ONE],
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
        let bits6: Vec<GuestGf128> = (0..6)
            .map(|b| GuestGf128::from_bool((((56 + k) >> b) & 1) != 0))
            .collect();
        push_word_claim(
            &mut mosaic_claims,
            6,
            &bits6,
            &store_claims.r_st_cyc_out,
            store_claims.low_addr_bit_claims[k],
        );
    }

    // Step 5b: MulDiv
    let md_shout = if let Some(ref md) = proof.muldiv {
        Some(verify_cpu_muldiv_step(
            n,
            ids.bus_aux,
            ids.muldiv.unwrap(),
            md,
            &mut mosaic_claims,
            &mut transcript,
        )?)
    } else {
        None
    };

    // Step 5c: Precompiles
    let precompile_shout_owned = if let Some(ref pre) = proof.precompiles {
        Some(verify_cpu_precompile_step(
            n,
            rom.ccs_specs(),
            &ids,
            pre,
            &mut mosaic_claims,
            &mut transcript,
        )?)
    } else {
        None
    };

    // Step 6: Bytecode BinaryShout
    let md_shout_ref = md_shout.as_ref().map(|(r, e, o)| (r.as_slice(), *e, *o));
    let pc_shout_ref = precompile_shout_owned
        .as_ref()
        .map(|t| (t.0.as_slice(), t.1, t.2, t.3, t.4.as_slice(), t.5, t.6, t.7));
    let shout_claims = verify_binary_shout(
        rom,
        bc_addr_bits,
        4,
        n,
        &vs_claims,
        &r_reg_idx_bit,
        &r_reg_idx_cyc,
        &proof.reg_idx_evals,
        &shift_claims,
        &store_claims,
        md_shout_ref,
        pc_shout_ref,
        vs_boundaries.next_after_end,
        &proof.bytecode_shout,
        proof.rom_opening.as_ref(),
        &mut transcript,
    )?;
    push_onehot_claims(&mut mosaic_claims, 16 + ram_d, &shout_claims);

    Ok(GuestPreparedVerification {
        layout,
        mosaic_claims,
        transcript,
        comp_mem_words: ids.mem_words,
        comp_mem_oh_base: ids.mem_oh_base,
    })
}

#[cfg(feature = "nonzk")]
pub fn verify_magnetar_guest(
    rom: &GuestPreprocessedRom,
    initial_ram: &GuestSparseInitialRam,
    proof: &GuestMagnetarProof,
) -> Result<(), &'static str> {
    rom.validate()?;
    initial_ram.validate(rom.ram_addr_bits)?;
    let init_ram_digest = sparse_initial_ram_digest(initial_ram, rom.ram_addr_bits);
    let empty_regs = GuestSparseInitialRam::new();
    let bounds = GuestVirtualSpartanBoundaries {
        init_mpc: rom.entry_mpc,
        final_mpc: rom.halt_mpc,
        next_after_end: None,
        active_pad: None,
    };
    let mut prep = verify_magnetar_guest_before_open(
        rom,
        &init_ram_digest,
        Some(initial_ram),
        None,
        &empty_regs,
        bounds,
        None,
        None,
        proof,
    )?;
    verify_mosaic(
        &prep.layout,
        &proof.commitment,
        &prep.mosaic_claims,
        &proof.mosaic_proof,
        &mut prep.transcript,
    )
}

#[cfg(feature = "nonzk")]
#[inline(never)]
pub fn verify_magnetar_guest_committed_rom(
    rom_hdr: &GuestCommittedRomHeader,
    initial_ram: &GuestSparseInitialRam,
    proof: &GuestMagnetarProof,
) -> Result<(), &'static str> {
    rom_hdr.validate()?;
    initial_ram.validate(rom_hdr.ram_addr_bits)?;
    let rom_d = committed_rom_digest(rom_hdr);
    let init_ram_digest = sparse_initial_ram_digest(initial_ram, rom_hdr.ram_addr_bits);
    let empty_regs = GuestSparseInitialRam::new();
    let bounds = GuestVirtualSpartanBoundaries {
        init_mpc: rom_hdr.entry_mpc,
        final_mpc: rom_hdr.halt_mpc,
        next_after_end: None,
        active_pad: None,
    };
    let mut prep = verify_magnetar_guest_before_open_with_rom_digest(
        GuestRomOracle::Committed(rom_hdr),
        &rom_d,
        &init_ram_digest,
        Some(initial_ram),
        None,
        &empty_regs,
        bounds,
        None,
        None,
        proof,
    )?;
    verify_mosaic(
        &prep.layout,
        &proof.commitment,
        &prep.mosaic_claims,
        &proof.mosaic_proof,
        &mut prep.transcript,
    )
}

pub fn hash_end_regs(end_regs: &[u64; 64]) -> [u8; 32] {
    let mut h = GuestSha256::new();
    h.update(b"magnetar-end-regs-v1");
    for &r in end_regs {
        h.update(&r.to_le_bytes());
    }
    h.finalize()
}

#[cfg(any(feature = "nonzk", feature = "cont_lift"))]
pub(crate) fn eval_reg_array_mle(
    regs: &[u64; 64],
    r_bit: &[GuestGf128],
    r_k: &[GuestGf128],
) -> GuestGf128 {
    let eq6 = eq_table(r_bit);
    let eq_k = eq_table(r_k);
    let mut acc = GuestGf128::ZERO;
    for (k, &w) in regs.iter().enumerate() {
        if w != 0 {
            acc += eq_k[k] * eval_u64_with_eq6(w, &eq6);
        }
    }
    acc
}

#[cfg(feature = "nonzk")]
#[inline(never)]
pub(crate) fn verify_delta_link(
    d: usize,
    c_bits: usize,
    base_comp: usize,
    inc_comp_id: usize,
    log_cycles: usize,
    r_bit: &[GuestGf128],
    r_k: &[GuestGf128],
    proof: &GuestDeltaLinkProof,
    mosaic_claims: &mut Vec<GuestBitClaim>,
    transcript: &mut GuestTranscript,
) -> Result<GuestGf128, &'static str> {
    transcript.absorb_gf128(b"cont-delta", proof.delta_eval);
    let (r_j, final_eval) =
        verify_sumcheck(&proof.sumcheck, proof.delta_eval, log_cycles, 2, transcript)
            .ok_or("delta link sumcheck failed")?;
    if final_eval != proof.wa_eval * proof.inc_eval {
        return Err("delta link product check failed");
    }
    transcript.absorb_gf128(b"cont-delta-wa", proof.wa_eval);
    transcript.absorb_gf128(b"cont-delta-inc", proof.inc_eval);

    let oh_claims = verify_addr_virtualization(
        d,
        c_bits,
        r_k,
        &[&r_j],
        &[GuestGf128::ONE],
        proof.wa_eval,
        &proof.addr_virt_proof,
        transcript,
    )?;
    push_onehot_claims(mosaic_claims, base_comp, &oh_claims);
    push_word_claim(mosaic_claims, inc_comp_id, r_bit, &r_j, proof.inc_eval);
    Ok(proof.delta_eval)
}

#[cfg(feature = "nonzk")]
#[inline(never)]
pub(crate) fn verify_committed_magnetar_guest_with_digests(
    rom: GuestRomOracle<'_>,
    rom_digest_bytes: &[u8; 32],
    initial_ram: &GuestSparseInitialRam,
    init_ram_digest: &[u8; 32],
    committed: &GuestCommittedProof,
) -> Result<(), &'static str> {
    if committed.end_regs[0] != 0 {
        return Err("x0 must be zero");
    }
    let empty_regs = GuestSparseInitialRam::new();
    let bounds = GuestVirtualSpartanBoundaries {
        init_mpc: rom.entry_mpc(),
        final_mpc: rom.halt_mpc(),
        next_after_end: None,
        active_pad: None,
    };
    let end_regs_hash = hash_end_regs(&committed.end_regs);
    let mut prep = verify_magnetar_guest_before_open_with_rom_digest(
        rom,
        rom_digest_bytes,
        init_ram_digest,
        Some(initial_ram),
        None,
        &empty_regs,
        bounds,
        Some(&end_regs_hash),
        None,
        &committed.proof,
    )?;

    let r_end_bit = prep.transcript.challenge_vec(6);
    let r_end_k = prep.transcript.challenge_vec(REG_ADDR_BITS);
    let got = verify_delta_link(
        2,
        3,
        14,
        8,
        committed.proof.log_cycles,
        &r_end_bit,
        &r_end_k,
        &committed.reg_end_link,
        &mut prep.mosaic_claims,
        &mut prep.transcript,
    )?;
    let expected = eval_reg_array_mle(&committed.end_regs, &r_end_bit, &r_end_k);
    if got != expected {
        return Err("committed reg_end_link boundary mismatch");
    }

    verify_mosaic(
        &prep.layout,
        &committed.proof.commitment,
        &prep.mosaic_claims,
        &committed.proof.mosaic_proof,
        &mut prep.transcript,
    )
}

#[cfg(feature = "nonzk")]
#[inline(never)]
pub fn verify_committed_magnetar_guest(
    rom: &GuestPreprocessedRom,
    initial_ram: &GuestSparseInitialRam,
    committed: &GuestCommittedProof,
) -> Result<(), &'static str> {
    rom.validate()?;
    initial_ram.validate(rom.ram_addr_bits)?;
    let rom_d = rom_digest(rom);
    let init_ram_d = sparse_initial_ram_digest(initial_ram, rom.ram_addr_bits);
    verify_committed_magnetar_guest_with_digests(
        GuestRomOracle::Inline(rom),
        &rom_d,
        initial_ram,
        &init_ram_d,
        committed,
    )
}

#[inline(never)]
fn validate_verifier_hdr(
    verifier_rom_hdr: &GuestCommittedRomHeader,
    verifier_init_ram: &GuestSparseInitialRam,
    out_rom_d: &mut [u8; 32],
    out_ram_d: &mut [u8; 32],
) -> Result<(), &'static str> {
    verifier_rom_hdr.validate()?;
    verifier_init_ram.validate(verifier_rom_hdr.ram_addr_bits)?;
    *out_rom_d = committed_rom_digest(verifier_rom_hdr);
    *out_ram_d = sparse_initial_ram_digest(verifier_init_ram, verifier_rom_hdr.ram_addr_bits);
    Ok(())
}

#[inline(never)]
fn validate_merge_identities(
    verifier_rom_hdr: &GuestCommittedRomHeader,
    verifier_init_ram: &GuestSparseInitialRam,
    left_stmt: &RecursionStatement,
    right_stmt: &RecursionStatement,
    out: &mut RecursionStatement,
) -> Result<(), &'static str> {
    validate_verifier_hdr(
        verifier_rom_hdr,
        verifier_init_ram,
        &mut out.verifier_rom_digest,
        &mut out.verifier_init_ram_digest,
    )?;
    let v_rom_d = &out.verifier_rom_digest;
    let v_ram_d = &out.verifier_init_ram_digest;
    if left_stmt.verifier_rom_digest != *v_rom_d
        || left_stmt.verifier_init_ram_digest != *v_ram_d
        || right_stmt.verifier_rom_digest != *v_rom_d
        || right_stmt.verifier_init_ram_digest != *v_ram_d
    {
        return Err("child verifier identity mismatch");
    }
    if left_stmt.app_rom_digest != right_stmt.app_rom_digest
        || left_stmt.app_init_ram_digest != right_stmt.app_init_ram_digest
    {
        return Err("child app identity mismatch");
    }
    if left_stmt.num_verified_proofs == 0 || right_stmt.num_verified_proofs == 0 {
        return Err("zero child proof count");
    }
    out.app_rom_digest = left_stmt.app_rom_digest;
    out.app_init_ram_digest = left_stmt.app_init_ram_digest;
    Ok(())
}

#[inline(never)]
fn validate_step_ivc_identities(
    verifier_rom_hdr: &GuestCommittedRomHeader,
    verifier_init_ram: &GuestSparseInitialRam,
    prev_stmt: &RecursionStatement,
    app_rom: GuestRomOracle<'_>,
    app_init_ram: &GuestSparseInitialRam,
    out: &mut RecursionStatement,
) -> Result<(), &'static str> {
    validate_verifier_hdr(
        verifier_rom_hdr,
        verifier_init_ram,
        &mut out.verifier_rom_digest,
        &mut out.verifier_init_ram_digest,
    )?;
    app_rom.validate()?;
    app_init_ram.validate(app_rom.ram_addr_bits())?;
    out.app_rom_digest = app_rom.digest();
    out.app_init_ram_digest = sparse_initial_ram_digest(app_init_ram, app_rom.ram_addr_bits());
    if prev_stmt.verifier_rom_digest != out.verifier_rom_digest
        || prev_stmt.verifier_init_ram_digest != out.verifier_init_ram_digest
        || prev_stmt.app_rom_digest != out.app_rom_digest
        || prev_stmt.app_init_ram_digest != out.app_init_ram_digest
        || prev_stmt.num_verified_proofs == 0
    {
        return Err("prev_stmt identity mismatch");
    }
    Ok(())
}

#[cfg(all(feature = "zk", not(feature = "inline_rom_only")))]
#[inline(never)]
fn verify_zk_child_stmt(
    verifier_rom_hdr: &GuestCommittedRomHeader,
    verifier_init_ram: &GuestSparseInitialRam,
    ids: &RecursionStatement,
    stmt: &RecursionStatement,
    proof: &crate::proof_types::GuestCommittedZkProof,
) -> Result<(), &'static str> {
    crate::zk::verify_committed_magnetar_zk_guest_with_digests(
        GuestRomOracle::Committed(verifier_rom_hdr),
        &ids.verifier_rom_digest,
        verifier_init_ram,
        &ids.verifier_init_ram_digest,
        proof,
    )?;
    if proof.public_io_digest() != stmt.digest() {
        return Err("child proof committed digest != stmt.digest()");
    }
    Ok(())
}

#[cfg(feature = "zk")]
#[inline(never)]
fn set_stmt_fold(
    out: &mut RecursionStatement,
    io_a: &[u8; 32],
    io_b: &[u8; 32],
    num_verified_proofs: u64,
    recursion_depth: u64,
) {
    out.folded_io_digest = RecursionStatement::fold_io_digests(io_a, io_b);
    out.num_verified_proofs = num_verified_proofs;
    out.recursion_depth = recursion_depth;
}

#[cfg(feature = "zk")]
#[inline(never)]
fn verify_app_leaf_zk(
    app_rom: GuestRomOracle<'_>,
    app_rom_d: &[u8; 32],
    app_init_ram: &GuestSparseInitialRam,
    app_ram_d: &[u8; 32],
    leaf_proof: &crate::proof_types::GuestCommittedZkProof,
) -> Result<(), &'static str> {
    crate::zk::verify_committed_magnetar_zk_guest_with_digests(
        app_rom,
        app_rom_d,
        app_init_ram,
        app_ram_d,
        leaf_proof,
    )
}

#[cfg(feature = "zk")]
#[inline(never)]
fn exec_wrap_leaf_zk(
    verifier_rom_digest: &[u8; 32],
    verifier_init_ram_digest: &[u8; 32],
    app_rom: GuestRomOracle<'_>,
    app_init_ram: &GuestSparseInitialRam,
    leaf_proof: &crate::proof_types::GuestCommittedZkProof,
    out: &mut RecursionStatement,
) -> Result<(), &'static str> {
    app_rom.validate()?;
    app_init_ram.validate(app_rom.ram_addr_bits())?;
    let app_rom_digest = app_rom.digest();
    let app_init_ram_digest = sparse_initial_ram_digest(app_init_ram, app_rom.ram_addr_bits());
    verify_app_leaf_zk(
        app_rom,
        &app_rom_digest,
        app_init_ram,
        &app_init_ram_digest,
        leaf_proof,
    )?;
    out.verifier_rom_digest = *verifier_rom_digest;
    out.verifier_init_ram_digest = *verifier_init_ram_digest;
    out.app_rom_digest = app_rom_digest;
    out.app_init_ram_digest = app_init_ram_digest;
    out.folded_io_digest = leaf_proof.public_io_digest();
    out.num_verified_proofs = 1;
    out.recursion_depth = 1;
    Ok(())
}

#[cfg(all(feature = "zk", not(feature = "inline_rom_only")))]
#[inline(never)]
fn exec_merge_two_zk(
    verifier_rom_hdr: &GuestCommittedRomHeader,
    verifier_init_ram: &GuestSparseInitialRam,
    left_stmt: &RecursionStatement,
    left_proof: &crate::proof_types::GuestCommittedZkProof,
    right_stmt: &RecursionStatement,
    right_proof: &crate::proof_types::GuestCommittedZkProof,
    out: &mut RecursionStatement,
) -> Result<(), &'static str> {
    validate_merge_identities(
        verifier_rom_hdr,
        verifier_init_ram,
        left_stmt,
        right_stmt,
        out,
    )?;
    verify_zk_child_stmt(verifier_rom_hdr, verifier_init_ram, out, left_stmt, left_proof)?;
    verify_zk_child_stmt(verifier_rom_hdr, verifier_init_ram, out, right_stmt, right_proof)?;
    let num_verified_proofs = left_stmt
        .num_verified_proofs
        .checked_add(right_stmt.num_verified_proofs)
        .ok_or("proof count overflow")?;
    set_stmt_fold(
        out,
        &left_stmt.folded_io_digest,
        &right_stmt.folded_io_digest,
        num_verified_proofs,
        left_stmt.recursion_depth.max(right_stmt.recursion_depth) + 1,
    );
    Ok(())
}

#[cfg(all(feature = "zk", not(feature = "inline_rom_only")))]
#[inline(never)]
fn exec_step_ivc_zk(
    verifier_rom_hdr: &GuestCommittedRomHeader,
    verifier_init_ram: &GuestSparseInitialRam,
    prev_stmt: &RecursionStatement,
    prev_proof: &crate::proof_types::GuestCommittedZkProof,
    app_rom: GuestRomOracle<'_>,
    app_init_ram: &GuestSparseInitialRam,
    leaf_proof: &crate::proof_types::GuestCommittedZkProof,
    out: &mut RecursionStatement,
) -> Result<(), &'static str> {
    validate_step_ivc_identities(
        verifier_rom_hdr,
        verifier_init_ram,
        prev_stmt,
        app_rom,
        app_init_ram,
        out,
    )?;
    verify_zk_child_stmt(verifier_rom_hdr, verifier_init_ram, out, prev_stmt, prev_proof)?;
    verify_app_leaf_zk(app_rom, &out.app_rom_digest, app_init_ram, &out.app_init_ram_digest, leaf_proof)?;
    let num_verified_proofs = prev_stmt
        .num_verified_proofs
        .checked_add(1)
        .ok_or("proof count overflow")?;
    set_stmt_fold(
        out,
        &prev_stmt.folded_io_digest,
        &leaf_proof.public_io_digest(),
        num_verified_proofs,
        prev_stmt.recursion_depth + 1,
    );
    Ok(())
}

#[cfg(feature = "nonzk")]
#[inline(never)]
fn exec_wrap_leaf_nonzk(
    verifier_rom_digest: &[u8; 32],
    verifier_init_ram_digest: &[u8; 32],
    app_rom: GuestRomOracle<'_>,
    app_init_ram: &GuestSparseInitialRam,
    leaf_proof: &GuestCommittedProof,
) -> Result<RecursionStatement, &'static str> {
    app_rom.validate()?;
    app_init_ram.validate(app_rom.ram_addr_bits())?;
    let app_rom_digest = app_rom.digest();
    let app_init_ram_digest = sparse_initial_ram_digest(app_init_ram, app_rom.ram_addr_bits());
    verify_committed_magnetar_guest_with_digests(
        app_rom,
        &app_rom_digest,
        app_init_ram,
        &app_init_ram_digest,
        leaf_proof,
    )?;
    Ok(RecursionStatement {
        verifier_rom_digest: *verifier_rom_digest,
        verifier_init_ram_digest: *verifier_init_ram_digest,
        app_rom_digest,
        app_init_ram_digest,
        folded_io_digest: leaf_proof.public_io_digest(),
        num_verified_proofs: 1,
        recursion_depth: 1,
    })
}

#[cfg(feature = "nonzk")]
#[inline(never)]
fn exec_step_ivc_nonzk(
    verifier_rom_hdr: &GuestCommittedRomHeader,
    verifier_init_ram: &GuestSparseInitialRam,
    prev_stmt: &RecursionStatement,
    prev_proof: &GuestCommittedProof,
    app_rom: GuestRomOracle<'_>,
    app_init_ram: &GuestSparseInitialRam,
    leaf_proof: &GuestCommittedProof,
) -> Result<RecursionStatement, &'static str> {
    let mut out = RecursionStatement::ZERO;
    validate_step_ivc_identities(
        verifier_rom_hdr,
        verifier_init_ram,
        prev_stmt,
        app_rom,
        app_init_ram,
        &mut out,
    )?;
    verify_committed_magnetar_guest_with_digests(
        GuestRomOracle::Committed(verifier_rom_hdr),
        &out.verifier_rom_digest,
        verifier_init_ram,
        &out.verifier_init_ram_digest,
        prev_proof,
    )?;
    if prev_proof.public_io_digest() != prev_stmt.digest() {
        return Err("prev_proof committed digest != prev_stmt.digest()");
    }
    verify_committed_magnetar_guest_with_digests(
        app_rom,
        &out.app_rom_digest,
        app_init_ram,
        &out.app_init_ram_digest,
        leaf_proof,
    )?;
    out.num_verified_proofs = prev_stmt
        .num_verified_proofs
        .checked_add(1)
        .ok_or("proof count overflow")?;
    out.recursion_depth = prev_stmt.recursion_depth + 1;
    out.folded_io_digest = RecursionStatement::fold_io_digests(
        &prev_stmt.folded_io_digest,
        &leaf_proof.public_io_digest(),
    );
    Ok(out)
}

#[cfg(not(feature = "inline_rom_only"))]
#[inline(never)]
pub fn execute_recursion_step(input: &RecursionInput) -> Result<RecursionStatement, &'static str> {
    match input {
        #[cfg(feature = "nonzk")]
        RecursionInput::WrapLeaf {
            verifier_rom_digest,
            verifier_init_ram_digest,
            app_rom,
            app_init_ram,
            leaf_proof,
        } => exec_wrap_leaf_nonzk(
            verifier_rom_digest,
            verifier_init_ram_digest,
            GuestRomOracle::Inline(app_rom),
            app_init_ram,
            leaf_proof,
        ),
        #[cfg(feature = "nonzk")]
        RecursionInput::WrapLeafCommittedRom {
            verifier_rom_digest,
            verifier_init_ram_digest,
            app_rom_hdr,
            app_init_ram,
            leaf_proof,
        } => exec_wrap_leaf_nonzk(
            verifier_rom_digest,
            verifier_init_ram_digest,
            GuestRomOracle::Committed(app_rom_hdr),
            app_init_ram,
            leaf_proof,
        ),
        #[cfg(feature = "nonzk")]
        RecursionInput::MergeTwo {
            verifier_rom_hdr,
            verifier_init_ram,
            left_stmt,
            left_proof,
            right_stmt,
            right_proof,
        } => {
            let mut out = RecursionStatement::ZERO;
            validate_merge_identities(
                verifier_rom_hdr,
                verifier_init_ram,
                left_stmt,
                right_stmt,
                &mut out,
            )?;
            verify_committed_magnetar_guest_with_digests(
                GuestRomOracle::Committed(verifier_rom_hdr),
                &out.verifier_rom_digest,
                verifier_init_ram,
                &out.verifier_init_ram_digest,
                left_proof,
            )?;
            if left_proof.public_io_digest() != left_stmt.digest() {
                return Err("left proof committed digest != left_stmt.digest()");
            }
            verify_committed_magnetar_guest_with_digests(
                GuestRomOracle::Committed(verifier_rom_hdr),
                &out.verifier_rom_digest,
                verifier_init_ram,
                &out.verifier_init_ram_digest,
                right_proof,
            )?;
            if right_proof.public_io_digest() != right_stmt.digest() {
                return Err("right proof committed digest != right_stmt.digest()");
            }
            out.num_verified_proofs = left_stmt
                .num_verified_proofs
                .checked_add(right_stmt.num_verified_proofs)
                .ok_or("proof count overflow")?;
            out.recursion_depth = left_stmt.recursion_depth.max(right_stmt.recursion_depth) + 1;
            out.folded_io_digest = RecursionStatement::fold_io_digests(
                &left_stmt.folded_io_digest,
                &right_stmt.folded_io_digest,
            );
            Ok(out)
        }
        #[cfg(feature = "nonzk")]
        RecursionInput::StepIvc {
            verifier_rom_hdr,
            verifier_init_ram,
            prev_stmt,
            prev_proof,
            app_rom,
            app_init_ram,
            leaf_proof,
        } => exec_step_ivc_nonzk(
            verifier_rom_hdr,
            verifier_init_ram,
            prev_stmt,
            prev_proof,
            GuestRomOracle::Inline(app_rom),
            app_init_ram,
            leaf_proof,
        ),
        #[cfg(feature = "nonzk")]
        RecursionInput::StepIvcCommittedRom {
            verifier_rom_hdr,
            verifier_init_ram,
            prev_stmt,
            prev_proof,
            app_rom_hdr,
            app_init_ram,
            leaf_proof,
        } => exec_step_ivc_nonzk(
            verifier_rom_hdr,
            verifier_init_ram,
            prev_stmt,
            prev_proof,
            GuestRomOracle::Committed(app_rom_hdr),
            app_init_ram,
            leaf_proof,
        ),
        #[cfg(feature = "zk")]
        RecursionInput::WrapLeafZk {
            verifier_rom_digest,
            verifier_init_ram_digest,
            app_rom,
            app_init_ram,
            leaf_proof,
        } => {
            let mut out = RecursionStatement::ZERO;
            exec_wrap_leaf_zk(
                verifier_rom_digest,
                verifier_init_ram_digest,
                GuestRomOracle::Inline(app_rom),
                app_init_ram,
                leaf_proof,
                &mut out,
            )?;
            Ok(out)
        }
        #[cfg(feature = "zk")]
        RecursionInput::WrapLeafZkCommittedRom {
            verifier_rom_digest,
            verifier_init_ram_digest,
            app_rom_hdr,
            app_init_ram,
            leaf_proof,
        } => {
            let mut out = RecursionStatement::ZERO;
            exec_wrap_leaf_zk(
                verifier_rom_digest,
                verifier_init_ram_digest,
                GuestRomOracle::Committed(app_rom_hdr),
                app_init_ram,
                leaf_proof,
                &mut out,
            )?;
            Ok(out)
        }
        #[cfg(feature = "zk")]
        RecursionInput::MergeTwoZk {
            verifier_rom_hdr,
            verifier_init_ram,
            left_stmt,
            left_proof,
            right_stmt,
            right_proof,
        } => {
            let mut out = *left_stmt;
            exec_merge_two_zk(
                verifier_rom_hdr,
                verifier_init_ram,
                left_stmt,
                left_proof,
                right_stmt,
                right_proof,
                &mut out,
            )?;
            Ok(out)
        }
        #[cfg(feature = "zk")]
        RecursionInput::StepIvcZk {
            verifier_rom_hdr,
            verifier_init_ram,
            prev_stmt,
            prev_proof,
            app_rom,
            app_init_ram,
            leaf_proof,
        } => {
            let mut out = *prev_stmt;
            exec_step_ivc_zk(
                verifier_rom_hdr,
                verifier_init_ram,
                prev_stmt,
                prev_proof,
                GuestRomOracle::Inline(app_rom),
                app_init_ram,
                leaf_proof,
                &mut out,
            )?;
            Ok(out)
        }
        #[cfg(feature = "zk")]
        RecursionInput::StepIvcZkCommittedRom {
            verifier_rom_hdr,
            verifier_init_ram,
            prev_stmt,
            prev_proof,
            app_rom_hdr,
            app_init_ram,
            leaf_proof,
        } => {
            let mut out = *prev_stmt;
            exec_step_ivc_zk(
                verifier_rom_hdr,
                verifier_init_ram,
                prev_stmt,
                prev_proof,
                GuestRomOracle::Committed(app_rom_hdr),
                app_init_ram,
                leaf_proof,
                &mut out,
            )?;
            Ok(out)
        }
    }
}

/// Stream-decode and verify one recursion step directly from a [`WireReader`],
/// dropping the first child proof before decoding the second to cut peak guest RAM by ~3x.
#[cfg(not(feature = "inline_rom_only"))]
#[inline(never)]
pub fn execute_recursion_from_reader(
    r: &mut crate::proof_types::WireReader<'_>,
) -> Result<RecursionStatement, &'static str> {
    use crate::proof_types::{
        read_boxed_rom, read_committed_rom_header_from, read_recursion_stmt_from,
        read_sparse_ram_from,
    };
    let tag = r.read_u8();
    if let Some(e) = r.err {
        return Err(e);
    }
    match tag {
        #[cfg(feature = "nonzk")]
        0 | 6 => {
            let verifier_rom_digest = r.read_hash();
            let verifier_init_ram_digest = r.read_hash();
            let app_rom = if tag == 6 {
                OwnedGuestRom::Committed(read_committed_rom_header_from(r))
            } else {
                OwnedGuestRom::Inline(read_boxed_rom(r))
            };
            let app_init_ram = read_sparse_ram_from(r);
            let leaf_proof = crate::proof_types::read_committed_proof_from(r);
            r.finish()?;
            let out = exec_wrap_leaf_nonzk(
                &verifier_rom_digest,
                &verifier_init_ram_digest,
                app_rom.as_oracle(),
                &app_init_ram,
                &leaf_proof,
            )?;
            #[cfg(target_arch = "riscv64")]
            core::mem::forget((app_rom, app_init_ram, leaf_proof));
            Ok(out)
        }
        #[cfg(feature = "nonzk")]
        1 => {
            let verifier_rom_hdr = read_committed_rom_header_from(r);
            let verifier_init_ram = read_sparse_ram_from(r);
            let left_stmt = read_recursion_stmt_from(r);
            let left_proof = crate::proof_types::read_committed_proof_from(r);
            if let Some(e) = r.err {
                return Err(e);
            }
            let mut out = RecursionStatement::ZERO;
            validate_verifier_hdr(
                &verifier_rom_hdr,
                &verifier_init_ram,
                &mut out.verifier_rom_digest,
                &mut out.verifier_init_ram_digest,
            )?;
            if left_stmt.verifier_rom_digest != out.verifier_rom_digest
                || left_stmt.verifier_init_ram_digest != out.verifier_init_ram_digest
                || left_stmt.num_verified_proofs == 0
            {
                return Err("child verifier identity mismatch");
            }
            verify_committed_magnetar_guest_with_digests(
                GuestRomOracle::Committed(&verifier_rom_hdr),
                &out.verifier_rom_digest,
                &verifier_init_ram,
                &out.verifier_init_ram_digest,
                &left_proof,
            )?;
            if left_proof.public_io_digest() != left_stmt.digest() {
                return Err("left proof committed digest != left_stmt.digest()");
            }
            drop(left_proof);

            let right_stmt = read_recursion_stmt_from(r);
            let right_proof = crate::proof_types::read_committed_proof_from(r);
            r.finish()?;
            if right_stmt.verifier_rom_digest != out.verifier_rom_digest
                || right_stmt.verifier_init_ram_digest != out.verifier_init_ram_digest
                || right_stmt.num_verified_proofs == 0
            {
                return Err("child verifier identity mismatch");
            }
            if left_stmt.app_rom_digest != right_stmt.app_rom_digest
                || left_stmt.app_init_ram_digest != right_stmt.app_init_ram_digest
            {
                return Err("child app identity mismatch");
            }
            verify_committed_magnetar_guest_with_digests(
                GuestRomOracle::Committed(&verifier_rom_hdr),
                &out.verifier_rom_digest,
                &verifier_init_ram,
                &out.verifier_init_ram_digest,
                &right_proof,
            )?;
            if right_proof.public_io_digest() != right_stmt.digest() {
                return Err("right proof committed digest != right_stmt.digest()");
            }
            out.app_rom_digest = left_stmt.app_rom_digest;
            out.app_init_ram_digest = left_stmt.app_init_ram_digest;
            out.num_verified_proofs = left_stmt
                .num_verified_proofs
                .checked_add(right_stmt.num_verified_proofs)
                .ok_or("proof count overflow")?;
            out.recursion_depth = left_stmt.recursion_depth.max(right_stmt.recursion_depth) + 1;
            out.folded_io_digest = RecursionStatement::fold_io_digests(
                &left_stmt.folded_io_digest,
                &right_stmt.folded_io_digest,
            );
            #[cfg(target_arch = "riscv64")]
            core::mem::forget((verifier_rom_hdr, verifier_init_ram, right_proof));
            Ok(out)
        }
        #[cfg(feature = "nonzk")]
        2 | 7 => {
            let verifier_rom_hdr = read_committed_rom_header_from(r);
            let verifier_init_ram = read_sparse_ram_from(r);
            let prev_stmt = read_recursion_stmt_from(r);
            let prev_proof = crate::proof_types::read_committed_proof_from(r);
            if let Some(e) = r.err {
                return Err(e);
            }
            let mut out = RecursionStatement::ZERO;
            validate_verifier_hdr(
                &verifier_rom_hdr,
                &verifier_init_ram,
                &mut out.verifier_rom_digest,
                &mut out.verifier_init_ram_digest,
            )?;
            if prev_stmt.verifier_rom_digest != out.verifier_rom_digest
                || prev_stmt.verifier_init_ram_digest != out.verifier_init_ram_digest
                || prev_stmt.num_verified_proofs == 0
            {
                return Err("prev_stmt identity mismatch");
            }
            verify_committed_magnetar_guest_with_digests(
                GuestRomOracle::Committed(&verifier_rom_hdr),
                &out.verifier_rom_digest,
                &verifier_init_ram,
                &out.verifier_init_ram_digest,
                &prev_proof,
            )?;
            if prev_proof.public_io_digest() != prev_stmt.digest() {
                return Err("prev_proof committed digest != prev_stmt.digest()");
            }
            drop(prev_proof);

            let app_rom = if tag == 7 {
                OwnedGuestRom::Committed(read_committed_rom_header_from(r))
            } else {
                OwnedGuestRom::Inline(read_boxed_rom(r))
            };
            let app_init_ram = read_sparse_ram_from(r);
            let leaf_proof = crate::proof_types::read_committed_proof_from(r);
            r.finish()?;
            let app_oracle = app_rom.as_oracle();
            app_oracle.validate()?;
            app_init_ram.validate(app_oracle.ram_addr_bits())?;
            out.app_rom_digest = app_oracle.digest();
            out.app_init_ram_digest =
                sparse_initial_ram_digest(&app_init_ram, app_oracle.ram_addr_bits());
            if prev_stmt.app_rom_digest != out.app_rom_digest
                || prev_stmt.app_init_ram_digest != out.app_init_ram_digest
            {
                return Err("prev_stmt identity mismatch");
            }
            verify_committed_magnetar_guest_with_digests(
                app_oracle,
                &out.app_rom_digest,
                &app_init_ram,
                &out.app_init_ram_digest,
                &leaf_proof,
            )?;
            out.num_verified_proofs = prev_stmt
                .num_verified_proofs
                .checked_add(1)
                .ok_or("proof count overflow")?;
            out.recursion_depth = prev_stmt.recursion_depth + 1;
            out.folded_io_digest = RecursionStatement::fold_io_digests(
                &prev_stmt.folded_io_digest,
                &leaf_proof.public_io_digest(),
            );
            #[cfg(target_arch = "riscv64")]
            core::mem::forget((verifier_rom_hdr, verifier_init_ram, app_rom, app_init_ram, leaf_proof));
            Ok(out)
        }
        #[cfg(feature = "zk")]
        3 | 8 => {
            let verifier_rom_digest = r.read_hash();
            let verifier_init_ram_digest = r.read_hash();
            let app_rom = if tag == 8 {
                OwnedGuestRom::Committed(read_committed_rom_header_from(r))
            } else {
                OwnedGuestRom::Inline(read_boxed_rom(r))
            };
            let app_init_ram = read_sparse_ram_from(r);
            let leaf_proof = crate::proof_types::read_boxed_zk_proof(r);
            r.finish()?;
            let mut out = RecursionStatement::ZERO;
            exec_wrap_leaf_zk(
                &verifier_rom_digest,
                &verifier_init_ram_digest,
                app_rom.as_oracle(),
                &app_init_ram,
                &leaf_proof,
                &mut out,
            )?;
            #[cfg(target_arch = "riscv64")]
            core::mem::forget((app_rom, app_init_ram, leaf_proof));
            Ok(out)
        }
        #[cfg(feature = "zk")]
        4 => {
            let verifier_rom_hdr = read_committed_rom_header_from(r);
            let verifier_init_ram = read_sparse_ram_from(r);
            let left_stmt = read_recursion_stmt_from(r);
            let left_proof = crate::proof_types::read_boxed_zk_proof(r);
            if let Some(e) = r.err {
                return Err(e);
            }
            let mut out = RecursionStatement::ZERO;
            validate_verifier_hdr(
                &verifier_rom_hdr,
                &verifier_init_ram,
                &mut out.verifier_rom_digest,
                &mut out.verifier_init_ram_digest,
            )?;
            if left_stmt.verifier_rom_digest != out.verifier_rom_digest
                || left_stmt.verifier_init_ram_digest != out.verifier_init_ram_digest
                || left_stmt.num_verified_proofs == 0
            {
                return Err("child verifier identity mismatch");
            }
            verify_zk_child_stmt(
                &verifier_rom_hdr,
                &verifier_init_ram,
                &out,
                &left_stmt,
                &left_proof,
            )?;
            drop(left_proof);

            let right_stmt = read_recursion_stmt_from(r);
            let right_proof = crate::proof_types::read_boxed_zk_proof(r);
            r.finish()?;
            if right_stmt.verifier_rom_digest != out.verifier_rom_digest
                || right_stmt.verifier_init_ram_digest != out.verifier_init_ram_digest
                || right_stmt.num_verified_proofs == 0
            {
                return Err("child verifier identity mismatch");
            }
            if left_stmt.app_rom_digest != right_stmt.app_rom_digest
                || left_stmt.app_init_ram_digest != right_stmt.app_init_ram_digest
            {
                return Err("child app identity mismatch");
            }
            verify_zk_child_stmt(
                &verifier_rom_hdr,
                &verifier_init_ram,
                &out,
                &right_stmt,
                &right_proof,
            )?;
            out.app_rom_digest = left_stmt.app_rom_digest;
            out.app_init_ram_digest = left_stmt.app_init_ram_digest;
            let num_verified_proofs = left_stmt
                .num_verified_proofs
                .checked_add(right_stmt.num_verified_proofs)
                .ok_or("proof count overflow")?;
            set_stmt_fold(
                &mut out,
                &left_stmt.folded_io_digest,
                &right_stmt.folded_io_digest,
                num_verified_proofs,
                left_stmt.recursion_depth.max(right_stmt.recursion_depth) + 1,
            );
            #[cfg(target_arch = "riscv64")]
            core::mem::forget((verifier_rom_hdr, verifier_init_ram, right_proof));
            Ok(out)
        }
        #[cfg(feature = "zk")]
        5 | 9 => {
            let verifier_rom_hdr = read_committed_rom_header_from(r);
            let verifier_init_ram = read_sparse_ram_from(r);
            let prev_stmt = read_recursion_stmt_from(r);
            let prev_proof = crate::proof_types::read_boxed_zk_proof(r);
            if let Some(e) = r.err {
                return Err(e);
            }
            let mut out = RecursionStatement::ZERO;
            validate_verifier_hdr(
                &verifier_rom_hdr,
                &verifier_init_ram,
                &mut out.verifier_rom_digest,
                &mut out.verifier_init_ram_digest,
            )?;
            if prev_stmt.verifier_rom_digest != out.verifier_rom_digest
                || prev_stmt.verifier_init_ram_digest != out.verifier_init_ram_digest
                || prev_stmt.num_verified_proofs == 0
            {
                return Err("prev_stmt identity mismatch");
            }
            verify_zk_child_stmt(
                &verifier_rom_hdr,
                &verifier_init_ram,
                &out,
                &prev_stmt,
                &prev_proof,
            )?;
            drop(prev_proof);

            let app_rom = if tag == 9 {
                OwnedGuestRom::Committed(read_committed_rom_header_from(r))
            } else {
                OwnedGuestRom::Inline(read_boxed_rom(r))
            };
            let app_init_ram = read_sparse_ram_from(r);
            let leaf_proof = crate::proof_types::read_boxed_zk_proof(r);
            r.finish()?;
            let app_oracle = app_rom.as_oracle();
            app_oracle.validate()?;
            app_init_ram.validate(app_oracle.ram_addr_bits())?;
            out.app_rom_digest = app_oracle.digest();
            out.app_init_ram_digest =
                sparse_initial_ram_digest(&app_init_ram, app_oracle.ram_addr_bits());
            if prev_stmt.app_rom_digest != out.app_rom_digest
                || prev_stmt.app_init_ram_digest != out.app_init_ram_digest
            {
                return Err("prev_stmt identity mismatch");
            }
            verify_app_leaf_zk(
                app_oracle,
                &out.app_rom_digest,
                &app_init_ram,
                &out.app_init_ram_digest,
                &leaf_proof,
            )?;
            let num_verified_proofs = prev_stmt
                .num_verified_proofs
                .checked_add(1)
                .ok_or("proof count overflow")?;
            set_stmt_fold(
                &mut out,
                &prev_stmt.folded_io_digest,
                &leaf_proof.public_io_digest(),
                num_verified_proofs,
                prev_stmt.recursion_depth + 1,
            );
            #[cfg(target_arch = "riscv64")]
            core::mem::forget((verifier_rom_hdr, verifier_init_ram, app_rom, app_init_ram, leaf_proof));
            Ok(out)
        }
        _ => Err("unknown RecursionInput variant"),
    }
}
