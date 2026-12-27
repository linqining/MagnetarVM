//! `#![no_std]` proof/ROM/initial-RAM data structures and canonical little-endian binary decoder.

use alloc::vec::Vec;

use crate::bus::{GuestBusLeafProof, GuestGkrLayerProof, GuestGrandProductProof};
use crate::ligerito::{GuestLevelProof, GuestLigeritoCommitment, GuestLigeritoProof};
use crate::merkle::{GuestPrunedMerkleProof, Hash};
use crate::mosaic::GuestMosaicProof;
use crate::r1cs::{decode_dma_op, F_RD_MULDIV};
pub use crate::r1cs::{GuestShiftOp, GuestStoreKind};
use crate::transcript::{GuestSumcheckProof, GuestSumcheckRound};
use crate::{GuestGf128, GuestSha256};

// ============================================================================
// Public Program & Initial State Inputs
// ============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuestPrecompileConfig {
    pub sha256: bool,
    pub keccak: bool,
    pub gf128: bool,
    pub gf128_dot: bool,
    pub gf128_mul16: bool,
    pub mul32_8: bool,
    pub ntt_bfly8: bool,
    pub blake3: bool,
    pub uint256: bool,
    pub m31_mul8: bool,
    pub gfb254_mul: bool,
    pub hint: bool,
    pub custom_ccs_mask: u16,
}

impl GuestPrecompileConfig {
    #[inline]
    pub const fn any(self) -> bool {
        self.sha256
            || self.keccak
            || self.gf128
            || self.gf128_dot
            || self.gf128_mul16
            || self.mul32_8
            || self.ntt_bfly8
            || self.blake3
            || self.uint256
            || self.m31_mul8
            || self.gfb254_mul
            || self.hint
            || self.custom_ccs_mask != 0
    }

    #[inline]
    pub const fn any_crypto(self) -> bool {
        self.sha256
            || self.keccak
            || self.gf128
            || self.gf128_dot
            || self.gf128_mul16
            || self.mul32_8
            || self.ntt_bfly8
            || self.blake3
            || self.uint256
            || self.m31_mul8
            || self.gfb254_mul
            || self.custom_ccs_mask != 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestBytecodeEntry {
    pub micro_pc: u32,
    pub fallthrough_mpc: u32,
    pub branch_mpc: u32,
    pub arch_pc_half: u32,
    pub is_first_uop: bool,
    pub rs1: u8,
    pub rs2: u8,
    pub rd: u8,
    pub imm: u64,
    pub flags: u32,
    pub shift_op: GuestShiftOp,
    pub shift_amt: u8,
    pub store_kind: GuestStoreKind,
}

impl GuestBytecodeEntry {
    #[inline]
    pub fn arch_first_u32(&self) -> u32 {
        (self.arch_pc_half & 0x7f_ffff) | ((self.is_first_uop as u32) << 31)
    }

    #[inline]
    pub fn meta_lo_word(&self) -> u64 {
        (self.micro_pc as u64) | ((self.fallthrough_mpc as u64) << 32)
    }

    #[inline]
    pub fn meta_hi_word(&self) -> u64 {
        (self.branch_mpc as u64) | ((self.arch_first_u32() as u64) << 32)
    }
}

#[derive(Clone, Debug)]
pub struct GuestPreprocessedRom {
    pub rom_base: u64,
    pub ram_base: u64,
    pub ram_addr_bits: usize,
    pub entry_mpc: u32,
    pub halt_mpc: u32,
    pub trap_mpc: u32,
    pub entries: Vec<GuestBytecodeEntry>,
    pub rom_addr_bits: usize,
    pub precompile_cfg: GuestPrecompileConfig,
    pub has_dma_ops: bool,
    pub dma_ops: Vec<(u32, u16)>,
    pub custom_ccs_specs: Vec<crate::ccs::GuestDualCcsSpec>,
    pub ccs_specs_digest: [u8; 32],
}

impl GuestPreprocessedRom {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.ram_addr_bits == 0 || self.ram_addr_bits > 28 || self.ram_addr_bits % 4 != 0 {
            return Err("ram_addr_bits must be a multiple of 4 in 4..=28");
        }
        if self.rom_addr_bits < 4 || self.rom_addr_bits > 24 {
            return Err("rom_addr_bits must be in 4..=24");
        }
        let full_len = 1usize << self.rom_addr_bits;
        if self.entries.len() > full_len {
            return Err("rom entries length exceeds 2^rom_addr_bits");
        }
        if self.has_dma_ops == self.dma_ops.is_empty() {
            return Err("non-canonical has_dma_ops vs sparse dma_ops");
        }
        let mut prev_idx: Option<u32> = None;
        for &(idx, op) in &self.dma_ops {
            if (idx as usize) >= full_len || op == 0 {
                return Err("invalid sparse dma_ops entry");
            }
            if let Some(p) = prev_idx {
                if idx <= p {
                    return Err("dma_ops indices not strictly increasing");
                }
            }
            prev_idx = Some(idx);
            let tag = (op >> 8) as u64;
            let is_out = ((op >> 7) & 1) != 0;
            let beat = (op & 0x7f) as u8;
            if tag == crate::bus::TAG_HINT {
                if !is_out || beat > 1 {
                    return Err("invalid TAG_HINT dma_op encoding");
                }
                if op == crate::r1cs::DMA_OP_HINT_LEN {
                    let e = self.rom_entry_padded(idx as usize);
                    if e.rd != 45 || (e.flags & (1u32 << F_RD_MULDIV)) == 0 {
                        return Err("DMA_OP_HINT_LEN must write solely to REG_HINT_REM");
                    }
                }
            } else {
                if tag >= 32 {
                    return Err("dma_op precompile tag out of bounds");
                }
                let limit = if is_out { 32u8 } else { 66u8 };
                if beat >= limit {
                    return Err("dma_op beat index out of bounds");
                }
            }
        }
        if self.rom_base % 2 != 0 {
            return Err("rom_base must be 2-byte aligned");
        }
        let ram_bytes = 1u64 << (self.ram_addr_bits + 3);
        if self.ram_base & (ram_bytes - 1) != 0 {
            return Err("ram_base must be aligned to RAM byte size");
        }
        if (self.entry_mpc as usize) >= full_len
            || (self.halt_mpc as usize) >= full_len
            || (self.trap_mpc as usize) >= full_len
        {
            return Err("entry/halt/trap mpc out of ROM bounds");
        }
        if self.halt_mpc == self.trap_mpc {
            return Err("halt_mpc must differ from trap_mpc");
        }
        const MASK_ALU_A: u32 =
            (1u32 << crate::r1cs::F_A_RS1) | (1u32 << crate::r1cs::F_A_EQ);
        const MASK_ALU_B: u32 = (1u32 << crate::r1cs::F_B_RS2)
            | (1u32 << crate::r1cs::F_B_NOT_RS2)
            | (1u32 << crate::r1cs::F_B_IMM)
            | (1u32 << crate::r1cs::F_B_NOT_IMM);
        const MASK_SEXT: u32 = (1u32 << crate::r1cs::F_SEXT_W32)
            | (1u32 << crate::r1cs::F_SEXT_W16)
            | (1u32 << crate::r1cs::F_SEXT_W8);
        const MASK_BR_DIRECT: u32 = (1u32 << crate::r1cs::F_BR_CARRY)
            | (1u32 << crate::r1cs::F_BR_NOT_CARRY)
            | (1u32 << crate::r1cs::F_BR_LTS)
            | (1u32 << crate::r1cs::F_BR_GES)
            | (1u32 << crate::r1cs::F_IS_JAL);
        const MASK_BR_JMP: u32 = MASK_BR_DIRECT | (1u32 << crate::r1cs::F_IS_JALR);
        const MASK_RD: u32 = (1u32 << crate::r1cs::F_RD_SUM)
            | (1u32 << crate::r1cs::F_RD_SUMW)
            | (1u32 << crate::r1cs::F_RD_AND)
            | (1u32 << crate::r1cs::F_RD_XOR)
            | (1u32 << crate::r1cs::F_RD_OR)
            | (1u32 << crate::r1cs::F_RD_LTU)
            | (1u32 << crate::r1cs::F_RD_LTS)
            | (1u32 << crate::r1cs::F_RD_SHIFT)
            | (1u32 << crate::r1cs::F_RD_COND_SHIFT)
            | (1u32 << crate::r1cs::F_RD_IMM)
            | (1u32 << crate::r1cs::F_RD_LD)
            | (1u32 << crate::r1cs::F_RD_LW)
            | (1u32 << crate::r1cs::F_RD_LH)
            | (1u32 << crate::r1cs::F_RD_LB)
            | (1u32 << F_RD_MULDIV);

        for (idx, e) in self.entries.iter().enumerate() {
            if e.micro_pc != idx as u32 {
                return Err("rom entry micro_pc does not match table index");
            }
            if e.arch_pc_half >= (1u32 << 23) {
                return Err("rom entry arch_pc_half exceeds 23 bits");
            }
            if (e.fallthrough_mpc as usize) >= full_len {
                return Err("rom entry fallthrough_mpc out of ROM bounds");
            }
            if e.rs1 >= 64 || e.rs2 >= 64 || e.rd >= 64 {
                return Err("rom entry register index out of bounds");
            }
            if (e.flags & MASK_RD).count_ones() > 1 {
                return Err("rom entry enables multiple mutually exclusive RD write flags");
            }
            if e.rd == 0 && (e.flags & MASK_RD) != 0 {
                return Err("rom entry targets x0 with active RD write flag");
            }
            if (e.flags & MASK_ALU_A).count_ones() > 1
                || (e.flags & MASK_ALU_B).count_ones() > 1
                || (e.flags & MASK_SEXT).count_ones() > 1
                || (e.flags & MASK_BR_JMP).count_ones() > 1
            {
                return Err("rom entry enables multiple mutually exclusive ALU/SEXT/branch flags");
            }
            if (e.flags & MASK_BR_DIRECT) != 0 && (e.branch_mpc as usize) >= full_len {
                return Err("rom entry branch_mpc out of ROM bounds");
            }
            if e.store_kind != GuestStoreKind::None
                && (e.flags & (1u32 << crate::r1cs::F_IS_MEM)) == 0
            {
                return Err("rom entry sets store_kind without F_IS_MEM");
            }
            if (e.flags & (1u32 << crate::r1cs::F_IS_MEM)) != 0 && (e.flags & MASK_BR_JMP) != 0 {
                return Err("rom entry combines F_IS_MEM with branch/jump flag");
            }
        }
        for &terminal_mpc in &[self.halt_mpc, self.trap_mpc] {
            let te = self.rom_entry_padded(terminal_mpc as usize);
            if te.fallthrough_mpc != terminal_mpc
                || te.flags != 0
                || te.rd != 0
                || te.shift_op != GuestShiftOp::None
                || te.store_kind != GuestStoreKind::None
                || self.dma_op(terminal_mpc) != 0
            {
                return Err("halt_mpc/trap_mpc must be side-effect-free self-loops");
            }
        }
        Ok(())
    }

    #[inline]
    pub fn dma_op(&self, mpc: u32) -> u16 {
        self.dma_ops
            .binary_search_by_key(&mpc, |&(k, _)| k)
            .map_or(0, |i| self.dma_ops[i].1)
    }

    #[inline]
    pub fn uses_muldiv(&self) -> bool {
        let mask = 1u32 << F_RD_MULDIV;
        self.entries
            .iter()
            .enumerate()
            .any(|(i, e)| (e.flags & mask) != 0 && self.dma_op(i as u32) == 0)
    }

    #[inline]
    pub fn uses_precompiles(&self) -> bool {
        self.precompile_cfg.any_crypto()
    }

    #[inline]
    pub fn uses_bus_aux(&self) -> bool {
        self.uses_muldiv() || self.precompile_cfg.any()
    }

    #[inline]
    pub fn rom_entry_padded(&self, k: usize) -> GuestBytecodeEntry {
        if k < self.entries.len() {
            self.entries[k]
        } else {
            GuestBytecodeEntry {
                micro_pc: k as u32,
                fallthrough_mpc: self.trap_mpc,
                branch_mpc: 0,
                arch_pc_half: 0,
                is_first_uop: false,
                rs1: 0,
                rs2: 0,
                rd: 0,
                imm: 0,
                flags: 0,
                shift_op: GuestShiftOp::None,
                shift_amt: 0,
                store_kind: GuestStoreKind::None,
            }
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GuestSparseInitialRam {
    pub entries: Vec<(u32, u64)>,
}

impl GuestSparseInitialRam {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn validate(&self, ram_addr_bits: usize) -> Result<(), &'static str> {
        let limit = 1u64 << ram_addr_bits;
        let mut prev: Option<u32> = None;
        for &(idx, w) in &self.entries {
            if w == 0 {
                return Err("SparseInitialRam must not contain zero words");
            }
            if (idx as u64) >= limit {
                return Err("SparseInitialRam index exceeds 2^ram_addr_bits");
            }
            if let Some(p) = prev {
                if idx <= p {
                    return Err("SparseInitialRam entries must be strictly ascending");
                }
            }
            prev = Some(idx);
        }
        Ok(())
    }
}

// ============================================================================
// Magnetar Proof Component Types
// ============================================================================

#[derive(Clone, Debug)]
pub struct GuestVirtualSpartanProof {
    pub s1_row_proof: GuestSumcheckProof,
    pub s2_row_proof: GuestSumcheckProof,
    pub cyc_proof: GuestSumcheckProof,
    pub cyc_evals: [GuestGf128; 5],
    pub inner_bit_proof: GuestSumcheckProof,
    pub seg_evals: [GuestGf128; 15],
    pub bc_flags_eval: GuestGf128,
    pub ram_addr_eval: GuestGf128,
    pub bus_aux_eval: Option<GuestGf128>,
    pub bc_meta_hi_eval: GuestGf128,
    pub pc_cont_proof: GuestSumcheckProof,
    pub pc_cont_evals: [GuestGf128; 5],
    pub pc_shift_proof: GuestSumcheckProof,
    pub pc_shift_evals: [GuestGf128; 2],
}

#[derive(Clone, Debug)]
pub struct GuestOneHotProof {
    pub collision_proof: GuestSumcheckProof,
    pub evals_at_r: Vec<GuestGf128>,
    pub evals_at_r_prime: Vec<GuestGf128>,
    pub row_sum_proof: GuestSumcheckProof,
    pub evals_at_rho: Vec<GuestGf128>,
}

#[derive(Clone, Debug)]
pub struct GuestAddrVirtProof {
    pub sumcheck: GuestSumcheckProof,
    pub comp_evals: Vec<GuestGf128>,
}

#[derive(Clone, Debug)]
pub struct GuestAddrBitsProof {
    pub sumcheck: GuestSumcheckProof,
    pub comp_evals: Vec<GuestGf128>,
}

#[derive(Clone, Debug)]
pub struct GuestBinaryTwistProof {
    pub inc_at_rcyc: Option<GuestGf128>,
    pub rw_cyc_proof: GuestSumcheckProof,
    pub rw_addr_proof: GuestSumcheckProof,
    pub rw_port_evals: Vec<GuestGf128>,
    pub rw_val_eval: GuestGf128,
    pub val_eval_proof: GuestSumcheckProof,
    pub val_wa_eval: GuestGf128,
    pub val_inc_eval: GuestGf128,
    pub port_virt_proof: GuestAddrVirtProof,
    pub onehot_proof: GuestOneHotProof,
}

#[derive(Clone, Debug)]
pub struct GuestBinaryShoutProof {
    pub read_proof: GuestSumcheckProof,
    pub group_fetch_evals: Vec<GuestGf128>,
    pub addr_virt_proof: GuestAddrVirtProof,
    pub onehot_proof: GuestOneHotProof,
}

#[derive(Clone, Debug)]
pub struct GuestShiftRouterProof {
    pub stage1_proof: GuestSumcheckProof,
    pub stage1_a_eval: GuestGf128,
    pub stage2_proof: GuestSumcheckProof,
    pub stage2_evals: [GuestGf128; 3],
}

#[derive(Clone, Debug)]
pub struct GuestStoreRouterProof {
    pub inc_ram_eval: GuestGf128,
    pub stage1_proof: GuestSumcheckProof,
    pub stage1_a_eval: GuestGf128,
    pub stage2_proof: GuestSumcheckProof,
    pub stage2_evals: [GuestGf128; 6],
}

#[derive(Clone, Debug)]
pub struct GuestMulDivProof {
    pub log_rows: usize,
    pub s1_row_proof: GuestSumcheckProof,
    pub s2_row_proof: GuestSumcheckProof,
    pub cyc_proof: GuestSumcheckProof,
    pub cyc_evals: [GuestGf128; 5],
    pub inner_col_proof: GuestSumcheckProof,
    pub row_w_eval: GuestGf128,
    pub gp_proof: GuestGrandProductProof,
    pub leaf_proof: GuestBusLeafProof,
    pub bus_col_proof: GuestSumcheckProof,
    pub bus_col_eval: GuestGf128,
}

#[derive(Clone, Debug)]
pub struct GuestMagnetarMulDivProof {
    pub cpu_gp_proof: GuestGrandProductProof,
    pub cpu_leaf_proof: GuestBusLeafProof,
    pub cpu_words: [GuestGf128; 3],
    pub cpu_op_eval: GuestGf128,
    pub muldiv_proof: GuestMulDivProof,
}

#[derive(Clone, Debug)]
pub struct GuestCoprocBusHalfProof {
    pub gp_proof: GuestGrandProductProof,
    pub leaf_proof: GuestBusLeafProof,
    pub bus_col_proof: GuestSumcheckProof,
    pub bus_col_eval: GuestGf128,
}

#[derive(Clone, Debug)]
pub struct GuestCoprocProof {
    pub log_rows: usize,
    pub s1_row_proof: Option<GuestSumcheckProof>,
    pub s2_row_proof: Option<GuestSumcheckProof>,
    pub cyc_proof: GuestSumcheckProof,
    pub cyc_evals: [GuestGf128; 5],
    pub inner_col_proof: GuestSumcheckProof,
    pub row_w_eval: GuestGf128,
    pub in_bus: GuestCoprocBusHalfProof,
    pub out_bus: GuestCoprocBusHalfProof,
}

#[derive(Clone, Debug)]
pub struct GuestMagnetarPrecompilesProof {
    pub cpu_in_gp: GuestGrandProductProof,
    pub cpu_in_leaf: GuestBusLeafProof,
    pub cpu_in_words: [GuestGf128; 2],
    pub cpu_in_tag_eval: GuestGf128,
    pub cpu_in_beat_eval: GuestGf128,

    pub cpu_out_gp: GuestGrandProductProof,
    pub cpu_out_leaf: GuestBusLeafProof,
    pub cpu_out_words: [GuestGf128; 2],
    pub cpu_out_tag_eval: GuestGf128,
    pub cpu_out_beat_eval: GuestGf128,

    pub sha256_proof: Option<GuestCoprocProof>,
    pub keccak_proof: Option<GuestCoprocProof>,
    pub gf128_proof: Option<GuestCoprocProof>,
    pub gf128_dot_proof: Option<GuestCoprocProof>,
    pub gf128_mul16_proof: Option<GuestCoprocProof>,
    pub mul32_8_proof: Option<GuestCoprocProof>,
    pub ntt_bfly8_proof: Option<GuestCoprocProof>,
    pub blake3_proof: Option<GuestCoprocProof>,
    pub uint256_proof: Option<GuestCoprocProof>,
    pub m31_mul8_proof: Option<GuestCoprocProof>,
    pub gfb254_mul_proof: Option<GuestCoprocProof>,
    pub custom_ccs_proofs: Vec<(u8, crate::ccs::GuestCcsCoprocProof)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestCommittedRomHeader {
    pub rom_base: u64,
    pub ram_base: u64,
    pub ram_addr_bits: usize,
    pub entry_mpc: u32,
    pub halt_mpc: u32,
    pub trap_mpc: u32,
    pub rom_addr_bits: usize,
    pub precompile_cfg: GuestPrecompileConfig,
    pub uses_muldiv: bool,
    pub rom_commitment: GuestLigeritoCommitment,
    pub ccs_specs_digest: [u8; 32],
    pub custom_ccs_specs: Vec<crate::ccs::GuestDualCcsSpec>,
}

impl GuestCommittedRomHeader {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.ram_addr_bits == 0 || self.ram_addr_bits > 28 || self.ram_addr_bits % 4 != 0 {
            return Err("ram_addr_bits must be a multiple of 4 in 4..=28");
        }
        if self.rom_addr_bits < 4 || self.rom_addr_bits > 24 {
            return Err("rom_addr_bits must be in 4..=24");
        }
        if self.rom_base % 2 != 0 {
            return Err("rom_base must be 2-byte aligned");
        }
        let ram_bytes = 1u64 << (self.ram_addr_bits + 3);
        if self.ram_base & (ram_bytes - 1) != 0 {
            return Err("ram_base must be aligned to RAM byte size");
        }
        let full_len = 1usize << self.rom_addr_bits;
        if (self.entry_mpc as usize) >= full_len
            || (self.halt_mpc as usize) >= full_len
            || (self.trap_mpc as usize) >= full_len
        {
            return Err("entry/halt/trap mpc out of ROM bounds");
        }
        if self.halt_mpc == self.trap_mpc {
            return Err("halt_mpc must differ from trap_mpc");
        }
        let bc_addr_bits = ((self.rom_addr_bits.max(4) + 3) / 4) * 4;
        let expected_packed_log_len = (bc_addr_bits + crate::vm_verify::ROM_ROW_LOG_BITS) - 7;
        if self.rom_commitment.log_size != expected_packed_log_len {
            return Err("rom_commitment log_size mismatch");
        }
        Ok(())
    }

    #[inline]
    pub fn uses_precompiles(&self) -> bool {
        self.precompile_cfg.any_crypto()
    }

    #[inline]
    pub fn uses_bus_aux(&self) -> bool {
        self.uses_muldiv || self.precompile_cfg.any()
    }
}

#[derive(Clone, Debug)]
pub struct GuestRomOpeningProof {
    pub col_sumcheck: GuestSumcheckProof,
    pub rom_point_eval: GuestGf128,
    pub mosaic_proof: GuestMosaicProof,
}

#[derive(Clone, Debug)]
pub struct GuestMagnetarProof {
    pub log_cycles: usize,
    pub commitment: GuestLigeritoCommitment,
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
    pub mosaic_proof: GuestMosaicProof,
}

#[derive(Clone, Debug)]
pub struct GuestDeltaLinkProof {
    pub delta_eval: GuestGf128,
    pub sumcheck: GuestSumcheckProof,
    pub wa_eval: GuestGf128,
    pub inc_eval: GuestGf128,
    pub addr_virt_proof: GuestAddrVirtProof,
}

#[cfg(feature = "nonzk")]
#[derive(Clone, Debug)]
pub struct GuestCommittedProof {
    pub proof: GuestMagnetarProof,
    pub end_regs: [u64; 64],
    pub reg_end_link: GuestDeltaLinkProof,
}

#[cfg(feature = "nonzk")]
impl GuestCommittedProof {
    pub fn public_io_digest(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for i in 0..4 {
            out[i * 8..(i + 1) * 8].copy_from_slice(&self.end_regs[36 + i].to_le_bytes());
        }
        out
    }
}

#[cfg(feature = "zk")]
#[derive(Clone, Debug)]
pub struct GuestCommittedZkProof {
    pub proof: crate::zk::GuestMagnetarZkProof,
    pub pub_out_words: [u64; 4],
    pub reg_end_link: GuestDeltaLinkProof,
}

#[cfg(feature = "zk")]
impl GuestCommittedZkProof {
    #[inline(never)]
    pub fn public_io_digest(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, w) in self.pub_out_words.iter().enumerate() {
            out[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecursionStatement {
    pub verifier_rom_digest: [u8; 32],
    pub verifier_init_ram_digest: [u8; 32],
    pub app_rom_digest: [u8; 32],
    pub app_init_ram_digest: [u8; 32],
    pub folded_io_digest: [u8; 32],
    pub num_verified_proofs: u64,
    pub recursion_depth: u64,
}

impl RecursionStatement {
    pub const ZERO: Self = Self {
        verifier_rom_digest: [0u8; 32],
        verifier_init_ram_digest: [0u8; 32],
        app_rom_digest: [0u8; 32],
        app_init_ram_digest: [0u8; 32],
        folded_io_digest: [0u8; 32],
        num_verified_proofs: 0,
        recursion_depth: 0,
    };

    #[inline(never)]
    pub fn digest(&self) -> [u8; 32] {
        let mut h = GuestSha256::new();
        h.update(b"magnetar-rec-stmt-v1");
        h.update(&self.verifier_rom_digest);
        h.update(&self.verifier_init_ram_digest);
        h.update(&self.app_rom_digest);
        h.update(&self.app_init_ram_digest);
        h.update(&self.folded_io_digest);
        h.update(&self.num_verified_proofs.to_le_bytes());
        h.update(&self.recursion_depth.to_le_bytes());
        h.finalize()
    }

    #[inline(never)]
    pub fn fold_io_digests(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
        let mut h = GuestSha256::new();
        h.update(b"magnetar-rec-fold-v1");
        h.update(left);
        h.update(right);
        h.finalize()
    }
}

#[derive(Clone, Debug)]
pub enum RecursionInput {
    #[cfg(feature = "nonzk")]
    WrapLeaf {
        verifier_rom_digest: [u8; 32],
        verifier_init_ram_digest: [u8; 32],
        app_rom: alloc::boxed::Box<GuestPreprocessedRom>,
        app_init_ram: GuestSparseInitialRam,
        leaf_proof: alloc::boxed::Box<GuestCommittedProof>,
    },
    #[cfg(feature = "nonzk")]
    MergeTwo {
        verifier_rom_hdr: GuestCommittedRomHeader,
        verifier_init_ram: GuestSparseInitialRam,
        left_stmt: RecursionStatement,
        left_proof: alloc::boxed::Box<GuestCommittedProof>,
        right_stmt: RecursionStatement,
        right_proof: alloc::boxed::Box<GuestCommittedProof>,
    },
    #[cfg(feature = "nonzk")]
    StepIvc {
        verifier_rom_hdr: GuestCommittedRomHeader,
        verifier_init_ram: GuestSparseInitialRam,
        prev_stmt: RecursionStatement,
        prev_proof: alloc::boxed::Box<GuestCommittedProof>,
        app_rom: alloc::boxed::Box<GuestPreprocessedRom>,
        app_init_ram: GuestSparseInitialRam,
        leaf_proof: alloc::boxed::Box<GuestCommittedProof>,
    },
    #[cfg(feature = "nonzk")]
    WrapLeafCommittedRom {
        verifier_rom_digest: [u8; 32],
        verifier_init_ram_digest: [u8; 32],
        app_rom_hdr: GuestCommittedRomHeader,
        app_init_ram: GuestSparseInitialRam,
        leaf_proof: alloc::boxed::Box<GuestCommittedProof>,
    },
    #[cfg(feature = "nonzk")]
    StepIvcCommittedRom {
        verifier_rom_hdr: GuestCommittedRomHeader,
        verifier_init_ram: GuestSparseInitialRam,
        prev_stmt: RecursionStatement,
        prev_proof: alloc::boxed::Box<GuestCommittedProof>,
        app_rom_hdr: GuestCommittedRomHeader,
        app_init_ram: GuestSparseInitialRam,
        leaf_proof: alloc::boxed::Box<GuestCommittedProof>,
    },
    #[cfg(feature = "zk")]
    WrapLeafZk {
        verifier_rom_digest: [u8; 32],
        verifier_init_ram_digest: [u8; 32],
        app_rom: alloc::boxed::Box<GuestPreprocessedRom>,
        app_init_ram: GuestSparseInitialRam,
        leaf_proof: alloc::boxed::Box<GuestCommittedZkProof>,
    },
    #[cfg(feature = "zk")]
    WrapLeafZkCommittedRom {
        verifier_rom_digest: [u8; 32],
        verifier_init_ram_digest: [u8; 32],
        app_rom_hdr: GuestCommittedRomHeader,
        app_init_ram: GuestSparseInitialRam,
        leaf_proof: alloc::boxed::Box<GuestCommittedZkProof>,
    },
    #[cfg(feature = "zk")]
    MergeTwoZk {
        verifier_rom_hdr: GuestCommittedRomHeader,
        verifier_init_ram: GuestSparseInitialRam,
        left_stmt: RecursionStatement,
        left_proof: alloc::boxed::Box<GuestCommittedZkProof>,
        right_stmt: RecursionStatement,
        right_proof: alloc::boxed::Box<GuestCommittedZkProof>,
    },
    #[cfg(feature = "zk")]
    StepIvcZk {
        verifier_rom_hdr: GuestCommittedRomHeader,
        verifier_init_ram: GuestSparseInitialRam,
        prev_stmt: RecursionStatement,
        prev_proof: alloc::boxed::Box<GuestCommittedZkProof>,
        app_rom: alloc::boxed::Box<GuestPreprocessedRom>,
        app_init_ram: GuestSparseInitialRam,
        leaf_proof: alloc::boxed::Box<GuestCommittedZkProof>,
    },
    #[cfg(feature = "zk")]
    StepIvcZkCommittedRom {
        verifier_rom_hdr: GuestCommittedRomHeader,
        verifier_init_ram: GuestSparseInitialRam,
        prev_stmt: RecursionStatement,
        prev_proof: alloc::boxed::Box<GuestCommittedZkProof>,
        app_rom_hdr: GuestCommittedRomHeader,
        app_init_ram: GuestSparseInitialRam,
        leaf_proof: alloc::boxed::Box<GuestCommittedZkProof>,
    },
}

// Re-export helper from r1cs for convenience
#[inline]
pub fn entry_dma_is_non_hint(rom: &GuestPreprocessedRom, mpc: u32) -> Option<(u64, bool, u8)> {
    decode_dma_op(rom.dma_op(mpc))
}

// ============================================================================
// Bounds-Checked Canonical LE Binary Wire Decoder
// ============================================================================

const MAX_VEC_ELEMS: usize = 1 << 20;

enum WireSource<'a> {
    Slice(&'a [u8]),
    #[cfg(target_arch = "riscv64")]
    Hint {
        total_len: usize,
        words_rem: usize,
        buf: [u64; 16],
        buf_pos: usize,
        buf_len: usize,
    },
}

pub struct WireReader<'a> {
    src: WireSource<'a>,
    pos: usize,
    pub(crate) err: Option<&'static str>,
}

impl<'a> WireReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            src: WireSource::Slice(data),
            pos: 0,
            err: None,
        }
    }

    #[cfg(target_arch = "riscv64")]
    pub fn from_hint(total_len: usize) -> Self {
        Self {
            src: WireSource::Hint {
                total_len,
                words_rem: (total_len + 7) >> 3,
                buf: [0u64; 16],
                buf_pos: 0,
                buf_len: 0,
            },
            pos: 0,
            err: None,
        }
    }

    #[inline(always)]
    fn total_len(&self) -> usize {
        match self.src {
            WireSource::Slice(d) => d.len(),
            #[cfg(target_arch = "riscv64")]
            WireSource::Hint { total_len, .. } => total_len,
        }
    }

    pub fn remaining(&self) -> usize {
        self.total_len().saturating_sub(self.pos)
    }

    #[inline(never)]
    pub(crate) fn set_err(&mut self, msg: &'static str) {
        if self.err.is_none() {
            self.err = Some(msg);
        }
    }

    #[inline(never)]
    pub fn finish(&self) -> Result<(), &'static str> {
        if let Some(e) = self.err {
            return Err(e);
        }
        if self.pos != self.total_len() {
            return Err("trailing bytes in wire stream");
        }
        Ok(())
    }

    #[inline(never)]
    fn check_avail(&mut self, n: usize) -> Option<usize> {
        if self.err.is_some() {
            return None;
        }
        match self.pos.checked_add(n) {
            Some(e) if e <= self.total_len() => Some(e),
            _ => {
                self.set_err("unexpected EOF in wire stream");
                None
            }
        }
    }

    #[inline(never)]
    fn read_bytes_into(&mut self, dst: *mut u8, n: usize) -> bool {
        let Some(end) = self.check_avail(n) else {
            return false;
        };
        if n == 0 {
            return true;
        }
        match &mut self.src {
            WireSource::Slice(data) => {
                unsafe {
                    core::ptr::copy_nonoverlapping(data.as_ptr().add(self.pos), dst, n);
                }
                self.pos = end;
                true
            }
            #[cfg(target_arch = "riscv64")]
            WireSource::Hint {
                words_rem,
                buf,
                buf_pos,
                buf_len,
                ..
            } => {
                let mut done = 0usize;
                if *buf_pos < *buf_len {
                    let take = (*buf_len - *buf_pos).min(n);
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            (buf.as_ptr() as *const u8).add(*buf_pos),
                            dst,
                            take,
                        );
                    }
                    *buf_pos += take;
                    done += take;
                }
                while n - done >= 128 && *words_rem >= 16 {
                    let out_ptr = unsafe { dst.add(done) };
                    if (out_ptr as usize) & 7 != 0 {
                        break;
                    }
                    unsafe {
                        crate::sys_hint_read16_ptr(out_ptr as *mut u64);
                    }
                    *words_rem -= 16;
                    done += 128;
                }
                while done < n {
                    if *words_rem >= 16 {
                        unsafe {
                            crate::sys_hint_read16_ptr(buf.as_mut_ptr());
                        }
                        *words_rem -= 16;
                        *buf_len = 128;
                    } else {
                        buf[0] = crate::sys_hint_read();
                        *words_rem -= 1;
                        *buf_len = 8;
                    }
                    let take = (*buf_len).min(n - done);
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            buf.as_ptr() as *const u8,
                            dst.add(done),
                            take,
                        );
                    }
                    *buf_pos = take;
                    done += take;
                }
                self.pos = end;
                true
            }
        }
    }

    #[inline(never)]
    pub fn read_u8(&mut self) -> u8 {
        let mut b = 0u8;
        self.read_bytes_into(&mut b, 1);
        b
    }

    #[inline(never)]
    pub fn read_bool(&mut self) -> bool {
        match self.read_u8() {
            0 => false,
            1 => true,
            _ => {
                self.set_err("invalid bool byte");
                false
            }
        }
    }

    #[inline(never)]
    pub fn read_u16(&mut self) -> u16 {
        let mut b = [0u8; 2];
        self.read_bytes_into(b.as_mut_ptr(), 2);
        u16::from_le_bytes(b)
    }

    #[inline(never)]
    pub fn read_u32(&mut self) -> u32 {
        let mut b = [0u8; 4];
        self.read_bytes_into(b.as_mut_ptr(), 4);
        u32::from_le_bytes(b)
    }

    #[inline(never)]
    pub fn read_u64(&mut self) -> u64 {
        let mut b = [0u8; 8];
        self.read_bytes_into(b.as_mut_ptr(), 8);
        u64::from_le_bytes(b)
    }

    #[inline(always)]
    pub fn read_usize(&mut self) -> usize {
        self.read_u32() as usize
    }

    #[inline(never)]
    pub fn read_count_shift(&mut self, max: usize, elem_shift: u32) -> usize {
        let c = self.read_usize();
        if self.err.is_some() {
            return 0;
        }
        if c > max || c > (self.remaining() >> elem_shift) {
            self.set_err("wire vector length exceeds bound or remaining buffer");
            return 0;
        }
        c
    }

    #[inline(never)]
    pub fn read_count_min_bytes(&mut self, max: usize, min_elem_bytes: usize) -> usize {
        let c = self.read_usize();
        if self.err.is_some() {
            return 0;
        }
        let step = min_elem_bytes.max(1);
        if c > max || c.saturating_mul(step) > self.remaining() {
            self.set_err("wire vector length exceeds bound or remaining buffer");
            return 0;
        }
        c
    }

    #[inline(always)]
    pub fn read_count(&mut self, max: usize) -> usize {
        self.read_count_shift(max, 2)
    }

    #[inline(never)]
    pub fn read_hash(&mut self) -> Hash {
        let mut out = [0u8; 32];
        self.read_bytes_into(out.as_mut_ptr(), 32);
        out
    }

    #[inline(never)]
    pub fn read_gf128(&mut self) -> GuestGf128 {
        let mut out = [0u64; 2];
        self.read_bytes_into(out.as_mut_ptr() as *mut u8, 16);
        GuestGf128([out[0].to_le(), out[1].to_le()])
    }

    #[inline(never)]
    pub fn align_to_8(&mut self) {
        let rem = (8 - (self.pos & 7)) & 7;
        if rem > 0 {
            let mut pad = [0u8; 8];
            if self.read_bytes_into(pad.as_mut_ptr(), rem) {
                for &b in &pad[..rem] {
                    if b != 0 {
                        self.set_err("non-zero alignment padding in wire stream");
                        return;
                    }
                }
            }
        }
    }

    #[inline(never)]
    pub fn read_usize_vec(&mut self) -> Vec<usize> {
        let n = self.read_count_shift(MAX_VEC_ELEMS, 2);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            if self.err.is_some() {
                break;
            }
            out.push(self.read_usize());
        }
        out
    }

    #[inline(never)]
    pub fn read_hash_vec(&mut self) -> Vec<Hash> {
        let n = self.read_count_shift(MAX_VEC_ELEMS, 5);
        self.align_to_8();
        let mut out = Vec::with_capacity(n);
        if n > 0 && self.read_bytes_into(out.as_mut_ptr() as *mut u8, n * 32) {
            unsafe { out.set_len(n) };
        }
        out
    }

    #[inline(never)]
    pub fn read_gf128_vec(&mut self) -> Vec<GuestGf128> {
        let n = self.read_count_shift(MAX_VEC_ELEMS, 4);
        self.align_to_8();
        let mut out: Vec<GuestGf128> = Vec::with_capacity(n);
        if n > 0 && self.read_bytes_into(out.as_mut_ptr() as *mut u8, n * 16) {
            unsafe {
                out.set_len(n);
            }
            #[cfg(not(target_endian = "little"))]
            for slot in &mut out {
                slot.0[0] = slot.0[0].to_le();
                slot.0[1] = slot.0[1].to_le();
            }
        }
        out
    }

    #[inline(never)]
    pub fn read_gf128_into(&mut self, dst: &mut [GuestGf128]) {
        let n = dst.len();
        if n == 0 {
            return;
        }
        if self.read_bytes_into(dst.as_mut_ptr() as *mut u8, n * 16) {
            #[cfg(not(target_endian = "little"))]
            for slot in dst {
                slot.0[0] = slot.0[0].to_le();
                slot.0[1] = slot.0[1].to_le();
            }
        }
    }

    #[inline(always)]
    pub fn read_gf128_array<const N: usize>(&mut self) -> [GuestGf128; N] {
        let mut out = [GuestGf128::ZERO; N];
        self.read_gf128_into(&mut out);
        out
    }

    #[inline(never)]
    pub fn read_opt_sumcheck(&mut self) -> Option<GuestSumcheckProof> {
        if self.read_bool() {
            Some(read_sumcheck(self))
        } else {
            None
        }
    }

    #[inline(never)]
    fn read_opt_coproc(&mut self) -> Option<GuestCoprocProof> {
        if self.read_bool() {
            Some(read_coproc(self))
        } else {
            None
        }
    }

    #[inline(never)]
    pub fn read_opt_gf128(&mut self) -> Option<GuestGf128> {
        if self.read_bool() {
            Some(self.read_gf128())
        } else {
            None
        }
    }
}

#[inline(never)]
pub(crate) fn read_sumcheck(r: &mut WireReader<'_>) -> GuestSumcheckProof {
    let n = r.read_count(64);
    let mut rounds = Vec::with_capacity(n);
    for _ in 0..n {
        let m = r.read_count(16);
        r.align_to_8();
        let mut coeffs: Vec<GuestGf128> = Vec::with_capacity(m);
        if m > 0 && r.read_bytes_into(coeffs.as_mut_ptr() as *mut u8, m * 16) {
            unsafe {
                coeffs.set_len(m);
            }
            #[cfg(not(target_endian = "little"))]
            for slot in &mut coeffs {
                slot.0[0] = slot.0[0].to_le();
                slot.0[1] = slot.0[1].to_le();
            }
        }
        rounds.push(GuestSumcheckRound { coeffs });
    }
    GuestSumcheckProof { rounds }
}

#[inline(never)]
fn read_merkle_proof(r: &mut WireReader<'_>) -> GuestPrunedMerkleProof {
    let n = r.read_count_shift(1 << 16, 5);
    r.align_to_8();
    let mut siblings = Vec::with_capacity(n);
    if n > 0 && r.read_bytes_into(siblings.as_mut_ptr() as *mut u8, n * 32) {
        unsafe {
            siblings.set_len(n);
        }
    }
    GuestPrunedMerkleProof { siblings }
}

#[inline(never)]
fn read_level_proof(r: &mut WireReader<'_>) -> GuestLevelProof {
    let num_rows = r.read_count_min_bytes(4096, 8);
    let mut opened_rows = Vec::with_capacity(num_rows);
    for _ in 0..num_rows {
        opened_rows.push(r.read_gf128_vec());
    }
    let merkle_proof = read_merkle_proof(r);
    let pow_nonce = r.read_u64();
    GuestLevelProof {
        opened_rows,
        merkle_proof,
        pow_nonce,
    }
}

#[inline(never)]
fn read_ligerito_proof(r: &mut WireReader<'_>) -> GuestLigeritoProof {
    let col_rounds = r.read_count(64);
    let mut col_eval_rounds = Vec::with_capacity(col_rounds);
    for _ in 0..col_rounds {
        col_eval_rounds.push(GuestSumcheckRound {
            coeffs: r.read_gf128_vec(),
        });
    }
    let initial_proof = read_level_proof(r);
    let initial_s = r.read_gf128();
    let n_cm = r.read_count(32);
    let mut recursive_commitments = Vec::with_capacity(n_cm);
    for _ in 0..n_cm {
        recursive_commitments.push(r.read_hash());
    }
    let n_sc = r.read_count(64);
    let mut sumcheck_rounds = Vec::with_capacity(n_sc);
    for _ in 0..n_sc {
        sumcheck_rounds.push(GuestSumcheckRound {
            coeffs: r.read_gf128_vec(),
        });
    }
    let n_rp = r.read_count(32);
    let mut recursive_proofs = Vec::with_capacity(n_rp);
    for _ in 0..n_rp {
        recursive_proofs.push(read_level_proof(r));
    }
    let recursive_s = r.read_gf128_vec();
    let yr = r.read_gf128_vec();
    let final_proof = read_level_proof(r);
    GuestLigeritoProof {
        col_eval_rounds,
        initial_proof,
        initial_s,
        recursive_commitments,
        sumcheck_rounds,
        recursive_proofs,
        recursive_s,
        yr,
        final_proof,
    }
}

#[inline(never)]
pub(crate) fn read_grand_product(r: &mut WireReader<'_>) -> GuestGrandProductProof {
    let log_len = r.read_usize();
    let root_prod = r.read_gf128();
    let l1_0 = r.read_gf128();
    let l1_1 = r.read_gf128();
    let n = r.read_count(32);
    let mut layers = Vec::with_capacity(n);
    for _ in 0..n {
        let sumcheck = read_sumcheck(r);
        let u0 = r.read_gf128();
        let u1 = r.read_gf128();
        layers.push(GuestGkrLayerProof { sumcheck, u0, u1 });
    }
    GuestGrandProductProof {
        log_len,
        root_prod,
        l1_0,
        l1_1,
        layers,
    }
}

#[inline(never)]
pub(crate) fn read_bus_leaf(r: &mut WireReader<'_>) -> GuestBusLeafProof {
    GuestBusLeafProof {
        sumcheck: read_sumcheck(r),
        en_eval: r.read_gf128(),
        h_eval: r.read_gf128(),
    }
}

#[inline(never)]
fn read_onehot(r: &mut WireReader<'_>) -> GuestOneHotProof {
    GuestOneHotProof {
        collision_proof: read_sumcheck(r),
        evals_at_r: r.read_gf128_vec(),
        evals_at_r_prime: r.read_gf128_vec(),
        row_sum_proof: read_sumcheck(r),
        evals_at_rho: r.read_gf128_vec(),
    }
}

#[inline(never)]
pub(crate) fn read_addr_virt(r: &mut WireReader<'_>) -> GuestAddrVirtProof {
    GuestAddrVirtProof {
        sumcheck: read_sumcheck(r),
        comp_evals: r.read_gf128_vec(),
    }
}

#[inline(never)]
fn read_binary_twist(r: &mut WireReader<'_>) -> GuestBinaryTwistProof {
    GuestBinaryTwistProof {
        inc_at_rcyc: r.read_opt_gf128(),
        rw_cyc_proof: read_sumcheck(r),
        rw_addr_proof: read_sumcheck(r),
        rw_port_evals: r.read_gf128_vec(),
        rw_val_eval: r.read_gf128(),
        val_eval_proof: read_sumcheck(r),
        val_wa_eval: r.read_gf128(),
        val_inc_eval: r.read_gf128(),
        port_virt_proof: read_addr_virt(r),
        onehot_proof: read_onehot(r),
    }
}

#[inline(never)]
fn read_coproc_half(r: &mut WireReader<'_>) -> GuestCoprocBusHalfProof {
    GuestCoprocBusHalfProof {
        gp_proof: read_grand_product(r),
        leaf_proof: read_bus_leaf(r),
        bus_col_proof: read_sumcheck(r),
        bus_col_eval: r.read_gf128(),
    }
}

#[inline(never)]
fn read_coproc(r: &mut WireReader<'_>) -> GuestCoprocProof {
    GuestCoprocProof {
        log_rows: r.read_usize(),
        s1_row_proof: r.read_opt_sumcheck(),
        s2_row_proof: r.read_opt_sumcheck(),
        cyc_proof: read_sumcheck(r),
        cyc_evals: r.read_gf128_array::<5>(),
        inner_col_proof: read_sumcheck(r),
        row_w_eval: r.read_gf128(),
        in_bus: read_coproc_half(r),
        out_bus: read_coproc_half(r),
    }
}

#[inline(never)]
fn unpack_rom_entry(
    w0: u64,
    w1: u64,
    w2: u64,
    w3: u64,
    err: &mut Option<&'static str>,
) -> GuestBytecodeEntry {
    let shift_op = match ((w3 >> 50) & 7) as u8 {
        0 => GuestShiftOp::None,
        1 => GuestShiftOp::Sll64,
        2 => GuestShiftOp::Srl64,
        3 => GuestShiftOp::Sra64,
        4 => GuestShiftOp::Sll32,
        5 => GuestShiftOp::Srl32,
        6 => GuestShiftOp::Sra32,
        _ => {
            if err.is_none() {
                *err = Some("invalid ShiftOp");
            }
            GuestShiftOp::None
        }
    };
    let store_kind = match ((w3 >> 59) & 7) as u8 {
        0 => GuestStoreKind::None,
        1 => GuestStoreKind::Sb,
        2 => GuestStoreKind::Sh,
        3 => GuestStoreKind::Sw,
        4 => GuestStoreKind::Sd,
        _ => {
            if err.is_none() {
                *err = Some("invalid StoreKind");
            }
            GuestStoreKind::None
        }
    };
    GuestBytecodeEntry {
        micro_pc: w0 as u32,
        fallthrough_mpc: (w0 >> 32) as u32,
        branch_mpc: w1 as u32,
        arch_pc_half: ((w1 >> 32) & 0x7f_ffff) as u32,
        is_first_uop: (w1 >> 63) != 0,
        rs1: ((w3 >> 32) & 0x3f) as u8,
        rs2: ((w3 >> 38) & 0x3f) as u8,
        rd: ((w3 >> 44) & 0x3f) as u8,
        imm: w2,
        flags: w3 as u32,
        shift_op,
        shift_amt: ((w3 >> 53) & 0x3f) as u8,
        store_kind,
    }
}

#[inline(never)]
pub(crate) fn read_rom_from(r: &mut WireReader<'_>) -> GuestPreprocessedRom {
    let rom_base = r.read_u64();
    let ram_base = r.read_u64();
    let ram_addr_bits = r.read_usize();
    let entry_mpc = r.read_u32();
    let halt_mpc = r.read_u32();
    let trap_mpc = r.read_u32();
    let rom_addr_bits = r.read_usize();
    let n_entries = r.read_count_shift(1 << 24, 5);
    r.align_to_8();
    let mut entries: Vec<GuestBytecodeEntry> = Vec::with_capacity(n_entries);
    if n_entries > 0 {
        let mut local_err = None;
        let mut words = [0u64; 4];
        unsafe {
            let mut dst = entries.as_mut_ptr();
            let mut ok = true;
            for _ in 0..n_entries {
                if !r.read_bytes_into(words.as_mut_ptr() as *mut u8, 32) {
                    ok = false;
                    break;
                }
                dst.write(unpack_rom_entry(
                    words[0].to_le(),
                    words[1].to_le(),
                    words[2].to_le(),
                    words[3].to_le(),
                    &mut local_err,
                ));
                dst = dst.add(1);
            }
            if ok {
                entries.set_len(n_entries);
            }
        }
        if let Some(msg) = local_err {
            r.set_err(msg);
        }
    }
    let precompile_cfg = GuestPrecompileConfig {
        sha256: r.read_bool(),
        keccak: r.read_bool(),
        gf128: r.read_bool(),
        gf128_dot: r.read_bool(),
        gf128_mul16: r.read_bool(),
        mul32_8: r.read_bool(),
        ntt_bfly8: r.read_bool(),
        blake3: r.read_bool(),
        uint256: r.read_bool(),
        m31_mul8: r.read_bool(),
        gfb254_mul: r.read_bool(),
        hint: r.read_bool(),
        custom_ccs_mask: r.read_u16(),
    };
    let (ccs_specs_digest, custom_ccs_specs) = if precompile_cfg.custom_ccs_mask != 0 {
        let dig = r.read_hash();
        let n_specs = r.read_usize();
        let mut specs = Vec::with_capacity(n_specs);
        for _ in 0..n_specs {
            specs.push(crate::ccs::read_dual_ccs_spec(r));
        }
        (dig, specs)
    } else {
        ([0u8; 32], Vec::new())
    };
    let has_dma_ops = r.read_bool();
    let dma_ops = if has_dma_ops {
        let n_dma = r.read_count_min_bytes(1 << 24, 6);
        let mut ops = Vec::with_capacity(n_dma);
        for _ in 0..n_dma {
            if r.err.is_some() {
                break;
            }
            let idx = r.read_u32();
            let op = r.read_u16();
            ops.push((idx, op));
        }
        ops
    } else {
        Vec::new()
    };
    GuestPreprocessedRom {
        rom_base,
        ram_base,
        ram_addr_bits,
        entry_mpc,
        halt_mpc,
        trap_mpc,
        entries,
        rom_addr_bits,
        precompile_cfg,
        has_dma_ops,
        dma_ops,
        custom_ccs_specs,
        ccs_specs_digest,
    }
}

pub fn decode_preprocessed_rom(bytes: &[u8]) -> Result<GuestPreprocessedRom, &'static str> {
    let mut r = WireReader::new(bytes);
    let rom = read_rom_from(&mut r);
    r.finish()?;
    Ok(rom)
}

#[inline(never)]
pub(crate) fn read_sparse_ram_from(r: &mut WireReader<'_>) -> GuestSparseInitialRam {
    let n = r.read_count_min_bytes(MAX_VEC_ELEMS, 12);
    let mut entries = Vec::with_capacity(n);
    for _ in 0..n {
        if r.err.is_some() {
            break;
        }
        let idx = r.read_u32();
        let word = r.read_u64();
        entries.push((idx, word));
    }
    GuestSparseInitialRam { entries }
}

pub fn decode_sparse_initial_ram(bytes: &[u8]) -> Result<GuestSparseInitialRam, &'static str> {
    let mut r = WireReader::new(bytes);
    let ram = read_sparse_ram_from(&mut r);
    r.finish()?;
    Ok(ram)
}

#[inline(never)]
fn read_magnetar_muldiv(r: &mut WireReader<'_>) -> GuestMagnetarMulDivProof {
    GuestMagnetarMulDivProof {
        cpu_gp_proof: read_grand_product(r),
        cpu_leaf_proof: read_bus_leaf(r),
        cpu_words: r.read_gf128_array::<3>(),
        cpu_op_eval: r.read_gf128(),
        muldiv_proof: GuestMulDivProof {
            log_rows: r.read_usize(),
            s1_row_proof: read_sumcheck(r),
            s2_row_proof: read_sumcheck(r),
            cyc_proof: read_sumcheck(r),
            cyc_evals: r.read_gf128_array::<5>(),
            inner_col_proof: read_sumcheck(r),
            row_w_eval: r.read_gf128(),
            gp_proof: read_grand_product(r),
            leaf_proof: read_bus_leaf(r),
            bus_col_proof: read_sumcheck(r),
            bus_col_eval: r.read_gf128(),
        },
    }
}

#[inline(never)]
fn read_magnetar_precompiles(r: &mut WireReader<'_>) -> GuestMagnetarPrecompilesProof {
    GuestMagnetarPrecompilesProof {
        cpu_in_gp: read_grand_product(r),
        cpu_in_leaf: read_bus_leaf(r),
        cpu_in_words: r.read_gf128_array::<2>(),
        cpu_in_tag_eval: r.read_gf128(),
        cpu_in_beat_eval: r.read_gf128(),
        cpu_out_gp: read_grand_product(r),
        cpu_out_leaf: read_bus_leaf(r),
        cpu_out_words: r.read_gf128_array::<2>(),
        cpu_out_tag_eval: r.read_gf128(),
        cpu_out_beat_eval: r.read_gf128(),
        sha256_proof: r.read_opt_coproc(),
        keccak_proof: r.read_opt_coproc(),
        gf128_proof: r.read_opt_coproc(),
        gf128_dot_proof: r.read_opt_coproc(),
        gf128_mul16_proof: r.read_opt_coproc(),
        mul32_8_proof: r.read_opt_coproc(),
        ntt_bfly8_proof: r.read_opt_coproc(),
        blake3_proof: r.read_opt_coproc(),
        uint256_proof: r.read_opt_coproc(),
        m31_mul8_proof: r.read_opt_coproc(),
        gfb254_mul_proof: r.read_opt_coproc(),
        custom_ccs_proofs: {
            let n = r.read_usize();
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                let slot = r.read_u8();
                let cp = crate::ccs::read_ccs_coproc_proof(r);
                out.push((slot, cp));
            }
            out
        },
    }
}

#[inline(never)]
pub(crate) fn read_mosaic_proof(r: &mut WireReader<'_>) -> GuestMosaicProof {
    GuestMosaicProof {
        batch_sumcheck: read_sumcheck(r),
        v_g: r.read_gf128(),
        rs_partials: r.read_gf128_vec(),
        rs_sumcheck: read_sumcheck(r),
        v_star: r.read_gf128(),
        ligerito_proof: read_ligerito_proof(r),
    }
}

#[inline(never)]
fn read_rom_opening(r: &mut WireReader<'_>) -> GuestRomOpeningProof {
    GuestRomOpeningProof {
        col_sumcheck: read_sumcheck(r),
        rom_point_eval: r.read_gf128(),
        mosaic_proof: read_mosaic_proof(r),
    }
}

#[inline(never)]
pub(crate) fn read_committed_rom_header_from(r: &mut WireReader<'_>) -> GuestCommittedRomHeader {
    let rom_base = r.read_u64();
    let ram_base = r.read_u64();
    let ram_addr_bits = r.read_usize();
    let entry_mpc = r.read_u32();
    let halt_mpc = r.read_u32();
    let trap_mpc = r.read_u32();
    let rom_addr_bits = r.read_usize();
    let precompile_cfg = GuestPrecompileConfig {
        sha256: r.read_bool(),
        keccak: r.read_bool(),
        gf128: r.read_bool(),
        gf128_dot: r.read_bool(),
        gf128_mul16: r.read_bool(),
        mul32_8: r.read_bool(),
        ntt_bfly8: r.read_bool(),
        blake3: r.read_bool(),
        uint256: r.read_bool(),
        m31_mul8: r.read_bool(),
        gfb254_mul: r.read_bool(),
        hint: r.read_bool(),
        custom_ccs_mask: r.read_u16(),
    };
    let uses_muldiv = r.read_bool();
    let rom_commitment = GuestLigeritoCommitment {
        root: r.read_hash(),
        log_size: r.read_usize(),
    };
    let (ccs_specs_digest, custom_ccs_specs) = if precompile_cfg.custom_ccs_mask != 0 {
        let dig = r.read_hash();
        let n_specs = r.read_usize();
        let mut specs = Vec::with_capacity(n_specs);
        for _ in 0..n_specs {
            specs.push(crate::ccs::read_dual_ccs_spec(r));
        }
        (dig, specs)
    } else {
        ([0u8; 32], Vec::new())
    };
    GuestCommittedRomHeader {
        rom_base,
        ram_base,
        ram_addr_bits,
        entry_mpc,
        halt_mpc,
        trap_mpc,
        rom_addr_bits,
        precompile_cfg,
        uses_muldiv,
        rom_commitment,
        ccs_specs_digest,
        custom_ccs_specs,
    }
}

pub fn decode_committed_rom_header(bytes: &[u8]) -> Result<GuestCommittedRomHeader, &'static str> {
    let mut r = WireReader::new(bytes);
    let hdr = read_committed_rom_header_from(&mut r);
    r.finish()?;
    Ok(hdr)
}

struct MagnetarCoreFields {
    virtual_spartan: GuestVirtualSpartanProof,
    reg_twist: GuestBinaryTwistProof,
    reg_idx_evals: [GuestGf128; 3],
    reg_idx_bits_proof: GuestAddrBitsProof,
    ram_twist: GuestBinaryTwistProof,
    ram_addr_bits_proof: GuestAddrBitsProof,
    shift_router: GuestShiftRouterProof,
    store_router: GuestStoreRouterProof,
    muldiv: Option<GuestMagnetarMulDivProof>,
    precompiles: Option<GuestMagnetarPrecompilesProof>,
    bytecode_shout: GuestBinaryShoutProof,
    rom_opening: Option<GuestRomOpeningProof>,
}

#[inline(never)]
fn read_magnetar_core_from(r: &mut WireReader<'_>) -> MagnetarCoreFields {
    let virtual_spartan = GuestVirtualSpartanProof {
        s1_row_proof: read_sumcheck(r),
        s2_row_proof: read_sumcheck(r),
        cyc_proof: read_sumcheck(r),
        cyc_evals: r.read_gf128_array::<5>(),
        inner_bit_proof: read_sumcheck(r),
        seg_evals: r.read_gf128_array::<15>(),
        bc_flags_eval: r.read_gf128(),
        ram_addr_eval: r.read_gf128(),
        bus_aux_eval: r.read_opt_gf128(),
        bc_meta_hi_eval: r.read_gf128(),
        pc_cont_proof: read_sumcheck(r),
        pc_cont_evals: r.read_gf128_array::<5>(),
        pc_shift_proof: read_sumcheck(r),
        pc_shift_evals: r.read_gf128_array::<2>(),
    };
    let reg_twist = read_binary_twist(r);
    let reg_idx_evals = r.read_gf128_array::<3>();
    let reg_idx_bits_proof = GuestAddrBitsProof {
        sumcheck: read_sumcheck(r),
        comp_evals: r.read_gf128_vec(),
    };
    let ram_twist = read_binary_twist(r);
    let ram_addr_bits_proof = GuestAddrBitsProof {
        sumcheck: read_sumcheck(r),
        comp_evals: r.read_gf128_vec(),
    };
    let shift_router = GuestShiftRouterProof {
        stage1_proof: read_sumcheck(r),
        stage1_a_eval: r.read_gf128(),
        stage2_proof: read_sumcheck(r),
        stage2_evals: r.read_gf128_array::<3>(),
    };
    let store_router = GuestStoreRouterProof {
        inc_ram_eval: r.read_gf128(),
        stage1_proof: read_sumcheck(r),
        stage1_a_eval: r.read_gf128(),
        stage2_proof: read_sumcheck(r),
        stage2_evals: r.read_gf128_array::<6>(),
    };
    let muldiv = if r.read_bool() {
        Some(read_magnetar_muldiv(r))
    } else {
        None
    };
    let precompiles = if r.read_bool() {
        Some(read_magnetar_precompiles(r))
    } else {
        None
    };
    let bytecode_shout = GuestBinaryShoutProof {
        read_proof: read_sumcheck(r),
        group_fetch_evals: r.read_gf128_vec(),
        addr_virt_proof: read_addr_virt(r),
        onehot_proof: read_onehot(r),
    };
    let rom_opening = if r.read_bool() {
        #[cfg(feature = "inline_rom_only")]
        {
            if r.err.is_none() {
                r.err = Some("committed rom_opening disabled");
            }
            None
        }
        #[cfg(not(feature = "inline_rom_only"))]
        Some(read_rom_opening(r))
    } else {
        None
    };
    MagnetarCoreFields {
        virtual_spartan,
        reg_twist,
        reg_idx_evals,
        reg_idx_bits_proof,
        ram_twist,
        ram_addr_bits_proof,
        shift_router,
        store_router,
        muldiv,
        precompiles,
        bytecode_shout,
        rom_opening,
    }
}

#[cfg(feature = "nonzk")]
#[inline(never)]
pub(crate) fn read_magnetar_proof_from(r: &mut WireReader<'_>) -> GuestMagnetarProof {
    let log_cycles = r.read_usize();
    let commitment = GuestLigeritoCommitment {
        root: r.read_hash(),
        log_size: r.read_usize(),
    };
    let core = read_magnetar_core_from(r);
    let mosaic_proof = read_mosaic_proof(r);
    GuestMagnetarProof {
        log_cycles,
        commitment,
        virtual_spartan: core.virtual_spartan,
        reg_twist: core.reg_twist,
        reg_idx_evals: core.reg_idx_evals,
        reg_idx_bits_proof: core.reg_idx_bits_proof,
        ram_twist: core.ram_twist,
        ram_addr_bits_proof: core.ram_addr_bits_proof,
        shift_router: core.shift_router,
        store_router: core.store_router,
        muldiv: core.muldiv,
        precompiles: core.precompiles,
        bytecode_shout: core.bytecode_shout,
        rom_opening: core.rom_opening,
        mosaic_proof,
    }
}

#[cfg(feature = "nonzk")]
pub fn decode_magnetar_proof(bytes: &[u8]) -> Result<GuestMagnetarProof, &'static str> {
    let mut r = WireReader::new(bytes);
    let proof = read_magnetar_proof_from(&mut r);
    r.finish()?;
    Ok(proof)
}

#[inline(never)]
pub(crate) fn read_delta_link_from(r: &mut WireReader<'_>) -> GuestDeltaLinkProof {
    GuestDeltaLinkProof {
        delta_eval: r.read_gf128(),
        sumcheck: read_sumcheck(r),
        wa_eval: r.read_gf128(),
        inc_eval: r.read_gf128(),
        addr_virt_proof: read_addr_virt(r),
    }
}

#[cfg(feature = "nonzk")]
#[inline(never)]
pub(crate) fn read_committed_proof_from(r: &mut WireReader<'_>) -> GuestCommittedProof {
    let proof = read_magnetar_proof_from(r);
    let mut end_regs = [0u64; 64];
    for slot in &mut end_regs {
        *slot = r.read_u64();
    }
    let reg_end_link = read_delta_link_from(r);
    GuestCommittedProof {
        proof,
        end_regs,
        reg_end_link,
    }
}

#[cfg(feature = "nonzk")]
pub fn decode_committed_proof(bytes: &[u8]) -> Result<GuestCommittedProof, &'static str> {
    let mut r = WireReader::new(bytes);
    let c = read_committed_proof_from(&mut r);
    r.finish()?;
    Ok(c)
}

#[cfg(feature = "zk")]
#[inline(never)]
fn read_zk_sumcheck_from(r: &mut WireReader<'_>) -> crate::zk::GuestZkSumcheckProof {
    crate::zk::GuestZkSumcheckProof {
        mask_sum: r.read_gf128(),
        masked_rounds: read_sumcheck(r),
        mask_eval: r.read_gf128(),
    }
}

#[cfg(feature = "zk")]
#[inline(never)]
pub(crate) fn read_zk_small_vector_from(r: &mut WireReader<'_>) -> crate::zk::GuestZkSmallVectorProof {
    let col_sc = if r.read_bool() {
        Some(crate::zk::GuestZkSmallColSumcheck {
            g_sum: r.read_gf128(),
            masked_rounds: read_sumcheck(r),
            z_g: r.read_gf128_vec(),
        })
    } else {
        None
    };
    crate::zk::GuestZkSmallVectorProof {
        col_sc,
        s_u: r.read_gf128(),
        m_masked: r.read_gf128_vec(),
        m_openings: r.read_gf128_vec(),
        m_merkle: read_merkle_proof(r),
        u_openings: r.read_gf128_vec(),
        pow_nonce: r.read_u64(),
    }
}

#[cfg(feature = "zk")]
#[inline(never)]
pub(crate) fn read_blinded_product_from(r: &mut WireReader<'_>) -> crate::zk::GuestBlindedProductProof {
    crate::zk::GuestBlindedProductProof {
        a_blind: r.read_gf128(),
        b_blind: r.read_gf128(),
        c_blind: r.read_gf128(),
        z: r.read_gf128(),
    }
}

#[cfg(feature = "zk")]
#[inline(never)]
fn read_ligerito_config_from(r: &mut WireReader<'_>) -> crate::ligerito::GuestLigeritoConfig {
    crate::ligerito::GuestLigeritoConfig {
        log_size: r.read_usize(),
        initial_log_m: r.read_usize(),
        initial_k: r.read_usize(),
        log_dims: r.read_usize_vec(),
        ks: r.read_usize_vec(),
        num_queries: r.read_usize(),
    }
}

#[cfg(feature = "zk")]
#[inline(never)]
fn read_ligerito_zk_from(r: &mut WireReader<'_>) -> crate::zk::GuestLigeritoZkProof {
    let config = read_ligerito_config_from(r);
    let cm_sc_mask = r.read_hash();
    let sc_mask_log_m = r.read_usize();
    let col_eval_sc = read_zk_sumcheck_from(r);
    let recursive_commitments = r.read_hash_vec();
    let initial_proof = read_level_proof(r);
    let initial_s = r.read_gf128();
    let n_rp = r.read_count_min_bytes(32, 32);
    let mut recursive_proofs = Vec::with_capacity(n_rp);
    for _ in 0..n_rp {
        if r.err.is_some() {
            break;
        }
        recursive_proofs.push(read_level_proof(r));
    }
    let recursive_s = r.read_gf128_vec();
    let n_sc = r.read_count_min_bytes(MAX_VEC_ELEMS, 36);
    let mut step_sumchecks = Vec::with_capacity(n_sc);
    for _ in 0..n_sc {
        if r.err.is_some() {
            break;
        }
        step_sumchecks.push(read_zk_sumcheck_from(r));
    }
    let cm_yr_u = r.read_hash();
    let yr_s_u = r.read_gf128();
    let yr_masked = r.read_gf128_vec();
    let yr_u_openings = r.read_gf128_vec();
    let yr_u_merkle = read_merkle_proof(r);
    let final_proof = read_level_proof(r);
    let sc_mask_proof = if r.read_bool() {
        Some(read_zk_small_vector_from(r))
    } else {
        None
    };
    crate::zk::GuestLigeritoZkProof {
        config,
        cm_sc_mask,
        sc_mask_log_m,
        col_eval_sc,
        step_sumchecks,
        sc_mask_proof,
        initial_proof,
        initial_s,
        recursive_commitments,
        recursive_proofs,
        recursive_s,
        cm_yr_u,
        yr_s_u,
        yr_masked,
        final_proof,
        yr_u_openings,
        yr_u_merkle,
    }
}

#[cfg(feature = "zk")]
#[inline(never)]
pub(crate) fn read_mosaic_zk_shared_from(r: &mut WireReader<'_>) -> crate::zk::GuestMosaicZkSharedProof {
    crate::zk::GuestMosaicZkSharedProof {
        batch_sumcheck: read_sumcheck(r),
        v_g: r.read_gf128(),
        rs_partials: r.read_gf128_vec(),
        rs_sumcheck: read_sumcheck(r),
        v_star: r.read_gf128(),
        ligerito_proof: read_ligerito_zk_from(r),
    }
}

#[cfg(feature = "zk")]
#[inline(never)]
pub(crate) fn read_magnetar_zk_proof_from(r: &mut WireReader<'_>) -> crate::zk::GuestMagnetarZkProof {
    let log_cycles = r.read_usize();
    let commitment = GuestLigeritoCommitment {
        root: r.read_hash(),
        log_size: r.read_usize(),
    };
    let cm_zk_aux = r.read_hash();
    let zk_aux_log_m = r.read_usize();
    let zk_num_rand_slots = r.read_usize();
    let zk_num_prods = r.read_usize();
    let sc_masked_inits = r.read_gf128_vec();
    let n_prod = r.read_count_shift(MAX_VEC_ELEMS, 6);
    let mut zk_products = Vec::with_capacity(n_prod);
    for _ in 0..n_prod {
        if r.err.is_some() {
            break;
        }
        zk_products.push(read_blinded_product_from(r));
    }
    let core = read_magnetar_core_from(r);
    let mosaic_zk_proof = read_mosaic_zk_shared_from(r);
    let zk_aux_proof = read_zk_small_vector_from(r);
    crate::zk::GuestMagnetarZkProof {
        log_cycles,
        commitment,
        cm_zk_aux,
        zk_aux_log_m,
        zk_num_rand_slots,
        zk_num_prods,
        sc_masked_inits,
        zk_products,
        virtual_spartan: core.virtual_spartan,
        reg_twist: core.reg_twist,
        reg_idx_evals: core.reg_idx_evals,
        reg_idx_bits_proof: core.reg_idx_bits_proof,
        ram_twist: core.ram_twist,
        ram_addr_bits_proof: core.ram_addr_bits_proof,
        shift_router: core.shift_router,
        store_router: core.store_router,
        muldiv: core.muldiv,
        precompiles: core.precompiles,
        bytecode_shout: core.bytecode_shout,
        rom_opening: core.rom_opening,
        mosaic_zk_proof,
        zk_aux_proof,
    }
}

#[cfg(feature = "zk")]
pub fn decode_magnetar_zk_proof(
    bytes: &[u8],
) -> Result<crate::zk::GuestMagnetarZkProof, &'static str> {
    let mut r = WireReader::new(bytes);
    let proof = read_magnetar_zk_proof_from(&mut r);
    r.finish()?;
    Ok(proof)
}

#[cfg(feature = "zk")]
#[inline(never)]
pub(crate) fn read_committed_zk_proof_from(r: &mut WireReader<'_>) -> GuestCommittedZkProof {
    let proof = read_magnetar_zk_proof_from(r);
    let mut pub_out_words = [0u64; 4];
    for slot in &mut pub_out_words {
        *slot = r.read_u64();
    }
    let reg_end_link = read_delta_link_from(r);
    GuestCommittedZkProof {
        proof,
        pub_out_words,
        reg_end_link,
    }
}

#[cfg(feature = "zk")]
pub fn decode_committed_zk_proof(bytes: &[u8]) -> Result<GuestCommittedZkProof, &'static str> {
    let mut r = WireReader::new(bytes);
    let c = read_committed_zk_proof_from(&mut r);
    r.finish()?;
    Ok(c)
}

#[inline(never)]
pub(crate) fn read_recursion_stmt_from(r: &mut WireReader<'_>) -> RecursionStatement {
    RecursionStatement {
        verifier_rom_digest: r.read_hash(),
        verifier_init_ram_digest: r.read_hash(),
        app_rom_digest: r.read_hash(),
        app_init_ram_digest: r.read_hash(),
        folded_io_digest: r.read_hash(),
        num_verified_proofs: r.read_u64(),
        recursion_depth: r.read_u64(),
    }
}

pub fn decode_recursion_statement(bytes: &[u8]) -> Result<RecursionStatement, &'static str> {
    let mut r = WireReader::new(bytes);
    let s = read_recursion_stmt_from(&mut r);
    r.finish()?;
    Ok(s)
}

#[inline(never)]
pub(crate) fn read_boxed_rom(r: &mut WireReader<'_>) -> alloc::boxed::Box<GuestPreprocessedRom> {
    alloc::boxed::Box::new(read_rom_from(r))
}

#[cfg(feature = "zk")]
#[inline(never)]
pub(crate) fn read_boxed_zk_proof(r: &mut WireReader<'_>) -> alloc::boxed::Box<GuestCommittedZkProof> {
    alloc::boxed::Box::new(read_committed_zk_proof_from(r))
}

pub fn decode_recursion_input(bytes: &[u8]) -> Result<RecursionInput, &'static str> {
    let mut r = WireReader::new(bytes);
    let tag = r.read_u8();
    if let Some(e) = r.err {
        return Err(e);
    }
    let inp = match tag {
        #[cfg(feature = "nonzk")]
        0 => RecursionInput::WrapLeaf {
            verifier_rom_digest: r.read_hash(),
            verifier_init_ram_digest: r.read_hash(),
            app_rom: read_boxed_rom(&mut r),
            app_init_ram: read_sparse_ram_from(&mut r),
            leaf_proof: alloc::boxed::Box::new(read_committed_proof_from(&mut r)),
        },
        #[cfg(feature = "nonzk")]
        1 => RecursionInput::MergeTwo {
            verifier_rom_hdr: read_committed_rom_header_from(&mut r),
            verifier_init_ram: read_sparse_ram_from(&mut r),
            left_stmt: read_recursion_stmt_from(&mut r),
            left_proof: alloc::boxed::Box::new(read_committed_proof_from(&mut r)),
            right_stmt: read_recursion_stmt_from(&mut r),
            right_proof: alloc::boxed::Box::new(read_committed_proof_from(&mut r)),
        },
        #[cfg(feature = "nonzk")]
        2 => RecursionInput::StepIvc {
            verifier_rom_hdr: read_committed_rom_header_from(&mut r),
            verifier_init_ram: read_sparse_ram_from(&mut r),
            prev_stmt: read_recursion_stmt_from(&mut r),
            prev_proof: alloc::boxed::Box::new(read_committed_proof_from(&mut r)),
            app_rom: read_boxed_rom(&mut r),
            app_init_ram: read_sparse_ram_from(&mut r),
            leaf_proof: alloc::boxed::Box::new(read_committed_proof_from(&mut r)),
        },
        #[cfg(feature = "zk")]
        3 => RecursionInput::WrapLeafZk {
            verifier_rom_digest: r.read_hash(),
            verifier_init_ram_digest: r.read_hash(),
            app_rom: read_boxed_rom(&mut r),
            app_init_ram: read_sparse_ram_from(&mut r),
            leaf_proof: read_boxed_zk_proof(&mut r),
        },
        #[cfg(feature = "zk")]
        4 => RecursionInput::MergeTwoZk {
            verifier_rom_hdr: read_committed_rom_header_from(&mut r),
            verifier_init_ram: read_sparse_ram_from(&mut r),
            left_stmt: read_recursion_stmt_from(&mut r),
            left_proof: read_boxed_zk_proof(&mut r),
            right_stmt: read_recursion_stmt_from(&mut r),
            right_proof: read_boxed_zk_proof(&mut r),
        },
        #[cfg(feature = "zk")]
        5 => RecursionInput::StepIvcZk {
            verifier_rom_hdr: read_committed_rom_header_from(&mut r),
            verifier_init_ram: read_sparse_ram_from(&mut r),
            prev_stmt: read_recursion_stmt_from(&mut r),
            prev_proof: read_boxed_zk_proof(&mut r),
            app_rom: read_boxed_rom(&mut r),
            app_init_ram: read_sparse_ram_from(&mut r),
            leaf_proof: read_boxed_zk_proof(&mut r),
        },
        #[cfg(feature = "nonzk")]
        6 => RecursionInput::WrapLeafCommittedRom {
            verifier_rom_digest: r.read_hash(),
            verifier_init_ram_digest: r.read_hash(),
            app_rom_hdr: read_committed_rom_header_from(&mut r),
            app_init_ram: read_sparse_ram_from(&mut r),
            leaf_proof: alloc::boxed::Box::new(read_committed_proof_from(&mut r)),
        },
        #[cfg(feature = "nonzk")]
        7 => RecursionInput::StepIvcCommittedRom {
            verifier_rom_hdr: read_committed_rom_header_from(&mut r),
            verifier_init_ram: read_sparse_ram_from(&mut r),
            prev_stmt: read_recursion_stmt_from(&mut r),
            prev_proof: alloc::boxed::Box::new(read_committed_proof_from(&mut r)),
            app_rom_hdr: read_committed_rom_header_from(&mut r),
            app_init_ram: read_sparse_ram_from(&mut r),
            leaf_proof: alloc::boxed::Box::new(read_committed_proof_from(&mut r)),
        },
        #[cfg(feature = "zk")]
        8 => RecursionInput::WrapLeafZkCommittedRom {
            verifier_rom_digest: r.read_hash(),
            verifier_init_ram_digest: r.read_hash(),
            app_rom_hdr: read_committed_rom_header_from(&mut r),
            app_init_ram: read_sparse_ram_from(&mut r),
            leaf_proof: read_boxed_zk_proof(&mut r),
        },
        #[cfg(feature = "zk")]
        9 => RecursionInput::StepIvcZkCommittedRom {
            verifier_rom_hdr: read_committed_rom_header_from(&mut r),
            verifier_init_ram: read_sparse_ram_from(&mut r),
            prev_stmt: read_recursion_stmt_from(&mut r),
            prev_proof: read_boxed_zk_proof(&mut r),
            app_rom_hdr: read_committed_rom_header_from(&mut r),
            app_init_ram: read_sparse_ram_from(&mut r),
            leaf_proof: read_boxed_zk_proof(&mut r),
        },
        _ => return Err("unknown RecursionInput variant"),
    };
    #[cfg(target_arch = "riscv64")]
    if let Err(e) = r.finish() {
        core::mem::forget(inp);
        return Err(e);
    }
    #[cfg(not(target_arch = "riscv64"))]
    r.finish()?;
    Ok(inp)
}
