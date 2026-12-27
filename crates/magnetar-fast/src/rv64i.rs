//! Lean RV64I virtual-instruction preprocessor, fast compact executor, and
//! Dual SIMD R1CS CPU arithmetization (Sections 2.1, 5.1, 5.4).
//!
//! # Witness layout (`W`: 1,024 bits/cycle = 16 aligned 64-bit words)
//!
//! **Direct (committed) segments (`0..8`, 512 bits/cycle = 64 B/cycle):**
//! - `0`: `alu_a` (64b) — adder/bitwise input A, ALSO source `X_sh` for Shift BinaryRouter
//! - `1`: `alu_b` (64b) — adder/bitwise input B
//! - `2`: `adder_carry` (64b) — carries `c_1..c_64` (`c_64` at bit 63 is carry-out)
//! - `3`: `and_out` (64b) — `alu_a & alu_b`
//! - `4`: `mem_old_copy` (64b) — copy of `ram_old_val` (Store BinaryRouter `X_st[0..64]`)
//! - `5`: `rs2_copy` (64b) — copy of `reg_rs2_val` (Store BinaryRouter `X_st[64..128]`)
//! - `6`: `load_lanes_flags` (64b):
//!   - `0..32`: `w32`, `32..48`: `w16`, `48..56`: `w8`
//!   - `56..59`: `low_addr[0..3]` (3 low byte-offset bits for Store Router & load muxes)
//!   - `59`: `lt_signed`, `60`: `branch_taken`, `61`: `cond_shift_bit`
//!   - `62`: `rd_sign_bit`, `63`: `cshift_en` (`f_rd_cond_shift & cond_shift_bit`)
//! - `7`: `ctrl_pc` (64b):
//!   - `0..24`: `next_mpc` (24b, bits `24..32` = 0 -> aligned 32b subcube `[0..32)`),
//!   - `32..55`: `jalr_target` (23b halfword `(target >> 1) & 0x7f_ffff`),
//!   - `55..61`: `cshift_mask[0..6]` (6b), `61..64`: `align_mask[0..3]` (3b)
//!
//! **Virtual (uncommitted) segments (`8..18`):**
//! - `8`:  `reg_rs1_val` (64b) — Register BinaryTwist (read 0)
//! - `9`:  `reg_rs2_val` (64b) — Register BinaryTwist (read 1)
//! - `10`: `reg_rd_val`  (64b) — Register BinaryTwist (write)
//! - `11`: `ram_old_val` (64b) — RAM BinaryTwist (read)
//! - `12`: `shift_out`   (64b) — Shift BinaryRouter
//! - `13`: `bc_imm`      (64b) — Bytecode BinaryShout (immediate / link pc / auipc val)
//! - `14`: `bc_meta_lo`  (64b) — Bytecode BinaryShout:
//!   - `0..32`: `micro_pc` (24b active, top 8b = 0)
//!   - `32..64`: `fallthrough_mpc` (24b active, top 8b = 0)
//! - `15`: split into TWO aligned 32-bit subcubes:
//!   - `15a` (cols `960..992`, 32b): `bc_flags` — Bytecode BinaryShout
//!   - `15b` (cols `992..1024`, 32b): `ram_addr` (up to 28b RAM word index) — RAM BinaryTwist
//! - `16`: `bus_aux`     (64b) — optional MulDiv / Precompile GKR-Bus output word
//! - `17`: `bc_meta_hi`  (64b) — Bytecode BinaryShout:
//!   - `0..32`: `branch_mpc` (24b active; also holds `1 << s` / `align_mask` / `MulDivOp`)
//!   - `32..63`: `arch_pc_half` (23b halfword `(pc >> 1) & 0x7f_ffff`, bits `55..63` = 0)
//!   - `63`: `is_first_uop` (1b)
//!
//! # Dual SIMD R1CS relations over shared `W`
//! - `s1` (over `F_2`, **128 constraints = 2^7**):
//!   - rows `0..64`: 64-bit adder carry `(a_i + c_i)(b_i + c_i) = c_{i+1} + c_i`
//!   - rows `64..128`: 64-bit bitwise AND `a_i * b_i = and_i`
//! - `s2` (over `GF(2^128)`, **57 live constraints, padded to 64 = 2^6**):
//!   - packed word selections, linear copies, load lane muxes, sign extension,
//!     `lt_signed`, `branch_taken`, `next_mpc`, `jalr`, `rd_val`, `cshift`, and load/store alignment!

use crate::bus::{
    MAX_CUSTOM_CCS_SLOTS, TAG_BLAKE3, TAG_CUSTOM_CCS_BASE, TAG_GF128, TAG_GF128_DOT,
    TAG_GF128_MUL16, TAG_GFB254_MUL, TAG_HINT, TAG_KECCAK, TAG_M31_MUL8, TAG_MUL32_8,
    TAG_NTT_BFLY8, TAG_SHA256, TAG_UINT256,
};
use crate::ccs::{CcsPluginRegistry, DualCcsSpec};
use crate::field::Gf128;
use crate::muldiv::{MulDivEvent, MulDivOp};
use crate::precompile::blake3::Blake3Event;
use crate::precompile::gf128::{Gf128DotEvent, Gf128Event, Gf128Mul16Event};
use crate::precompile::gfb254::Gfb254MulEvent;
use crate::precompile::keccak::KeccakEvent;
use crate::precompile::m31_mul::M31Mul8Event;
use crate::precompile::mul32::Mul32x8Event;
use crate::precompile::ntt_bfly::NttBfly8Event;
use crate::precompile::sha256::Sha256Event;
use crate::precompile::uint256::Uint256Event;
use crate::precompile::PrecompileConfig;
use crate::sparse_ram::{PagedRam, SparseInitialRam};
use magnetar_spec::syscall::{
    SYS_BLAKE3_COMPRESS, SYS_CLOCK, SYS_COMMIT, SYS_CUSTOM_CCS_BASE, SYS_EXIT, SYS_GF128_DOT16,
    SYS_GF128_MUL, SYS_GF128_MUL16, SYS_GFB254_MUL, SYS_HINT, SYS_HINT_LEN, SYS_HINT_READ16,
    SYS_KECCAK_PERMUTE, SYS_M31_MUL8, SYS_MUL32_8, SYS_NTT_BFLY8, SYS_READ, SYS_SHA256_COMPRESS,
    SYS_UINT256_MODMUL, SYS_VERIFY_DEFERRED, SYS_WRITE,
};
use magnetar_spec::{MachineConfig, Op, ProgramImage};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const NUM_DIRECT_SEGS: usize = 8;
pub const NUM_VIRTUAL_SEGS_64: usize = 7;
pub const TOTAL_WITNESS_BITS: usize = 1024;
pub const LOG_TOTAL_WITNESS_BITS: usize = 10;
pub const S1_NUM_ROWS: usize = 128;
pub const S1_LOG_ROWS: usize = 7;
pub const S2_NUM_ROWS: usize = 64;
pub const S2_LOG_ROWS: usize = 6;
/// Virtual register file size: `x0..x31` architectural + `x32` scratch (`K_reg = 64 = 2^6`).
pub const REG_ADDR_BITS: usize = 6;
pub const NUM_VIRTUAL_REGS: usize = 1 << REG_ADDR_BITS;
pub const SCRATCH_REG: u8 = 32;
pub const REG_PRECOMPILE_CID: u8 = 33;
pub const REG_DMA_TMP: u8 = 34;
pub const REG_RET_PC: u8 = 35;
/// Virtual registers `x36..x39` holding the committed 32-byte `public_io_digest` via `SYS_COMMIT`.
pub const REG_PUB_IO_0: u8 = 36;
/// Single-core RV64A load-reserved (`LR.W`/`LR.D`) reservation valid flag (`0` or `1`).
pub const REG_LR_VALID: u8 = 40;
/// Single-core RV64A load-reserved (`LR.W`/`LR.D`) reserved virtual address.
pub const REG_LR_ADDR: u8 = 41;
/// Scratch virtual register holding loaded old memory value during `AMO*` micro-op sequence.
pub const REG_AMO_OLD: u8 = 42;
/// Scratch virtual register holding computed new value during `AMO*` micro-op sequence.
pub const REG_AMO_NEW: u8 = 43;
/// Cold-init flag (`0` = uninitialized, `1` = initialized) for the CPU-constrained `HintTape` remaining counter.
pub const REG_HINT_INITED: u8 = 44;
/// CPU-R1CS-constrained remaining 64-bit word counter for `SYS_HINT` / `SYS_HINT_READ16` / `SYS_HINT_LEN`.
pub const REG_HINT_REM: u8 = 45;

pub const DMA_OP_HINT_READ: u16 = encode_dma_op(TAG_HINT, true, 0);
pub const DMA_OP_HINT_LEN: u16 = encode_dma_op(TAG_HINT, true, 1);

/// Non-deterministic private witness stream consumed sequentially via `SYS_HINT` / `SYS_HINT_LEN`.
#[derive(Clone, Debug, Default)]
pub struct HintTape {
    words: Vec<u64>,
    cursor: usize,
    trailing_words: usize,
}

impl HintTape {
    #[inline]
    pub fn new(words: Vec<u64>) -> Self {
        Self {
            words,
            cursor: 0,
            trailing_words: 0,
        }
    }

    /// Construct a per-segment hint slice that preserves exact `SYS_HINT_LEN` remaining counts
    /// for distributed worker execution without shipping unconsumed tail hints.
    #[inline]
    pub fn from_slice_with_trailing(words: Vec<u64>, trailing_words: usize) -> Self {
        Self {
            words,
            cursor: 0,
            trailing_words,
        }
    }

    /// Pack arbitrary bytes as little-endian 64-bit words (zero-padded to 8-byte boundary).
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let mut words = Vec::with_capacity((bytes.len() + 7) / 8);
        for chunk in bytes.chunks(8) {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            words.push(u64::from_le_bytes(buf));
        }
        Self::new(words)
    }

    #[inline]
    pub fn pop_u64(&mut self) -> Option<u64> {
        let v = self.words.get(self.cursor).copied()?;
        self.cursor += 1;
        Some(v)
    }

    #[inline]
    pub fn remaining_words(&self) -> u64 {
        (self.words.len().saturating_sub(self.cursor) + self.trailing_words) as u64
    }

    #[inline]
    pub fn total_words(&self) -> usize {
        self.words.len() + self.trailing_words
    }

    #[inline]
    pub fn slice(&self, start: usize, end: usize) -> Vec<u64> {
        let s = start.min(self.words.len());
        let e = end.min(self.words.len()).max(s);
        self.words[s..e].to_vec()
    }

    #[inline]
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    #[inline]
    pub fn set_cursor(&mut self, pos: usize) {
        self.cursor = pos.min(self.words.len());
    }
}

/// Pack `(tag, is_out, beat_idx)` into a non-zero `u16` per ROM entry.
#[inline]
pub const fn encode_dma_op(tag: u64, is_out: bool, beat: usize) -> u16 {
    ((tag as u16) << 8) | ((is_out as u16) << 7) | (beat as u16)
}

/// Unpack `(tag, is_out, beat_idx)` from a ROM entry's `dma_ops[mpc]` code (`0` -> `None`).
#[inline]
pub const fn decode_dma_op(code: u16) -> Option<(u64, bool, u8)> {
    if code == 0 {
        None
    } else {
        Some((
            (code >> 8) as u64,
            ((code >> 7) & 1) != 0,
            (code & 0x7f) as u8,
        ))
    }
}

// Bit positions inside `bc_flags` (32 bits at witness cols 960..992)
pub const F_A_RS1: usize = 0;
pub const F_A_EQ: usize = 1;
pub const F_B_RS2: usize = 2;
pub const F_B_NOT_RS2: usize = 3;
pub const F_B_IMM: usize = 4;
pub const F_B_NOT_IMM: usize = 5;
pub const F_CIN: usize = 6;
pub const F_RD_SUM: usize = 7;
pub const F_RD_SUMW: usize = 8;
pub const F_RD_AND: usize = 9;
pub const F_RD_XOR: usize = 10;
pub const F_RD_OR: usize = 11;
pub const F_RD_LTU: usize = 12;
pub const F_RD_LTS: usize = 13;
pub const F_RD_SHIFT: usize = 14;
pub const F_RD_COND_SHIFT: usize = 15;
pub const F_RD_IMM: usize = 16;
pub const F_RD_LD: usize = 17;
pub const F_RD_LW: usize = 18;
pub const F_RD_LH: usize = 19;
pub const F_RD_LB: usize = 20;
pub const F_SEXT_W32: usize = 21;
pub const F_SEXT_W16: usize = 22;
pub const F_SEXT_W8: usize = 23;
pub const F_BR_CARRY: usize = 24;
pub const F_BR_NOT_CARRY: usize = 25;
pub const F_BR_LTS: usize = 26;
pub const F_BR_GES: usize = 27;
pub const F_IS_JAL: usize = 28;
pub const F_IS_JALR: usize = 29;
pub const F_IS_MEM: usize = 30;
pub const F_RD_MULDIV: usize = 31;

// Column offsets in the 1024-bit shared witness `W`
pub const COL_ALU_A: usize = 0;
pub const COL_ALU_B: usize = 64;
pub const COL_ADDER_CARRY: usize = 128;
pub const COL_AND_OUT: usize = 192;
pub const COL_MEM_OLD_COPY: usize = 256;
pub const COL_RS2_COPY: usize = 320;
pub const COL_LOAD_LANES: usize = 384;
pub const COL_W32: usize = 384;
pub const COL_W16: usize = 384 + 32;
pub const COL_W8: usize = 384 + 48;
pub const COL_LOW_ADDR: usize = 384 + 56;
pub const COL_LT_SIGNED: usize = 384 + 59;
pub const COL_BRANCH_TAKEN: usize = 384 + 60;
pub const COL_COND_SHIFT_BIT: usize = 384 + 61;
pub const COL_RD_SIGN_BIT: usize = 384 + 62;
pub const COL_CSHIFT_EN: usize = 384 + 63;
pub const COL_CTRL_PC: usize = 448;
pub const COL_NEXT_MPC: usize = 448;
pub const COL_JALR_TARGET: usize = 448 + 32;
pub const COL_CSHIFT_MASK: usize = 448 + 55;
pub const COL_ALIGN_MASK: usize = 448 + 61;

pub const COL_REG_RS1: usize = 512;
pub const COL_REG_RS2: usize = 576;
pub const COL_REG_RD: usize = 640;
pub const COL_RAM_OLD: usize = 704;
pub const COL_SHIFT_OUT: usize = 768;
pub const COL_BC_IMM: usize = 832;
pub const COL_BC_META_LO: usize = 896;
pub const COL_MICRO_PC: usize = 896;
pub const COL_FALLTHROUGH_MPC: usize = 896 + 32;
pub const COL_BC_FLAGS: usize = 960;
pub const COL_RAM_ADDR: usize = 992;
pub const COL_BC_META_HI: usize = 1088;
pub const COL_BRANCH_MPC: usize = 1088;
pub const COL_ARCH_PC_HALF: usize = 1088 + 32;
pub const COL_IS_FIRST_UOP: usize = 1088 + 63;

/// Maximum log2 ROM bytecode entries (`2^24 = 16,777,216` virtual micro-ops).
pub const MAX_ROM_ADDR_BITS: usize = 24;
/// ROM architectural address page width (`2^24` bytes = 16 MiB).
pub const ROM_PAGE_BITS: usize = 24;

/// Static shift kind for BinaryRouter for shifts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum ShiftOp {
    None = 0,
    Sll64 = 1,
    Srl64 = 2,
    Sra64 = 3,
    Sll32 = 4,
    Srl32 = 5,
    Sra32 = 6,
}

impl ShiftOp {
    /// Encode `(kind, shamt)` into two shorter one-hot indices `(h_lo in 0..16, h_hi in 0..32)`
    /// as described in Section 5.4 (page 31). Returns `None` when not a shift.
    #[inline]
    pub fn to_routing_pair(self, shamt: u8) -> Option<(u8, u8)> {
        let k = match self {
            ShiftOp::None => return None,
            ShiftOp::Sll64 => 0u8,
            ShiftOp::Srl64 => 1u8,
            ShiftOp::Sra64 => 2u8,
            ShiftOp::Sll32 => 3u8,
            ShiftOp::Srl32 => 4u8,
            ShiftOp::Sra32 => 5u8,
        };
        let s = match self {
            ShiftOp::Sll32 | ShiftOp::Srl32 | ShiftOp::Sra32 => shamt & 31,
            _ => shamt & 63,
        };
        // h_lo = s & 15 (0..16), h_hi = k * 4 + (s >> 4) (0..24 < 32)
        Some((s & 15, k * 4 + (s >> 4)))
    }

    #[inline]
    pub fn from_routing_pair(h_lo: u8, h_hi: u8) -> Option<(Self, u8)> {
        let k = h_hi / 4;
        let s_hi = h_hi % 4;
        let shamt = (s_hi << 4) | (h_lo & 15);
        let op = match k {
            0 => ShiftOp::Sll64,
            1 => ShiftOp::Srl64,
            2 => ShiftOp::Sra64,
            3 => {
                if shamt >= 32 {
                    return None;
                }
                ShiftOp::Sll32
            }
            4 => {
                if shamt >= 32 {
                    return None;
                }
                ShiftOp::Srl32
            }
            5 => {
                if shamt >= 32 {
                    return None;
                }
                ShiftOp::Sra32
            }
            _ => return None,
        };
        Some((op, shamt))
    }

    /// Evaluate the exact 64-bit static bit routing on `input`.
    #[inline]
    pub fn apply(self, input: u64, shamt: u8) -> u64 {
        match self {
            ShiftOp::None => 0,
            ShiftOp::Sll64 => input.wrapping_shl((shamt & 63) as u32),
            ShiftOp::Srl64 => input.wrapping_shr((shamt & 63) as u32),
            ShiftOp::Sra64 => ((input as i64) >> (shamt & 63)) as u64,
            ShiftOp::Sll32 => (((input as u32).wrapping_shl((shamt & 31) as u32)) as i32 as i64) as u64,
            ShiftOp::Srl32 => (((input as u32).wrapping_shr((shamt & 31) as u32)) as i32 as i64) as u64,
            ShiftOp::Sra32 => ((((input as i32) >> (shamt & 31)) as i64)) as u64,
        }
    }

    /// For a given routing `(self, shamt)` and output bit `o in 0..64`, return
    /// `Some(u)` if output bit `o` copies input bit `u in 0..64`, or `None` if 0.
    #[inline]
    pub fn source_bit(self, shamt: u8, o: usize) -> Option<usize> {
        let s = shamt as usize;
        match self {
            ShiftOp::None => None,
            ShiftOp::Sll64 => (o >= s).then(|| o - s),
            ShiftOp::Srl64 => (o + s < 64).then(|| o + s),
            ShiftOp::Sra64 => Some((o + s).min(63)),
            ShiftOp::Sll32 => {
                let eff_o = o.min(31);
                (eff_o >= s).then(|| eff_o - s)
            }
            ShiftOp::Srl32 => {
                let eff_o = o.min(31);
                (eff_o + s < 32).then(|| eff_o + s)
            }
            ShiftOp::Sra32 => {
                let eff_o = o.min(31);
                Some((eff_o + s).min(31))
            }
        }
    }
}

/// Store width selector `Q_st` (0 = none, 1 = SB, 2 = SH, 3 = SW, 4 = SD).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum StoreKind {
    None = 0,
    Sb = 1,
    Sh = 2,
    Sw = 3,
    Sd = 4,
}

impl StoreKind {
    #[inline]
    pub fn one_hot_idx(self) -> Option<u8> {
        match self {
            StoreKind::None => None,
            StoreKind::Sb => Some(0),
            StoreKind::Sh => Some(1),
            StoreKind::Sw => Some(2),
            StoreKind::Sd => Some(3),
        }
    }

    #[inline]
    pub fn bytes(self) -> usize {
        match self {
            StoreKind::None => 0,
            StoreKind::Sb => 1,
            StoreKind::Sh => 2,
            StoreKind::Sw => 4,
            StoreKind::Sd => 8,
        }
    }
}

/// One row of the preprocessed public bytecode ROM table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BytecodeEntry {
    pub micro_pc: u32,
    pub fallthrough_mpc: u32,
    pub branch_mpc: u32,
    /// 23-bit architectural halfword offset `(pc >> 1) & 0x7f_ffff` within the 16 MiB ROM page.
    pub arch_pc_half: u32,
    pub is_first_uop: bool,
    pub rs1: u8,
    pub rs2: u8,
    pub rd: u8,
    pub imm: u64,
    pub flags: u32,
    pub shift_op: ShiftOp,
    pub shift_amt: u8,
    pub store_kind: StoreKind,
}

impl BytecodeEntry {
    /// Pack the `bc_meta_lo` 64-bit virtual segment (`micro_pc | (fallthrough_mpc << 32)`).
    #[inline]
    pub fn meta_lo_word(&self) -> u64 {
        (self.micro_pc as u64) | ((self.fallthrough_mpc as u64) << 32)
    }

    /// Pack `(arch_pc_half & 0x7f_ffff) | ((is_first_uop as u32) << 31)`.
    #[inline]
    pub fn arch_first_u32(&self) -> u32 {
        (self.arch_pc_half & 0x7f_ffff) | ((self.is_first_uop as u32) << 31)
    }

    /// Pack the `bc_meta_hi` 64-bit virtual segment (`branch_mpc | (arch_first_u32 << 32)`).
    #[inline]
    pub fn meta_hi_word(&self) -> u64 {
        (self.branch_mpc as u64) | ((self.arch_first_u32() as u64) << 32)
    }

    #[inline]
    pub fn shift_routing_pair(&self) -> Option<(u8, u8)> {
        self.shift_op.to_routing_pair(self.shift_amt)
    }
}

/// Preprocessed public bytecode table for an RV64I program (derived purely from
/// `ProgramImage` and `MachineConfig` during KeyGen by both prover and verifier).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreprocessedRom {
    pub rom_base: u64,
    pub ram_base: u64,
    pub ram_addr_bits: usize,
    pub entry_mpc: u32,
    pub halt_mpc: u32,
    /// Dedicated self-looping trap micro-PC (`trap_mpc != halt_mpc`, reached by `EBREAK` or ROM fall-through).
    pub trap_mpc: u32,
    /// Power-of-two padded bytecode rows (`len = 2^rom_addr_bits`).
    pub entries: Vec<BytecodeEntry>,
    pub rom_addr_bits: usize,
    /// Map from architectural halfword offset `(pc - rom_base) / 2` -> first `micro_pc`
    /// (`u32::MAX` sentinel for non-instruction mid-instruction halfwords).
    pub arch_to_mpc: Vec<u32>,
    /// Static hardware crypto precompiles enabled in this preprocessed ROM.
    #[serde(default)]
    pub precompile_cfg: PrecompileConfig,
    /// Optional per-`micro_pc` GKR-Bus DMA code (`0` = none, else `encode_dma_op`).
    #[serde(default)]
    pub dma_ops: Vec<u16>,
    /// Active custom Structured CCS coprocessor specs sorted by ascending slot ID (empty if unused).
    #[serde(default)]
    pub custom_ccs_specs: Vec<DualCcsSpec>,
    /// Canonical VK digest binding `(custom_ccs_mask, custom_ccs_specs)` (`[0u8; 32]` if unused).
    #[serde(default)]
    pub ccs_specs_digest: [u8; 32],
}

impl PreprocessedRom {
    /// Validate all structural and alignment invariants required for sound verification.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.ram_addr_bits == 0 || self.ram_addr_bits > 28 || self.ram_addr_bits % 4 != 0 {
            return Err("ram_addr_bits must be a multiple of 4 in 4..=28");
        }
        if self.rom_addr_bits < 4 || self.rom_addr_bits > MAX_ROM_ADDR_BITS {
            return Err("rom_addr_bits must be in 4..=24");
        }
        if self.entries.len() != (1usize << self.rom_addr_bits) {
            return Err("rom entries length does not match 2^rom_addr_bits");
        }
        if !self.dma_ops.is_empty() {
            if self.dma_ops.len() != self.entries.len() {
                return Err("dma_ops length does not match rom entries");
            }
            if self.dma_ops.iter().all(|&op| op == 0) {
                return Err("all-zero dma_ops must be empty for canonical ROM encoding");
            }
        }
        if self.rom_base % 2 != 0 {
            return Err("rom_base must be 2-byte aligned");
        }
        let ram_bytes = 1u64 << (self.ram_addr_bits + 3);
        if self.ram_base & (ram_bytes - 1) != 0 {
            return Err("ram_base must be aligned to RAM byte size");
        }
        let rom_len = self.entries.len();
        if (self.entry_mpc as usize) >= rom_len
            || (self.halt_mpc as usize) >= rom_len
            || (self.trap_mpc as usize) >= rom_len
        {
            return Err("entry/halt/trap mpc out of ROM bounds");
        }
        if self.halt_mpc == self.trap_mpc {
            return Err("halt_mpc must differ from trap_mpc");
        }
        const MASK_ALU_A: u32 = (1u32 << F_A_RS1) | (1u32 << F_A_EQ);
        const MASK_ALU_B: u32 =
            (1u32 << F_B_RS2) | (1u32 << F_B_NOT_RS2) | (1u32 << F_B_IMM) | (1u32 << F_B_NOT_IMM);
        const MASK_SEXT: u32 = (1u32 << F_SEXT_W32) | (1u32 << F_SEXT_W16) | (1u32 << F_SEXT_W8);
        const MASK_BR_DIRECT: u32 = (1u32 << F_BR_CARRY)
            | (1u32 << F_BR_NOT_CARRY)
            | (1u32 << F_BR_LTS)
            | (1u32 << F_BR_GES)
            | (1u32 << F_IS_JAL);
        const MASK_BR_JMP: u32 = MASK_BR_DIRECT | (1u32 << F_IS_JALR);
        const MASK_RD: u32 = (1u32 << F_RD_SUM)
            | (1u32 << F_RD_SUMW)
            | (1u32 << F_RD_AND)
            | (1u32 << F_RD_XOR)
            | (1u32 << F_RD_OR)
            | (1u32 << F_RD_LTU)
            | (1u32 << F_RD_LTS)
            | (1u32 << F_RD_SHIFT)
            | (1u32 << F_RD_COND_SHIFT)
            | (1u32 << F_RD_IMM)
            | (1u32 << F_RD_LD)
            | (1u32 << F_RD_LW)
            | (1u32 << F_RD_LH)
            | (1u32 << F_RD_LB)
            | (1u32 << F_RD_MULDIV);

        for (idx, e) in self.entries.iter().enumerate() {
            if e.micro_pc != idx as u32 {
                return Err("rom entry micro_pc does not match table index");
            }
            if e.arch_pc_half >= (1u32 << 23) {
                return Err("rom entry arch_pc_half exceeds 23 bits");
            }
            if (e.fallthrough_mpc as usize) >= rom_len {
                return Err("rom entry fallthrough_mpc out of ROM bounds");
            }
            if (e.rs1 as usize) >= NUM_VIRTUAL_REGS
                || (e.rs2 as usize) >= NUM_VIRTUAL_REGS
                || (e.rd as usize) >= NUM_VIRTUAL_REGS
            {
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
            if (e.flags & MASK_BR_DIRECT) != 0 && (e.branch_mpc as usize) >= rom_len {
                return Err("rom entry branch_mpc out of ROM bounds");
            }
            if e.store_kind != StoreKind::None && (e.flags & (1u32 << F_IS_MEM)) == 0 {
                return Err("rom entry sets store_kind without F_IS_MEM");
            }
            if (e.flags & (1u32 << F_IS_MEM)) != 0 && (e.flags & MASK_BR_JMP) != 0 {
                return Err("rom entry combines F_IS_MEM with branch/jump flag");
            }
        }
        for &terminal_mpc in &[self.halt_mpc, self.trap_mpc] {
            let te = &self.entries[terminal_mpc as usize];
            if te.fallthrough_mpc != terminal_mpc
                || te.flags != 0
                || te.rd != 0
                || te.shift_op != ShiftOp::None
                || te.store_kind != StoreKind::None
                || self.dma_op(terminal_mpc) != 0
            {
                return Err("halt_mpc/trap_mpc must be side-effect-free self-loops");
            }
        }
        for (idx, &code) in self.dma_ops.iter().enumerate() {
            if let Some((tag, is_out, beat)) = decode_dma_op(code) {
                if tag == TAG_HINT {
                    if !is_out || beat > 1 {
                        return Err("invalid TAG_HINT dma_op encoding");
                    }
                    if code == DMA_OP_HINT_LEN {
                        let e = &self.entries[idx];
                        if e.rd != REG_HINT_REM || (e.flags & (1u32 << F_RD_MULDIV)) == 0 {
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
        }
        Ok(())
    }

    #[inline]
    pub fn dma_op(&self, mpc: u32) -> u16 {
        self.dma_ops.get(mpc as usize).copied().unwrap_or(0)
    }

    /// Returns `true` iff any bytecode entry invokes the RV64M `MulDiv` coprocessor.
    #[inline]
    pub fn uses_muldiv(&self) -> bool {
        self.entries
            .iter()
            .enumerate()
            .any(|(i, e)| (e.flags & flag_bit(F_RD_MULDIV)) != 0 && self.dma_op(i as u32) == 0)
    }

    #[inline]
    pub fn uses_precompiles(&self) -> bool {
        self.precompile_cfg.any_crypto()
    }

    #[inline]
    pub fn uses_bus_aux(&self) -> bool {
        self.uses_muldiv() || self.precompile_cfg.any()
    }

    /// Returns `true` iff `mpc` lies inside a shared precompile dispatch/DMA stub
    /// (which must not be split across a continuation segment boundary).
    #[inline]
    pub fn is_in_precompile_stub(&self, mpc: u32) -> bool {
        if !self.precompile_cfg.any() {
            return false;
        }
        let stub_len = stub_uop_count(self.precompile_cfg, &self.custom_ccs_specs) as u32;
        let start = self.halt_mpc.saturating_sub(stub_len);
        mpc >= start && mpc < self.halt_mpc
    }
}

#[inline]
fn muldiv_op_for(op: Op) -> Option<MulDivOp> {
    match op {
        Op::Mul => Some(MulDivOp::Mul),
        Op::Mulh => Some(MulDivOp::Mulh),
        Op::Mulhsu => Some(MulDivOp::Mulhsu),
        Op::Mulhu => Some(MulDivOp::Mulhu),
        Op::Div => Some(MulDivOp::Div),
        Op::Divu => Some(MulDivOp::Divu),
        Op::Rem => Some(MulDivOp::Rem),
        Op::Remu => Some(MulDivOp::Remu),
        Op::Mulw => Some(MulDivOp::Mulw),
        Op::Divw => Some(MulDivOp::Divw),
        Op::Divuw => Some(MulDivOp::Divuw),
        Op::Remw => Some(MulDivOp::Remw),
        Op::Remuw => Some(MulDivOp::Remuw),
        _ => None,
    }
}

#[derive(Debug, Error)]
pub enum Rv64Error {
    #[error("decode failed at instruction {0}: {1} (MagnetarVM supports uncompressed RV64IM only; disable RVC/A/F/D)")]
    Decode(usize, String),
    #[error("unsupported instruction {0:?} at pc {1:#x} (MagnetarVM supports uncompressed RV64IM only; disable RVC/A/F/D)")]
    UnsupportedOp(Op, u64),
    #[error("hint tape exhausted on SYS_HINT read")]
    HintTapeExhausted,
    #[error("invalid branch/jump target {0:#x}")]
    InvalidTarget(u64),
    #[error("execution exceeded max_cycles {0}")]
    CycleLimit(usize),
    #[error("memory access {0:#x} out of bounds (ram_base={1:#x}, words={2})")]
    MemoryOutOfBounds(u64, u64, usize),
    #[error("misaligned memory access at {addr:#x} (required {align}-byte alignment)")]
    MisalignedMemoryAccess { addr: u64, align: u64 },
    #[error("execution trapped at micro-PC {0} (EBREAK or ROM fall-through)")]
    Trap(u32),
    #[error("RAM base {0:#x} must be aligned to RAM byte size {1:#x}")]
    UnalignedRamBase(u64, u64),
    #[error("ROM base {0:#x} must be 2-byte aligned")]
    UnalignedRomBase(u64),
    #[error("ram_addr_bits {0} must be a multiple of 4 in 4..=28")]
    InvalidRamAddrBits(usize),
    #[error("program too large ({0} virtual instructions > 16777215)")]
    ProgramTooLarge(usize),
    #[error("ROM range [{0:#x}, {1:#x}] crosses 16 MiB alignment boundary")]
    RomCrosses16MiB(u64, u64),
}

fn flag_bit(b: usize) -> u32 {
    1u32 << b
}

/// Deterministically preprocess an RV64I `ProgramImage` into the public virtual bytecode table
/// with automatic precompile syscall detection (`PrecompileConfig::auto`).
pub fn preprocess_rv64i(
    program: &ProgramImage,
    config: &MachineConfig,
    ram_addr_bits: usize,
) -> Result<PreprocessedRom, Rv64Error> {
    let cfg = PrecompileConfig::auto(program);
    preprocess_rv64i_with_precompiles(program, config, ram_addr_bits, cfg)
}

#[inline]
fn stub_uop_count(cfg: PrecompileConfig, ccs_specs: &[DualCcsSpec]) -> usize {
    if !cfg.any() {
        return 0;
    }
    let dispatch = 3
        + 2 * (cfg.sha256 as usize
            + cfg.keccak as usize
            + cfg.gf128 as usize
            + cfg.gf128_dot as usize
            + cfg.gf128_mul16 as usize
            + cfg.mul32_8 as usize
            + cfg.ntt_bfly8 as usize
            + cfg.blake3 as usize
            + cfg.uint256 as usize
            + cfg.m31_mul8 as usize
            + cfg.gfb254_mul as usize
            + ccs_specs.len())
        + if cfg.hint { 16 } else { 0 };
    let sha = if cfg.sha256 { 22 } else { 0 };
    let kec = if cfg.keccak { 77 } else { 0 };
    let gf = if cfg.gf128 { 10 } else { 0 };
    let gf_dot = if cfg.gf128_dot { 72 } else { 0 };
    let gf_mul16 = if cfg.gf128_mul16 { 130 } else { 0 };
    let mul32 = if cfg.mul32_8 { 26 } else { 0 };
    let bfly8 = if cfg.ntt_bfly8 { 31 } else { 0 };
    let blake3 = if cfg.blake3 { 34 } else { 0 };
    let uint256 = if cfg.uint256 { 22 } else { 0 };
    let m31_mul8 = if cfg.m31_mul8 { 18 } else { 0 };
    let gfb254_mul = if cfg.gfb254_mul { 18 } else { 0 };
    let ccs_uops: usize = ccs_specs
        .iter()
        .map(|s| 2 + s.num_in_words() + 2 * s.num_out_words())
        .sum();
    let hint = if cfg.hint { 61 } else { 0 };
    dispatch
        + sha
        + kec
        + gf
        + gf_dot
        + gf_mul16
        + mul32
        + bfly8
        + blake3
        + uint256
        + m31_mul8
        + gfb254_mul
        + ccs_uops
        + hint
}

/// Deterministically preprocess an RV64IM `ProgramImage` with explicit [`PrecompileConfig`].
pub fn preprocess_rv64i_with_precompiles(
    program: &ProgramImage,
    config: &MachineConfig,
    ram_addr_bits: usize,
    precompile_cfg: PrecompileConfig,
) -> Result<PreprocessedRom, Rv64Error> {
    preprocess_rv64i_with_ccs(program, config, ram_addr_bits, precompile_cfg, None)
}

/// Deterministically preprocess an RV64IM `ProgramImage` with optional pluggable custom CCS registry.
pub fn preprocess_rv64i_with_ccs(
    program: &ProgramImage,
    config: &MachineConfig,
    ram_addr_bits: usize,
    precompile_cfg: PrecompileConfig,
    ccs_registry: Option<&CcsPluginRegistry>,
) -> Result<PreprocessedRom, Rv64Error> {
    let custom_ccs_specs: Vec<DualCcsSpec> = if precompile_cfg.custom_ccs_mask != 0 {
        let reg = ccs_registry.ok_or(Rv64Error::Decode(
            0,
            "program uses custom CCS ecalls (0x0200..=0x020F) but no CcsPluginRegistry was provided".into(),
        ))?;
        reg.specs_for_mask(precompile_cfg.custom_ccs_mask)
            .map_err(|e| Rv64Error::Decode(0, e.to_string()))?
    } else {
        Vec::new()
    };
    let ccs_specs_digest =
        CcsPluginRegistry::digest_for_specs(precompile_cfg.custom_ccs_mask, &custom_ccs_specs);
    if ram_addr_bits == 0 || ram_addr_bits > 28 || ram_addr_bits % 4 != 0 {
        return Err(Rv64Error::InvalidRamAddrBits(ram_addr_bits));
    }
    if config.rom_base % 2 != 0 {
        return Err(Rv64Error::UnalignedRomBase(config.rom_base));
    }
    let ram_bytes = 1u64 << (ram_addr_bits + 3);
    if config.ram_base & (ram_bytes - 1) != 0 {
        return Err(Rv64Error::UnalignedRamBase(config.ram_base, ram_bytes));
    }

    let code_bytes = program.code_byte_len();
    let total_halfwords = code_bytes / 2;
    if code_bytes > 0 {
        let last_pc = config
            .rom_base
            .checked_add((code_bytes - 2) as u64)
            .ok_or(Rv64Error::ProgramTooLarge(total_halfwords))?;
        if (last_pc >> ROM_PAGE_BITS) != (config.rom_base >> ROM_PAGE_BITS) {
            return Err(Rv64Error::RomCrosses16MiB(config.rom_base, last_pc));
        }
    }
    let decoded = program
        .decode_stream()
        .map_err(|(half_idx, msg)| Rv64Error::Decode(half_idx, msg))?;

    // Pass 1: count virtual instructions per architectural instruction to build halfword `arch_to_mpc`.
    let mut arch_to_mpc = vec![u32::MAX; total_halfwords];
    let mut mpc_cursor = 0usize;
    let has_pre = precompile_cfg.any();
    for di in &decoded {
        let instr = &di.instr;
        arch_to_mpc[di.half_idx] = mpc_cursor as u32;
        let count = match instr.op {
            Op::Sll | Op::Srl | Op::Sra => 6,
            Op::Sllw => 6,
            Op::Srlw | Op::Sraw => 8,
            Op::Jalr if instr.rd != 0 && instr.imm != 0 => 2,
            Op::Ecall if has_pre => 2,
            // RV64A single-core atomic micro-op expansions
            Op::LrW | Op::LrD => 3,
            Op::ScW | Op::ScD => 7,
            Op::AmoswapW | Op::AmoswapD => 3,
            Op::AmoaddW
            | Op::AmoaddD
            | Op::AmoxorW
            | Op::AmoxorD
            | Op::AmoandW
            | Op::AmoandD
            | Op::AmoorW
            | Op::AmoorD => 4,
            Op::AmominD | Op::AmomaxD | Op::AmominuD | Op::AmomaxuD => 4,
            Op::AmominW | Op::AmomaxW | Op::AmominuW | Op::AmomaxuW => 5,
            _ => 1,
        };
        mpc_cursor += count;
    }
    let dispatch_mpc = mpc_cursor as u32;
    let stub_len = stub_uop_count(precompile_cfg, &custom_ccs_specs);
    mpc_cursor += stub_len;
    let halt_mpc = mpc_cursor as u32;
    let trap_mpc = (mpc_cursor + 1) as u32;
    mpc_cursor += 2; // dedicated self-looping HALT_NOP + TRAP_NOP rows
    if mpc_cursor > ((1usize << MAX_ROM_ADDR_BITS) - 1) {
        return Err(Rv64Error::ProgramTooLarge(mpc_cursor));
    }

    let target_mpc = |arch_pc: u64, offset: i64| -> Result<u32, Rv64Error> {
        let tgt = arch_pc.wrapping_add(offset as u64);
        let rel = tgt
            .checked_sub(config.rom_base)
            .ok_or(Rv64Error::InvalidTarget(tgt))?;
        if rel % 2 != 0 {
            return Err(Rv64Error::InvalidTarget(tgt));
        }
        let idx = (rel / 2) as usize;
        let m = arch_to_mpc
            .get(idx)
            .copied()
            .ok_or(Rv64Error::InvalidTarget(tgt))?;
        if m == u32::MAX {
            return Err(Rv64Error::InvalidTarget(tgt));
        }
        Ok(m)
    };

    // Pass 2: emit all virtual instructions.
    let mut entries = Vec::with_capacity(mpc_cursor);
    for (idx, di) in decoded.iter().enumerate() {
        let instr = di.instr;
        let byte_len = di.byte_len as u64;
        let pc = config.rom_base + (di.half_idx as u64) * 2;
        let arch_half = ((pc >> 1) & 0x7f_ffff) as u32;
        let start_mpc = arch_to_mpc[di.half_idx];
        // Falling off the end of ROM traps into `trap_mpc` (cannot satisfy `mpc[T-1] == halt_mpc`).
        let next_arch_mpc = if let Some(next_di) = decoded.get(idx + 1) {
            arch_to_mpc[next_di.half_idx]
        } else {
            trap_mpc
        };

        let rd_eff = if instr.op.writes_rd() && instr.rd != 0 {
            instr.rd
        } else {
            0
        };
        let writes = rd_eff != 0;

        let make_row = |mpc: u32,
                        fall: u32,
                        br: u32,
                        first: bool,
                        rs1: u8,
                        rs2: u8,
                        rd: u8,
                        imm: u64,
                        flags: u32,
                        shift_op: ShiftOp,
                        shift_amt: u8,
                        store_kind: StoreKind| BytecodeEntry {
            micro_pc: mpc,
            fallthrough_mpc: fall,
            branch_mpc: br,
            arch_pc_half: arch_half,
            is_first_uop: first,
            rs1,
            rs2,
            rd,
            imm,
            flags,
            shift_op,
            shift_amt,
            store_kind,
        };

        match instr.op {
            Op::Add => {
                let mut f = flag_bit(F_A_RS1) | flag_bit(F_B_RS2);
                if writes {
                    f |= flag_bit(F_RD_SUM);
                }
                entries.push(make_row(
                    start_mpc, next_arch_mpc, 0, true, instr.rs1, instr.rs2, rd_eff, 0, f,
                    ShiftOp::None, 0, StoreKind::None,
                ));
            }
            Op::Sub => {
                let mut f = flag_bit(F_A_RS1) | flag_bit(F_B_NOT_RS2) | flag_bit(F_CIN);
                if writes {
                    f |= flag_bit(F_RD_SUM);
                }
                entries.push(make_row(
                    start_mpc, next_arch_mpc, 0, true, instr.rs1, instr.rs2, rd_eff, 0, f,
                    ShiftOp::None, 0, StoreKind::None,
                ));
            }
            Op::Addw => {
                let mut f = flag_bit(F_A_RS1) | flag_bit(F_B_RS2);
                if writes {
                    f |= flag_bit(F_RD_SUMW);
                }
                entries.push(make_row(
                    start_mpc, next_arch_mpc, 0, true, instr.rs1, instr.rs2, rd_eff, 0, f,
                    ShiftOp::None, 0, StoreKind::None,
                ));
            }
            Op::Subw => {
                let mut f = flag_bit(F_A_RS1) | flag_bit(F_B_NOT_RS2) | flag_bit(F_CIN);
                if writes {
                    f |= flag_bit(F_RD_SUMW);
                }
                entries.push(make_row(
                    start_mpc, next_arch_mpc, 0, true, instr.rs1, instr.rs2, rd_eff, 0, f,
                    ShiftOp::None, 0, StoreKind::None,
                ));
            }
            Op::Addi => {
                let mut f = flag_bit(F_A_RS1) | flag_bit(F_B_IMM);
                if writes {
                    f |= flag_bit(F_RD_SUM);
                }
                entries.push(make_row(
                    start_mpc, next_arch_mpc, 0, true, instr.rs1, 0, rd_eff, instr.imm as u64, f,
                    ShiftOp::None, 0, StoreKind::None,
                ));
            }
            Op::Addiw => {
                let mut f = flag_bit(F_A_RS1) | flag_bit(F_B_IMM);
                if writes {
                    f |= flag_bit(F_RD_SUMW);
                }
                entries.push(make_row(
                    start_mpc, next_arch_mpc, 0, true, instr.rs1, 0, rd_eff, instr.imm as u64, f,
                    ShiftOp::None, 0, StoreKind::None,
                ));
            }
            Op::And => {
                let mut f = flag_bit(F_A_RS1) | flag_bit(F_B_RS2);
                if writes {
                    f |= flag_bit(F_RD_AND);
                }
                entries.push(make_row(
                    start_mpc, next_arch_mpc, 0, true, instr.rs1, instr.rs2, rd_eff, 0, f,
                    ShiftOp::None, 0, StoreKind::None,
                ));
            }
            Op::Andi => {
                let mut f = flag_bit(F_A_RS1) | flag_bit(F_B_IMM);
                if writes {
                    f |= flag_bit(F_RD_AND);
                }
                entries.push(make_row(
                    start_mpc, next_arch_mpc, 0, true, instr.rs1, 0, rd_eff, instr.imm as u64, f,
                    ShiftOp::None, 0, StoreKind::None,
                ));
            }
            Op::Xor => {
                let mut f = flag_bit(F_A_RS1) | flag_bit(F_B_RS2);
                if writes {
                    f |= flag_bit(F_RD_XOR);
                }
                entries.push(make_row(
                    start_mpc, next_arch_mpc, 0, true, instr.rs1, instr.rs2, rd_eff, 0, f,
                    ShiftOp::None, 0, StoreKind::None,
                ));
            }
            Op::Xori => {
                let mut f = flag_bit(F_A_RS1) | flag_bit(F_B_IMM);
                if writes {
                    f |= flag_bit(F_RD_XOR);
                }
                entries.push(make_row(
                    start_mpc, next_arch_mpc, 0, true, instr.rs1, 0, rd_eff, instr.imm as u64, f,
                    ShiftOp::None, 0, StoreKind::None,
                ));
            }
            Op::Or => {
                let mut f = flag_bit(F_A_RS1) | flag_bit(F_B_RS2);
                if writes {
                    f |= flag_bit(F_RD_OR);
                }
                entries.push(make_row(
                    start_mpc, next_arch_mpc, 0, true, instr.rs1, instr.rs2, rd_eff, 0, f,
                    ShiftOp::None, 0, StoreKind::None,
                ));
            }
            Op::Ori => {
                let mut f = flag_bit(F_A_RS1) | flag_bit(F_B_IMM);
                if writes {
                    f |= flag_bit(F_RD_OR);
                }
                entries.push(make_row(
                    start_mpc, next_arch_mpc, 0, true, instr.rs1, 0, rd_eff, instr.imm as u64, f,
                    ShiftOp::None, 0, StoreKind::None,
                ));
            }
            Op::Slt => {
                let mut f = flag_bit(F_A_RS1) | flag_bit(F_B_NOT_RS2) | flag_bit(F_CIN);
                if writes {
                    f |= flag_bit(F_RD_LTS);
                }
                entries.push(make_row(
                    start_mpc, next_arch_mpc, 0, true, instr.rs1, instr.rs2, rd_eff, 0, f,
                    ShiftOp::None, 0, StoreKind::None,
                ));
            }
            Op::Sltu => {
                let mut f = flag_bit(F_A_RS1) | flag_bit(F_B_NOT_RS2) | flag_bit(F_CIN);
                if writes {
                    f |= flag_bit(F_RD_LTU);
                }
                entries.push(make_row(
                    start_mpc, next_arch_mpc, 0, true, instr.rs1, instr.rs2, rd_eff, 0, f,
                    ShiftOp::None, 0, StoreKind::None,
                ));
            }
            Op::Slti => {
                let mut f = flag_bit(F_A_RS1) | flag_bit(F_B_NOT_IMM) | flag_bit(F_CIN);
                if writes {
                    f |= flag_bit(F_RD_LTS);
                }
                entries.push(make_row(
                    start_mpc, next_arch_mpc, 0, true, instr.rs1, 0, rd_eff, instr.imm as u64, f,
                    ShiftOp::None, 0, StoreKind::None,
                ));
            }
            Op::Sltiu => {
                let mut f = flag_bit(F_A_RS1) | flag_bit(F_B_NOT_IMM) | flag_bit(F_CIN);
                if writes {
                    f |= flag_bit(F_RD_LTU);
                }
                entries.push(make_row(
                    start_mpc, next_arch_mpc, 0, true, instr.rs1, 0, rd_eff, instr.imm as u64, f,
                    ShiftOp::None, 0, StoreKind::None,
                ));
            }
            Op::Lui => {
                let f = if writes { flag_bit(F_RD_IMM) } else { 0 };
                entries.push(make_row(
                    start_mpc, next_arch_mpc, 0, true, 0, 0, rd_eff, instr.imm as u64, f,
                    ShiftOp::None, 0, StoreKind::None,
                ));
            }
            Op::Auipc => {
                let val = pc.wrapping_add(instr.imm as u64);
                let f = if writes { flag_bit(F_RD_IMM) } else { 0 };
                entries.push(make_row(
                    start_mpc, next_arch_mpc, 0, true, 0, 0, rd_eff, val, f, ShiftOp::None, 0,
                    StoreKind::None,
                ));
            }
            Op::Jal => {
                let br = target_mpc(pc, instr.imm)?;
                let mut f = flag_bit(F_IS_JAL);
                if writes {
                    f |= flag_bit(F_RD_IMM);
                }
                entries.push(make_row(
                    start_mpc,
                    next_arch_mpc,
                    br,
                    true,
                    0,
                    0,
                    rd_eff,
                    pc.wrapping_add(byte_len),
                    f,
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
            }
            Op::Jalr => {
                if writes && instr.imm != 0 {
                    // 2-uop expansion when both `rd != 0` and `imm != 0`:
                    //   uop 0: ADDI x32, rs1, imm
                    //   uop 1: JALR rd, x32, 0   (bc_imm = pc + byte_len)
                    entries.push(make_row(
                        start_mpc,
                        start_mpc + 1,
                        0,
                        true,
                        instr.rs1,
                        0,
                        SCRATCH_REG,
                        instr.imm as u64,
                        flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_RD_SUM),
                        ShiftOp::None,
                        0,
                        StoreKind::None,
                    ));
                    entries.push(make_row(
                        start_mpc + 1,
                        next_arch_mpc,
                        0,
                        false,
                        SCRATCH_REG,
                        0,
                        rd_eff,
                        pc.wrapping_add(byte_len),
                        flag_bit(F_A_RS1) | flag_bit(F_IS_JALR) | flag_bit(F_RD_IMM),
                        ShiftOp::None,
                        0,
                        StoreKind::None,
                    ));
                } else {
                    let mut f = flag_bit(F_A_RS1) | flag_bit(F_IS_JALR);
                    let imm_val = if writes {
                        f |= flag_bit(F_RD_IMM);
                        pc.wrapping_add(byte_len)
                    } else {
                        f |= flag_bit(F_B_IMM);
                        instr.imm as u64
                    };
                    entries.push(make_row(
                        start_mpc,
                        next_arch_mpc,
                        0,
                        true,
                        instr.rs1,
                        0,
                        rd_eff,
                        imm_val,
                        f,
                        ShiftOp::None,
                        0,
                        StoreKind::None,
                    ));
                }
            }
            Op::Beq | Op::Bne | Op::Blt | Op::Bge | Op::Bltu | Op::Bgeu => {
                let br = target_mpc(pc, instr.imm)?;
                let f = match instr.op {
                    Op::Beq => flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY),
                    Op::Bne => flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_NOT_CARRY),
                    Op::Blt => {
                        flag_bit(F_A_RS1)
                            | flag_bit(F_B_NOT_RS2)
                            | flag_bit(F_CIN)
                            | flag_bit(F_BR_LTS)
                    }
                    Op::Bge => {
                        flag_bit(F_A_RS1)
                            | flag_bit(F_B_NOT_RS2)
                            | flag_bit(F_CIN)
                            | flag_bit(F_BR_GES)
                    }
                    Op::Bltu => {
                        flag_bit(F_A_RS1)
                            | flag_bit(F_B_NOT_RS2)
                            | flag_bit(F_CIN)
                            | flag_bit(F_BR_NOT_CARRY)
                    }
                    Op::Bgeu => {
                        flag_bit(F_A_RS1)
                            | flag_bit(F_B_NOT_RS2)
                            | flag_bit(F_CIN)
                            | flag_bit(F_BR_CARRY)
                    }
                    _ => unreachable!(),
                };
                entries.push(make_row(
                    start_mpc,
                    next_arch_mpc,
                    br,
                    true,
                    instr.rs1,
                    instr.rs2,
                    0,
                    0,
                    f,
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
            }
            Op::Ld | Op::Lw | Op::Lwu | Op::Lh | Op::Lhu | Op::Lb | Op::Lbu => {
                let mut f = flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_MEM);
                let align_mask: u32 = match instr.op {
                    Op::Ld => 0b111,
                    Op::Lw | Op::Lwu => 0b011,
                    Op::Lh | Op::Lhu => 0b001,
                    Op::Lb | Op::Lbu => 0b000,
                    _ => unreachable!(),
                };
                if writes {
                    match instr.op {
                        Op::Ld => f |= flag_bit(F_RD_LD),
                        Op::Lw => f |= flag_bit(F_RD_LW) | flag_bit(F_SEXT_W32),
                        Op::Lwu => f |= flag_bit(F_RD_LW),
                        Op::Lh => f |= flag_bit(F_RD_LH) | flag_bit(F_SEXT_W16),
                        Op::Lhu => f |= flag_bit(F_RD_LH),
                        Op::Lb => f |= flag_bit(F_RD_LB) | flag_bit(F_SEXT_W8),
                        Op::Lbu => f |= flag_bit(F_RD_LB),
                        _ => unreachable!(),
                    }
                }
                entries.push(make_row(
                    start_mpc,
                    next_arch_mpc,
                    align_mask,
                    true,
                    instr.rs1,
                    0,
                    rd_eff,
                    instr.imm as u64,
                    f,
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
            }
            Op::Sb | Op::Sh | Op::Sw | Op::Sd => {
                let (sk, align_mask): (StoreKind, u32) = match instr.op {
                    Op::Sb => (StoreKind::Sb, 0b000),
                    Op::Sh => (StoreKind::Sh, 0b001),
                    Op::Sw => (StoreKind::Sw, 0b011),
                    Op::Sd => (StoreKind::Sd, 0b111),
                    _ => unreachable!(),
                };
                let f = flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_MEM);
                entries.push(make_row(
                    start_mpc,
                    next_arch_mpc,
                    align_mask,
                    true,
                    instr.rs1,
                    instr.rs2,
                    0,
                    instr.imm as u64,
                    f,
                    ShiftOp::None,
                    0,
                    sk,
                ));
            }
            Op::Slli | Op::Srli | Op::Srai | Op::Slliw | Op::Srliw | Op::Sraiw => {
                let sop = match instr.op {
                    Op::Slli => ShiftOp::Sll64,
                    Op::Srli => ShiftOp::Srl64,
                    Op::Srai => ShiftOp::Sra64,
                    Op::Slliw => ShiftOp::Sll32,
                    Op::Srliw => ShiftOp::Srl32,
                    Op::Sraiw => ShiftOp::Sra32,
                    _ => unreachable!(),
                };
                let mut f = flag_bit(F_A_RS1);
                if writes {
                    f |= flag_bit(F_RD_SHIFT);
                }
                entries.push(make_row(
                    start_mpc,
                    next_arch_mpc,
                    0,
                    true,
                    instr.rs1,
                    0,
                    rd_eff,
                    0,
                    f,
                    sop,
                    instr.shamt,
                    StoreKind::None,
                ));
            }
            Op::Sll | Op::Srl | Op::Sra => {
                let sop = match instr.op {
                    Op::Sll => ShiftOp::Sll64,
                    Op::Srl => ShiftOp::Srl64,
                    Op::Sra => ShiftOp::Sra64,
                    _ => unreachable!(),
                };
                for s in 0..6u8 {
                    let mpc = start_mpc + s as u32;
                    let fall = if s == 5 { next_arch_mpc } else { mpc + 1 };
                    let src = if s == 0 { instr.rs1 } else { SCRATCH_REG };
                    let dst = if s == 5 { rd_eff } else { SCRATCH_REG };
                    let mut f = flag_bit(F_A_RS1);
                    if dst != 0 {
                        f |= flag_bit(F_RD_COND_SHIFT);
                    }
                    entries.push(make_row(
                        mpc,
                        fall,
                        1u32 << s,
                        s == 0,
                        src,
                        instr.rs2,
                        dst,
                        0,
                        f,
                        sop,
                        1u8 << s,
                        StoreKind::None,
                    ));
                }
            }
            Op::Sllw => {
                // 5 conditional Sll64 (1, 2, 4, 8, 16) + 1 Addiw(rd, x32, 0)
                for s in 0..5u8 {
                    let mpc = start_mpc + s as u32;
                    let src = if s == 0 { instr.rs1 } else { SCRATCH_REG };
                    let f = flag_bit(F_A_RS1) | flag_bit(F_RD_COND_SHIFT);
                    entries.push(make_row(
                        mpc,
                        mpc + 1,
                        1u32 << s,
                        s == 0,
                        src,
                        instr.rs2,
                        SCRATCH_REG,
                        0,
                        f,
                        ShiftOp::Sll64,
                        1u8 << s,
                        StoreKind::None,
                    ));
                }
                let mpc = start_mpc + 5;
                let mut f = flag_bit(F_A_RS1) | flag_bit(F_B_IMM);
                if writes {
                    f |= flag_bit(F_RD_SUMW);
                }
                entries.push(make_row(
                    mpc,
                    next_arch_mpc,
                    0,
                    false,
                    SCRATCH_REG,
                    0,
                    rd_eff,
                    0,
                    f,
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
            }
            Op::Srlw | Op::Sraw => {
                // Step 0: SLLI x32, rs1, 32
                // Step 1: SRLI/SRAI x32, x32, 32 (zero- or sign-extends low 32 bits)
                // Steps 2..7: 5 conditional SRLI/SRAI by 1,2,4,8,16
                // Step 7: ADDIW rd, x32, 0 (sign-extends bit 31)
                let r_op = if instr.op == Op::Srlw {
                    ShiftOp::Srl64
                } else {
                    ShiftOp::Sra64
                };
                entries.push(make_row(
                    start_mpc,
                    start_mpc + 1,
                    0,
                    true,
                    instr.rs1,
                    0,
                    SCRATCH_REG,
                    0,
                    flag_bit(F_A_RS1) | flag_bit(F_RD_SHIFT),
                    ShiftOp::Sll64,
                    32,
                    StoreKind::None,
                ));
                entries.push(make_row(
                    start_mpc + 1,
                    start_mpc + 2,
                    0,
                    false,
                    SCRATCH_REG,
                    0,
                    SCRATCH_REG,
                    0,
                    flag_bit(F_A_RS1) | flag_bit(F_RD_SHIFT),
                    r_op,
                    32,
                    StoreKind::None,
                ));
                for s in 0..5u8 {
                    let mpc = start_mpc + 2 + s as u32;
                    entries.push(make_row(
                        mpc,
                        mpc + 1,
                        1u32 << s,
                        false,
                        SCRATCH_REG,
                        instr.rs2,
                        SCRATCH_REG,
                        0,
                        flag_bit(F_A_RS1) | flag_bit(F_RD_COND_SHIFT),
                        r_op,
                        1u8 << s,
                        StoreKind::None,
                    ));
                }
                let mut f = flag_bit(F_A_RS1) | flag_bit(F_B_IMM);
                if writes {
                    f |= flag_bit(F_RD_SUMW);
                }
                entries.push(make_row(
                    start_mpc + 7,
                    next_arch_mpc,
                    0,
                    false,
                    SCRATCH_REG,
                    0,
                    rd_eff,
                    0,
                    f,
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
            }
            Op::Fence => {
                entries.push(make_row(
                    start_mpc, next_arch_mpc, 0, true, 0, 0, 0, 0, 0, ShiftOp::None, 0,
                    StoreKind::None,
                ));
            }
            Op::Ecall => {
                if precompile_cfg.any() {
                    // Save `pc + 4` in REG_RET_PC and jump to shared precompile/exit dispatcher!
                    entries.push(make_row(
                        start_mpc,
                        start_mpc + 1,
                        0,
                        true,
                        0,
                        0,
                        REG_RET_PC,
                        pc.wrapping_add(byte_len),
                        flag_bit(F_RD_IMM),
                        ShiftOp::None,
                        0,
                        StoreKind::None,
                    ));
                    entries.push(make_row(
                        start_mpc + 1,
                        start_mpc + 1,
                        dispatch_mpc,
                        false,
                        0,
                        0,
                        0,
                        0,
                        flag_bit(F_IS_JAL),
                        ShiftOp::None,
                        0,
                        StoreKind::None,
                    ));
                } else {
                    // Clean halt: transition to self-looping `halt_mpc`.
                    entries.push(make_row(
                        start_mpc,
                        halt_mpc,
                        0,
                        true,
                        0,
                        0,
                        0,
                        0,
                        0,
                        ShiftOp::None,
                        0,
                        StoreKind::None,
                    ));
                }
            }
            Op::Ebreak => {
                // Trap: transition to self-looping `trap_mpc != halt_mpc` (unprovable!).
                entries.push(make_row(
                    start_mpc,
                    trap_mpc,
                    0,
                    true,
                    0,
                    0,
                    0,
                    0,
                    0,
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
            }
            op if muldiv_op_for(op).is_some() => {
                let md_op = muldiv_op_for(op).unwrap();
                let (flags, br) = if writes {
                    (
                        flag_bit(F_A_RS1) | flag_bit(F_B_RS2) | flag_bit(F_RD_MULDIV),
                        md_op as u32,
                    )
                } else {
                    (0, 0)
                };
                entries.push(make_row(
                    start_mpc,
                    next_arch_mpc,
                    br,
                    true,
                    instr.rs1,
                    instr.rs2,
                    rd_eff,
                    0,
                    flags,
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
            }
            // =================================================================
            // RV64A Single-Core Atomic Instructions (LR/SC/AMO*)
            // =================================================================
            Op::LrW | Op::LrD => {
                let is_w = matches!(instr.op, Op::LrW);
                let align_mask = if is_w { 0b011 } else { 0b111 };
                // uop 0: REG_LR_ADDR = rs1 (save before potentially overwriting rd == rs1)
                entries.push(make_row(
                    start_mpc,
                    start_mpc + 1,
                    0,
                    true,
                    instr.rs1,
                    0,
                    REG_LR_ADDR,
                    0,
                    flag_bit(F_A_RS1) | flag_bit(F_RD_SUM),
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
                // uop 1: REG_LR_VALID = 1
                entries.push(make_row(
                    start_mpc + 1,
                    start_mpc + 2,
                    0,
                    false,
                    0,
                    0,
                    REG_LR_VALID,
                    1,
                    flag_bit(F_RD_IMM),
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
                // uop 2: LW/LD rd_eff, 0(REG_LR_ADDR)
                let mut f_ld = flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_MEM);
                if writes {
                    if is_w {
                        f_ld |= flag_bit(F_RD_LW) | flag_bit(F_SEXT_W32);
                    } else {
                        f_ld |= flag_bit(F_RD_LD);
                    }
                }
                entries.push(make_row(
                    start_mpc + 2,
                    next_arch_mpc,
                    align_mask,
                    false,
                    REG_LR_ADDR,
                    0,
                    rd_eff,
                    0,
                    f_ld,
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
            }
            Op::ScW | Op::ScD => {
                let is_w = matches!(instr.op, Op::ScW);
                let (sk, align_mask) = if is_w {
                    (StoreKind::Sw, 0b011)
                } else {
                    (StoreKind::Sd, 0b111)
                };
                let fail_mpc = start_mpc + 5;
                // uop 0: BEQ REG_LR_VALID, x0, fail_mpc
                entries.push(make_row(
                    start_mpc,
                    start_mpc + 1,
                    fail_mpc,
                    true,
                    REG_LR_VALID,
                    0,
                    0,
                    0,
                    flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY),
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
                // uop 1: BNE rs1, REG_LR_ADDR, fail_mpc
                entries.push(make_row(
                    start_mpc + 1,
                    start_mpc + 2,
                    fail_mpc,
                    false,
                    instr.rs1,
                    REG_LR_ADDR,
                    0,
                    0,
                    flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_NOT_CARRY),
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
                // uop 2: SW/SD rs2, 0(rs1)
                entries.push(make_row(
                    start_mpc + 2,
                    start_mpc + 3,
                    align_mask,
                    false,
                    instr.rs1,
                    instr.rs2,
                    0,
                    0,
                    flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_MEM),
                    ShiftOp::None,
                    0,
                    sk,
                ));
                // uop 3: REG_LR_VALID = 0
                entries.push(make_row(
                    start_mpc + 3,
                    start_mpc + 4,
                    0,
                    false,
                    0,
                    0,
                    REG_LR_VALID,
                    0,
                    flag_bit(F_RD_IMM),
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
                // uop 4 (success): rd_eff = 0 -> next_arch_mpc
                entries.push(make_row(
                    start_mpc + 4,
                    next_arch_mpc,
                    0,
                    false,
                    0,
                    0,
                    rd_eff,
                    0,
                    if writes { flag_bit(F_RD_IMM) } else { 0 },
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
                // uop 5 (fail): REG_LR_VALID = 0
                entries.push(make_row(
                    fail_mpc,
                    fail_mpc + 1,
                    0,
                    false,
                    0,
                    0,
                    REG_LR_VALID,
                    0,
                    flag_bit(F_RD_IMM),
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
                // uop 6 (fail): rd_eff = 1 -> next_arch_mpc
                entries.push(make_row(
                    fail_mpc + 1,
                    next_arch_mpc,
                    0,
                    false,
                    0,
                    0,
                    rd_eff,
                    1,
                    if writes { flag_bit(F_RD_IMM) } else { 0 },
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
            }
            Op::AmoswapW | Op::AmoswapD => {
                let is_w = matches!(instr.op, Op::AmoswapW);
                let (sk, align_mask, ld_flags) = if is_w {
                    (
                        StoreKind::Sw,
                        0b011,
                        flag_bit(F_A_RS1)
                            | flag_bit(F_B_IMM)
                            | flag_bit(F_IS_MEM)
                            | flag_bit(F_RD_LW)
                            | flag_bit(F_SEXT_W32),
                    )
                } else {
                    (
                        StoreKind::Sd,
                        0b111,
                        flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_MEM) | flag_bit(F_RD_LD),
                    )
                };
                // uop 0: LW/LD REG_AMO_OLD, 0(rs1)
                entries.push(make_row(
                    start_mpc,
                    start_mpc + 1,
                    align_mask,
                    true,
                    instr.rs1,
                    0,
                    REG_AMO_OLD,
                    0,
                    ld_flags,
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
                // uop 1: SW/SD rs2, 0(rs1)
                entries.push(make_row(
                    start_mpc + 1,
                    start_mpc + 2,
                    align_mask,
                    false,
                    instr.rs1,
                    instr.rs2,
                    0,
                    0,
                    flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_MEM),
                    ShiftOp::None,
                    0,
                    sk,
                ));
                // uop 2: rd_eff = REG_AMO_OLD -> next_arch_mpc
                entries.push(make_row(
                    start_mpc + 2,
                    next_arch_mpc,
                    0,
                    false,
                    REG_AMO_OLD,
                    0,
                    rd_eff,
                    0,
                    if writes {
                        flag_bit(F_A_RS1) | flag_bit(F_RD_SUM)
                    } else {
                        0
                    },
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
            }
            Op::AmoaddW
            | Op::AmoaddD
            | Op::AmoxorW
            | Op::AmoxorD
            | Op::AmoandW
            | Op::AmoandD
            | Op::AmoorW
            | Op::AmoorD => {
                let is_w = matches!(
                    instr.op,
                    Op::AmoaddW | Op::AmoxorW | Op::AmoandW | Op::AmoorW
                );
                let (sk, align_mask, ld_flags) = if is_w {
                    (
                        StoreKind::Sw,
                        0b011,
                        flag_bit(F_A_RS1)
                            | flag_bit(F_B_IMM)
                            | flag_bit(F_IS_MEM)
                            | flag_bit(F_RD_LW)
                            | flag_bit(F_SEXT_W32),
                    )
                } else {
                    (
                        StoreKind::Sd,
                        0b111,
                        flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_MEM) | flag_bit(F_RD_LD),
                    )
                };
                let alu_flags = match instr.op {
                    Op::AmoaddW | Op::AmoaddD => {
                        flag_bit(F_A_RS1) | flag_bit(F_B_RS2) | flag_bit(F_RD_SUM)
                    }
                    Op::AmoxorW | Op::AmoxorD => {
                        flag_bit(F_A_RS1) | flag_bit(F_B_RS2) | flag_bit(F_RD_XOR)
                    }
                    Op::AmoandW | Op::AmoandD => {
                        flag_bit(F_A_RS1) | flag_bit(F_B_RS2) | flag_bit(F_RD_AND)
                    }
                    Op::AmoorW | Op::AmoorD => {
                        flag_bit(F_A_RS1) | flag_bit(F_B_RS2) | flag_bit(F_RD_OR)
                    }
                    _ => unreachable!(),
                };
                // uop 0: LW/LD REG_AMO_OLD, 0(rs1)
                entries.push(make_row(
                    start_mpc,
                    start_mpc + 1,
                    align_mask,
                    true,
                    instr.rs1,
                    0,
                    REG_AMO_OLD,
                    0,
                    ld_flags,
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
                // uop 1: REG_AMO_NEW = REG_AMO_OLD <op> rs2
                entries.push(make_row(
                    start_mpc + 1,
                    start_mpc + 2,
                    0,
                    false,
                    REG_AMO_OLD,
                    instr.rs2,
                    REG_AMO_NEW,
                    0,
                    alu_flags,
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
                // uop 2: SW/SD REG_AMO_NEW, 0(rs1)
                entries.push(make_row(
                    start_mpc + 2,
                    start_mpc + 3,
                    align_mask,
                    false,
                    instr.rs1,
                    REG_AMO_NEW,
                    0,
                    0,
                    flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_MEM),
                    ShiftOp::None,
                    0,
                    sk,
                ));
                // uop 3: rd_eff = REG_AMO_OLD -> next_arch_mpc
                entries.push(make_row(
                    start_mpc + 3,
                    next_arch_mpc,
                    0,
                    false,
                    REG_AMO_OLD,
                    0,
                    rd_eff,
                    0,
                    if writes {
                        flag_bit(F_A_RS1) | flag_bit(F_RD_SUM)
                    } else {
                        0
                    },
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
            }
            Op::AmominD | Op::AmomaxD | Op::AmominuD | Op::AmomaxuD => {
                // Skip store when `REG_AMO_OLD` already wins the min/max comparison.
                let skip_flags = match instr.op {
                    Op::AmominD => {
                        flag_bit(F_A_RS1)
                            | flag_bit(F_B_NOT_RS2)
                            | flag_bit(F_CIN)
                            | flag_bit(F_BR_LTS)
                    }
                    Op::AmomaxD => {
                        flag_bit(F_A_RS1)
                            | flag_bit(F_B_NOT_RS2)
                            | flag_bit(F_CIN)
                            | flag_bit(F_BR_GES)
                    }
                    Op::AmominuD => {
                        flag_bit(F_A_RS1)
                            | flag_bit(F_B_NOT_RS2)
                            | flag_bit(F_CIN)
                            | flag_bit(F_BR_NOT_CARRY)
                    }
                    Op::AmomaxuD => {
                        flag_bit(F_A_RS1)
                            | flag_bit(F_B_NOT_RS2)
                            | flag_bit(F_CIN)
                            | flag_bit(F_BR_CARRY)
                    }
                    _ => unreachable!(),
                };
                // uop 0: LD REG_AMO_OLD, 0(rs1)
                entries.push(make_row(
                    start_mpc,
                    start_mpc + 1,
                    0b111,
                    true,
                    instr.rs1,
                    0,
                    REG_AMO_OLD,
                    0,
                    flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_MEM) | flag_bit(F_RD_LD),
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
                // uop 1: branch to `start_mpc + 3` if `old` wins
                entries.push(make_row(
                    start_mpc + 1,
                    start_mpc + 2,
                    start_mpc + 3,
                    false,
                    REG_AMO_OLD,
                    instr.rs2,
                    0,
                    0,
                    skip_flags,
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
                // uop 2: SD rs2, 0(rs1)
                entries.push(make_row(
                    start_mpc + 2,
                    start_mpc + 3,
                    0b111,
                    false,
                    instr.rs1,
                    instr.rs2,
                    0,
                    0,
                    flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_MEM),
                    ShiftOp::None,
                    0,
                    StoreKind::Sd,
                ));
                // uop 3: rd_eff = REG_AMO_OLD -> next_arch_mpc
                entries.push(make_row(
                    start_mpc + 3,
                    next_arch_mpc,
                    0,
                    false,
                    REG_AMO_OLD,
                    0,
                    rd_eff,
                    0,
                    if writes {
                        flag_bit(F_A_RS1) | flag_bit(F_RD_SUM)
                    } else {
                        0
                    },
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
            }
            Op::AmominW | Op::AmomaxW | Op::AmominuW | Op::AmomaxuW => {
                // Sign-extending both 32-bit operands to 64 bits preserves BOTH signed and unsigned 32-bit order!
                let skip_flags = match instr.op {
                    Op::AmominW => {
                        flag_bit(F_A_RS1)
                            | flag_bit(F_B_NOT_RS2)
                            | flag_bit(F_CIN)
                            | flag_bit(F_BR_LTS)
                    }
                    Op::AmomaxW => {
                        flag_bit(F_A_RS1)
                            | flag_bit(F_B_NOT_RS2)
                            | flag_bit(F_CIN)
                            | flag_bit(F_BR_GES)
                    }
                    Op::AmominuW => {
                        flag_bit(F_A_RS1)
                            | flag_bit(F_B_NOT_RS2)
                            | flag_bit(F_CIN)
                            | flag_bit(F_BR_NOT_CARRY)
                    }
                    Op::AmomaxuW => {
                        flag_bit(F_A_RS1)
                            | flag_bit(F_B_NOT_RS2)
                            | flag_bit(F_CIN)
                            | flag_bit(F_BR_CARRY)
                    }
                    _ => unreachable!(),
                };
                // uop 0: LW REG_AMO_OLD, 0(rs1)  (sign-extended 32->64)
                entries.push(make_row(
                    start_mpc,
                    start_mpc + 1,
                    0b011,
                    true,
                    instr.rs1,
                    0,
                    REG_AMO_OLD,
                    0,
                    flag_bit(F_A_RS1)
                        | flag_bit(F_B_IMM)
                        | flag_bit(F_IS_MEM)
                        | flag_bit(F_RD_LW)
                        | flag_bit(F_SEXT_W32),
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
                // uop 1: ADDIW REG_AMO_NEW, rs2, 0 (sign-extend rs2[31:0] to 64 bits)
                entries.push(make_row(
                    start_mpc + 1,
                    start_mpc + 2,
                    0,
                    false,
                    instr.rs2,
                    0,
                    REG_AMO_NEW,
                    0,
                    flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_RD_SUMW),
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
                // uop 2: branch to `start_mpc + 4` if `old` wins
                entries.push(make_row(
                    start_mpc + 2,
                    start_mpc + 3,
                    start_mpc + 4,
                    false,
                    REG_AMO_OLD,
                    REG_AMO_NEW,
                    0,
                    0,
                    skip_flags,
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
                // uop 3: SW REG_AMO_NEW, 0(rs1)
                entries.push(make_row(
                    start_mpc + 3,
                    start_mpc + 4,
                    0b011,
                    false,
                    instr.rs1,
                    REG_AMO_NEW,
                    0,
                    0,
                    flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_MEM),
                    ShiftOp::None,
                    0,
                    StoreKind::Sw,
                ));
                // uop 4: rd_eff = REG_AMO_OLD -> next_arch_mpc
                entries.push(make_row(
                    start_mpc + 4,
                    next_arch_mpc,
                    0,
                    false,
                    REG_AMO_OLD,
                    0,
                    rd_eff,
                    0,
                    if writes {
                        flag_bit(F_A_RS1) | flag_bit(F_RD_SUM)
                    } else {
                        0
                    },
                    ShiftOp::None,
                    0,
                    StoreKind::None,
                ));
            }
            other => return Err(Rv64Error::UnsupportedOp(other, pc)),
        }
    }

    // Shared hardware precompile dispatcher + DMA micro-op stubs (only when precompiles enabled!)
    let mut dma_ops: Vec<u16> = if precompile_cfg.any() {
        vec![0u16; entries.len()]
    } else {
        Vec::new()
    };
    if precompile_cfg.any() {
        let dispatch_uops = 3
            + 2 * (precompile_cfg.sha256 as usize
                + precompile_cfg.keccak as usize
                + precompile_cfg.gf128 as usize
                + precompile_cfg.gf128_dot as usize
                + precompile_cfg.gf128_mul16 as usize
                + precompile_cfg.mul32_8 as usize
                + precompile_cfg.ntt_bfly8 as usize
                + precompile_cfg.blake3 as usize
                + precompile_cfg.uint256 as usize
                + precompile_cfg.m31_mul8 as usize
                + precompile_cfg.gfb254_mul as usize
                + custom_ccs_specs.len())
            + if precompile_cfg.hint { 16 } else { 0 };
        let sha_stub_mpc = dispatch_mpc + dispatch_uops as u32;
        let kec_stub_mpc = sha_stub_mpc + if precompile_cfg.sha256 { 22 } else { 0 };
        let gf_stub_mpc = kec_stub_mpc + if precompile_cfg.keccak { 77 } else { 0 };
        let gf_dot_stub_mpc = gf_stub_mpc + if precompile_cfg.gf128 { 10 } else { 0 };
        let gf_mul16_stub_mpc = gf_dot_stub_mpc + if precompile_cfg.gf128_dot { 72 } else { 0 };
        let mul32_8_stub_mpc =
            gf_mul16_stub_mpc + if precompile_cfg.gf128_mul16 { 130 } else { 0 };
        let ntt_bfly8_stub_mpc = mul32_8_stub_mpc + if precompile_cfg.mul32_8 { 26 } else { 0 };
        let blake3_stub_mpc = ntt_bfly8_stub_mpc + if precompile_cfg.ntt_bfly8 { 31 } else { 0 };
        let uint256_stub_mpc = blake3_stub_mpc + if precompile_cfg.blake3 { 34 } else { 0 };
        let m31_mul8_stub_mpc = uint256_stub_mpc + if precompile_cfg.uint256 { 22 } else { 0 };
        let gfb254_mul_stub_mpc =
            m31_mul8_stub_mpc + if precompile_cfg.m31_mul8 { 18 } else { 0 };
        let mut ccs_cur_stub_mpc =
            gfb254_mul_stub_mpc + if precompile_cfg.gfb254_mul { 18 } else { 0 };
        let mut ccs_stub_mpcs: Vec<u32> = Vec::with_capacity(custom_ccs_specs.len());
        for sp in &custom_ccs_specs {
            ccs_stub_mpcs.push(ccs_cur_stub_mpc);
            ccs_cur_stub_mpc += (2 + sp.num_in_words() + 2 * sp.num_out_words()) as u32;
        }
        let hint_read16_stub_mpc = ccs_cur_stub_mpc;
        let hint_read_stub_mpc = hint_read16_stub_mpc + 37;
        let hint_len_stub_mpc = hint_read_stub_mpc + 6;
        let commit_stub_mpc = hint_len_stub_mpc + 5;
        let write_stub_mpc = commit_stub_mpc + 5;
        let read_stub_mpc = write_stub_mpc + 2;
        let clock_stub_mpc = read_stub_mpc + 2;
        let verify_deferred_stub_mpc = clock_stub_mpc + 2;
        let mut push_stub = |row: BytecodeEntry, dma: u16| {
            entries.push(row);
            dma_ops.push(dma);
        };
        let stub_row = |mpc: u32,
                        fall: u32,
                        br: u32,
                        rs1: u8,
                        rs2: u8,
                        rd: u8,
                        imm: u64,
                        flags: u32,
                        sk: StoreKind| BytecodeEntry {
            micro_pc: mpc,
            fallthrough_mpc: fall,
            branch_mpc: br,
            arch_pc_half: 0,
            is_first_uop: false,
            rs1,
            rs2,
            rd,
            imm,
            flags,
            shift_op: ShiftOp::None,
            shift_amt: 0,
            store_kind: sk,
        };
        let mut m = dispatch_mpc;
        if precompile_cfg.gf128 {
            push_stub(
                stub_row(m, m + 1, 0, 0, 0, REG_DMA_TMP, SYS_GF128_MUL, flag_bit(F_RD_IMM), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 1, m + 2, gf_stub_mpc, 17, REG_DMA_TMP, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
            m += 2;
        }
        if precompile_cfg.sha256 {
            push_stub(
                stub_row(m, m + 1, 0, 0, 0, REG_DMA_TMP, SYS_SHA256_COMPRESS, flag_bit(F_RD_IMM), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 1, m + 2, sha_stub_mpc, 17, REG_DMA_TMP, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
            m += 2;
        }
        if precompile_cfg.keccak {
            push_stub(
                stub_row(m, m + 1, 0, 0, 0, REG_DMA_TMP, SYS_KECCAK_PERMUTE, flag_bit(F_RD_IMM), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 1, m + 2, kec_stub_mpc, 17, REG_DMA_TMP, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
            m += 2;
        }
        if precompile_cfg.gf128_dot {
            push_stub(
                stub_row(m, m + 1, 0, 0, 0, REG_DMA_TMP, SYS_GF128_DOT16, flag_bit(F_RD_IMM), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 1, m + 2, gf_dot_stub_mpc, 17, REG_DMA_TMP, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
            m += 2;
        }
        if precompile_cfg.gf128_mul16 {
            push_stub(
                stub_row(m, m + 1, 0, 0, 0, REG_DMA_TMP, SYS_GF128_MUL16, flag_bit(F_RD_IMM), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 1, m + 2, gf_mul16_stub_mpc, 17, REG_DMA_TMP, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
            m += 2;
        }
        if precompile_cfg.mul32_8 {
            push_stub(
                stub_row(m, m + 1, 0, 0, 0, REG_DMA_TMP, SYS_MUL32_8, flag_bit(F_RD_IMM), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 1, m + 2, mul32_8_stub_mpc, 17, REG_DMA_TMP, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
            m += 2;
        }
        if precompile_cfg.ntt_bfly8 {
            push_stub(
                stub_row(m, m + 1, 0, 0, 0, REG_DMA_TMP, SYS_NTT_BFLY8, flag_bit(F_RD_IMM), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 1, m + 2, ntt_bfly8_stub_mpc, 17, REG_DMA_TMP, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
            m += 2;
        }
        if precompile_cfg.blake3 {
            push_stub(
                stub_row(m, m + 1, 0, 0, 0, REG_DMA_TMP, SYS_BLAKE3_COMPRESS, flag_bit(F_RD_IMM), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 1, m + 2, blake3_stub_mpc, 17, REG_DMA_TMP, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
            m += 2;
        }
        if precompile_cfg.uint256 {
            push_stub(
                stub_row(m, m + 1, 0, 0, 0, REG_DMA_TMP, SYS_UINT256_MODMUL, flag_bit(F_RD_IMM), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 1, m + 2, uint256_stub_mpc, 17, REG_DMA_TMP, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
            m += 2;
        }
        if precompile_cfg.m31_mul8 {
            push_stub(
                stub_row(m, m + 1, 0, 0, 0, REG_DMA_TMP, SYS_M31_MUL8, flag_bit(F_RD_IMM), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 1, m + 2, m31_mul8_stub_mpc, 17, REG_DMA_TMP, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
            m += 2;
        }
        if precompile_cfg.gfb254_mul {
            push_stub(
                stub_row(m, m + 1, 0, 0, 0, REG_DMA_TMP, SYS_GFB254_MUL, flag_bit(F_RD_IMM), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 1, m + 2, gfb254_mul_stub_mpc, 17, REG_DMA_TMP, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
            m += 2;
        }
        for (idx, sp) in custom_ccs_specs.iter().enumerate() {
            let slot = sp.tag.saturating_sub(TAG_CUSTOM_CCS_BASE);
            push_stub(
                stub_row(
                    m,
                    m + 1,
                    0,
                    0,
                    0,
                    REG_DMA_TMP,
                    SYS_CUSTOM_CCS_BASE + slot,
                    flag_bit(F_RD_IMM),
                    StoreKind::None,
                ),
                0,
            );
            push_stub(
                stub_row(
                    m + 1,
                    m + 2,
                    ccs_stub_mpcs[idx],
                    17,
                    REG_DMA_TMP,
                    0,
                    0,
                    flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY),
                    StoreKind::None,
                ),
                0,
            );
            m += 2;
        }
        if precompile_cfg.hint {
            push_stub(
                stub_row(m, m + 1, 0, 0, 0, REG_DMA_TMP, SYS_HINT, flag_bit(F_RD_IMM), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 1, m + 2, hint_read_stub_mpc, 17, REG_DMA_TMP, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
            m += 2;
            push_stub(
                stub_row(m, m + 1, 0, 0, 0, REG_DMA_TMP, SYS_HINT_READ16, flag_bit(F_RD_IMM), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 1, m + 2, hint_read16_stub_mpc, 17, REG_DMA_TMP, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
            m += 2;
            push_stub(
                stub_row(m, m + 1, 0, 0, 0, REG_DMA_TMP, SYS_COMMIT, flag_bit(F_RD_IMM), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 1, m + 2, commit_stub_mpc, 17, REG_DMA_TMP, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
            m += 2;
            // Place SYS_HINT_LEN and a7 == 0 / SYS_EXIT before infrequent SYS_WRITE/SYS_READ/SYS_CLOCK
            // so SYS_HINT (<=10), SYS_COMMIT (13), SYS_HINT_LEN (<=15), and SYS_EXIT (13) all fit in < 2^4 cycles.
            push_stub(
                stub_row(m, m + 1, 0, 0, 0, REG_DMA_TMP, SYS_HINT_LEN, flag_bit(F_RD_IMM), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 1, m + 2, hint_len_stub_mpc, 17, REG_DMA_TMP, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
            m += 2;
            push_stub(
                stub_row(m, m + 1, halt_mpc, 17, 0, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 1, m + 2, 0, 0, 0, REG_DMA_TMP, SYS_EXIT, flag_bit(F_RD_IMM), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 2, m + 3, halt_mpc, 17, REG_DMA_TMP, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
            m += 3;
            push_stub(
                stub_row(m, m + 1, 0, 0, 0, REG_DMA_TMP, SYS_WRITE, flag_bit(F_RD_IMM), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 1, m + 2, write_stub_mpc, 17, REG_DMA_TMP, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
            m += 2;
            push_stub(
                stub_row(m, m + 1, 0, 0, 0, REG_DMA_TMP, SYS_READ, flag_bit(F_RD_IMM), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 1, m + 2, read_stub_mpc, 17, REG_DMA_TMP, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
            m += 2;
            push_stub(
                stub_row(m, m + 1, 0, 0, 0, REG_DMA_TMP, SYS_CLOCK, flag_bit(F_RD_IMM), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 1, m + 2, clock_stub_mpc, 17, REG_DMA_TMP, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
            m += 2;
            push_stub(
                stub_row(m, m + 1, 0, 0, 0, REG_DMA_TMP, SYS_VERIFY_DEFERRED, flag_bit(F_RD_IMM), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 1, trap_mpc, verify_deferred_stub_mpc, 17, REG_DMA_TMP, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
        } else {
            // Check a7 == 0 -> halt_mpc; a7 == SYS_EXIT (93) -> halt_mpc; else -> trap_mpc
            push_stub(
                stub_row(m, m + 1, halt_mpc, 17, 0, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 1, m + 2, 0, 0, 0, REG_DMA_TMP, SYS_EXIT, flag_bit(F_RD_IMM), StoreKind::None),
                0,
            );
            push_stub(
                stub_row(m + 2, trap_mpc, halt_mpc, 17, REG_DMA_TMP, 0, 0, flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY), StoreKind::None),
                0,
            );
        }

        let emit_dma_block = |push_stub: &mut dyn FnMut(BytecodeEntry, u16),
                              start_m: u32,
                              tag: u64,
                              in_ptrs: &[(u8, usize)],
                              n_out: usize| {
            let mut cur = start_m;
            // call_id += 1
            push_stub(
                stub_row(cur, cur + 1, 0, REG_PRECOMPILE_CID, 0, REG_PRECOMPILE_CID, 1, flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_RD_SUM), StoreKind::None),
                0,
            );
            cur += 1;
            let mut beat_in = 0usize;
            for &(ptr_reg, n_words) in in_ptrs {
                for off in 0..n_words {
                    push_stub(
                        stub_row(
                            cur,
                            cur + 1,
                            0b111,
                            ptr_reg,
                            REG_PRECOMPILE_CID,
                            REG_DMA_TMP,
                            (off * 8) as u64,
                            flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_MEM) | flag_bit(F_RD_LD),
                            StoreKind::None,
                        ),
                        encode_dma_op(tag, false, beat_in),
                    );
                    cur += 1;
                    beat_in += 1;
                }
            }
            for b_out in 0..n_out {
                push_stub(
                    stub_row(cur, cur + 1, 0, 0, REG_PRECOMPILE_CID, REG_DMA_TMP, 0, flag_bit(F_RD_MULDIV), StoreKind::None),
                    encode_dma_op(tag, true, b_out),
                );
                cur += 1;
                push_stub(
                    stub_row(
                        cur,
                        cur + 1,
                        0b111,
                        10,
                        REG_DMA_TMP,
                        0,
                        (b_out * 8) as u64,
                        flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_MEM),
                        StoreKind::Sd,
                    ),
                    0,
                );
                cur += 1;
            }
            // Return via JALR x0, x35, 0
            push_stub(
                stub_row(cur, cur + 1, 0, REG_RET_PC, 0, 0, 0, flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_JALR), StoreKind::None),
                0,
            );
        };

        if precompile_cfg.sha256 {
            emit_dma_block(&mut push_stub, sha_stub_mpc, TAG_SHA256, &[(10, 4), (11, 8)], 4);
        }
        if precompile_cfg.keccak {
            emit_dma_block(&mut push_stub, kec_stub_mpc, TAG_KECCAK, &[(10, 25)], 25);
        }
        if precompile_cfg.gf128 {
            emit_dma_block(&mut push_stub, gf_stub_mpc, TAG_GF128, &[(10, 2), (11, 2)], 2);
        }
        if precompile_cfg.gf128_dot {
            emit_dma_block(
                &mut push_stub,
                gf_dot_stub_mpc,
                TAG_GF128_DOT,
                &[(10, 2), (11, 32), (12, 32)],
                2,
            );
        }
        if precompile_cfg.gf128_mul16 {
            emit_dma_block(
                &mut push_stub,
                gf_mul16_stub_mpc,
                TAG_GF128_MUL16,
                &[(11, 32), (12, 32)],
                32,
            );
        }
        if precompile_cfg.mul32_8 {
            emit_dma_block(
                &mut push_stub,
                mul32_8_stub_mpc,
                TAG_MUL32_8,
                &[(11, 4), (12, 4)],
                8,
            );
        }
        if precompile_cfg.ntt_bfly8 {
            emit_dma_block(
                &mut push_stub,
                ntt_bfly8_stub_mpc,
                TAG_NTT_BFLY8,
                &[(11, 4), (12, 4), (13, 5)],
                8,
            );
        }
        if precompile_cfg.blake3 {
            emit_dma_block(
                &mut push_stub,
                blake3_stub_mpc,
                TAG_BLAKE3,
                &[(10, 8), (11, 8)],
                8,
            );
        }
        if precompile_cfg.uint256 {
            emit_dma_block(
                &mut push_stub,
                uint256_stub_mpc,
                TAG_UINT256,
                &[(10, 4), (11, 4), (12, 4)],
                4,
            );
        }
        if precompile_cfg.m31_mul8 {
            emit_dma_block(
                &mut push_stub,
                m31_mul8_stub_mpc,
                TAG_M31_MUL8,
                &[(11, 4), (12, 4)],
                4,
            );
        }
        if precompile_cfg.gfb254_mul {
            emit_dma_block(
                &mut push_stub,
                gfb254_mul_stub_mpc,
                TAG_GFB254_MUL,
                &[(10, 4), (11, 4)],
                4,
            );
        }
        for (idx, sp) in custom_ccs_specs.iter().enumerate() {
            emit_dma_block(
                &mut push_stub,
                ccs_stub_mpcs[idx],
                sp.tag,
                &[(11, sp.num_in_words())],
                sp.num_out_words(),
            );
        }
        if precompile_cfg.hint {
            // hint_read16_stub (37 uops):
            //   +0: beq REG_HINT_INITED, x0, +35 (cold-init initial total length once)
            //   +1: REG_HINT_REM -= 16 (traps to trap_mpc if REG_HINT_REM <u 16)
            //   +2..+33: 16x (DMA_OP_HINT_READ -> REG_DMA_TMP, Sd [a0 + 8*i])
            //   +34: JALR x0, REG_RET_PC
            //   +35..+36: cold-init REG_HINT_REM = DMA_OP_HINT_LEN, REG_HINT_INITED = 1; j (+1)
            push_stub(
                stub_row(
                    hint_read16_stub_mpc,
                    hint_read16_stub_mpc + 1,
                    hint_read16_stub_mpc + 35,
                    REG_HINT_INITED,
                    0,
                    0,
                    0,
                    flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY),
                    StoreKind::None,
                ),
                0,
            );
            push_stub(
                stub_row(
                    hint_read16_stub_mpc + 1,
                    hint_read16_stub_mpc + 2,
                    trap_mpc,
                    REG_HINT_REM,
                    0,
                    REG_HINT_REM,
                    16,
                    flag_bit(F_A_RS1)
                        | flag_bit(F_B_NOT_IMM)
                        | flag_bit(F_CIN)
                        | flag_bit(F_RD_SUM)
                        | flag_bit(F_BR_NOT_CARRY),
                    StoreKind::None,
                ),
                0,
            );
            for i in 0..16usize {
                let cur = hint_read16_stub_mpc + 2 + (2 * i) as u32;
                push_stub(
                    stub_row(
                        cur,
                        cur + 1,
                        0,
                        0,
                        0,
                        REG_DMA_TMP,
                        0,
                        flag_bit(F_RD_MULDIV),
                        StoreKind::None,
                    ),
                    DMA_OP_HINT_READ,
                );
                push_stub(
                    stub_row(
                        cur + 1,
                        cur + 2,
                        0b111,
                        10,
                        REG_DMA_TMP,
                        0,
                        (i * 8) as u64,
                        flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_MEM),
                        StoreKind::Sd,
                    ),
                    0,
                );
            }
            push_stub(
                stub_row(
                    hint_read16_stub_mpc + 34,
                    hint_read16_stub_mpc + 35,
                    0,
                    REG_RET_PC,
                    0,
                    0,
                    0,
                    flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_JALR),
                    StoreKind::None,
                ),
                0,
            );
            push_stub(
                stub_row(
                    hint_read16_stub_mpc + 35,
                    hint_read16_stub_mpc + 36,
                    0,
                    0,
                    0,
                    REG_HINT_REM,
                    0,
                    flag_bit(F_RD_MULDIV),
                    StoreKind::None,
                ),
                DMA_OP_HINT_LEN,
            );
            push_stub(
                stub_row(
                    hint_read16_stub_mpc + 36,
                    hint_read16_stub_mpc + 1,
                    hint_read16_stub_mpc + 1,
                    0,
                    0,
                    REG_HINT_INITED,
                    1,
                    flag_bit(F_RD_IMM) | flag_bit(F_IS_JAL),
                    StoreKind::None,
                ),
                0,
            );

            // hint_read_stub (6 uops):
            //   +0: beq REG_HINT_INITED, x0, +4
            //   +1: REG_HINT_REM -= 1 (traps to trap_mpc if REG_HINT_REM == 0)
            //   +2: DMA_OP_HINT_READ -> a0 (x10)
            //   +3: JALR x0, REG_RET_PC
            //   +4..+5: cold-init REG_HINT_REM = DMA_OP_HINT_LEN, REG_HINT_INITED = 1; j (+1)
            push_stub(
                stub_row(
                    hint_read_stub_mpc,
                    hint_read_stub_mpc + 1,
                    hint_read_stub_mpc + 4,
                    REG_HINT_INITED,
                    0,
                    0,
                    0,
                    flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY),
                    StoreKind::None,
                ),
                0,
            );
            push_stub(
                stub_row(
                    hint_read_stub_mpc + 1,
                    hint_read_stub_mpc + 2,
                    trap_mpc,
                    REG_HINT_REM,
                    0,
                    REG_HINT_REM,
                    1,
                    flag_bit(F_A_RS1)
                        | flag_bit(F_B_NOT_IMM)
                        | flag_bit(F_CIN)
                        | flag_bit(F_RD_SUM)
                        | flag_bit(F_BR_NOT_CARRY),
                    StoreKind::None,
                ),
                0,
            );
            push_stub(
                stub_row(
                    hint_read_stub_mpc + 2,
                    hint_read_stub_mpc + 3,
                    0,
                    0,
                    0,
                    10,
                    0,
                    flag_bit(F_RD_MULDIV),
                    StoreKind::None,
                ),
                DMA_OP_HINT_READ,
            );
            push_stub(
                stub_row(
                    hint_read_stub_mpc + 3,
                    hint_read_stub_mpc + 4,
                    0,
                    REG_RET_PC,
                    0,
                    0,
                    0,
                    flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_JALR),
                    StoreKind::None,
                ),
                0,
            );
            push_stub(
                stub_row(
                    hint_read_stub_mpc + 4,
                    hint_read_stub_mpc + 5,
                    0,
                    0,
                    0,
                    REG_HINT_REM,
                    0,
                    flag_bit(F_RD_MULDIV),
                    StoreKind::None,
                ),
                DMA_OP_HINT_LEN,
            );
            push_stub(
                stub_row(
                    hint_read_stub_mpc + 5,
                    hint_read_stub_mpc + 1,
                    hint_read_stub_mpc + 1,
                    0,
                    0,
                    REG_HINT_INITED,
                    1,
                    flag_bit(F_RD_IMM) | flag_bit(F_IS_JAL),
                    StoreKind::None,
                ),
                0,
            );

            // hint_len_stub (5 uops):
            //   +0: beq REG_HINT_INITED, x0, +3
            //   +1: add a0 (x10), REG_HINT_REM, x0  (CPU-R1CS-constrained remaining counter!)
            //   +2: JALR x0, REG_RET_PC
            //   +3..+4: cold-init REG_HINT_REM = DMA_OP_HINT_LEN, REG_HINT_INITED = 1; j (+1)
            push_stub(
                stub_row(
                    hint_len_stub_mpc,
                    hint_len_stub_mpc + 1,
                    hint_len_stub_mpc + 3,
                    REG_HINT_INITED,
                    0,
                    0,
                    0,
                    flag_bit(F_A_EQ) | flag_bit(F_CIN) | flag_bit(F_BR_CARRY),
                    StoreKind::None,
                ),
                0,
            );
            push_stub(
                stub_row(
                    hint_len_stub_mpc + 1,
                    hint_len_stub_mpc + 2,
                    0,
                    REG_HINT_REM,
                    0,
                    10,
                    0,
                    flag_bit(F_A_RS1) | flag_bit(F_RD_SUM),
                    StoreKind::None,
                ),
                0,
            );
            push_stub(
                stub_row(
                    hint_len_stub_mpc + 2,
                    hint_len_stub_mpc + 3,
                    0,
                    REG_RET_PC,
                    0,
                    0,
                    0,
                    flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_JALR),
                    StoreKind::None,
                ),
                0,
            );
            push_stub(
                stub_row(
                    hint_len_stub_mpc + 3,
                    hint_len_stub_mpc + 4,
                    0,
                    0,
                    0,
                    REG_HINT_REM,
                    0,
                    flag_bit(F_RD_MULDIV),
                    StoreKind::None,
                ),
                DMA_OP_HINT_LEN,
            );
            push_stub(
                stub_row(
                    hint_len_stub_mpc + 4,
                    hint_len_stub_mpc + 1,
                    hint_len_stub_mpc + 1,
                    0,
                    0,
                    REG_HINT_INITED,
                    1,
                    flag_bit(F_RD_IMM) | flag_bit(F_IS_JAL),
                    StoreKind::None,
                ),
                0,
            );
            // commit_stub (5 uops): load 32-byte digest at *a0 into x36..x39, JALR x0, REG_RET_PC
            for i in 0..4u8 {
                push_stub(
                    stub_row(
                        commit_stub_mpc + i as u32,
                        commit_stub_mpc + i as u32 + 1,
                        0b111,
                        10,
                        0,
                        REG_PUB_IO_0 + i,
                        (i as u64) * 8,
                        flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_MEM) | flag_bit(F_RD_LD),
                        StoreKind::None,
                    ),
                    0,
                );
            }
            push_stub(
                stub_row(
                    commit_stub_mpc + 4,
                    commit_stub_mpc + 5,
                    0,
                    REG_RET_PC,
                    0,
                    0,
                    0,
                    flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_JALR),
                    StoreKind::None,
                ),
                0,
            );
            // write_stub (2 uops): a0 = a2 (len), JALR x0, REG_RET_PC
            push_stub(
                stub_row(
                    write_stub_mpc,
                    write_stub_mpc + 1,
                    0,
                    0,
                    12,
                    10,
                    0,
                    flag_bit(F_B_RS2) | flag_bit(F_RD_SUM),
                    StoreKind::None,
                ),
                0,
            );
            push_stub(
                stub_row(
                    write_stub_mpc + 1,
                    write_stub_mpc + 2,
                    0,
                    REG_RET_PC,
                    0,
                    0,
                    0,
                    flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_JALR),
                    StoreKind::None,
                ),
                0,
            );
            // read_stub (2 uops): a0 = -38 (-ENOSYS), JALR x0, REG_RET_PC
            push_stub(
                stub_row(
                    read_stub_mpc,
                    read_stub_mpc + 1,
                    0,
                    0,
                    0,
                    10,
                    (-38i64) as u64,
                    flag_bit(F_RD_IMM),
                    StoreKind::None,
                ),
                0,
            );
            push_stub(
                stub_row(
                    read_stub_mpc + 1,
                    read_stub_mpc + 2,
                    0,
                    REG_RET_PC,
                    0,
                    0,
                    0,
                    flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_JALR),
                    StoreKind::None,
                ),
                0,
            );
            // clock_stub (2 uops): a0 = 0 (deterministic clock), JALR x0, REG_RET_PC
            push_stub(
                stub_row(
                    clock_stub_mpc,
                    clock_stub_mpc + 1,
                    0,
                    0,
                    0,
                    10,
                    0,
                    flag_bit(F_RD_IMM),
                    StoreKind::None,
                ),
                0,
            );
            push_stub(
                stub_row(
                    clock_stub_mpc + 1,
                    clock_stub_mpc + 2,
                    0,
                    REG_RET_PC,
                    0,
                    0,
                    0,
                    flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_JALR),
                    StoreKind::None,
                ),
                0,
            );
            // verify_deferred_stub (2 uops): a0 = 0 (host records claim), JALR x0, REG_RET_PC
            push_stub(
                stub_row(
                    verify_deferred_stub_mpc,
                    verify_deferred_stub_mpc + 1,
                    0,
                    0,
                    0,
                    10,
                    0,
                    flag_bit(F_RD_IMM),
                    StoreKind::None,
                ),
                0,
            );
            push_stub(
                stub_row(
                    verify_deferred_stub_mpc + 1,
                    verify_deferred_stub_mpc + 2,
                    0,
                    REG_RET_PC,
                    0,
                    0,
                    0,
                    flag_bit(F_A_RS1) | flag_bit(F_B_IMM) | flag_bit(F_IS_JALR),
                    StoreKind::None,
                ),
                0,
            );
        }
    }
    assert_eq!(entries.len(), halt_mpc as usize);

    // Dedicated terminal self-looping HALT_NOP row at `halt_mpc`.
    entries.push(BytecodeEntry {
        micro_pc: halt_mpc,
        fallthrough_mpc: halt_mpc,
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
    });

    // Dedicated self-looping TRAP_NOP row at `trap_mpc` (cannot reach `halt_mpc`).
    entries.push(BytecodeEntry {
        micro_pc: trap_mpc,
        fallthrough_mpc: trap_mpc,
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
    });

    // Pad ROM to a power of two (minimum 16 rows so `rom_addr_bits >= 4`).
    // All unused padding rows route to `trap_mpc` (never `halt_mpc`).
    let padded_len = entries.len().max(16).next_power_of_two();
    let rom_addr_bits = padded_len.trailing_zeros() as usize;
    while entries.len() < padded_len {
        let mpc = entries.len() as u32;
        entries.push(BytecodeEntry {
            micro_pc: mpc,
            fallthrough_mpc: trap_mpc,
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
        });
    }
    if !dma_ops.is_empty() {
        dma_ops.resize(padded_len, 0);
    }

    let entry_rel = config
        .entry
        .checked_sub(config.rom_base)
        .ok_or(Rv64Error::InvalidTarget(config.entry))?;
    if entry_rel % 2 != 0 {
        return Err(Rv64Error::InvalidTarget(config.entry));
    }
    let entry_mpc = *arch_to_mpc
        .get((entry_rel / 2) as usize)
        .ok_or(Rv64Error::InvalidTarget(config.entry))?;
    if entry_mpc == u32::MAX {
        return Err(Rv64Error::InvalidTarget(config.entry));
    }

    Ok(PreprocessedRom {
        rom_base: config.rom_base,
        ram_base: config.ram_base,
        ram_addr_bits,
        entry_mpc,
        halt_mpc,
        trap_mpc,
        entries,
        rom_addr_bits,
        arch_to_mpc,
        precompile_cfg,
        dma_ops,
        custom_ccs_specs,
        ccs_specs_digest,
    })
}

/// Ultra-compact per-cycle execution record (56 bytes/cycle — 234 MiB at 2^22 cycles,
/// dropped immediately once the packed witness is built!).
///
/// Actually stored in Structure-of-Arrays (SoA) for maximum cache locality and
/// zero-overhead feeding into Virtual Spartan, BinaryTwist, BinaryShout, BinaryRouter!
#[derive(Clone, Debug)]
pub struct CompactTrace {
    pub num_cycles: usize,
    pub log_cycles: usize,
    /// Per-cycle `micro_pc` fetched from `PreprocessedRom`.
    pub mpc: Vec<u32>,
    /// Per-cycle register values read/written.
    pub rs1_val: Vec<u64>,
    pub rs2_val: Vec<u64>,
    pub rd_val: Vec<u64>,
    /// Per-cycle register increment (`old_rd ^ new_rd`).
    pub reg_inc: Vec<u64>,
    /// Per-cycle RAM word address (`0` when `f_is_mem == 0`, up to 28 bits used).
    pub ram_addr: Vec<u32>,
    /// Per-cycle RAM old word read before write.
    pub ram_old: Vec<u64>,
    /// Per-cycle RAM write increment (`old ^ new`; `0` on non-stores).
    pub ram_inc: Vec<u64>,
    /// Final architectural registers `x0..x31` (public output / checkable).
    pub final_regs: [u64; 32],
    /// Initial RAM words (public sparse non-zero initial state `M_0`).
    pub initial_ram: SparseInitialRam,
    /// Actual non-padding virtual cycles executed before entering `halt_mpc`.
    pub executed_cycles: usize,
    /// Ordered active `MulDiv` coprocessor events (`rd != 0` cycles with `F_RD_MULDIV`).
    pub muldiv_events: Vec<MulDivEvent>,
    /// Ordered active `SYS_SHA256_COMPRESS` coprocessor events.
    pub sha256_events: Vec<Sha256Event>,
    /// Ordered active `SYS_KECCAK_PERMUTE` coprocessor events.
    pub keccak_events: Vec<KeccakEvent>,
    /// Ordered active `SYS_GF128_MUL` coprocessor events.
    pub gf128_events: Vec<Gf128Event>,
    /// Ordered active `SYS_GF128_DOT16` coprocessor events.
    pub gf128_dot_events: Vec<Gf128DotEvent>,
    /// Ordered active `SYS_GF128_MUL16` coprocessor events.
    pub gf128_mul16_events: Vec<Gf128Mul16Event>,
    /// Ordered active `SYS_MUL32_8` coprocessor events.
    pub mul32_8_events: Vec<Mul32x8Event>,
    /// Ordered active `SYS_NTT_BFLY8` coprocessor events.
    pub ntt_bfly8_events: Vec<NttBfly8Event>,
    /// Ordered active `SYS_BLAKE3_COMPRESS` coprocessor events.
    pub blake3_events: Vec<Blake3Event>,
    /// Ordered active `SYS_UINT256_MODMUL` coprocessor events.
    pub uint256_events: Vec<Uint256Event>,
    /// Ordered active `SYS_M31_MUL8` coprocessor events.
    pub m31_mul8_events: Vec<M31Mul8Event>,
    /// Ordered active `SYS_GFB254_MUL` coprocessor events.
    pub gfb254_mul_events: Vec<Gfb254MulEvent>,
    /// Accumulated witness rows per active custom CCS slot (`(slot_id, flat_rows)`).
    pub custom_ccs_rows: Vec<(u8, Vec<u64>)>,
    /// Captured guest stdout bytes written via `SYS_WRITE(fd=1, buf, len)`.
    pub stdout: Vec<u8>,
    /// Captured guest stderr bytes written via `SYS_WRITE(fd=2, buf, len)`.
    pub stderr: Vec<u8>,
    /// Ordered deferred inner proof claims `(vk_digest, pub_io_digest)` emitted via `SYS_VERIFY_DEFERRED`.
    pub deferred_claims: Vec<([u8; 32], [u8; 32])>,
}

/// Compute 64-bit ripple-carry adder carries `c_1..c_64` (`c_64` at bit 63) and `sum`.
#[inline(always)]
pub fn compute_adder(a: u64, b: u64, cin: bool) -> (u64, u64) {
    // Full 65-bit sum: carries `c_1..c_63` equal `(a ^ b ^ sum) >> 1` and `c_64` is overflow!
    let (s1, ov1) = a.overflowing_add(b);
    let (sum, ov2) = s1.overflowing_add(cin as u64);
    let cout = (ov1 || ov2) as u64;
    // Notice: bit i of `sum` is `a[i] ^ b[i] ^ c_i`, so `c_i = a[i] ^ b[i] ^ sum[i]` for i = 0..63!
    // Therefore `c_1..c_63` live in bits `1..64` of `a ^ b ^ sum`, and shifting right by 1
    // puts `c_1..c_63` in bits `0..62`, and `cout` (`c_64`) goes in bit `63`!
    let carries = ((a ^ b ^ sum) >> 1) | (cout << 63);
    (sum, carries)
}

/// Execute a preprocessed RV64I program directly into a compact SoA trace
/// using dense initial bytes at `ram_base`, padded to `target_cycles`.
pub fn execute_compact(
    rom: &PreprocessedRom,
    initial_ram_bytes: &[u8],
    target_cycles: usize,
) -> Result<CompactTrace, Rv64Error> {
    let initial_ram = SparseInitialRam::from_dense_bytes(initial_ram_bytes, rom.ram_addr_bits);
    execute_compact_sparse(rom, &initial_ram, target_cycles)
}

/// Result of executing one fixed window (`target_cycles` virtual cycles) starting from
/// an arbitrary `(start_mpc, start_regs, ram)` continuation state.
#[derive(Clone, Debug)]
pub struct SegmentExecution {
    pub trace: CompactTrace,
    pub halted: bool,
    /// Active non-padding cycles (`1 <= active_cycles <= trace.num_cycles`).
    /// When `< trace.num_cycles` on a non-final continuation segment, cycles
    /// `active_cycles..trace.num_cycles` are deterministically padded with `halt_mpc`
    /// so a precompile DMA stub is never split across a segment boundary.
    pub active_cycles: usize,
    pub next_mpc: u32,
    pub end_regs: [u64; NUM_VIRTUAL_REGS],
    /// Sorted unique 32-bit word addresses accessed in this segment (always includes `0`).
    pub touched_addrs: Vec<u32>,
    /// Committed 32-byte guest public output digest (`SYS_COMMIT` -> virtual `x36..x39`).
    pub public_io_digest: [u8; 32],
}

/// Execute a preprocessed RV64I program over sparse 4 KiB-paged RAM (`PagedRam`,
/// supporting up to 28-bit word addresses = 2 GiB) directly into a compact SoA trace
/// padded to `target_cycles` (a power of two >= executed cycles).
pub fn execute_compact_sparse(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    target_cycles: usize,
) -> Result<CompactTrace, Rv64Error> {
    let mut hint = HintTape::default();
    execute_compact_sparse_with_hints(rom, initial_ram, &mut hint, target_cycles)
}

/// Execute with non-deterministic private witness `hint_tape` (`SYS_HINT` / `SYS_HINT_LEN`).
pub fn execute_compact_sparse_with_hints(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    hint_tape: &mut HintTape,
    target_cycles: usize,
) -> Result<CompactTrace, Rv64Error> {
    let mut ram = PagedRam::from_initial(initial_ram);
    let seg = execute_segment_in_place_with_hints(
        rom,
        &mut ram,
        initial_ram.clone(),
        hint_tape,
        rom.entry_mpc,
        [0u64; NUM_VIRTUAL_REGS],
        target_cycles,
        true,
    )?;
    Ok(seg.trace)
}

/// Execute a single fixed window of `target_cycles` cycles in place on `ram`, returning
/// the segment trace plus the exact continuation exit state `(halted, next_mpc, end_regs)`.
pub fn execute_segment_in_place(
    rom: &PreprocessedRom,
    ram: &mut PagedRam,
    initial_ram_snapshot: SparseInitialRam,
    start_mpc: u32,
    start_regs: [u64; NUM_VIRTUAL_REGS],
    target_cycles: usize,
    require_halt: bool,
) -> Result<SegmentExecution, Rv64Error> {
    let mut hint = HintTape::default();
    execute_segment_in_place_with_hints(
        rom,
        ram,
        initial_ram_snapshot,
        &mut hint,
        start_mpc,
        start_regs,
        target_cycles,
        require_halt,
    )
}

/// Execute until clean halt (`halt_mpc`) and pad to the tightest power of two `>= 16`
/// in a single pass with zero wasted padding cycles!
pub fn execute_to_halt_auto_pad(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    hint_tape: &mut HintTape,
    max_cycles: usize,
) -> Result<SegmentExecution, Rv64Error> {
    execute_to_halt_auto_pad_with_ccs(rom, initial_ram, hint_tape, max_cycles, None)
}

/// Execute until clean halt with optional pluggable custom CCS coprocessor registry.
pub fn execute_to_halt_auto_pad_with_ccs(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    hint_tape: &mut HintTape,
    max_cycles: usize,
    ccs_registry: Option<&CcsPluginRegistry>,
) -> Result<SegmentExecution, Rv64Error> {
    let mut ram = PagedRam::from_initial(initial_ram);
    execute_window_core(
        rom,
        &mut ram,
        initial_ram.clone(),
        hint_tape,
        rom.entry_mpc,
        [0u64; NUM_VIRTUAL_REGS],
        None,
        max_cycles,
        true,
        false,
        ccs_registry,
    )
}

/// Execute a single fixed window in place on `ram` with mutable non-deterministic `hint_tape`.
pub fn execute_segment_in_place_with_hints(
    rom: &PreprocessedRom,
    ram: &mut PagedRam,
    initial_ram_snapshot: SparseInitialRam,
    hint_tape: &mut HintTape,
    start_mpc: u32,
    start_regs: [u64; NUM_VIRTUAL_REGS],
    target_cycles: usize,
    require_halt: bool,
) -> Result<SegmentExecution, Rv64Error> {
    execute_segment_in_place_with_hints_and_ccs(
        rom,
        ram,
        initial_ram_snapshot,
        hint_tape,
        start_mpc,
        start_regs,
        target_cycles,
        require_halt,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn execute_segment_in_place_with_hints_and_ccs(
    rom: &PreprocessedRom,
    ram: &mut PagedRam,
    initial_ram_snapshot: SparseInitialRam,
    hint_tape: &mut HintTape,
    start_mpc: u32,
    start_regs: [u64; NUM_VIRTUAL_REGS],
    target_cycles: usize,
    require_halt: bool,
    ccs_registry: Option<&CcsPluginRegistry>,
) -> Result<SegmentExecution, Rv64Error> {
    assert!(target_cycles.is_power_of_two() && target_cycles >= 2);
    execute_window_core(
        rom,
        ram,
        initial_ram_snapshot,
        hint_tape,
        start_mpc,
        start_regs,
        Some(target_cycles),
        target_cycles,
        require_halt,
        false,
        ccs_registry,
    )
}

/// Execute a fixed-window continuation segment with automatic precompile DMA stub alignment:
/// if the window boundary lands inside a precompile stub, rolls back ONLY the incomplete stub
/// (`<= ~150` cycles) to the clean architectural boundary right before entering the stub and
/// pads the remaining tail with `halt_mpc` (`active_cycles < target_cycles`).
#[allow(clippy::too_many_arguments)]
pub fn execute_segment_auto_align_with_hints(
    rom: &PreprocessedRom,
    ram: &mut PagedRam,
    initial_ram_snapshot: SparseInitialRam,
    hint_tape: &mut HintTape,
    start_mpc: u32,
    start_regs: [u64; NUM_VIRTUAL_REGS],
    target_cycles: usize,
) -> Result<SegmentExecution, Rv64Error> {
    execute_segment_auto_align_with_hints_and_ccs(
        rom,
        ram,
        initial_ram_snapshot,
        hint_tape,
        start_mpc,
        start_regs,
        target_cycles,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn execute_segment_auto_align_with_hints_and_ccs(
    rom: &PreprocessedRom,
    ram: &mut PagedRam,
    initial_ram_snapshot: SparseInitialRam,
    hint_tape: &mut HintTape,
    start_mpc: u32,
    start_regs: [u64; NUM_VIRTUAL_REGS],
    target_cycles: usize,
    ccs_registry: Option<&CcsPluginRegistry>,
) -> Result<SegmentExecution, Rv64Error> {
    assert!(target_cycles.is_power_of_two() && target_cycles >= 16);
    execute_window_core(
        rom,
        ram,
        initial_ram_snapshot,
        hint_tape,
        start_mpc,
        start_regs,
        Some(target_cycles),
        target_cycles,
        false,
        true,
        ccs_registry,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_window_core(
    rom: &PreprocessedRom,
    ram: &mut PagedRam,
    initial_ram_snapshot: SparseInitialRam,
    hint_tape: &mut HintTape,
    start_mpc: u32,
    start_regs: [u64; NUM_VIRTUAL_REGS],
    fixed_target: Option<usize>,
    max_cycles: usize,
    require_halt: bool,
    auto_align_stubs: bool,
    ccs_registry: Option<&CcsPluginRegistry>,
) -> Result<SegmentExecution, Rv64Error> {
    let ram_words = 1usize << rom.ram_addr_bits;
    let mut ram_word0 = ram.read_word(0);
    let initial_ram_owned = initial_ram_snapshot;

    let mut regs = start_regs;
    let mut cur_mpc = start_mpc;

    let cap = fixed_target.unwrap_or_else(|| max_cycles.min(4096));
    let mut mpc = Vec::with_capacity(cap);
    let mut rs1_val = Vec::with_capacity(cap);
    let mut rs2_val = Vec::with_capacity(cap);
    let mut rd_val = Vec::with_capacity(cap);
    let mut reg_inc = Vec::with_capacity(cap);
    let mut ram_addr = Vec::with_capacity(cap);
    let mut ram_old = Vec::with_capacity(cap);
    let mut ram_inc = Vec::with_capacity(cap);

    let mut executed_cycles = fixed_target.unwrap_or(0);
    let mut halted_recorded = false;
    let mut target_limit = fixed_target;
    let mut muldiv_events = Vec::new();
    let mut sha256_events = Vec::new();
    let mut keccak_events = Vec::new();
    let mut gf128_events = Vec::new();
    let mut gf128_dot_events = Vec::new();
    let mut gf128_mul16_events = Vec::new();
    let mut mul32_8_events = Vec::new();
    let mut ntt_bfly8_events = Vec::new();
    let mut blake3_events = Vec::new();
    let mut uint256_events = Vec::new();
    let mut m31_mul8_events = Vec::new();
    let mut gfb254_mul_events = Vec::new();
    let mut custom_ccs_rows: Vec<(u8, Vec<u64>)> = rom
        .custom_ccs_specs
        .iter()
        .map(|s| ((s.tag - TAG_CUSTOM_CCS_BASE) as u8, Vec::new()))
        .collect();
    let mut stdout: Vec<u8> = Vec::new();
    let mut stderr: Vec<u8> = Vec::new();
    let mut deferred_claims: Vec<([u8; 32], [u8; 32])> = Vec::new();
    let write_stub_mpc = if rom.precompile_cfg.hint {
        Some(rom.halt_mpc - 8)
    } else {
        None
    };
    let verify_deferred_stub_mpc = if rom.precompile_cfg.hint {
        Some(rom.halt_mpc - 2)
    } else {
        None
    };
    let mut dma_in_buf = [0u64; 66];
    let mut dma_out_buf = [0u64; 32];
    let align_guard_start = if auto_align_stubs && rom.precompile_cfg.any() {
        fixed_target.unwrap_or(0).saturating_sub(512)
    } else {
        usize::MAX
    };
    let mut stub_ckpt: Option<(usize, u32, [u64; NUM_VIRTUAL_REGS], usize, [usize; 15], [usize; MAX_CUSTOM_CCS_SLOTS])> = None;

    loop {
        let cyc = mpc.len();
        if let Some(lim) = target_limit {
            if cyc >= lim {
                break;
            }
        } else if cyc >= max_cycles {
            return Err(Rv64Error::CycleLimit(max_cycles));
        }
        if cur_mpc == rom.trap_mpc {
            return Err(Rv64Error::Trap(cur_mpc));
        }
        // Snapshot clean architectural state right before entering a precompile stub near window end.
        let ckpt_before = if cyc >= align_guard_start && !rom.is_in_precompile_stub(cur_mpc) {
            let mut ccs_lens = [0usize; MAX_CUSTOM_CCS_SLOTS];
            for (i, (_, buf)) in custom_ccs_rows.iter().enumerate() {
                ccs_lens[i] = buf.len();
            }
            Some((
                cyc,
                cur_mpc,
                regs,
                hint_tape.cursor(),
                [
                    muldiv_events.len(),
                    sha256_events.len(),
                    keccak_events.len(),
                    gf128_events.len(),
                    gf128_dot_events.len(),
                    gf128_mul16_events.len(),
                    mul32_8_events.len(),
                    ntt_bfly8_events.len(),
                    blake3_events.len(),
                    uint256_events.len(),
                    m31_mul8_events.len(),
                    gfb254_mul_events.len(),
                    stdout.len(),
                    stderr.len(),
                    deferred_claims.len(),
                ],
                ccs_lens,
            ))
        } else {
            None
        };
        // Host side-effect capture for `SYS_WRITE` (fd 1/2) and `SYS_VERIFY_DEFERRED` (zero circuit overhead).
        if write_stub_mpc == Some(cur_mpc) {
            let fd = regs[10];
            let ptr = regs[11];
            let len = regs[12];
            if (fd == 1 || fd == 2) && len > 0 {
                let cap = (len.min(16 * 1024 * 1024)) as usize;
                let ram_bytes = 1u64 << (rom.ram_addr_bits + 3);
                if let Some(rel) = ptr.checked_sub(rom.ram_base) {
                    if rel.saturating_add(cap as u64) <= ram_bytes {
                        let dst = if fd == 1 { &mut stdout } else { &mut stderr };
                        dst.reserve(cap);
                        for off in 0..cap {
                            let baddr = rel + off as u64;
                            let w = ram.read_word((baddr >> 3) as u32);
                            dst.push(((w >> ((baddr & 7) * 8)) & 0xff) as u8);
                        }
                    }
                }
            }
        } else if verify_deferred_stub_mpc == Some(cur_mpc) {
            let vk_ptr = regs[10];
            let io_ptr = regs[11];
            let ram_bytes = 1u64 << (rom.ram_addr_bits + 3);
            let mut read_32 = |ptr: u64| -> Option<[u8; 32]> {
                let rel = ptr.checked_sub(rom.ram_base)?;
                if rel.checked_add(32)? > ram_bytes {
                    return None;
                }
                let mut out = [0u8; 32];
                for off in 0..32u64 {
                    let baddr = rel + off;
                    let w = ram.read_word((baddr >> 3) as u32);
                    out[off as usize] = ((w >> ((baddr & 7) * 8)) & 0xff) as u8;
                }
                Some(out)
            };
            if let (Some(vk_d), Some(io_d)) = (read_32(vk_ptr), read_32(io_ptr)) {
                deferred_claims.push((vk_d, io_d));
            }
        }
        let e = rom.entries[cur_mpc as usize];
        let dma_op = decode_dma_op(rom.dma_op(cur_mpc));
        let f = e.flags;
        if cur_mpc == rom.halt_mpc && !halted_recorded {
            executed_cycles = cyc;
            halted_recorded = true;
            if target_limit.is_none() {
                target_limit = Some((cyc + 1).next_power_of_two().max(16));
            }
        }

        let r1 = regs[e.rs1 as usize];
        let r2 = regs[e.rs2 as usize];

        let alu_a = if (f & flag_bit(F_A_RS1)) != 0 {
            r1
        } else if (f & flag_bit(F_A_EQ)) != 0 {
            !(r1 ^ r2)
        } else {
            0
        };
        let alu_b = if (f & flag_bit(F_B_RS2)) != 0 {
            r2
        } else if (f & flag_bit(F_B_NOT_RS2)) != 0 {
            !r2
        } else if (f & flag_bit(F_B_IMM)) != 0 {
            e.imm
        } else if (f & flag_bit(F_B_NOT_IMM)) != 0 {
            !e.imm
        } else {
            0
        };
        let cin = (f & flag_bit(F_CIN)) != 0;
        let (adder_sum, carries) = compute_adder(alu_a, alu_b, cin);
        let cout = (carries >> 63) & 1;
        let a_sign = (alu_a >> 63) & 1;
        let b_sign = (alu_b >> 63) & 1;
        let lt_signed = a_sign ^ ((a_sign ^ b_sign) & (a_sign ^ 1 ^ cout));

        // Memory (paged sparse lookup + cached word 0 for idle cycles)
        let (r_addr, r_old, r_inc) = if (f & flag_bit(F_IS_MEM)) != 0 {
            let align_mask = (e.branch_mpc & 7) as u64;
            if (adder_sum & align_mask) != 0 {
                return Err(Rv64Error::MisalignedMemoryAccess {
                    addr: adder_sum,
                    align: align_mask + 1,
                });
            }
            let off = adder_sum
                .checked_sub(rom.ram_base)
                .ok_or(Rv64Error::MemoryOutOfBounds(
                    adder_sum,
                    rom.ram_base,
                    ram_words,
                ))?;
            let word_idx_u64 = off >> 3;
            if word_idx_u64 >= ram_words as u64 {
                return Err(Rv64Error::MemoryOutOfBounds(
                    adder_sum,
                    rom.ram_base,
                    ram_words,
                ));
            }
            let word_idx = word_idx_u64 as u32;
            let old = ram.read_word(word_idx);
            let lane = (adder_sum & 7) as usize;
            let inc = match e.store_kind {
                StoreKind::None => 0u64,
                StoreKind::Sb => {
                    let mask = 0xffu64 << (lane * 8);
                    (old ^ (r2 << (lane * 8))) & mask
                }
                StoreKind::Sh => {
                    let mask = 0xffffu64 << (lane * 8);
                    (old ^ (r2 << (lane * 8))) & mask
                }
                StoreKind::Sw => {
                    let mask = 0xffff_ffffu64 << (lane * 8);
                    (old ^ (r2 << (lane * 8))) & mask
                }
                StoreKind::Sd => old ^ r2,
            };
            if inc != 0 {
                let new_w = old ^ inc;
                ram.write_word(word_idx, new_w);
                if word_idx == 0 {
                    ram_word0 = new_w;
                }
            }
            (word_idx, old, inc)
        } else {
            (0u32, ram_word0, 0u64)
        };

        // Load lanes
        let low_addr = (adder_sum & 7) as usize;
        let w32 = if (low_addr & 4) != 0 {
            (r_old >> 32) as u32
        } else {
            r_old as u32
        };
        let w16 = if (low_addr & 2) != 0 {
            (w32 >> 16) as u16
        } else {
            w32 as u16
        };
        let w8 = if (low_addr & 1) != 0 {
            (w16 >> 8) as u8
        } else {
            w16 as u8
        };

        // Shift
        let shift_out = e.shift_op.apply(alu_a, e.shift_amt);

        // Execute precompile DMA / non-deterministic Hint capture cleanly before `rd_v` mux!
        let precompile_out_rd = if let Some((tag, is_out, beat)) = dma_op {
            if tag == TAG_HINT {
                match (is_out, beat) {
                    (true, 0) => Some(hint_tape.pop_u64().ok_or(Rv64Error::HintTapeExhausted)?),
                    (true, 1) => Some(hint_tape.remaining_words()),
                    _ => Some(0),
                }
            } else if !is_out {
                let slot = dma_in_buf
                    .get_mut(beat as usize)
                    .ok_or(Rv64Error::Trap(cur_mpc))?;
                *slot = r_old;
                match (tag, beat) {
                    (TAG_SHA256, 11) => {
                        let ev = Sha256Event::eval(
                            r2,
                            dma_in_buf[0..4].try_into().unwrap(),
                            dma_in_buf[4..12].try_into().unwrap(),
                        );
                        dma_out_buf[..4].copy_from_slice(&ev.state_out);
                        sha256_events.push(ev);
                    }
                    (TAG_KECCAK, 24) => {
                        let ev = KeccakEvent::eval(r2, dma_in_buf[..25].try_into().unwrap());
                        dma_out_buf[..25].copy_from_slice(&ev.state_out);
                        keccak_events.push(ev);
                    }
                    (TAG_GF128, 3) => {
                        let ev = Gf128Event::eval(
                            r2,
                            dma_in_buf[0],
                            dma_in_buf[1],
                            dma_in_buf[2],
                            dma_in_buf[3],
                        );
                        dma_out_buf[0] = ev.c_lo;
                        dma_out_buf[1] = ev.c_hi;
                        gf128_events.push(ev);
                    }
                    (TAG_GF128_DOT, 65) => {
                        let ev = Gf128DotEvent::from_dma_words(r2, &dma_in_buf);
                        dma_out_buf[0] = ev.acc_out[0];
                        dma_out_buf[1] = ev.acc_out[1];
                        gf128_dot_events.push(ev);
                    }
                    (TAG_GF128_MUL16, 63) => {
                        let ev = Gf128Mul16Event::from_dma_words(r2, &dma_in_buf);
                        for k in 0..16 {
                            dma_out_buf[2 * k] = ev.c[k][0];
                            dma_out_buf[2 * k + 1] = ev.c[k][1];
                        }
                        gf128_mul16_events.push(ev);
                    }
                    (TAG_MUL32_8, 7) => {
                        let ev = Mul32x8Event::from_dma_words(r2, &dma_in_buf);
                        dma_out_buf[..8].copy_from_slice(&ev.c_words);
                        mul32_8_events.push(ev);
                    }
                    (TAG_NTT_BFLY8, 12) => {
                        let ev = NttBfly8Event::try_from_dma_words(r2, &dma_in_buf)
                            .ok_or(Rv64Error::Trap(cur_mpc))?;
                        dma_out_buf[0..4].copy_from_slice(&ev.u_out_words);
                        dma_out_buf[4..8].copy_from_slice(&ev.v_out_words);
                        ntt_bfly8_events.push(ev);
                    }
                    (TAG_BLAKE3, 15) => {
                        let state_in: [u64; 8] = dma_in_buf[0..8].try_into().unwrap();
                        let block_in: [u64; 8] = dma_in_buf[8..16].try_into().unwrap();
                        let ev = Blake3Event::eval(r2, state_in, block_in);
                        dma_out_buf[0..8].copy_from_slice(&ev.state_out);
                        blake3_events.push(ev);
                    }
                    (TAG_UINT256, 11) => {
                        let a: [u64; 4] = dma_in_buf[0..4].try_into().unwrap();
                        let b: [u64; 4] = dma_in_buf[4..8].try_into().unwrap();
                        let m: [u64; 4] = dma_in_buf[8..12].try_into().unwrap();
                        let ev = Uint256Event::try_eval(r2, a, b, m)
                            .ok_or(Rv64Error::Trap(cur_mpc))?;
                        dma_out_buf[0..4].copy_from_slice(&ev.r);
                        uint256_events.push(ev);
                    }
                    (TAG_M31_MUL8, 7) => {
                        let ev = M31Mul8Event::from_dma_words(r2, &dma_in_buf)
                            .ok_or(Rv64Error::Trap(cur_mpc))?;
                        dma_out_buf[0..4].copy_from_slice(&ev.c_words);
                        m31_mul8_events.push(ev);
                    }
                    (TAG_GFB254_MUL, 7) => {
                        let ev = Gfb254MulEvent::from_dma_words(r2, &dma_in_buf);
                        dma_out_buf[0..4].copy_from_slice(&ev.c);
                        gfb254_mul_events.push(ev);
                    }
                    (t_ccs, b_idx) if t_ccs >= TAG_CUSTOM_CCS_BASE && t_ccs < TAG_CUSTOM_CCS_BASE + MAX_CUSTOM_CCS_SLOTS as u64 => {
                        let slot = (t_ccs - TAG_CUSTOM_CCS_BASE) as u8;
                        if let Some(reg) = ccs_registry {
                            if let Some(plugin) = reg.get(slot) {
                                let n_in = plugin.spec().num_in_words();
                                if (b_idx as usize) + 1 == n_in {
                                    let (outs, rows) = plugin.execute_call(r2, &dma_in_buf[..n_in]);
                                    debug_assert_eq!(outs.len(), plugin.spec().num_out_words());
                                    debug_assert_eq!(
                                        rows.len(),
                                        plugin.spec().rows_per_call() * plugin.spec().row_u64_words()
                                    );
                                    dma_out_buf[..outs.len()].copy_from_slice(&outs);
                                    if let Some((_, dst)) =
                                        custom_ccs_rows.iter_mut().find(|(s, _)| *s == slot)
                                    {
                                        dst.extend_from_slice(&rows);
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
                None
            } else {
                Some(
                    *dma_out_buf
                        .get(beat as usize)
                        .ok_or(Rv64Error::Trap(cur_mpc))?,
                )
            }
        } else {
            None
        };

        // RD value
        let rd_v = if let Some(out_v) = precompile_out_rd {
            out_v
        } else if (f & flag_bit(F_RD_SUM)) != 0 {
            adder_sum
        } else if (f & flag_bit(F_RD_SUMW)) != 0 {
            (adder_sum as i32 as i64) as u64
        } else if (f & flag_bit(F_RD_AND)) != 0 {
            alu_a & alu_b
        } else if (f & flag_bit(F_RD_XOR)) != 0 {
            alu_a ^ alu_b
        } else if (f & flag_bit(F_RD_OR)) != 0 {
            alu_a | alu_b
        } else if (f & flag_bit(F_RD_LTU)) != 0 {
            1 ^ cout
        } else if (f & flag_bit(F_RD_LTS)) != 0 {
            lt_signed
        } else if (f & flag_bit(F_RD_SHIFT)) != 0 {
            shift_out
        } else if (f & flag_bit(F_RD_COND_SHIFT)) != 0 {
            let bit_idx = e.branch_mpc.trailing_zeros() as usize;
            if ((r2 >> bit_idx) & 1) != 0 {
                shift_out
            } else {
                r1
            }
        } else if (f & flag_bit(F_RD_IMM)) != 0 {
            e.imm
        } else if (f & flag_bit(F_RD_LD)) != 0 {
            r_old
        } else if (f & flag_bit(F_RD_LW)) != 0 {
            if (f & flag_bit(F_SEXT_W32)) != 0 {
                (w32 as i32 as i64) as u64
            } else {
                w32 as u64
            }
        } else if (f & flag_bit(F_RD_LH)) != 0 {
            if (f & flag_bit(F_SEXT_W16)) != 0 {
                (w16 as i16 as i64) as u64
            } else {
                w16 as u64
            }
        } else if (f & flag_bit(F_RD_LB)) != 0 {
            if (f & flag_bit(F_SEXT_W8)) != 0 {
                (w8 as i8 as i64) as u64
            } else {
                w8 as u64
            }
        } else if (f & flag_bit(F_RD_MULDIV)) != 0 {
            let md_op = MulDivOp::from_u8((e.branch_mpc & 0xf) as u8)
                .expect("invalid MulDivOp in preprocessed ROM");
            let out = md_op.eval(r1, r2);
            muldiv_events.push(MulDivEvent {
                op: md_op,
                a: r1,
                b: r2,
                rd: out,
            });
            out
        } else {
            0
        };

        // Write register
        let old_rd = regs[e.rd as usize];
        let r_reg_inc = if e.rd != 0 {
            regs[e.rd as usize] = rd_v;
            old_rd ^ rd_v
        } else {
            0
        };

        // Next micro-PC
        let branch_taken = if (f & flag_bit(F_BR_CARRY)) != 0 {
            cout != 0
        } else if (f & flag_bit(F_BR_NOT_CARRY)) != 0 {
            cout == 0
        } else if (f & flag_bit(F_BR_LTS)) != 0 {
            lt_signed != 0
        } else if (f & flag_bit(F_BR_GES)) != 0 {
            lt_signed == 0
        } else {
            (f & flag_bit(F_IS_JAL)) != 0
        };
        let next_mpc = if (f & flag_bit(F_IS_JALR)) != 0 {
            let tgt = adder_sum & !1;
            let rel = tgt
                .checked_sub(rom.rom_base)
                .ok_or(Rv64Error::InvalidTarget(tgt))?;
            if rel % 2 != 0 {
                return Err(Rv64Error::InvalidTarget(tgt));
            }
            let m = *rom
                .arch_to_mpc
                .get((rel / 2) as usize)
                .ok_or(Rv64Error::InvalidTarget(tgt))?;
            if m == u32::MAX {
                return Err(Rv64Error::InvalidTarget(tgt));
            }
            m
        } else if branch_taken {
            e.branch_mpc
        } else {
            e.fallthrough_mpc
        };

        if next_mpc == rom.trap_mpc && e.rs1 == REG_HINT_REM && e.rd == REG_HINT_REM {
            return Err(Rv64Error::HintTapeExhausted);
        }

        if let Some(ckpt) = ckpt_before {
            if rom.is_in_precompile_stub(next_mpc) {
                stub_ckpt = Some(ckpt);
            }
        }

        mpc.push(cur_mpc);
        rs1_val.push(r1);
        rs2_val.push(r2);
        rd_val.push(rd_v);
        reg_inc.push(r_reg_inc);
        ram_addr.push(r_addr);
        ram_old.push(r_old);
        ram_inc.push(r_inc);

        cur_mpc = next_mpc;
    }

    let target_cycles = mpc.len();
    let mut active_cycles = target_cycles;
    let mut halted = halted_recorded || cur_mpc == rom.halt_mpc;
    if auto_align_stubs && !halted && rom.is_in_precompile_stub(cur_mpc) {
        if let Some((cut, cut_mpc, cut_regs, cut_hint, cut_ev, cut_ccs)) = stub_ckpt {
            if cut >= 1 {
                // Roll back ONLY the incomplete precompile stub (`cut..target_cycles`) and pad with `halt_mpc`.
                for j in (cut..target_cycles).rev() {
                    if ram_inc[j] != 0 {
                        ram.write_word(ram_addr[j], ram_old[j]);
                    }
                }
                ram_word0 = ram.read_word(0);
                mpc.truncate(cut);
                rs1_val.truncate(cut);
                rs2_val.truncate(cut);
                rd_val.truncate(cut);
                reg_inc.truncate(cut);
                ram_addr.truncate(cut);
                ram_old.truncate(cut);
                ram_inc.truncate(cut);
                muldiv_events.truncate(cut_ev[0]);
                sha256_events.truncate(cut_ev[1]);
                keccak_events.truncate(cut_ev[2]);
                gf128_events.truncate(cut_ev[3]);
                gf128_dot_events.truncate(cut_ev[4]);
                gf128_mul16_events.truncate(cut_ev[5]);
                mul32_8_events.truncate(cut_ev[6]);
                ntt_bfly8_events.truncate(cut_ev[7]);
                blake3_events.truncate(cut_ev[8]);
                uint256_events.truncate(cut_ev[9]);
                m31_mul8_events.truncate(cut_ev[10]);
                gfb254_mul_events.truncate(cut_ev[11]);
                for (i, (_, buf)) in custom_ccs_rows.iter_mut().enumerate() {
                    buf.truncate(cut_ccs[i]);
                }
                stdout.truncate(cut_ev[12]);
                stderr.truncate(cut_ev[13]);
                deferred_claims.truncate(cut_ev[14]);
                regs = cut_regs;
                hint_tape.set_cursor(cut_hint);

                mpc.resize(target_cycles, rom.halt_mpc);
                rs1_val.resize(target_cycles, 0);
                rs2_val.resize(target_cycles, 0);
                rd_val.resize(target_cycles, 0);
                reg_inc.resize(target_cycles, 0);
                ram_addr.resize(target_cycles, 0);
                ram_old.resize(target_cycles, ram_word0);
                ram_inc.resize(target_cycles, 0);

                cur_mpc = cut_mpc;
                active_cycles = cut;
                executed_cycles = cut;
                halted = false;
            }
        }
    }
    if require_halt && !halted {
        return Err(Rv64Error::CycleLimit(target_cycles));
    }

    let mut final_regs = [0u64; 32];
    final_regs.copy_from_slice(&regs[..32]);

    let mut touched_addrs = ram_addr.clone();
    touched_addrs.push(0);
    touched_addrs.sort_unstable();
    touched_addrs.dedup();

    let mut public_io_digest = [0u8; 32];
    for i in 0..4 {
        public_io_digest[i * 8..(i + 1) * 8]
            .copy_from_slice(&regs[REG_PUB_IO_0 as usize + i].to_le_bytes());
    }

    Ok(SegmentExecution {
        trace: CompactTrace {
            num_cycles: target_cycles,
            log_cycles: target_cycles.trailing_zeros() as usize,
            mpc,
            rs1_val,
            rs2_val,
            rd_val,
            reg_inc,
            ram_addr,
            ram_old,
            ram_inc,
            final_regs,
            initial_ram: initial_ram_owned,
            executed_cycles,
            muldiv_events,
            sha256_events,
            keccak_events,
            gf128_events,
            gf128_dot_events,
            gf128_mul16_events,
            mul32_8_events,
            ntt_bfly8_events,
            blake3_events,
            uint256_events,
            m31_mul8_events,
            gfb254_mul_events,
            custom_ccs_rows,
            stdout,
            stderr,
            deferred_claims,
        },
        halted,
        active_cycles,
        next_mpc: cur_mpc,
        end_regs: regs,
        touched_addrs,
        public_io_digest,
    })
}

/// Compute all 18 64-bit witness words (`Seg 0..17`) for cycle `cyc`.
///
/// Words `0..8` are the Direct segments; `8..16` are Virtual segments (`14 = bc_meta_lo`);
/// `16 = bus_aux` (`rd` on `F_RD_MULDIV`, else `0`); `17 = bc_meta_hi`.
#[inline]
pub fn cycle_witness_words(rom: &PreprocessedRom, trace: &CompactTrace, cyc: usize) -> [u64; 18] {
    let e = rom.entries[trace.mpc[cyc] as usize];
    let f = e.flags;
    let r1 = trace.rs1_val[cyc];
    let r2 = trace.rs2_val[cyc];
    let rd = trace.rd_val[cyc];
    let r_old = trace.ram_old[cyc];
    let r_addr = trace.ram_addr[cyc];

    let alu_a = if (f & flag_bit(F_A_RS1)) != 0 {
        r1
    } else if (f & flag_bit(F_A_EQ)) != 0 {
        !(r1 ^ r2)
    } else {
        0
    };
    let alu_b = if (f & flag_bit(F_B_RS2)) != 0 {
        r2
    } else if (f & flag_bit(F_B_NOT_RS2)) != 0 {
        !r2
    } else if (f & flag_bit(F_B_IMM)) != 0 {
        e.imm
    } else if (f & flag_bit(F_B_NOT_IMM)) != 0 {
        !e.imm
    } else {
        0
    };
    let cin = (f & flag_bit(F_CIN)) != 0;
    let (adder_sum, carries) = compute_adder(alu_a, alu_b, cin);
    let and_out = alu_a & alu_b;
    let cout = (carries >> 63) & 1;
    let a_sign = (alu_a >> 63) & 1;
    let b_sign = (alu_b >> 63) & 1;
    let lt_signed = a_sign ^ ((a_sign ^ b_sign) & (a_sign ^ 1 ^ cout));

    let low_addr = (adder_sum & 7) as u64;
    let w32 = if (low_addr & 4) != 0 {
        (r_old >> 32) as u32
    } else {
        r_old as u32
    };
    let w16 = if (low_addr & 2) != 0 {
        (w32 >> 16) as u16
    } else {
        w32 as u16
    };
    let w8 = if (low_addr & 1) != 0 {
        (w16 >> 8) as u8
    } else {
        w16 as u8
    };

    let branch_taken = if (f & flag_bit(F_BR_CARRY)) != 0 {
        cout
    } else if (f & flag_bit(F_BR_NOT_CARRY)) != 0 {
        1 ^ cout
    } else if (f & flag_bit(F_BR_LTS)) != 0 {
        lt_signed
    } else if (f & flag_bit(F_BR_GES)) != 0 {
        1 ^ lt_signed
    } else {
        ((f & flag_bit(F_IS_JAL)) != 0) as u64
    };

    let is_cshift = (f & flag_bit(F_RD_COND_SHIFT)) != 0;
    let cshift_mask = if is_cshift { (e.branch_mpc & 0x3f) as u64 } else { 0 };
    let cond_shift_bit = if is_cshift {
        let s = e.branch_mpc.trailing_zeros() as usize;
        (r2 >> s) & 1
    } else {
        0
    };
    let cshift_en = (is_cshift as u64) & cond_shift_bit;

    let rd_sign_bit = if (f & flag_bit(F_RD_SUMW)) != 0 {
        (adder_sum >> 31) & 1
    } else if (f & flag_bit(F_SEXT_W32)) != 0 {
        ((w32 >> 31) & 1) as u64
    } else if (f & flag_bit(F_SEXT_W16)) != 0 {
        ((w16 >> 15) & 1) as u64
    } else if (f & flag_bit(F_SEXT_W8)) != 0 {
        ((w8 >> 7) & 1) as u64
    } else {
        0
    };

    let load_lanes_flags = (w32 as u64)
        | ((w16 as u64) << 32)
        | ((w8 as u64) << 48)
        | (low_addr << 56)
        | (lt_signed << 59)
        | (branch_taken << 60)
        | (cond_shift_bit << 61)
        | (rd_sign_bit << 62)
        | (cshift_en << 63);

    let next_mpc = if branch_taken != 0 {
        e.branch_mpc
    } else {
        e.fallthrough_mpc
    };
    let jalr_target_half = if (f & flag_bit(F_IS_JALR)) != 0 {
        ((adder_sum & !1) >> 1) & 0x7f_ffff
    } else {
        0
    };
    let align_mask = if (f & flag_bit(F_IS_MEM)) != 0 {
        (e.branch_mpc & 7) as u64
    } else {
        0
    };
    let ctrl_pc = (next_mpc as u64)
        | (jalr_target_half << 32)
        | (cshift_mask << 55)
        | (align_mask << 61);

    let shift_out = e.shift_op.apply(alu_a, e.shift_amt);
    let bc_meta_lo = e.meta_lo_word();
    let bc_meta_hi = e.meta_hi_word();
    let bc_flags_and_ram_addr = (f as u64) | ((r_addr as u64) << 32);
    let bus_aux = if (f & flag_bit(F_RD_MULDIV)) != 0 {
        rd
    } else {
        0
    };

    [
        alu_a,
        alu_b,
        carries,
        and_out,
        r_old,
        r2,
        load_lanes_flags,
        ctrl_pc,
        r1,
        r2,
        rd,
        r_old,
        shift_out,
        e.imm,
        bc_meta_lo,
        bc_flags_and_ram_addr,
        bus_aux,
        bc_meta_hi,
    ]
}

// =============================================================================
// Dual SIMD R1CS Base Matrix Definitions (`s1` over F_2, `s2` over GF(2^128))
// =============================================================================

/// Sparse entry `(col_idx, coeff)` in a base R1CS matrix row.
/// `col_idx in 0..1024` indexes the base witness `W`, `1024..1088` indexes optional
/// `bus_aux` (`seg 16`), and `col_idx == 2048` is the constant `1`.
pub const COL_BUS_AUX: usize = 1024;
pub const COL_CONST_ONE: usize = 2048;
pub const BASE_Z_COLS: usize = 4096; // 0..1024 = W, 1024..1088 = bus_aux, 1088..2048 = 0, 2048 = 1
pub const LOG_BASE_Z_COLS: usize = 12;

/// Sparse R1CS row: `sum (col, coeff)` for A, B, C.
#[derive(Clone, Debug, Default)]
pub struct SparseRow {
    pub a: Vec<(u16, Gf128)>,
    pub b: Vec<(u16, Gf128)>,
    pub c: Vec<(u16, Gf128)>,
}

/// Complete Dual SIMD R1CS base matrices (`s1`: 128 bit rows, `s2`: 64 packed rows).
/// Depends ONLY on `rom_base` and `ram_base` (public machine config!).
#[derive(Clone, Debug)]
pub struct DualCpuR1cs {
    pub rom_base: u64,
    pub ram_base: u64,
    pub s1_rows: Vec<SparseRow>,
    pub s2_rows: Vec<SparseRow>,
}

fn push_packed_word(terms: &mut Vec<(u16, Gf128)>, start_col: usize, bits: usize, shift: usize) {
    for i in 0..bits {
        terms.push(((start_col + i) as u16, Gf128(1u128 << (shift + i))));
    }
}

fn push_adder_sum_packed(terms: &mut Vec<(u16, Gf128)>, start_bit: usize, num_bits: usize) {
    // adder_sum[b] = alu_a[b] ^ alu_b[b] ^ c_b, where c_0 = f_cin and c_b = adder_carry[b-1] for b>=1.
    for i in 0..num_bits {
        let b = start_bit + i;
        let w = Gf128(1u128 << i);
        terms.push(((COL_ALU_A + b) as u16, w));
        terms.push(((COL_ALU_B + b) as u16, w));
        if b == 0 {
            terms.push(((COL_BC_FLAGS + F_CIN) as u16, w));
        } else {
            terms.push(((COL_ADDER_CARRY + b - 1) as u16, w));
        }
    }
}

fn mask_bits_gf128(from_bit: usize, to_bit: usize) -> Gf128 {
    let mut m = 0u128;
    for i in from_bit..to_bit {
        m |= 1u128 << i;
    }
    Gf128(m)
}

/// Build the public Dual SIMD R1CS base matrices `(s1, s2)` for the RV64I CPU.
/// Process-wide bounded cache for `DualCpuR1cs` keyed by `(rom_base, ram_base)`.
/// Builds new entries outside the mutex and bounds cache size to prevent unbounded memory growth.
pub fn cached_dual_cpu_r1cs(rom_base: u64, ram_base: u64) -> std::sync::Arc<DualCpuR1cs> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};
    const MAX_CACHED_R1CS: usize = 32;
    static CACHE: OnceLock<Mutex<HashMap<(u64, u64), Arc<DualCpuR1cs>>>> = OnceLock::new();
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = map
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(rom_base, ram_base))
        .cloned()
    {
        return hit;
    }
    let built = Arc::new(build_dual_cpu_r1cs(rom_base, ram_base));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(hit) = guard.get(&(rom_base, ram_base)).cloned() {
        return hit;
    }
    if guard.len() < MAX_CACHED_R1CS {
        guard.insert((rom_base, ram_base), Arc::clone(&built));
    }
    built
}

pub fn build_dual_cpu_r1cs(rom_base: u64, ram_base: u64) -> DualCpuR1cs {
    let one = Gf128::ONE;
    let c1 = COL_CONST_ONE as u16;
    let all_ones_64 = Gf128(u64::MAX as u128);

    // -------------------------------------------------------------------------
    // s1 (over F_2): EXACTLY 128 constraints
    // -------------------------------------------------------------------------
    let mut s1_rows = Vec::with_capacity(S1_NUM_ROWS);
    // Rows 0..64: 64-bit ripple-carry adder carries
    // (alu_a[i] + c_i) * (alu_b[i] + c_i) = c_{i+1} + c_i
    for i in 0..64 {
        let cin_col = if i == 0 {
            (COL_BC_FLAGS + F_CIN) as u16
        } else {
            (COL_ADDER_CARRY + i - 1) as u16
        };
        let cout_col = (COL_ADDER_CARRY + i) as u16;
        s1_rows.push(SparseRow {
            a: vec![((COL_ALU_A + i) as u16, one), (cin_col, one)],
            b: vec![((COL_ALU_B + i) as u16, one), (cin_col, one)],
            c: vec![(cout_col, one), (cin_col, one)],
        });
    }
    // Rows 64..128: 64-bit bitwise AND
    for i in 0..64 {
        s1_rows.push(SparseRow {
            a: vec![((COL_ALU_A + i) as u16, one)],
            b: vec![((COL_ALU_B + i) as u16, one)],
            c: vec![((COL_AND_OUT + i) as u16, one)],
        });
    }
    debug_assert_eq!(s1_rows.len(), S1_NUM_ROWS);

    // -------------------------------------------------------------------------
    // s2 (over GF(2^128)): 57 live packed constraints, padded to 64
    // -------------------------------------------------------------------------
    let mut s2 = Vec::with_capacity(S2_NUM_ROWS);
    let fl = |bit: usize| (COL_BC_FLAGS + bit) as u16;
    let cout_col = (COL_ADDER_CARRY + 63) as u16;

    // 1. ALU A selection (3 rows)
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_ALU_A, 64, 0);
        push_packed_word(&mut b, COL_REG_RS1, 64, 0);
        s2.push(SparseRow {
            a: vec![(fl(F_A_RS1), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = vec![(c1, all_ones_64)];
        push_packed_word(&mut b, COL_ALU_A, 64, 0);
        push_packed_word(&mut b, COL_REG_RS1, 64, 0);
        push_packed_word(&mut b, COL_REG_RS2, 64, 0);
        s2.push(SparseRow {
            a: vec![(fl(F_A_EQ), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_ALU_A, 64, 0);
        s2.push(SparseRow {
            a: vec![(c1, one), (fl(F_A_RS1), one), (fl(F_A_EQ), one)],
            b,
            c: vec![],
        });
    }

    // 2. ALU B selection (5 rows)
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_ALU_B, 64, 0);
        push_packed_word(&mut b, COL_REG_RS2, 64, 0);
        s2.push(SparseRow {
            a: vec![(fl(F_B_RS2), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = vec![(c1, all_ones_64)];
        push_packed_word(&mut b, COL_ALU_B, 64, 0);
        push_packed_word(&mut b, COL_REG_RS2, 64, 0);
        s2.push(SparseRow {
            a: vec![(fl(F_B_NOT_RS2), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_ALU_B, 64, 0);
        push_packed_word(&mut b, COL_BC_IMM, 64, 0);
        s2.push(SparseRow {
            a: vec![(fl(F_B_IMM), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = vec![(c1, all_ones_64)];
        push_packed_word(&mut b, COL_ALU_B, 64, 0);
        push_packed_word(&mut b, COL_BC_IMM, 64, 0);
        s2.push(SparseRow {
            a: vec![(fl(F_B_NOT_IMM), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_ALU_B, 64, 0);
        s2.push(SparseRow {
            a: vec![
                (c1, one),
                (fl(F_B_RS2), one),
                (fl(F_B_NOT_RS2), one),
                (fl(F_B_IMM), one),
                (fl(F_B_NOT_IMM), one),
            ],
            b,
            c: vec![],
        });
    }

    // 3. Direct copies + low_addr + RAM address binding (5 rows)
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_MEM_OLD_COPY, 64, 0);
        push_packed_word(&mut b, COL_RAM_OLD, 64, 0);
        s2.push(SparseRow {
            a: vec![(c1, one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_RS2_COPY, 64, 0);
        push_packed_word(&mut b, COL_REG_RS2, 64, 0);
        s2.push(SparseRow {
            a: vec![(c1, one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_LOW_ADDR, 3, 0);
        push_adder_sum_packed(&mut b, 0, 3);
        s2.push(SparseRow {
            a: vec![(c1, one)],
            b,
            c: vec![],
        });
    }
    {
        // f_is_mem * (pack32(ram_addr) + pack61(adder_sum[3..64]) + (ram_base >> 3)) = 0
        // Valid because `ram_base` is aligned to 2^(ram_addr_bits + 3) so subtraction
        // `(adder_sum >> 3) - (ram_base >> 3)` equals bitwise XOR for every in-bounds address,
        // and any >32-bit word address makes bits 32..61 non-zero and unsatisfiable!
        let mut b = vec![(c1, Gf128((ram_base >> 3) as u128))];
        push_packed_word(&mut b, COL_RAM_ADDR, 32, 0);
        push_adder_sum_packed(&mut b, 3, 61);
        s2.push(SparseRow {
            a: vec![(fl(F_IS_MEM), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_RAM_ADDR, 32, 0);
        s2.push(SparseRow {
            a: vec![(c1, one), (fl(F_IS_MEM), one)],
            b,
            c: vec![],
        });
    }

    // 4. Sub-word load lane extraction muxes (3 rows)
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_MEM_OLD_COPY, 32, 0);
        push_packed_word(&mut b, COL_MEM_OLD_COPY + 32, 32, 0);
        let mut c = Vec::new();
        push_packed_word(&mut c, COL_W32, 32, 0);
        push_packed_word(&mut c, COL_MEM_OLD_COPY, 32, 0);
        s2.push(SparseRow {
            a: vec![((COL_LOW_ADDR + 2) as u16, one)],
            b,
            c,
        });
    }
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_W32, 16, 0);
        push_packed_word(&mut b, COL_W32 + 16, 16, 0);
        let mut c = Vec::new();
        push_packed_word(&mut c, COL_W16, 16, 0);
        push_packed_word(&mut c, COL_W32, 16, 0);
        s2.push(SparseRow {
            a: vec![((COL_LOW_ADDR + 1) as u16, one)],
            b,
            c,
        });
    }
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_W16, 8, 0);
        push_packed_word(&mut b, COL_W16 + 8, 8, 0);
        let mut c = Vec::new();
        push_packed_word(&mut c, COL_W8, 8, 0);
        push_packed_word(&mut c, COL_W16, 8, 0);
        s2.push(SparseRow {
            a: vec![(COL_LOW_ADDR as u16, one)],
            b,
            c,
        });
    }

    // 5. Sign extension bit `rd_sign_bit` (5 rows)
    {
        // f_rd_sumw * (rd_sign_bit + adder_sum[31]) = 0
        let mut b = vec![(COL_RD_SIGN_BIT as u16, one)];
        push_adder_sum_packed(&mut b, 31, 1);
        s2.push(SparseRow {
            a: vec![(fl(F_RD_SUMW), one)],
            b,
            c: vec![],
        });
    }
    s2.push(SparseRow {
        a: vec![(fl(F_SEXT_W32), one)],
        b: vec![(COL_RD_SIGN_BIT as u16, one), ((COL_W32 + 31) as u16, one)],
        c: vec![],
    });
    s2.push(SparseRow {
        a: vec![(fl(F_SEXT_W16), one)],
        b: vec![(COL_RD_SIGN_BIT as u16, one), ((COL_W16 + 15) as u16, one)],
        c: vec![],
    });
    s2.push(SparseRow {
        a: vec![(fl(F_SEXT_W8), one)],
        b: vec![(COL_RD_SIGN_BIT as u16, one), ((COL_W8 + 7) as u16, one)],
        c: vec![],
    });
    s2.push(SparseRow {
        a: vec![
            (c1, one),
            (fl(F_RD_SUMW), one),
            (fl(F_SEXT_W32), one),
            (fl(F_SEXT_W16), one),
            (fl(F_SEXT_W8), one),
        ],
        b: vec![(COL_RD_SIGN_BIT as u16, one)],
        c: vec![],
    });

    // 6. Signed comparison `lt_signed` (1 row)
    // (alu_a[63] + alu_b[63]) * (alu_a[63] + 1 + cout) = lt_signed + alu_a[63]
    s2.push(SparseRow {
        a: vec![
            ((COL_ALU_A + 63) as u16, one),
            ((COL_ALU_B + 63) as u16, one),
        ],
        b: vec![
            ((COL_ALU_A + 63) as u16, one),
            (c1, one),
            (cout_col, one),
        ],
        c: vec![
            (COL_LT_SIGNED as u16, one),
            ((COL_ALU_A + 63) as u16, one),
        ],
    });

    // 7. Branch condition `branch_taken` (3 rows)
    s2.push(SparseRow {
        a: vec![(fl(F_BR_CARRY), one), (fl(F_BR_NOT_CARRY), one)],
        b: vec![
            (COL_BRANCH_TAKEN as u16, one),
            (cout_col, one),
            (fl(F_BR_NOT_CARRY), one),
        ],
        c: vec![],
    });
    s2.push(SparseRow {
        a: vec![(fl(F_BR_LTS), one), (fl(F_BR_GES), one)],
        b: vec![
            (COL_BRANCH_TAKEN as u16, one),
            (COL_LT_SIGNED as u16, one),
            (fl(F_BR_GES), one),
        ],
        c: vec![],
    });
    s2.push(SparseRow {
        a: vec![
            (c1, one),
            (fl(F_BR_CARRY), one),
            (fl(F_BR_NOT_CARRY), one),
            (fl(F_BR_LTS), one),
            (fl(F_BR_GES), one),
        ],
        b: vec![(COL_BRANCH_TAKEN as u16, one), (fl(F_IS_JAL), one)],
        c: vec![],
    });

    // 8. `next_mpc` and `jalr_target` (2 rows)
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_FALLTHROUGH_MPC, 32, 0);
        push_packed_word(&mut b, COL_BRANCH_MPC, 32, 0);
        let mut c = Vec::new();
        push_packed_word(&mut c, COL_NEXT_MPC, 32, 0);
        push_packed_word(&mut c, COL_FALLTHROUGH_MPC, 32, 0);
        s2.push(SparseRow {
            a: vec![(COL_BRANCH_TAKEN as u16, one)],
            b,
            c,
        });
    }
    {
        // Full 63-bit JALR target check (16 MiB ROM page, 2-byte halfword resolution):
        //   bits 0..23:  adder_sum[1..24] == jalr_target[0..23] (23-bit `arch_pc_half`)
        //   bits 23..63: adder_sum[24..64] == (rom_base >> 24) (40-bit ROM page)
        //   Note: rows 45 & 53 independently force `ctrl_pc[55..64] == 0` on JALR (`F_RD_COND_SHIFT=F_IS_MEM=0`).
        let mut b = vec![(c1, Gf128(((rom_base >> ROM_PAGE_BITS) as u128) << 23))];
        push_packed_word(&mut b, COL_JALR_TARGET, 23, 0);
        push_adder_sum_packed(&mut b, 1, 63);
        s2.push(SparseRow {
            a: vec![(fl(F_IS_JALR), one)],
            b,
            c: vec![],
        });
    }

    // 9. `rd_val` selection (16 rows: 14 ops + cshift_en + none)
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_REG_RD, 64, 0);
        push_adder_sum_packed(&mut b, 0, 64);
        s2.push(SparseRow {
            a: vec![(fl(F_RD_SUM), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = vec![(COL_RD_SIGN_BIT as u16, mask_bits_gf128(32, 64))];
        push_packed_word(&mut b, COL_REG_RD, 64, 0);
        push_adder_sum_packed(&mut b, 0, 32);
        s2.push(SparseRow {
            a: vec![(fl(F_RD_SUMW), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_REG_RD, 64, 0);
        push_packed_word(&mut b, COL_AND_OUT, 64, 0);
        s2.push(SparseRow {
            a: vec![(fl(F_RD_AND), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_REG_RD, 64, 0);
        push_packed_word(&mut b, COL_ALU_A, 64, 0);
        push_packed_word(&mut b, COL_ALU_B, 64, 0);
        s2.push(SparseRow {
            a: vec![(fl(F_RD_XOR), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_REG_RD, 64, 0);
        push_packed_word(&mut b, COL_ALU_A, 64, 0);
        push_packed_word(&mut b, COL_ALU_B, 64, 0);
        push_packed_word(&mut b, COL_AND_OUT, 64, 0);
        s2.push(SparseRow {
            a: vec![(fl(F_RD_OR), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = vec![(c1, one), (cout_col, one)];
        push_packed_word(&mut b, COL_REG_RD, 64, 0);
        s2.push(SparseRow {
            a: vec![(fl(F_RD_LTU), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = vec![(COL_LT_SIGNED as u16, one)];
        push_packed_word(&mut b, COL_REG_RD, 64, 0);
        s2.push(SparseRow {
            a: vec![(fl(F_RD_LTS), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_REG_RD, 64, 0);
        push_packed_word(&mut b, COL_SHIFT_OUT, 64, 0);
        s2.push(SparseRow {
            a: vec![(fl(F_RD_SHIFT), one)],
            b,
            c: vec![],
        });
    }
    // cshift_en = f_rd_cond_shift * cond_shift_bit
    s2.push(SparseRow {
        a: vec![(fl(F_RD_COND_SHIFT), one)],
        b: vec![(COL_COND_SHIFT_BIT as u16, one)],
        c: vec![(COL_CSHIFT_EN as u16, one)],
    });
    // f_rd_cond_shift * (rd + rs1) = cshift_en * (shift_out + rs1)
    // Wait: both sides are products! Rewrite cleanly as TWO rows or `cshift_en`:
    // Notice when `f_rd_cond_shift == 0`, `cshift_en == 0`, so:
    //   Row A: `cshift_en * (rd + shift_out) = 0`
    //   Row B: `(f_rd_cond_shift + cshift_en) * (rd + rs1) = 0`!
    // CHECK THAT!
    // - `f_rd_cond_shift = 0`: `cshift_en = 0` -> both rows `0 = 0`!
    // - `f_rd_cond_shift = 1, cond_shift_bit = 1`: `cshift_en = 1` -> Row A forces `rd = shift_out`, Row B `0 = 0`!
    // - `f_rd_cond_shift = 1, cond_shift_bit = 0`: `cshift_en = 0` -> Row A `0 = 0`, Row B forces `rd = rs1`!
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_REG_RD, 64, 0);
        push_packed_word(&mut b, COL_SHIFT_OUT, 64, 0);
        s2.push(SparseRow {
            a: vec![(COL_CSHIFT_EN as u16, one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_REG_RD, 64, 0);
        push_packed_word(&mut b, COL_REG_RS1, 64, 0);
        s2.push(SparseRow {
            a: vec![(fl(F_RD_COND_SHIFT), one), (COL_CSHIFT_EN as u16, one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_REG_RD, 64, 0);
        push_packed_word(&mut b, COL_BC_IMM, 64, 0);
        s2.push(SparseRow {
            a: vec![(fl(F_RD_IMM), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_REG_RD, 64, 0);
        push_packed_word(&mut b, COL_MEM_OLD_COPY, 64, 0);
        s2.push(SparseRow {
            a: vec![(fl(F_RD_LD), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = vec![(COL_RD_SIGN_BIT as u16, mask_bits_gf128(32, 64))];
        push_packed_word(&mut b, COL_REG_RD, 64, 0);
        push_packed_word(&mut b, COL_W32, 32, 0);
        s2.push(SparseRow {
            a: vec![(fl(F_RD_LW), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = vec![(COL_RD_SIGN_BIT as u16, mask_bits_gf128(16, 64))];
        push_packed_word(&mut b, COL_REG_RD, 64, 0);
        push_packed_word(&mut b, COL_W16, 16, 0);
        s2.push(SparseRow {
            a: vec![(fl(F_RD_LH), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = vec![(COL_RD_SIGN_BIT as u16, mask_bits_gf128(8, 64))];
        push_packed_word(&mut b, COL_REG_RD, 64, 0);
        push_packed_word(&mut b, COL_W8, 8, 0);
        s2.push(SparseRow {
            a: vec![(fl(F_RD_LB), one)],
            b,
            c: vec![],
        });
    }
    // No RD write -> `rd_val == 0`
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_REG_RD, 64, 0);
        s2.push(SparseRow {
            a: vec![
                (c1, one),
                (fl(F_RD_SUM), one),
                (fl(F_RD_SUMW), one),
                (fl(F_RD_AND), one),
                (fl(F_RD_XOR), one),
                (fl(F_RD_OR), one),
                (fl(F_RD_LTU), one),
                (fl(F_RD_LTS), one),
                (fl(F_RD_SHIFT), one),
                (fl(F_RD_COND_SHIFT), one),
                (fl(F_RD_IMM), one),
                (fl(F_RD_LD), one),
                (fl(F_RD_LW), one),
                (fl(F_RD_LH), one),
                (fl(F_RD_LB), one),
                (fl(F_RD_MULDIV), one),
            ],
            b,
            c: vec![],
        });
    }

    // 10. Conditional shift selector mask & `cond_shift_bit` (8 rows)
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_CSHIFT_MASK, 6, 0);
        push_packed_word(&mut b, COL_BRANCH_MPC, 6, 0);
        s2.push(SparseRow {
            a: vec![(fl(F_RD_COND_SHIFT), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_CSHIFT_MASK, 6, 0);
        s2.push(SparseRow {
            a: vec![(c1, one), (fl(F_RD_COND_SHIFT), one)],
            b,
            c: vec![],
        });
    }
    for s in 0..6 {
        s2.push(SparseRow {
            a: vec![((COL_CSHIFT_MASK + s) as u16, one)],
            b: vec![
                (COL_COND_SHIFT_BIT as u16, one),
                ((COL_REG_RS2 + s) as u16, one),
            ],
            c: vec![],
        });
    }

    // 11. Memory alignment enforcement (`LH/LHU/SH`: 2B, `LW/LWU/SW`: 4B, `LD/SD`: 8B) (5 rows: 52..57)
    // On `F_IS_MEM = 1`, ROM's `branch_mpc[0..3]` holds the 3-bit alignment mask copied into `ctrl_pc[38..41]`.
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_ALIGN_MASK, 3, 0);
        push_packed_word(&mut b, COL_BRANCH_MPC, 3, 0);
        s2.push(SparseRow {
            a: vec![(fl(F_IS_MEM), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_ALIGN_MASK, 3, 0);
        s2.push(SparseRow {
            a: vec![(c1, one), (fl(F_IS_MEM), one)],
            b,
            c: vec![],
        });
    }
    for s in 0..3 {
        s2.push(SparseRow {
            a: vec![((COL_ALIGN_MASK + s) as u16, one)],
            b: vec![((COL_LOW_ADDR + s) as u16, one)],
            c: vec![],
        });
    }

    // 12. RV64M GKR bus output bridge (row 57): `F_RD_MULDIV * (reg_rd + bus_aux) = 0`
    {
        let mut b = Vec::new();
        push_packed_word(&mut b, COL_REG_RD, 64, 0);
        push_packed_word(&mut b, COL_BUS_AUX, 64, 0);
        s2.push(SparseRow {
            a: vec![(fl(F_RD_MULDIV), one)],
            b,
            c: vec![],
        });
    }

    assert!(s2.len() <= S2_NUM_ROWS, "s2 rows {} > 64", s2.len());
    while s2.len() < S2_NUM_ROWS {
        s2.push(SparseRow::default());
    }

    DualCpuR1cs {
        rom_base,
        ram_base,
        s1_rows,
        s2_rows: s2,
    }
}

/// Evaluate `(A*z, B*z, C*z)` for one `s2` row on a cycle's `[u64; 18]` witness
/// (`w[16] = bus_aux`, `w[17] = bc_meta_hi`).
#[inline]
pub fn eval_sparse_row_with_aux(
    row: &SparseRow,
    w: &[u64; 18],
    bus_aux: u64,
) -> (Gf128, Gf128, Gf128) {
    let eval_vec = |terms: &[(u16, Gf128)]| -> Gf128 {
        let mut acc = Gf128::ZERO;
        for &(col, coeff) in terms {
            let c = col as usize;
            let bit = if c == COL_CONST_ONE {
                1u64
            } else if c >= COL_BUS_AUX && c < COL_BUS_AUX + 64 {
                (bus_aux >> (c - COL_BUS_AUX)) & 1
            } else {
                (w[c >> 6] >> (c & 63)) & 1
            };
            if bit != 0 {
                acc += coeff;
            }
        }
        acc
    };
    (eval_vec(&row.a), eval_vec(&row.b), eval_vec(&row.c))
}

/// Evaluate `(A*z, B*z, C*z)` for one `s2` row on a cycle's `[u64; 18]` witness (`bus_aux = w[16]`).
#[inline]
pub fn eval_sparse_row(row: &SparseRow, w: &[u64; 18]) -> (Gf128, Gf128, Gf128) {
    eval_sparse_row_with_aux(row, w, w[16])
}

/// Fast direct evaluator for ALL 64 rows of `s2` on a cycle's `[u64; 18]` witness!
///
/// Replaces sparse bit-by-bit loops with direct `u64` word arithmetic (~30x faster!)
/// and is unit-tested to match `eval_sparse_row_with_aux` bit-for-bit on EVERY row!
#[inline]
pub fn eval_s2_cycle_fast(
    w: &[u64; 18],
    bus_aux: u64,
    rom_base: u64,
    ram_base: u64,
    out_a: &mut [Gf128; S2_NUM_ROWS],
    out_b: &mut [Gf128; S2_NUM_ROWS],
    out_c: &mut [Gf128; S2_NUM_ROWS],
) {
    let alu_a = w[0];
    let alu_b = w[1];
    let carries = w[2];
    let and_out = w[3];
    let mem_old_copy = w[4];
    let rs2_copy = w[5];
    let llf = w[6];
    let ctrl_pc = w[7];
    let rs1 = w[8];
    let rs2 = w[9];
    let rd = w[10];
    let ram_old = w[11];
    let shift_out = w[12];
    let imm = w[13];
    let bc_meta_lo = w[14];
    let bc_fl_ram = w[15];
    let bc_meta_hi = w[17];

    let f = bc_fl_ram as u32;
    let ram_addr = bc_fl_ram >> 32;
    let cin = ((f >> F_CIN) & 1) as u64;
    let adder_sum = alu_a ^ alu_b ^ ((carries << 1) | cin);
    let cout = (carries >> 63) & 1;

    let w32 = llf & 0xffff_ffff;
    let w16 = (llf >> 32) & 0xffff;
    let w8 = (llf >> 48) & 0xff;
    let low_addr = (llf >> 56) & 7;
    let lt_signed = (llf >> 59) & 1;
    let branch_taken = (llf >> 60) & 1;
    let cond_shift_bit = (llf >> 61) & 1;
    let rd_sign_bit = (llf >> 62) & 1;
    let cshift_en = (llf >> 63) & 1;

    let next_mpc = ctrl_pc & 0xffff_ffff;
    let jalr_target = (ctrl_pc >> 32) & 0x7f_ffff;
    let cshift_mask = (ctrl_pc >> 55) & 0x3f;
    let align_mask = (ctrl_pc >> 61) & 0x7;

    let fall_mpc = bc_meta_lo >> 32;
    let br_mpc = bc_meta_hi & 0xffff_ffff;

    let fb = |bit: usize| ((f >> bit) & 1) as u64;
    let g = |v: u64| Gf128(v as u128);
    let sign32 = if rd_sign_bit != 0 { 0xffff_ffff_0000_0000u64 } else { 0 };
    let sign16 = if rd_sign_bit != 0 { 0xffff_ffff_ffff_0000u64 } else { 0 };
    let sign8 = if rd_sign_bit != 0 { 0xffff_ffff_ffff_ff00u64 } else { 0 };

    macro_rules! set_row {
        ($idx:expr, $a:expr, $b:expr, $c:expr) => {
            out_a[$idx] = g($a);
            out_b[$idx] = g($b);
            out_c[$idx] = g($c);
        };
    }

    // 0..3: ALU A
    set_row!(0, fb(F_A_RS1), alu_a ^ rs1, 0);
    set_row!(1, fb(F_A_EQ), u64::MAX ^ alu_a ^ rs1 ^ rs2, 0);
    set_row!(2, 1 ^ fb(F_A_RS1) ^ fb(F_A_EQ), alu_a, 0);

    // 3..8: ALU B
    set_row!(3, fb(F_B_RS2), alu_b ^ rs2, 0);
    set_row!(4, fb(F_B_NOT_RS2), u64::MAX ^ alu_b ^ rs2, 0);
    set_row!(5, fb(F_B_IMM), alu_b ^ imm, 0);
    set_row!(6, fb(F_B_NOT_IMM), u64::MAX ^ alu_b ^ imm, 0);
    set_row!(
        7,
        1 ^ fb(F_B_RS2) ^ fb(F_B_NOT_RS2) ^ fb(F_B_IMM) ^ fb(F_B_NOT_IMM),
        alu_b,
        0
    );

    // 8..13: copies + low_addr + RAM addr
    set_row!(8, 1, mem_old_copy ^ ram_old, 0);
    set_row!(9, 1, rs2_copy ^ rs2, 0);
    set_row!(10, 1, low_addr ^ (adder_sum & 7), 0);
    set_row!(11, fb(F_IS_MEM), ram_addr ^ (adder_sum >> 3) ^ (ram_base >> 3), 0);
    set_row!(12, 1 ^ fb(F_IS_MEM), ram_addr, 0);

    // 13..16: load lane muxes
    set_row!(
        13,
        (low_addr >> 2) & 1,
        (mem_old_copy & 0xffff_ffff) ^ (mem_old_copy >> 32),
        w32 ^ (mem_old_copy & 0xffff_ffff)
    );
    set_row!(
        14,
        (low_addr >> 1) & 1,
        (w32 & 0xffff) ^ (w32 >> 16),
        w16 ^ (w32 & 0xffff)
    );
    set_row!(
        15,
        low_addr & 1,
        (w16 & 0xff) ^ (w16 >> 8),
        w8 ^ (w16 & 0xff)
    );

    // 16..21: rd_sign_bit
    set_row!(16, fb(F_RD_SUMW), rd_sign_bit ^ ((adder_sum >> 31) & 1), 0);
    set_row!(17, fb(F_SEXT_W32), rd_sign_bit ^ ((w32 >> 31) & 1), 0);
    set_row!(18, fb(F_SEXT_W16), rd_sign_bit ^ ((w16 >> 15) & 1), 0);
    set_row!(19, fb(F_SEXT_W8), rd_sign_bit ^ ((w8 >> 7) & 1), 0);
    set_row!(
        20,
        1 ^ fb(F_RD_SUMW) ^ fb(F_SEXT_W32) ^ fb(F_SEXT_W16) ^ fb(F_SEXT_W8),
        rd_sign_bit,
        0
    );

    // 21: lt_signed
    let a63 = (alu_a >> 63) & 1;
    let b63 = (alu_b >> 63) & 1;
    set_row!(21, a63 ^ b63, a63 ^ 1 ^ cout, lt_signed ^ a63);

    // 22..25: branch_taken
    set_row!(
        22,
        fb(F_BR_CARRY) ^ fb(F_BR_NOT_CARRY),
        branch_taken ^ cout ^ fb(F_BR_NOT_CARRY),
        0
    );
    set_row!(
        23,
        fb(F_BR_LTS) ^ fb(F_BR_GES),
        branch_taken ^ lt_signed ^ fb(F_BR_GES),
        0
    );
    set_row!(
        24,
        1 ^ fb(F_BR_CARRY) ^ fb(F_BR_NOT_CARRY) ^ fb(F_BR_LTS) ^ fb(F_BR_GES),
        branch_taken ^ fb(F_IS_JAL),
        0
    );

    // 25..27: next_mpc, jalr_target
    set_row!(25, branch_taken, fall_mpc ^ br_mpc, next_mpc ^ fall_mpc);
    set_row!(
        26,
        fb(F_IS_JALR),
        (adder_sum >> 1) ^ jalr_target ^ ((rom_base >> ROM_PAGE_BITS) << 23),
        0
    );

    // 27..44: rd_val selection
    set_row!(27, fb(F_RD_SUM), rd ^ adder_sum, 0);
    set_row!(28, fb(F_RD_SUMW), rd ^ (adder_sum & 0xffff_ffff) ^ sign32, 0);
    set_row!(29, fb(F_RD_AND), rd ^ and_out, 0);
    set_row!(30, fb(F_RD_XOR), rd ^ alu_a ^ alu_b, 0);
    set_row!(31, fb(F_RD_OR), rd ^ alu_a ^ alu_b ^ and_out, 0);
    set_row!(32, fb(F_RD_LTU), rd ^ 1 ^ cout, 0);
    set_row!(33, fb(F_RD_LTS), rd ^ lt_signed, 0);
    set_row!(34, fb(F_RD_SHIFT), rd ^ shift_out, 0);
    set_row!(35, fb(F_RD_COND_SHIFT), cond_shift_bit, cshift_en);
    set_row!(36, cshift_en, rd ^ shift_out, 0);
    set_row!(37, fb(F_RD_COND_SHIFT) ^ cshift_en, rd ^ rs1, 0);
    set_row!(38, fb(F_RD_IMM), rd ^ imm, 0);
    set_row!(39, fb(F_RD_LD), rd ^ mem_old_copy, 0);
    set_row!(40, fb(F_RD_LW), rd ^ w32 ^ sign32, 0);
    set_row!(41, fb(F_RD_LH), rd ^ w16 ^ sign16, 0);
    set_row!(42, fb(F_RD_LB), rd ^ w8 ^ sign8, 0);
    let any_rd = fb(F_RD_SUM)
        ^ fb(F_RD_SUMW)
        ^ fb(F_RD_AND)
        ^ fb(F_RD_XOR)
        ^ fb(F_RD_OR)
        ^ fb(F_RD_LTU)
        ^ fb(F_RD_LTS)
        ^ fb(F_RD_SHIFT)
        ^ fb(F_RD_COND_SHIFT)
        ^ fb(F_RD_IMM)
        ^ fb(F_RD_LD)
        ^ fb(F_RD_LW)
        ^ fb(F_RD_LH)
        ^ fb(F_RD_LB)
        ^ fb(F_RD_MULDIV);
    set_row!(43, 1 ^ any_rd, rd, 0);

    // 44..52: cshift_mask & cond_shift_bit
    set_row!(44, fb(F_RD_COND_SHIFT), cshift_mask ^ (br_mpc & 0x3f), 0);
    set_row!(45, 1 ^ fb(F_RD_COND_SHIFT), cshift_mask, 0);
    for s in 0..6 {
        set_row!(
            46 + s,
            (cshift_mask >> s) & 1,
            cond_shift_bit ^ ((rs2 >> s) & 1),
            0
        );
    }

    // 52..57: memory alignment constraints
    set_row!(52, fb(F_IS_MEM), align_mask ^ (br_mpc & 0x7), 0);
    set_row!(53, 1 ^ fb(F_IS_MEM), align_mask, 0);
    for s in 0..3 {
        set_row!(54 + s, (align_mask >> s) & 1, (low_addr >> s) & 1, 0);
    }
    set_row!(57, fb(F_RD_MULDIV), rd ^ bus_aux, 0);

    for r in 58..S2_NUM_ROWS {
        out_a[r] = Gf128::ZERO;
        out_b[r] = Gf128::ZERO;
        out_c[r] = Gf128::ZERO;
    }
}

/// Number of active/paired rows in `s2` (58 live rows `0..58`; `58..64` are zero).
pub const S2_LIVE_ROWS: usize = 58;
/// The ONLY 6 row indices in `s2` with non-zero `C` entries.
pub const S2_C_ROWS: [usize; 6] = [13, 14, 15, 21, 25, 35];

/// Fast bit-packed evaluator for `s1` (128 bit rows) on a cycle's `[u64; 16]` witness.
/// Returns `(a1, b1, c1)` as `u128` bitmasks where bit `r` is row `r` (`0..128`).
#[inline(always)]
pub fn eval_s1_cycle_bits(w: &[u64; 18]) -> (u128, u128, u128) {
    let alu_a = w[0];
    let alu_b = w[1];
    let carries = w[2];
    let and_out = w[3];
    let cin = (w[15] >> F_CIN) & 1;
    let c_in_word = (carries << 1) | cin;
    let a1 = ((alu_a ^ c_in_word) as u128) | ((alu_a as u128) << 64);
    let b1 = ((alu_b ^ c_in_word) as u128) | ((alu_b as u128) << 64);
    let c1 = ((carries ^ c_in_word) as u128) | ((and_out as u128) << 64);
    (a1, b1, c1)
}

/// Ultra-fast 1-bit `A2` mask evaluator for `s2` (skips computing all 52 `B2` words!).
#[inline(always)]
pub fn eval_s2_a_mask_and_c(w: &[u64; 18]) -> (u64, [u64; 6]) {
    let alu_a = w[0];
    let alu_b = w[1];
    let mem_old_copy = w[4];
    let llf = w[6];
    let ctrl_pc = w[7];
    let bc_meta_lo = w[14];
    let f = w[15] as u32;

    let w32 = llf & 0xffff_ffff;
    let w16 = (llf >> 32) & 0xffff;
    let w8 = (llf >> 48) & 0xff;
    let low_addr = (llf >> 56) & 7;
    let lt_signed = (llf >> 59) & 1;
    let branch_taken = (llf >> 60) & 1;
    let cshift_en = (llf >> 63) & 1;

    let next_mpc = ctrl_pc & 0xffff_ffff;
    let cshift_mask = (ctrl_pc >> 55) & 0x3f;
    let align_mask = (ctrl_pc >> 61) & 0x7;
    let fall_mpc = bc_meta_lo >> 32;

    let fb = |bit: usize| ((f >> bit) & 1) as u64;
    let a63 = (alu_a >> 63) & 1;
    let b63 = (alu_b >> 63) & 1;

    let any_rd = fb(F_RD_SUM)
        ^ fb(F_RD_SUMW)
        ^ fb(F_RD_AND)
        ^ fb(F_RD_XOR)
        ^ fb(F_RD_OR)
        ^ fb(F_RD_LTU)
        ^ fb(F_RD_LTS)
        ^ fb(F_RD_SHIFT)
        ^ fb(F_RD_COND_SHIFT)
        ^ fb(F_RD_IMM)
        ^ fb(F_RD_LD)
        ^ fb(F_RD_LW)
        ^ fb(F_RD_LH)
        ^ fb(F_RD_LB)
        ^ fb(F_RD_MULDIV);

    let a_mask: u64 = (fb(F_A_RS1) << 0)
        | (fb(F_A_EQ) << 1)
        | ((1 ^ fb(F_A_RS1) ^ fb(F_A_EQ)) << 2)
        | (fb(F_B_RS2) << 3)
        | (fb(F_B_NOT_RS2) << 4)
        | (fb(F_B_IMM) << 5)
        | (fb(F_B_NOT_IMM) << 6)
        | ((1 ^ fb(F_B_RS2) ^ fb(F_B_NOT_RS2) ^ fb(F_B_IMM) ^ fb(F_B_NOT_IMM)) << 7)
        | (1u64 << 8)
        | (1u64 << 9)
        | (1u64 << 10)
        | (fb(F_IS_MEM) << 11)
        | ((1 ^ fb(F_IS_MEM)) << 12)
        | (((low_addr >> 2) & 1) << 13)
        | (((low_addr >> 1) & 1) << 14)
        | ((low_addr & 1) << 15)
        | (fb(F_RD_SUMW) << 16)
        | (fb(F_SEXT_W32) << 17)
        | (fb(F_SEXT_W16) << 18)
        | (fb(F_SEXT_W8) << 19)
        | ((1 ^ fb(F_RD_SUMW) ^ fb(F_SEXT_W32) ^ fb(F_SEXT_W16) ^ fb(F_SEXT_W8)) << 20)
        | ((a63 ^ b63) << 21)
        | ((fb(F_BR_CARRY) ^ fb(F_BR_NOT_CARRY)) << 22)
        | ((fb(F_BR_LTS) ^ fb(F_BR_GES)) << 23)
        | ((1 ^ fb(F_BR_CARRY) ^ fb(F_BR_NOT_CARRY) ^ fb(F_BR_LTS) ^ fb(F_BR_GES)) << 24)
        | (branch_taken << 25)
        | (fb(F_IS_JALR) << 26)
        | (fb(F_RD_SUM) << 27)
        | (fb(F_RD_SUMW) << 28)
        | (fb(F_RD_AND) << 29)
        | (fb(F_RD_XOR) << 30)
        | (fb(F_RD_OR) << 31)
        | (fb(F_RD_LTU) << 32)
        | (fb(F_RD_LTS) << 33)
        | (fb(F_RD_SHIFT) << 34)
        | (fb(F_RD_COND_SHIFT) << 35)
        | (cshift_en << 36)
        | ((fb(F_RD_COND_SHIFT) ^ cshift_en) << 37)
        | (fb(F_RD_IMM) << 38)
        | (fb(F_RD_LD) << 39)
        | (fb(F_RD_LW) << 40)
        | (fb(F_RD_LH) << 41)
        | (fb(F_RD_LB) << 42)
        | ((1 ^ any_rd) << 43)
        | (fb(F_RD_COND_SHIFT) << 44)
        | ((1 ^ fb(F_RD_COND_SHIFT)) << 45)
        | ((cshift_mask & 0x3f) << 46)
        | (fb(F_IS_MEM) << 52)
        | ((1 ^ fb(F_IS_MEM)) << 53)
        | ((align_mask & 0x7) << 54)
        | (fb(F_RD_MULDIV) << 57);

    let c_vals = [
        w32 ^ (mem_old_copy & 0xffff_ffff),
        w16 ^ (w32 & 0xffff),
        w8 ^ (w16 & 0xff),
        lt_signed ^ a63,
        next_mpc ^ fall_mpc,
        cshift_en,
    ];
    (a_mask, c_vals)
}

/// Fast `u64`-native evaluator for ALL 52 live rows of `s2` on a cycle's `[u64; 16]` witness!
///
/// Returns `(a_mask, b_words, c_vals)` where:
/// - bit `r` of `a_mask` is `A2[r] in {0, 1}` for `r in 0..52` (bits `52..64` are 0),
/// - `b_words[r]` is `B2[r]` as a `u64` for `r in 0..52`,
/// - `c_vals[i]` is `C2[S2_C_ROWS[i]]` as a `u64` for `i in 0..6`.
#[inline]
pub fn eval_s2_cycle_u64(
    w: &[u64; 18],
    bus_aux: u64,
    rom_base: u64,
    ram_base: u64,
) -> (u64, [u64; S2_LIVE_ROWS], [u64; 6]) {
    let alu_a = w[0];
    let alu_b = w[1];
    let carries = w[2];
    let and_out = w[3];
    let mem_old_copy = w[4];
    let rs2_copy = w[5];
    let llf = w[6];
    let ctrl_pc = w[7];
    let rs1 = w[8];
    let rs2 = w[9];
    let rd = w[10];
    let ram_old = w[11];
    let shift_out = w[12];
    let imm = w[13];
    let bc_meta_lo = w[14];
    let bc_fl_ram = w[15];
    let bc_meta_hi = w[17];

    let f = bc_fl_ram as u32;
    let ram_addr = bc_fl_ram >> 32;
    let cin = ((f >> F_CIN) & 1) as u64;
    let adder_sum = alu_a ^ alu_b ^ ((carries << 1) | cin);
    let cout = (carries >> 63) & 1;

    let w32 = llf & 0xffff_ffff;
    let w16 = (llf >> 32) & 0xffff;
    let w8 = (llf >> 48) & 0xff;
    let low_addr = (llf >> 56) & 7;
    let lt_signed = (llf >> 59) & 1;
    let branch_taken = (llf >> 60) & 1;
    let cond_shift_bit = (llf >> 61) & 1;
    let rd_sign_bit = (llf >> 62) & 1;
    let cshift_en = (llf >> 63) & 1;

    let next_mpc = ctrl_pc & 0xffff_ffff;
    let jalr_target = (ctrl_pc >> 32) & 0x7f_ffff;
    let cshift_mask = (ctrl_pc >> 55) & 0x3f;
    let align_mask = (ctrl_pc >> 61) & 0x7;

    let fall_mpc = bc_meta_lo >> 32;
    let br_mpc = bc_meta_hi & 0xffff_ffff;

    let fb = |bit: usize| ((f >> bit) & 1) as u64;
    let sign32 = if rd_sign_bit != 0 { 0xffff_ffff_0000_0000u64 } else { 0 };
    let sign16 = if rd_sign_bit != 0 { 0xffff_ffff_ffff_0000u64 } else { 0 };
    let sign8 = if rd_sign_bit != 0 { 0xffff_ffff_ffff_ff00u64 } else { 0 };

    let a63 = (alu_a >> 63) & 1;
    let b63 = (alu_b >> 63) & 1;

    let any_rd = fb(F_RD_SUM)
        ^ fb(F_RD_SUMW)
        ^ fb(F_RD_AND)
        ^ fb(F_RD_XOR)
        ^ fb(F_RD_OR)
        ^ fb(F_RD_LTU)
        ^ fb(F_RD_LTS)
        ^ fb(F_RD_SHIFT)
        ^ fb(F_RD_COND_SHIFT)
        ^ fb(F_RD_IMM)
        ^ fb(F_RD_LD)
        ^ fb(F_RD_LW)
        ^ fb(F_RD_LH)
        ^ fb(F_RD_LB)
        ^ fb(F_RD_MULDIV);

    let a_mask: u64 = (fb(F_A_RS1) << 0)
        | (fb(F_A_EQ) << 1)
        | ((1 ^ fb(F_A_RS1) ^ fb(F_A_EQ)) << 2)
        | (fb(F_B_RS2) << 3)
        | (fb(F_B_NOT_RS2) << 4)
        | (fb(F_B_IMM) << 5)
        | (fb(F_B_NOT_IMM) << 6)
        | ((1 ^ fb(F_B_RS2) ^ fb(F_B_NOT_RS2) ^ fb(F_B_IMM) ^ fb(F_B_NOT_IMM)) << 7)
        | (1u64 << 8)
        | (1u64 << 9)
        | (1u64 << 10)
        | (fb(F_IS_MEM) << 11)
        | ((1 ^ fb(F_IS_MEM)) << 12)
        | (((low_addr >> 2) & 1) << 13)
        | (((low_addr >> 1) & 1) << 14)
        | ((low_addr & 1) << 15)
        | (fb(F_RD_SUMW) << 16)
        | (fb(F_SEXT_W32) << 17)
        | (fb(F_SEXT_W16) << 18)
        | (fb(F_SEXT_W8) << 19)
        | ((1 ^ fb(F_RD_SUMW) ^ fb(F_SEXT_W32) ^ fb(F_SEXT_W16) ^ fb(F_SEXT_W8)) << 20)
        | ((a63 ^ b63) << 21)
        | ((fb(F_BR_CARRY) ^ fb(F_BR_NOT_CARRY)) << 22)
        | ((fb(F_BR_LTS) ^ fb(F_BR_GES)) << 23)
        | ((1 ^ fb(F_BR_CARRY) ^ fb(F_BR_NOT_CARRY) ^ fb(F_BR_LTS) ^ fb(F_BR_GES)) << 24)
        | (branch_taken << 25)
        | (fb(F_IS_JALR) << 26)
        | (fb(F_RD_SUM) << 27)
        | (fb(F_RD_SUMW) << 28)
        | (fb(F_RD_AND) << 29)
        | (fb(F_RD_XOR) << 30)
        | (fb(F_RD_OR) << 31)
        | (fb(F_RD_LTU) << 32)
        | (fb(F_RD_LTS) << 33)
        | (fb(F_RD_SHIFT) << 34)
        | (fb(F_RD_COND_SHIFT) << 35)
        | (cshift_en << 36)
        | ((fb(F_RD_COND_SHIFT) ^ cshift_en) << 37)
        | (fb(F_RD_IMM) << 38)
        | (fb(F_RD_LD) << 39)
        | (fb(F_RD_LW) << 40)
        | (fb(F_RD_LH) << 41)
        | (fb(F_RD_LB) << 42)
        | ((1 ^ any_rd) << 43)
        | (fb(F_RD_COND_SHIFT) << 44)
        | ((1 ^ fb(F_RD_COND_SHIFT)) << 45)
        | ((cshift_mask & 0x3f) << 46)
        | (fb(F_IS_MEM) << 52)
        | ((1 ^ fb(F_IS_MEM)) << 53)
        | ((align_mask & 0x7) << 54)
        | (fb(F_RD_MULDIV) << 57);

    let b: [u64; S2_LIVE_ROWS] = [
        alu_a ^ rs1,
        u64::MAX ^ alu_a ^ rs1 ^ rs2,
        alu_a,
        alu_b ^ rs2,
        u64::MAX ^ alu_b ^ rs2,
        alu_b ^ imm,
        u64::MAX ^ alu_b ^ imm,
        alu_b,
        mem_old_copy ^ ram_old,
        rs2_copy ^ rs2,
        low_addr ^ (adder_sum & 7),
        ram_addr ^ (adder_sum >> 3) ^ (ram_base >> 3),
        ram_addr,
        (mem_old_copy & 0xffff_ffff) ^ (mem_old_copy >> 32),
        (w32 & 0xffff) ^ (w32 >> 16),
        (w16 & 0xff) ^ (w16 >> 8),
        rd_sign_bit ^ ((adder_sum >> 31) & 1),
        rd_sign_bit ^ ((w32 >> 31) & 1),
        rd_sign_bit ^ ((w16 >> 15) & 1),
        rd_sign_bit ^ ((w8 >> 7) & 1),
        rd_sign_bit,
        a63 ^ 1 ^ cout,
        branch_taken ^ cout ^ fb(F_BR_NOT_CARRY),
        branch_taken ^ lt_signed ^ fb(F_BR_GES),
        branch_taken ^ fb(F_IS_JAL),
        fall_mpc ^ br_mpc,
        (adder_sum >> 1) ^ jalr_target ^ ((rom_base >> ROM_PAGE_BITS) << 23),
        rd ^ adder_sum,
        rd ^ (adder_sum & 0xffff_ffff) ^ sign32,
        rd ^ and_out,
        rd ^ alu_a ^ alu_b,
        rd ^ alu_a ^ alu_b ^ and_out,
        rd ^ 1 ^ cout,
        rd ^ lt_signed,
        rd ^ shift_out,
        cond_shift_bit,
        rd ^ shift_out,
        rd ^ rs1,
        rd ^ imm,
        rd ^ mem_old_copy,
        rd ^ w32 ^ sign32,
        rd ^ w16 ^ sign16,
        rd ^ w8 ^ sign8,
        rd,
        cshift_mask ^ (br_mpc & 0x3f),
        cshift_mask,
        cond_shift_bit ^ ((rs2 >> 0) & 1),
        cond_shift_bit ^ ((rs2 >> 1) & 1),
        cond_shift_bit ^ ((rs2 >> 2) & 1),
        cond_shift_bit ^ ((rs2 >> 3) & 1),
        cond_shift_bit ^ ((rs2 >> 4) & 1),
        cond_shift_bit ^ ((rs2 >> 5) & 1),
        align_mask ^ (br_mpc & 0x7),
        align_mask,
        (low_addr >> 0) & 1,
        (low_addr >> 1) & 1,
        (low_addr >> 2) & 1,
        rd ^ bus_aux,
    ];

    let c_vals: [u64; 6] = [
        w32 ^ (mem_old_copy & 0xffff_ffff),
        w16 ^ (w32 & 0xffff),
        w8 ^ (w16 & 0xff),
        lt_signed ^ a63,
        next_mpc ^ fall_mpc,
        cshift_en,
    ];

    (a_mask, b, c_vals)
}

/// Check that EVERY cycle of `trace` satisfies both `s1` (128 bit constraints)
/// and `s2` (64 packed constraints), AND that `eval_s2_cycle_fast` matches the
/// sparse matrix definition!
pub fn check_dual_r1cs(rom: &PreprocessedRom, trace: &CompactTrace) -> Result<(), String> {
    let r1cs = build_dual_cpu_r1cs(rom.rom_base, rom.ram_base);
    let mut s2a = [Gf128::ZERO; S2_NUM_ROWS];
    let mut s2b = [Gf128::ZERO; S2_NUM_ROWS];
    let mut s2c = [Gf128::ZERO; S2_NUM_ROWS];

    for cyc in 0..trace.num_cycles {
        let w = cycle_witness_words(rom, trace, cyc);
        // Check s1
        let cin = ((w[15] >> F_CIN) & 1) as u64;
        let c_in_word = (w[2] << 1) | cin;
        let a1_lo = w[0] ^ c_in_word;
        let b1_lo = w[1] ^ c_in_word;
        let c1_lo = w[2] ^ c_in_word;
        if (a1_lo & b1_lo) != c1_lo {
            return Err(format!("s1 adder failed at cycle {cyc}"));
        }
        if (w[0] & w[1]) != w[3] {
            return Err(format!("s1 AND failed at cycle {cyc}"));
        }
        // Check s2 fast vs sparse
        let bus_aux = if ((w[15] as u32) & flag_bit(F_RD_MULDIV)) != 0 {
            trace.rd_val[cyc]
        } else {
            0
        };
        eval_s2_cycle_fast(&w, bus_aux, rom.rom_base, rom.ram_base, &mut s2a, &mut s2b, &mut s2c);
        for r in 0..S2_NUM_ROWS {
            if s2a[r] * s2b[r] != s2c[r] {
                return Err(format!("s2 row {r} failed at cycle {cyc} (mpc={})", trace.mpc[cyc]));
            }
            if cyc < 16 {
                let (sa, sb, sc) = eval_sparse_row_with_aux(&r1cs.s2_rows[r], &w, bus_aux);
                if (sa, sb, sc) != (s2a[r], s2b[r], s2c[r]) {
                    return Err(format!(
                        "s2 fast/sparse mismatch at cycle {cyc}, row {r}: fast=({:?},{:?},{:?}) sparse=({:?},{:?},{:?})",
                        s2a[r], s2b[r], s2c[r], sa, sb, sc
                    ));
                }
            }
        }
        // Check cross-step PC continuity
        if cyc + 1 < trace.num_cycles {
            let e = rom.entries[trace.mpc[cyc] as usize];
            let next_e = rom.entries[trace.mpc[cyc + 1] as usize];
            if (e.flags & flag_bit(F_IS_JALR)) != 0 {
                let target_half = ((w[7] >> 32) & 0x7f_ffff) as u32;
                if next_e.arch_pc_half != target_half || !next_e.is_first_uop {
                    return Err(format!("jalr continuity failed at cycle {cyc}"));
                }
            } else {
                let expected_mpc = (w[7] & 0xffff_ffff) as u32;
                if next_e.micro_pc != expected_mpc {
                    return Err(format!(
                        "pc continuity failed at cycle {cyc}: expected mpc {expected_mpc}, got {}",
                        next_e.micro_pc
                    ));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnetar_spec::Instruction;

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
    fn rv64i_all_ops_satisfy_dual_simd_r1cs() {
        let ram_base = 0x1000_0000u64;
        let rom_base = 0x1000u64;
        let prog = vec![
            // Setup base address x10 = 0x1000_0000
            enc(Op::Lui, 10, 0, 0, 0x1000_0000, 0),
            // Arithmetic & bitwise & comparisons
            enc(Op::Addi, 1, 0, 0, -5, 0),
            enc(Op::Addi, 2, 0, 0, 17, 0),
            enc(Op::Add, 3, 1, 2, 0, 0),       // 12
            enc(Op::Sub, 4, 2, 1, 0, 0),       // 22
            enc(Op::Addw, 5, 1, 2, 0, 0),      // 12
            enc(Op::Subw, 6, 1, 2, 0, 0),      // -22
            enc(Op::Addiw, 7, 2, 0, -100, 0),  // -83
            enc(Op::And, 8, 1, 2, 0, 0),
            enc(Op::Or, 9, 1, 2, 0, 0),
            enc(Op::Xor, 11, 1, 2, 0, 0),
            enc(Op::Andi, 12, 2, 0, 0xf, 0),
            enc(Op::Ori, 13, 2, 0, 0x100, 0),
            enc(Op::Xori, 14, 2, 0, 0xff, 0),
            enc(Op::Slt, 15, 1, 2, 0, 0),      // -5 < 17 => 1
            enc(Op::Sltu, 16, 1, 2, 0, 0),     // u64::MAX-4 < 17 => 0
            enc(Op::Slti, 17, 1, 0, -10, 0),   // -5 < -10 => 0
            enc(Op::Sltiu, 18, 2, 0, 20, 0),   // 17 < 20 => 1
            enc(Op::Auipc, 19, 0, 0, 0x2000, 0),
            // Immediate shifts
            enc(Op::Slli, 20, 2, 0, 0, 5),
            enc(Op::Srli, 21, 1, 0, 0, 4),
            enc(Op::Srai, 22, 1, 0, 0, 2),
            enc(Op::Slliw, 23, 2, 0, 0, 28),
            enc(Op::Srliw, 24, 1, 0, 0, 1),
            enc(Op::Sraiw, 25, 1, 0, 0, 1),
            // Register shifts (expanded to virtual instructions!)
            enc(Op::Addi, 26, 0, 0, 3, 0),
            enc(Op::Sll, 27, 2, 26, 0, 0),
            enc(Op::Srl, 28, 1, 26, 0, 0),
            enc(Op::Sra, 29, 1, 26, 0, 0),
            enc(Op::Sllw, 27, 2, 26, 0, 0),
            enc(Op::Srlw, 28, 1, 26, 0, 0),
            enc(Op::Sraw, 29, 1, 26, 0, 0),
            // Sub-word stores & loads across all lanes
            enc(Op::Sd, 0, 10, 1, 0, 0),
            enc(Op::Sb, 0, 10, 2, 3, 0),
            enc(Op::Sh, 0, 10, 4, 4, 0),
            enc(Op::Sw, 0, 10, 13, 8, 0),
            enc(Op::Ld, 20, 10, 0, 0, 0),
            enc(Op::Lb, 21, 10, 0, 3, 0),
            enc(Op::Lbu, 22, 10, 0, 3, 0),
            enc(Op::Lh, 23, 10, 0, 4, 0),
            enc(Op::Lhu, 24, 10, 0, 4, 0),
            enc(Op::Lw, 25, 10, 0, 8, 0),
            enc(Op::Lwu, 26, 10, 0, 8, 0),
            // Branches (taken and not taken)
            enc(Op::Beq, 0, 3, 5, 8, 0),       // 12 == 12 -> skip next
            enc(Op::Addi, 30, 0, 0, 999, 0),   // skipped
            enc(Op::Bne, 0, 1, 2, 8, 0),       // -5 != 17 -> skip next
            enc(Op::Addi, 30, 0, 0, 999, 0),   // skipped
            enc(Op::Blt, 0, 1, 2, 8, 0),       // -5 < 17 -> skip next
            enc(Op::Addi, 30, 0, 0, 999, 0),   // skipped
            enc(Op::Bge, 0, 2, 1, 8, 0),       // 17 >= -5 -> skip next
            enc(Op::Addi, 30, 0, 0, 999, 0),   // skipped
            enc(Op::Bltu, 0, 2, 1, 8, 0),      // 17 <u -5 -> skip next
            enc(Op::Addi, 30, 0, 0, 999, 0),   // skipped
            enc(Op::Bgeu, 0, 1, 2, 8, 0),      // -5 >=u 17 -> skip next
            enc(Op::Addi, 30, 0, 0, 999, 0),   // skipped
            // JAL + 2-uop JALR (rd != 0, imm != 0) + 1-uop JALR (return)
            enc(Op::Jal, 20, 0, 0, 8, 0),      // skip next instruction, write return pc to x20
            enc(Op::Addi, 30, 0, 0, 999, 0),   // skipped
            enc(Op::Auipc, 31, 0, 0, 0, 0),    // x31 = pc of this Auipc
            enc(Op::Jalr, 31, 31, 0, 12, 0),   // 2-uop JALR: jump to pc+12 (func), x31 = pc+8 (ecall)
            enc(Op::Ecall, 0, 0, 0, 0, 0),     // halt upon return
            // func: x30 = 42; jalr x0, x31, 0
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
            max_cycles: 256,
        };
        let rom = preprocess_rv64i(&image, &config, 16).unwrap();
        let trace = execute_compact(&rom, &[], 128).unwrap();
        check_dual_r1cs(&rom, &trace).unwrap();

        assert_eq!(trace.final_regs[3], 12);
        assert_eq!(trace.final_regs[4], 22);
        assert_eq!(trace.final_regs[15], 1);
        assert_eq!(trace.final_regs[16], 0);
        assert_eq!(trace.final_regs[27], 17u64 << 3);
        assert_eq!(trace.final_regs[28], ((-5i64 as u32) >> 3) as i32 as u64);
        assert_eq!(trace.final_regs[29], ((-5i32) >> 3) as i64 as u64);
        assert_eq!(trace.final_regs[30], 42);
    }

    #[test]
    fn rv64im_all_13_ops_satisfy_dual_simd_r1cs() {
        let ram_base = 0x1000_0000u64;
        let rom_base = 0x1000u64;
        let prog = vec![
            enc(Op::Addi, 1, 0, 0, -25, 0),
            enc(Op::Addi, 2, 0, 0, 7, 0),
            enc(Op::Mul, 3, 1, 2, 0, 0),     // -175
            enc(Op::Mulh, 4, 1, 2, 0, 0),    // -1
            enc(Op::Mulhsu, 5, 1, 2, 0, 0),  // -1
            enc(Op::Mulhu, 6, 1, 2, 0, 0),   // 6
            enc(Op::Div, 7, 1, 2, 0, 0),     // -3
            enc(Op::Divu, 8, 1, 2, 0, 0),
            enc(Op::Rem, 9, 1, 2, 0, 0),     // -4
            enc(Op::Remu, 10, 1, 2, 0, 0),
            enc(Op::Mulw, 11, 1, 2, 0, 0),   // -175
            enc(Op::Divw, 12, 1, 2, 0, 0),   // -3
            enc(Op::Divuw, 13, 1, 2, 0, 0),
            enc(Op::Remw, 14, 1, 2, 0, 0),   // -4
            enc(Op::Remuw, 15, 1, 2, 0, 0),
            // Edge cases: div-by-zero and signed overflow
            enc(Op::Div, 16, 1, 0, 0, 0),    // -1
            enc(Op::Rem, 17, 1, 0, 0, 0),    // x1 (-25)
            // rd == x0 must suppress event emission
            enc(Op::Mul, 0, 1, 2, 0, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];

        let image = ProgramImage::new(rom_base, prog);
        let config = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1 << 19,
            stack_top: ram_base + (1 << 19),
            max_cycles: 128,
        };
        let rom = preprocess_rv64i(&image, &config, 16).unwrap();
        assert!(rom.uses_muldiv());
        let trace = execute_compact(&rom, &[], 64).unwrap();
        check_dual_r1cs(&rom, &trace).unwrap();

        assert_eq!(trace.muldiv_events.len(), 15);
        assert_eq!(trace.final_regs[3], (-175i64) as u64);
        assert_eq!(trace.final_regs[4], (-1i64) as u64);
        assert_eq!(trace.final_regs[7], (-3i64) as u64);
        assert_eq!(trace.final_regs[9], (-4i64) as u64);
        assert_eq!(trace.final_regs[16], u64::MAX);
        assert_eq!(trace.final_regs[17], (-25i64) as u64);
    }

    #[test]
    fn guest_abi_last_ecall_io_and_hint_eof_behave_cleanly() {
        let ram_base = 0x1000_0000u64;
        let rom_base = 0x1000u64;
        let mk_cfg = || MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1 << 16,
            stack_top: ram_base + (1 << 16),
            max_cycles: 256,
        };

        // 1. SYS_WRITE (64), SYS_READ (63), SYS_CLOCK (1001), plus final-word SYS_EXIT (93) ecall
        let prog_io = vec![
            enc(Op::Addi, 10, 0, 0, 1, 0),    // fd = 1
            enc(Op::Lui, 11, 0, 0, 0x1000_0000, 0),
            enc(Op::Addi, 12, 0, 0, 13, 0),   // len = 13
            enc(Op::Addi, 17, 0, 0, 64, 0),   // SYS_WRITE
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Addi, 1, 10, 0, 0, 0),    // x1 = 13
            enc(Op::Addi, 17, 0, 0, 63, 0),   // SYS_READ
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Addi, 2, 10, 0, 0, 0),    // x2 = -38
            enc(Op::Addi, 17, 0, 0, 1001, 0), // SYS_CLOCK
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Addi, 3, 10, 0, 0, 0),    // x3 = 0
            enc(Op::Addi, 17, 0, 0, 93, 0),   // SYS_EXIT as VERY LAST word in ROM!
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];
        let image_io = ProgramImage::new(rom_base, prog_io);
        let rom_io = preprocess_rv64i(&image_io, &mk_cfg(), 12).unwrap();
        assert!(rom_io.precompile_cfg.hint);
        let trace_io = execute_compact_sparse(&rom_io, &SparseInitialRam::new(), 128).unwrap();
        check_dual_r1cs(&rom_io, &trace_io).unwrap();
        assert_eq!(trace_io.final_regs[1], 13);
        assert_eq!(trace_io.final_regs[2], (-38i64) as u64);
        assert_eq!(trace_io.final_regs[3], 0);
        assert_eq!(trace_io.stdout.len(), 13);

        // 1b. Host captures exact SYS_WRITE stdout/stderr bytes and SYS_VERIFY_DEFERRED claims
        let mut init_bytes = vec![0u8; 256];
        init_bytes[3..16].copy_from_slice(b"hello stdout!");
        init_bytes[35..39].copy_from_slice(b"err!");
        let vk_d = [0xAAu8; 32];
        let io_d = [0x55u8; 32];
        init_bytes[64..96].copy_from_slice(&vk_d);
        init_bytes[96..128].copy_from_slice(&io_d);
        let init_ram = SparseInitialRam::from_dense_bytes(&init_bytes, 12);
        let prog_cap = vec![
            enc(Op::Lui, 5, 0, 0, 0x1000_0000, 0),
            // write(1, ram+3, 13)
            enc(Op::Addi, 10, 0, 0, 1, 0),
            enc(Op::Addi, 11, 5, 0, 3, 0),
            enc(Op::Addi, 12, 0, 0, 13, 0),
            enc(Op::Addi, 17, 0, 0, 64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            // write(2, ram+35, 4)
            enc(Op::Addi, 10, 0, 0, 2, 0),
            enc(Op::Addi, 11, 5, 0, 35, 0),
            enc(Op::Addi, 12, 0, 0, 4, 0),
            enc(Op::Addi, 17, 0, 0, 64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            // verify_deferred(ram+64, ram+96)
            enc(Op::Addi, 10, 5, 0, 64, 0),
            enc(Op::Addi, 11, 5, 0, 96, 0),
            enc(Op::Addi, 17, 0, 0, SYS_VERIFY_DEFERRED as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Addi, 17, 0, 0, 93, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];
        let rom_cap = preprocess_rv64i(&ProgramImage::new(rom_base, prog_cap), &mk_cfg(), 12).unwrap();
        let tr_cap = execute_compact_sparse(&rom_cap, &init_ram, 256).unwrap();
        check_dual_r1cs(&rom_cap, &tr_cap).unwrap();
        assert_eq!(tr_cap.stdout, b"hello stdout!");
        assert_eq!(tr_cap.stderr, b"err!");
        assert_eq!(tr_cap.deferred_claims, vec![(vk_d, io_d)]);

        // 2. Final-word ecall with bogus syscall number traps instead of halting!
        let prog_bad = vec![
            enc(Op::Addi, 17, 0, 0, 1002, 0), // enable hint dispatcher
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Addi, 17, 0, 0, 777, 0), // unknown syscall at last word
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];
        let image_bad = ProgramImage::new(rom_base, prog_bad);
        let rom_bad = preprocess_rv64i(&image_bad, &mk_cfg(), 12).unwrap();
        assert!(matches!(
            execute_compact_sparse(&rom_bad, &SparseInitialRam::new(), 64),
            Err(Rv64Error::Trap(_))
        ));

        // 3. HintTape EOF returns Err(Rv64Error::HintTapeExhausted)
        let prog_hint = vec![
            enc(Op::Addi, 17, 0, 0, 1000, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Addi, 17, 0, 0, 93, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];
        let image_hint = ProgramImage::new(rom_base, prog_hint);
        let rom_hint = preprocess_rv64i(&image_hint, &mk_cfg(), 12).unwrap();
        let mut empty_hint = HintTape::default();
        assert!(matches!(
            execute_compact_sparse_with_hints(
                &rom_hint,
                &SparseInitialRam::new(),
                &mut empty_hint,
                64
            ),
            Err(Rv64Error::HintTapeExhausted)
        ));
    }

    #[test]
    fn rv64imac_rvc_compressed_and_all_22_rv64a_atomics_satisfy_dual_r1cs() {
        let rom_base = 0x1000u64;
        let ram_base = 0x1000_0000u64;
        let push32 = |h: &mut Vec<u16>, w: u32| {
            h.push(w as u16);
            h.push((w >> 16) as u16);
        };

        // 1. Test ALL 22 RV64A instructions + aliasing (rd == rs1) + signed/unsigned 32-bit edge cases
        let mut prog_a: Vec<u32> = Vec::new();
        // x10 = ram_base
        prog_a.push(enc(Op::Lui, 10, 0, 0, ram_base as i64, 0));
        // x11 = ram_base + 8 (for 64-bit .D atomics)
        prog_a.push(enc(Op::Addi, 11, 10, 0, 8, 0));
        // x12 = ram_base + 16 (for 32-bit .W atomics)
        prog_a.push(enc(Op::Addi, 12, 10, 0, 16, 0));
        // x13 = 0x100 (initial mem[x11] = 100, mem[x12] = 0x7fff_ffff)
        prog_a.push(enc(Op::Addi, 13, 0, 0, 100, 0));
        prog_a.push(enc(Op::Sd, 0, 11, 13, 0, 0));

        // LR.D + SC.D success (expected rd=x14=0, mem[x11]=200)
        prog_a.push(enc(Op::LrD, 1, 11, 0, 0, 0)); // x1 = 100
        prog_a.push(enc(Op::Addi, 14, 0, 0, 200, 0));
        prog_a.push(enc(Op::ScD, 2, 11, 14, 0, 0)); // x2 = 0 (success!), mem[x11] = 200
        // Second SC.D without LR.D MUST fail (x3 = 1, mem[x11] stays 200)
        prog_a.push(enc(Op::Addi, 14, 0, 0, 999, 0));
        prog_a.push(enc(Op::ScD, 3, 11, 14, 0, 0)); // x3 = 1 (fail!)
        // LR.D on x11, SC.D on x10 (wrong addr) MUST fail (x4 = 1)
        prog_a.push(enc(Op::LrD, 4, 11, 0, 0, 0)); // x4 = 200
        prog_a.push(enc(Op::ScD, 5, 10, 14, 0, 0)); // x5 = 1 (wrong addr fail!)
        // LR.W + SC.W success with rd == rs1 aliasing check via x15 = x12
        prog_a.push(enc(Op::Add, 15, 12, 0, 0, 0));
        prog_a.push(enc(Op::Addi, 14, 0, 0, -5, 0));
        prog_a.push(enc(Op::Sw, 0, 12, 14, 0, 0)); // mem32[x12] = -5
        prog_a.push(enc(Op::LrW, 15, 15, 0, 0, 0)); // x15 = -5 (sign-extended! rd==rs1!)
        prog_a.push(enc(Op::Addi, 14, 0, 0, 77, 0));
        prog_a.push(enc(Op::ScW, 6, 12, 14, 0, 0)); // x6 = 0 (success!), mem32[x12] = 77

        // 64-bit AMOs on mem[x11] (currently 200):
        prog_a.push(enc(Op::Addi, 14, 0, 0, 50, 0));
        prog_a.push(enc(Op::AmoswapD, 7, 11, 14, 0, 0)); // x7 = 200, mem = 50
        prog_a.push(enc(Op::Addi, 14, 0, 0, 7, 0));
        prog_a.push(enc(Op::AmoaddD, 8, 11, 14, 0, 0)); // x8 = 50, mem = 57
        prog_a.push(enc(Op::Addi, 14, 0, 0, 0x0f, 0));
        prog_a.push(enc(Op::AmoxorD, 9, 11, 14, 0, 0)); // x9 = 57, mem = 57 ^ 15 = 54
        prog_a.push(enc(Op::Addi, 14, 0, 0, 0x30, 0));
        prog_a.push(enc(Op::AmoandD, 16, 11, 14, 0, 0)); // x16 = 54, mem = 54 & 0x30 = 0x30 (48)
        prog_a.push(enc(Op::Addi, 14, 0, 0, 0x05, 0));
        prog_a.push(enc(Op::AmoorD, 17, 11, 14, 0, 0)); // x17 = 48, mem = 53
        prog_a.push(enc(Op::Addi, 14, 0, 0, -10, 0));
        prog_a.push(enc(Op::AmominD, 18, 11, 14, 0, 0)); // x18 = 53, mem = -10 (signed min)
        prog_a.push(enc(Op::Addi, 14, 0, 0, 5, 0));
        prog_a.push(enc(Op::AmomaxD, 19, 11, 14, 0, 0)); // x19 = -10, mem = 5 (signed max)
        prog_a.push(enc(Op::Addi, 14, 0, 0, -1, 0));
        prog_a.push(enc(Op::AmominuD, 20, 11, 14, 0, 0)); // x20 = 5, mem = 5 (5 <_u u64::MAX)
        prog_a.push(enc(Op::AmomaxuD, 21, 11, 14, 0, 0)); // x21 = 5, mem = u64::MAX
        prog_a.push(enc(Op::Ld, 22, 11, 0, 0, 0)); // x22 = u64::MAX

        // 32-bit AMOs on mem32[x12] (currently 77), testing dirty upper 32 bits in rs2!
        prog_a.push(enc(Op::Lui, 14, 0, 0, -0x8000_0000i64, 0)); // 0xffff_ffff_8000_0000
        prog_a.push(enc(Op::Srli, 14, 14, 0, 0, 32)); // 0x0000_0000_ffff_ffff
        prog_a.push(enc(Op::Slli, 14, 14, 0, 0, 32)); // dirty upper bits = 0xffff_ffff_0000_0000
        prog_a.push(enc(Op::Addi, 14, 14, 0, 10, 0)); // low32 = 10, high32 = 0xffff_ffff
        prog_a.push(enc(Op::AmoswapW, 23, 12, 14, 0, 0)); // x23 = 77, mem32 = 10
        prog_a.push(enc(Op::AmoaddW, 0, 12, 14, 0, 0)); // rd=0, mem32 = 20
        prog_a.push(enc(Op::AmoxorW, 0, 12, 14, 0, 0)); // mem32 = 20 ^ 10 = 30
        prog_a.push(enc(Op::AmoandW, 0, 12, 14, 0, 0)); // mem32 = 30 & 10 = 10
        prog_a.push(enc(Op::AmoorW, 0, 12, 14, 0, 0)); // mem32 = 10
        // Set mem32[x12] = 0x7fff_ffff, compare against 0x8000_0000 (with dirty upper bits = 0)
        prog_a.push(enc(Op::Lui, 24, 0, 0, -0x8000_0000i64, 0)); // 0xffff_ffff_8000_0000
        prog_a.push(enc(Op::Addiw, 25, 24, 0, -1, 0)); // 0x0000_0000_7fff_ffff
        prog_a.push(enc(Op::Sw, 0, 12, 25, 0, 0)); // mem32 = 0x7fff_ffff
        prog_a.push(enc(Op::Slli, 24, 24, 0, 0, 32));
        prog_a.push(enc(Op::Srli, 24, 24, 0, 0, 32)); // x24 = 0x0000_0000_8000_0000 (dirty upper 0!)
        prog_a.push(enc(Op::AmominW, 26, 12, 24, 0, 0)); // signed min(0x7fffffff, -0x80000000) -> mem32 = 0x8000_0000
        prog_a.push(enc(Op::AmomaxW, 27, 12, 25, 0, 0)); // x27 = -0x8000_0000 (sext!), mem32 = 0x7fff_ffff
        prog_a.push(enc(Op::AmominuW, 28, 12, 24, 0, 0)); // unsigned min(0x7fffffff, 0x80000000) -> stays 0x7fff_ffff
        prog_a.push(enc(Op::AmomaxuW, 29, 12, 24, 0, 0)); // x29 = 0x7fff_ffff, mem32 = 0x8000_0000
        prog_a.push(enc(Op::Lwu, 30, 12, 0, 0, 0)); // x30 = 0x8000_0000
        prog_a.push(enc(Op::Ecall, 0, 0, 0, 0, 0));

        let cfg = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1 << 16,
            stack_top: ram_base + (1 << 16),
            max_cycles: 512,
        };
        let rom_a = preprocess_rv64i(&ProgramImage::new(rom_base, prog_a), &cfg, 12).unwrap();
        let trace_a = execute_compact_sparse(&rom_a, &SparseInitialRam::new(), 512).unwrap();
        check_dual_r1cs(&rom_a, &trace_a).unwrap();
        assert_eq!(trace_a.final_regs[1], 100);
        assert_eq!(trace_a.final_regs[2], 0);
        assert_eq!(trace_a.final_regs[3], 1);
        assert_eq!(trace_a.final_regs[4], 200);
        assert_eq!(trace_a.final_regs[5], 1);
        assert_eq!(trace_a.final_regs[15], (-5i64) as u64);
        assert_eq!(trace_a.final_regs[6], 0);
        assert_eq!(trace_a.final_regs[7], 200);
        assert_eq!(trace_a.final_regs[8], 50);
        assert_eq!(trace_a.final_regs[9], 57);
        assert_eq!(trace_a.final_regs[16], 54);
        assert_eq!(trace_a.final_regs[17], 48);
        assert_eq!(trace_a.final_regs[18], 53);
        assert_eq!(trace_a.final_regs[19], (-10i64) as u64);
        assert_eq!(trace_a.final_regs[20], 5);
        assert_eq!(trace_a.final_regs[21], 5);
        assert_eq!(trace_a.final_regs[22], u64::MAX);
        assert_eq!(trace_a.final_regs[23], 77);
        assert_eq!(trace_a.final_regs[26], 0x7fff_ffff);
        assert_eq!(trace_a.final_regs[27], (-0x8000_0000i64) as u64);
        assert_eq!(trace_a.final_regs[28], 0x7fff_ffff);
        assert_eq!(trace_a.final_regs[29], 0x7fff_ffff);
        assert_eq!(trace_a.final_regs[30], 0x8000_0000);

        // 2. Mixed 16-bit RVC compressed + 32-bit RV64I stream (including C.JALR linking pc+2!)
        // Layout (offsets in bytes from rom_base = 0x1000):
        // +0  (2B): c.li   x8, 10        (0x4429)  -> x8 = 10
        // +2  (2B): c.li   x9, 3         (0x448d)  -> x9 = 3
        // +4  (2B): c.add  x8, x9        (0x9426)  -> x8 = 13
        // +6  (4B): auipc  x10, 0                  -> x10 = 0x1006
        // +10 (4B): addi   x10, x10, 12            -> x10 = 0x1012 (halfword-aligned target!)
        // +14 (2B): c.jalr x10           (0x9502)  -> x1 = 0x1010 (pc+2!), jump to 0x1012
        // +16 (2B): c.j    +6            (0xa019)  -> jump to 0x1016 (skip helper!)
        // +18 (2B): c.addi x8, 7         (0x041d)  -> helper at 0x1012: x8 = 20
        // +20 (2B): c.jr   x1            (0x8082)  -> return to 0x1010
        // +22 (4B): ecall                          -> halt at 0x1016
        let mut halfs: Vec<u16> = Vec::new();
        halfs.push(0x4429); // c.li x8, 10
        halfs.push(0x448d); // c.li x9, 3
        halfs.push(0x9426); // c.add x8, x9
        push32(&mut halfs, enc(Op::Auipc, 10, 0, 0, 0, 0));
        push32(&mut halfs, enc(Op::Addi, 10, 10, 0, 12, 0));
        halfs.push(0x9502); // c.jalr x10  (links x1 = 0x1000 + 16 = 0x1010!)
        halfs.push(0xa019); // c.j +6      (0x1010 + 6 = 0x1016)
        halfs.push(0x041d); // c.addi x8, 7 (at 0x1012)
        halfs.push(0x8082); // c.jr x1      (at 0x1014)
        push32(&mut halfs, enc(Op::Ecall, 0, 0, 0, 0, 0)); // at 0x1016

        let img_c = ProgramImage::from_halfwords(rom_base, halfs);
        let rom_c = preprocess_rv64i(&img_c, &cfg, 12).unwrap();
        let trace_c = execute_compact_sparse(&rom_c, &SparseInitialRam::new(), 64).unwrap();
        check_dual_r1cs(&rom_c, &trace_c).unwrap();
        assert_eq!(trace_c.final_regs[1], rom_base + 16);
        assert_eq!(trace_c.final_regs[8], 20);
        assert_eq!(trace_c.final_regs[9], 3);
    }
}
