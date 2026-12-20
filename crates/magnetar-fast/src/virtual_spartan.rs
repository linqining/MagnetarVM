//! Fast Virtual Spartan over Dual SIMD R1CS (`s1` over `F_2`, `s2` over `GF(2^128)`)
//! plus Cross-Step PC Continuity & Boundary State Binding (Paper §5.1 Remark 4, §5.3).
//!
//! Architecture & Memory Discipline:
//! - **Phase 1A (`s1` 7 row rounds, Gruen eq-factored)**: zero heap allocation;
//!   Rounds 0–1 use 16-nibble bucket accumulation (ZERO `Gf128` multiplies per cycle!),
//!   Round 2 uses precomputed 256-entry product LUT (only 2 `Gf128` muls/cycle!),
//!   Rounds 3–6 use `ByteBitLut` over `eq(r_{<k})`.
//! - **Phase 1B (`s2` 6 row rounds, Gruen eq-factored)**: zero heap allocation;
//!   exploits 1-bit `A2` sparsity (~11 active rows out of 64) and 3-`pmull` `mul_u64`
//!   arithmetic, plus pre-accumulated 6-row `C2_acc`.
//! - **Phase 2 (Combined `n`-round cycle sum-check, Gruen + Split-Eq)**: fuses Round 0
//!   on the fly, then folds into only 5 half-size (`T/2`) arrays (`a1, b1, a2, b2, c_comb`)
//!   — only 160 MiB peak at `2^22` cycles (2.5 MiB at `2^16`).
//! - **Phase 3 (Inner witness fold + 6-round bit sum-check)**: folds all 1,024 witness
//!   columns at `r_cyc` via L1/L2 nibble buckets (ZERO `Gf128` multiplies!), runs 6 tiny
//!   rounds over `r_bit[0..6]`, and emits 8 Direct + 9 Virtual segment claims.
//! - **Phase 4 (Cross-Step PC Continuity & Initial/Final State)**: enforces `next_mpc`
//!   and `jalr_target` + `is_first_uop` transitions across all `j in [0, T-2]` via one
//!   degree-3 sum-check + one degree-2 `inc(r_pc, y)` shift sum-check, converting packed
//!   16-bit claims to bit-level MLE claims for free via the rank-1 `R_PACK16` identity!

use crate::field::{
    eq_eval, eq_eval_bool, eq_table, fold_lsb_in_place, inc_eval, mle_u32_bits,
    pack32_point_and_scale, ByteBitLut, Gf128,
};
#[cfg(test)]
use crate::rv64i::build_dual_cpu_r1cs;
use crate::rv64i::{
    cached_dual_cpu_r1cs, eval_s1_cycle_bits, eval_s2_a_mask_and_c, eval_s2_cycle_u64,
    CompactTrace,
    DualCpuR1cs, PreprocessedRom, COL_CONST_ONE, F_BR_GES, F_BR_NOT_CARRY, F_CIN, F_IS_JAL,
    F_IS_JALR, ROM_PAGE_BITS, S1_LOG_ROWS, S1_NUM_ROWS, S2_C_ROWS, S2_LIVE_ROWS, S2_LOG_ROWS,
    S2_NUM_ROWS,
};
use crate::sumcheck::{gruen_deg3_round, verify_sumcheck, RoundPoly, SumcheckProof};
use crate::transcript::Transcript;
use crate::zk_sumcheck::{
    prove_product2_with_opt_masker, ZkLinear, ZkProverCtx, ZkRoundMasker, ZkVal, ZkVerifierCtx,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum VirtualSpartanError {
    #[error("Virtual Spartan verification failed: {0}")]
    Verify(&'static str),
}

/// Complete proof for Virtual Spartan (Dual SIMD R1CS) + Cross-Step PC Continuity.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VirtualSpartanProof {
    pub s1_row_proof: SumcheckProof,
    pub s2_row_proof: SumcheckProof,
    pub cyc_proof: SumcheckProof,
    /// `[va1, vb1, va2, vb2, vc_comb]` where `vc_comb = vc1 + gamma * vc2`.
    pub cyc_evals: [Gf128; 5],
    /// 6-round degree-2 inner sum-check over `r_bit[0..6]`.
    pub inner_bit_proof: SumcheckProof,
    /// Segment evaluations `Seg_0..Seg_14` at `(r_bit[0..6], r_cyc)` (`Seg_14 = bc_meta_lo`).
    pub seg_evals: [Gf128; 15],
    /// `bc_flags(r_bit[0..5], r_cyc)`.
    pub bc_flags_eval: Gf128,
    /// `ram_addr(r_bit[0..5], r_cyc)` (32-bit subcube `seg 15b`).
    pub ram_addr_eval: Gf128,
    /// Optional `bus_aux(r_bit[0..6], r_cyc)` (`seg 16`, present iff coprocessor active).
    pub bus_aux_eval: Option<Gf128>,
    /// `bc_meta_hi(r_bit[0..6], r_cyc)` (`seg 17 = branch_mpc | (arch_first_u32 << 32)`).
    pub bc_meta_hi_eval: Gf128,
    /// `n`-round degree-3 cross-step PC continuity sum-check.
    pub pc_cont_proof: SumcheckProof,
    /// `[v_is_jalr, v_next_mpc, v_jalr_tgt, v_sh_mpc, v_sh_af]` at `r_pc`.
    pub pc_cont_evals: [Gf128; 5],
    /// `n`-round degree-2 `inc(r_pc, y)` shift-binding sum-check.
    pub pc_shift_proof: SumcheckProof,
    /// `[v_micro_pc_sh, v_arch_first_sh]` at `r_sh`.
    pub pc_shift_evals: [Gf128; 2],
}

/// All evaluation claims emitted by Virtual Spartan + PC Continuity for downstream
/// stages (MosaicPCS, Reg BinaryTwist, RAM BinaryTwist, Shift BinaryRouter, Bytecode Shout).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VirtualSpartanClaims {
    pub r_bit: Vec<Gf128>,
    pub r_cyc: Vec<Gf128>,
    /// 8 Direct segment evaluations at `(r_bit[0..6], r_cyc)` -> MosaicPCS.
    pub direct_seg_evals: [Gf128; 8],
    /// Virtual segment evaluations at `(r_bit[0..6], r_cyc)`.
    pub reg_rs1: Gf128,
    pub reg_rs2: Gf128,
    pub reg_rd: Gf128,
    pub ram_old: Gf128,
    pub shift_out: Gf128,
    pub bc_imm: Gf128,
    pub bc_meta_lo: Gf128,
    pub bc_meta_hi: Gf128,
    /// `bc_flags` at `(r_bit[0..5], r_cyc)` -> Bytecode Shout.
    pub bc_flags: Gf128,
    /// `ram_addr` at `(r_bit[0..5], r_cyc)` -> RAM Twist addr-bit check (up to 28-bit active).
    pub ram_addr: Gf128,
    /// Optional `bus_aux` (`seg 16`) at `(r_bit[0..6], r_cyc)` -> MosaicPCS (`comp_bus_aux`).
    pub bus_aux: Option<Gf128>,
    /// Cross-step PC claims on `seg 7` (`ctrl_pc`) and `bc_flags` at `r_pc`.
    pub r_pc: Vec<Gf128>,
    /// Claim on `Seg_7([R_PACK32, 0], r_pc)` -> MosaicPCS.
    pub ctrl_next_mpc_claim: Gf128,
    /// Claim on `Seg_7([R_PACK32, 1], r_pc)` -> MosaicPCS.
    pub ctrl_jalr_tgt_claim: Gf128,
    /// Claim on `bc_flags(bits5(F_IS_JALR), r_pc)` -> Bytecode Shout.
    pub pc_is_jalr_claim: Gf128,
    /// Shifted PC claims on `bc_meta_lo` and `bc_meta_hi` at `r_sh`.
    pub r_sh: Vec<Gf128>,
    /// Claim on `bc_meta_lo([R_PACK32, 0], r_sh)` -> Bytecode Shout.
    pub sh_micro_pc_claim: Gf128,
    /// Claim on `bc_meta_hi([R_PACK32, 1], r_sh)` -> Bytecode Shout.
    pub sh_arch_first_claim: Gf128,
    /// Boundary PC claims on `bc_meta_lo[0..32]` at `j = 0`, `j = final_mpc_cycle`,
    /// and optional `j = active_cycles` (`halt_mpc` tail padding) -> Bytecode Shout.
    pub r_boundary_bit: Vec<Gf128>,
    pub init_mpc_claim: Gf128,
    pub final_mpc_cycle: usize,
    pub final_mpc_claim: Gf128,
    pub pad_mpc_claim: Option<(usize, Gf128)>,
}

/// Symbolic ZK-mode evaluation claims emitted by Virtual Spartan + PC Continuity.
#[derive(Clone, Debug)]
pub struct VirtualSpartanZkClaims {
    pub r_bit: Vec<Gf128>,
    pub r_cyc: Vec<Gf128>,
    pub direct_seg_evals: [ZkLinear; 8],
    pub reg_rs1: ZkLinear,
    pub reg_rs2: ZkLinear,
    pub reg_rd: ZkLinear,
    pub ram_old: ZkLinear,
    pub shift_out: ZkLinear,
    pub bc_imm: ZkLinear,
    pub bc_meta_lo: ZkLinear,
    pub bc_meta_hi: ZkLinear,
    pub bc_flags: ZkLinear,
    pub ram_addr: ZkLinear,
    pub bus_aux: Option<ZkLinear>,
    pub r_pc: Vec<Gf128>,
    pub ctrl_next_mpc_claim: ZkLinear,
    pub ctrl_jalr_tgt_claim: ZkLinear,
    pub pc_is_jalr_claim: ZkLinear,
    pub r_sh: Vec<Gf128>,
    pub sh_micro_pc_claim: ZkLinear,
    pub sh_arch_first_claim: ZkLinear,
    pub r_boundary_bit: Vec<Gf128>,
    pub init_mpc_claim: ZkLinear,
    pub final_mpc_cycle: usize,
    pub final_mpc_claim: ZkLinear,
    pub pad_mpc_claim: Option<(usize, ZkLinear)>,
}

/// Reconstruct the 18 64-bit witness words for cycle `cyc` directly from the
/// already-committed 8 direct segments + compact trace + ROM (ZERO adder recomputation!).
/// Note: `w[16]` (`bus_aux`) is populated separately by callers when active.
#[inline(always)]
fn load_cycle_words(
    rom: &PreprocessedRom,
    trace: &CompactTrace,
    direct_segs: &[&[u64]; 8],
    cyc: usize,
) -> [u64; 18] {
    let e = &rom.entries[trace.mpc[cyc] as usize];
    let alu_a = direct_segs[0][cyc];
    [
        alu_a,
        direct_segs[1][cyc],
        direct_segs[2][cyc],
        direct_segs[3][cyc],
        direct_segs[4][cyc],
        direct_segs[5][cyc],
        direct_segs[6][cyc],
        direct_segs[7][cyc],
        trace.rs1_val[cyc],
        trace.rs2_val[cyc],
        trace.rd_val[cyc],
        trace.ram_old[cyc],
        e.shift_op.apply(alu_a, e.shift_amt),
        e.imm,
        e.meta_lo_word(),
        (e.flags as u64) | ((trace.ram_addr[cyc] as u64) << 32),
        0,
        e.meta_hi_word(),
    ]
}

/// Fast `s1` bitmasks `(a1, b1, c1)` directly from `direct_segs[0..4]` and `rom`.
#[inline(always)]
fn load_s1_bits(
    rom: &PreprocessedRom,
    trace: &CompactTrace,
    direct_segs: &[&[u64]; 8],
    cyc: usize,
) -> (u128, u128, u128) {
    let alu_a = direct_segs[0][cyc];
    let alu_b = direct_segs[1][cyc];
    let carries = direct_segs[2][cyc];
    let and_out = direct_segs[3][cyc];
    let cin = ((rom.entries[trace.mpc[cyc] as usize].flags >> F_CIN) & 1) as u64;
    let c_in_word = (carries << 1) | cin;
    let a1 = ((alu_a ^ c_in_word) as u128) | ((alu_a as u128) << 64);
    let b1 = ((alu_b ^ c_in_word) as u128) | ((alu_b as u128) << 64);
    let c1 = ((carries ^ c_in_word) as u128) | ((and_out as u128) << 64);
    (a1, b1, c1)
}

/// Compact the 32 even-indexed bits (`0, 2, 4, ..., 62`) of `x` into bits `0..32`.
#[inline(always)]
fn compact_even_bits_u64(mut x: u64) -> u32 {
    x &= 0x5555_5555_5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0f0f_0f0f_0f0f_0f0f;
    x = (x | (x >> 4)) & 0x00ff_00ff_00ff_00ff;
    x = (x | (x >> 8)) & 0x0000_ffff_0000_ffff;
    x = (x | (x >> 16)) & 0x0000_0000_ffff_ffff;
    x as u32
}

/// Compact the 64 even-indexed bits of a `u128` into a `u64`.
#[inline(always)]
fn compact_even_bits_u128(x: u128) -> u64 {
    let lo = compact_even_bits_u64(x as u64) as u64;
    let hi = compact_even_bits_u64((x >> 64) as u64) as u64;
    lo | (hi << 32)
}

/// Compact every 4th bit (`0, 4, 8, ..., 60`) of `x` into bits `0..16`.
#[inline(always)]
fn compact_quad_bits_u64(mut x: u64) -> u16 {
    x &= 0x1111_1111_1111_1111;
    x = (x | (x >> 3)) & 0x0303_0303_0303_0303;
    x = (x | (x >> 6)) & 0x000f_000f_000f_000f;
    x = (x | (x >> 12)) & 0x0000_00ff_0000_00ff;
    x = (x | (x >> 24)) & 0x0000_0000_0000_ffff;
    x as u16
}

#[inline(always)]
fn compact_quad_bits_u128(x: u128) -> u32 {
    let lo = compact_quad_bits_u64(x as u64) as u32;
    let hi = compact_quad_bits_u64((x >> 64) as u64) as u32;
    lo | (hi << 16)
}

/// Fold a 16-nibble bucket table `buckets[n][nib]` (64 bits total) against `weights[0..64]`.
fn fold_nibble_buckets_64(buckets: &[[Gf128; 16]; 16], weights: &[Gf128]) -> Gf128 {
    debug_assert_eq!(weights.len(), 64);
    let mut total = Gf128::ZERO;
    for n in 0..16 {
        let w = &weights[n * 4..n * 4 + 4];
        let mut w_nib = [Gf128::ZERO; 16];
        for b in 0..4 {
            let bit = 1usize << b;
            for prev in 0..bit {
                w_nib[prev | bit] = w_nib[prev] + w[b];
            }
        }
        for nib in 1..16 {
            total += buckets[n][nib] * w_nib[nib];
        }
    }
    total
}

/// Fold an 8-nibble bucket table `buckets[n][nib]` (32 bits total) against `weights[0..32]`.
fn fold_nibble_buckets_32(buckets: &[[Gf128; 16]; 8], weights: &[Gf128]) -> Gf128 {
    debug_assert_eq!(weights.len(), 32);
    let mut total = Gf128::ZERO;
    for n in 0..8 {
        let w = &weights[n * 4..n * 4 + 4];
        let mut w_nib = [Gf128::ZERO; 16];
        for b in 0..4 {
            let bit = 1usize << b;
            for prev in 0..bit {
                w_nib[prev | bit] = w_nib[prev] + w[b];
            }
        }
        for nib in 1..16 {
            total += buckets[n][nib] * w_nib[nib];
        }
    }
    total
}

/// Fold a 16-nibble bucket table into the 64 individual bit sums `out[0..64]`.
fn unpack_nibble_buckets_64(buckets: &[[Gf128; 16]; 16], out: &mut [Gf128]) {
    debug_assert_eq!(out.len(), 64);
    for n in 0..16 {
        let b = &buckets[n];
        for bit in 0..4 {
            let mask = 1usize << bit;
            let mut acc = Gf128::ZERO;
            for nib in 1..16 {
                if (nib & mask) != 0 {
                    acc += b[nib];
                }
            }
            out[n * 4 + bit] = acc;
        }
    }
}

/// Pre-combined word-level linear evaluator for `sum_{r in base..end} w[r] * B2[r](cycle)`.
/// Collapses all 52 packed rows of `B2` into ~14 `mul_u64`s + conditional 1-bit XORs (~3x faster!).
#[derive(Clone)]
struct S2B2Combiner {
    c_const: Gf128,
    w_alu_a: Gf128,
    w_alu_b: Gf128,
    w_rs1: Gf128,
    w_rs2: Gf128,
    w_imm: Gf128,
    w_mem_old: Gf128,
    w_ram_old: Gf128,
    w_rs2_copy: Gf128,
    w_rd: Gf128,
    w_and: Gf128,
    w_shift: Gf128,
    w_sign: Gf128,
    w_bt: Gf128,
    w_cout: Gf128,
    w_lts: Gf128,
    w_csb: Gf128,
    w_csm: Gf128,
    w_ram_addr: Gf128,
    // Remaining individual row weights
    w10: Gf128,
    w11: Gf128,
    w13: Gf128,
    w14: Gf128,
    w15: Gf128,
    w16: Gf128,
    w17: Gf128,
    w18: Gf128,
    w19: Gf128,
    w21: Gf128,
    w22: Gf128,
    w23: Gf128,
    w24: Gf128,
    w25: Gf128,
    w26: Gf128,
    w27: Gf128,
    w28: Gf128,
    w40: Gf128,
    w41: Gf128,
    w42: Gf128,
    w44: Gf128,
    w46_51: [Gf128; 6],
    has_46_51: bool,
    w_align_mask: Gf128,
    w52: Gf128,
    w54_56: [Gf128; 3],
    has_54_56: bool,
    w_bus_aux: Gf128,
}

impl S2B2Combiner {
    fn from_slice(weights: &[Gf128], base: usize, rom_base: u64, ram_base: u64) -> Self {
        let mut w = [Gf128::ZERO; S2_LIVE_ROWS];
        let end = (base + weights.len()).min(S2_LIVE_ROWS);
        for r in base..end {
            w[r] = weights[r - base];
        }
        let c_const = (w[1] + w[4] + w[6]).mul_u64(u64::MAX)
            + w[11].mul_u64(ram_base >> 3)
            + w[21]
            + w[32]
            + w[26].mul_u64((rom_base >> ROM_PAGE_BITS) << 23);
        let mut w_rd = w[57];
        for r in 27..44 {
            if r != 35 {
                w_rd += w[r];
            }
        }
        let w_sign = (w[28] + w[40]).mul_u64(0xffff_ffff_0000_0000)
            + w[41].mul_u64(0xffff_ffff_ffff_0000)
            + w[42].mul_u64(0xffff_ffff_ffff_ff00)
            + w[16]
            + w[17]
            + w[18]
            + w[19]
            + w[20];
        let mut w_csb = w[35];
        let mut w46_51 = [Gf128::ZERO; 6];
        let mut has_46_51 = false;
        for s in 0..6 {
            w46_51[s] = w[46 + s];
            w_csb += w[46 + s];
            if !w[46 + s].is_zero() {
                has_46_51 = true;
            }
        }
        Self {
            c_const,
            w_alu_a: w[0] + w[1] + w[2] + w[30] + w[31],
            w_alu_b: w[3] + w[4] + w[5] + w[6] + w[7] + w[30] + w[31],
            w_rs1: w[0] + w[1] + w[37],
            w_rs2: w[1] + w[3] + w[4] + w[9],
            w_imm: w[5] + w[6] + w[38],
            w_mem_old: w[8] + w[39],
            w_ram_old: w[8],
            w_rs2_copy: w[9],
            w_rd,
            w_and: w[29] + w[31],
            w_shift: w[34] + w[36],
            w_sign,
            w_bt: w[22] + w[23] + w[24],
            w_cout: w[21] + w[22] + w[32],
            w_lts: w[23] + w[33],
            w_csb,
            w_csm: w[44] + w[45],
            w_ram_addr: w[11] + w[12],
            w10: w[10],
            w11: w[11],
            w13: w[13],
            w14: w[14],
            w15: w[15],
            w16: w[16],
            w17: w[17],
            w18: w[18],
            w19: w[19],
            w21: w[21],
            w22: w[22],
            w23: w[23],
            w24: w[24],
            w25: w[25],
            w26: w[26],
            w27: w[27],
            w28: w[28],
            w40: w[40],
            w41: w[41],
            w42: w[42],
            w44: w[44],
            w46_51,
            has_46_51,
            w_align_mask: w[52] + w[53],
            w52: w[52],
            w54_56: [w[54], w[55], w[56]],
            has_54_56: !w[54].is_zero() || !w[55].is_zero() || !w[56].is_zero(),
            w_bus_aux: w[57],
        }
    }

    #[inline]
    fn eval(&self, w: &[u64; 18], bus_aux: u64) -> Gf128 {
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
        let cin = ((f >> F_CIN) & 1) as u64;
        let adder_sum = alu_a ^ alu_b ^ ((carries << 1) | cin);

        let mut acc = self.c_const;
        if !self.w_alu_a.is_zero() && alu_a != 0 {
            acc += self.w_alu_a.mul_u64(alu_a);
        }
        if !self.w_alu_b.is_zero() && alu_b != 0 {
            acc += self.w_alu_b.mul_u64(alu_b);
        }
        if !self.w_rs1.is_zero() && rs1 != 0 {
            acc += self.w_rs1.mul_u64(rs1);
        }
        if !self.w_rs2.is_zero() && rs2 != 0 {
            acc += self.w_rs2.mul_u64(rs2);
        }
        if !self.w_imm.is_zero() && imm != 0 {
            acc += self.w_imm.mul_u64(imm);
        }
        if !self.w_mem_old.is_zero() && mem_old_copy != 0 {
            acc += self.w_mem_old.mul_u64(mem_old_copy);
        }
        if !self.w_ram_old.is_zero() && ram_old != 0 {
            acc += self.w_ram_old.mul_u64(ram_old);
        }
        if !self.w_rs2_copy.is_zero() && rs2_copy != 0 {
            acc += self.w_rs2_copy.mul_u64(rs2_copy);
        }
        if !self.w_rd.is_zero() && rd != 0 {
            acc += self.w_rd.mul_u64(rd);
        }
        if !self.w_and.is_zero() && and_out != 0 {
            acc += self.w_and.mul_u64(and_out);
        }
        if !self.w_shift.is_zero() && shift_out != 0 {
            acc += self.w_shift.mul_u64(shift_out);
        }

        // 1-bit & small packed fields
        let w32 = llf & 0xffff_ffff;
        let w16 = (llf >> 32) & 0xffff;
        let w8 = (llf >> 48) & 0xff;
        let low_addr = (llf >> 56) & 7;
        if ((llf >> 62) & 1) != 0 {
            acc += self.w_sign;
        }
        if ((llf >> 60) & 1) != 0 {
            acc += self.w_bt;
        }
        if ((carries >> 63) & 1) != 0 {
            acc += self.w_cout;
        }
        if ((llf >> 59) & 1) != 0 {
            acc += self.w_lts;
        }
        if ((llf >> 61) & 1) != 0 {
            acc += self.w_csb;
        }
        if !self.w_csm.is_zero() {
            let csm = (ctrl_pc >> 55) & 0x3f;
            if csm != 0 {
                acc += self.w_csm.mul_u64(csm);
            }
        }
        if !self.w_ram_addr.is_zero() {
            let ra = bc_fl_ram >> 32;
            if ra != 0 {
                acc += self.w_ram_addr.mul_u64(ra);
            }
        }
        if !self.w10.is_zero() {
            let v = low_addr ^ (adder_sum & 7);
            if v != 0 {
                acc += self.w10.mul_u64(v);
            }
        }
        if !self.w11.is_zero() {
            let v = adder_sum >> 3;
            if v != 0 {
                acc += self.w11.mul_u64(v);
            }
        }
        if !self.w13.is_zero() {
            let v = (mem_old_copy & 0xffff_ffff) ^ (mem_old_copy >> 32);
            if v != 0 {
                acc += self.w13.mul_u64(v);
            }
        }
        if !self.w14.is_zero() {
            let v = (w32 & 0xffff) ^ (w32 >> 16);
            if v != 0 {
                acc += self.w14.mul_u64(v);
            }
        }
        if !self.w15.is_zero() {
            let v = (w16 & 0xff) ^ (w16 >> 8);
            if v != 0 {
                acc += self.w15.mul_u64(v);
            }
        }
        if ((adder_sum >> 31) & 1) != 0 {
            acc += self.w16;
        }
        if ((w32 >> 31) & 1) != 0 {
            acc += self.w17;
        }
        if ((w16 >> 15) & 1) != 0 {
            acc += self.w18;
        }
        if ((w8 >> 7) & 1) != 0 {
            acc += self.w19;
        }
        if ((alu_a >> 63) & 1) != 0 {
            acc += self.w21;
        }
        if ((f >> F_BR_NOT_CARRY) & 1) != 0 {
            acc += self.w22;
        }
        if ((f >> F_BR_GES) & 1) != 0 {
            acc += self.w23;
        }
        if ((f >> F_IS_JAL) & 1) != 0 {
            acc += self.w24;
        }
        if !self.w25.is_zero() {
            let v = (bc_meta_lo >> 32) ^ (bc_meta_hi & 0xffff_ffff);
            if v != 0 {
                acc += self.w25.mul_u64(v);
            }
        }
        if !self.w26.is_zero() {
            let v = (adder_sum >> 1) ^ ((ctrl_pc >> 32) & 0x7f_ffff);
            if v != 0 {
                acc += self.w26.mul_u64(v);
            }
        }
        if !self.w27.is_zero() && adder_sum != 0 {
            acc += self.w27.mul_u64(adder_sum);
        }
        if !self.w28.is_zero() {
            let v = adder_sum & 0xffff_ffff;
            if v != 0 {
                acc += self.w28.mul_u64(v);
            }
        }
        if !self.w40.is_zero() && w32 != 0 {
            acc += self.w40.mul_u64(w32);
        }
        if !self.w41.is_zero() && w16 != 0 {
            acc += self.w41.mul_u64(w16);
        }
        if !self.w42.is_zero() && w8 != 0 {
            acc += self.w42.mul_u64(w8);
        }
        if !self.w44.is_zero() {
            let v = bc_meta_hi & 0x3f;
            if v != 0 {
                acc += self.w44.mul_u64(v);
            }
        }
        if self.has_46_51 {
            for s in 0..6 {
                if ((rs2 >> s) & 1) != 0 {
                    acc += self.w46_51[s];
                }
            }
        }
        if !self.w_align_mask.is_zero() {
            let am = (ctrl_pc >> 61) & 0x7;
            if am != 0 {
                acc += self.w_align_mask.mul_u64(am);
            }
        }
        if !self.w52.is_zero() {
            let bm = bc_meta_hi & 0x7;
            if bm != 0 {
                acc += self.w52.mul_u64(bm);
            }
        }
        if self.has_54_56 {
            for s in 0..3 {
                if ((low_addr >> s) & 1) != 0 {
                    acc += self.w54_56[s];
                }
            }
        }
        if !self.w_bus_aux.is_zero() && bus_aux != 0 {
            acc += self.w_bus_aux.mul_u64(bus_aux);
        }
        acc
    }
}

/// Phase 1A: 7 Gruen eq-factored row rounds on `s1` (128 bit rows), ZERO large allocations!
fn prove_s1_row_rounds(
    rom: &PreprocessedRom,
    trace: &CompactTrace,
    direct_segs: &[&[u64]; 8],
    eq_cyc: &[Gf128],
    tau_row_1: &[Gf128],
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (SumcheckProof, Vec<Gf128>, Gf128, Option<ZkVal>) {
    let t = trace.num_cycles;

    let mut masker = zk
        .as_deref_mut()
        .map(|z| z.begin_sumcheck(S1_LOG_ROWS, 3, Gf128::ZERO, &ZkLinear::zero(), transcript));

    let mut c1_folded = vec![Gf128::ZERO; S1_NUM_ROWS];
    let mut rounds = Vec::with_capacity(S1_LOG_ROWS);
    let mut r_row: Vec<Gf128> = Vec::with_capacity(S1_LOG_ROWS);
    let mut claim = Gf128::ZERO;
    let mut eq_prefix = Gf128::ONE;

    for round in 0..S1_LOG_ROWS {
        let tau_i = tau_row_1[round];
        let need_q1 = tau_i.is_zero();
        let eq_hi = eq_table(&tau_row_1[round + 1..]);
        let num_pairs = eq_hi.len();

        let (ab_q0, ab_q1, ab_q2) = match round {
            0 => {
                // Fused Round 0 + `c1_acc` in ONE single pass over `T` (ZERO `Gf128` multiplies per cycle!)
                let chunk_sz = 2048usize.min(t);
                let num_chunks = t / chunk_sz;
                let (c1_buckets, b0, b1, b2) = (0..num_chunks)
                    .into_par_iter()
                    .map(|cid| {
                        let start = cid * chunk_sz;
                        let mut c_acc = vec![[Gf128::ZERO; 16]; 32];
                        let mut acc0 = vec![[Gf128::ZERO; 16]; 16];
                        let mut acc1 = if need_q1 {
                            vec![[Gf128::ZERO; 16]; 16]
                        } else {
                            Vec::new()
                        };
                        let mut acc2 = vec![[Gf128::ZERO; 16]; 16];
                        for cyc in start..start + chunk_sz {
                            let (a1, b1, c1) = load_s1_bits(rom, trace, direct_segs, cyc);
                            let w = eq_cyc[cyc];
                            let c_lo = c1 as u64;
                            let c_hi = (c1 >> 64) as u64;
                            for n in 0..16 {
                                c_acc[n][((c_lo >> (n * 4)) & 0xf) as usize] += w;
                                c_acc[16 + n][((c_hi >> (n * 4)) & 0xf) as usize] += w;
                            }
                            let m0 = compact_even_bits_u128(a1 & b1);
                            let da = a1 ^ (a1 >> 1);
                            let db = b1 ^ (b1 >> 1);
                            let m2 = compact_even_bits_u128(da & db);
                            for n in 0..16 {
                                acc0[n][((m0 >> (n * 4)) & 0xf) as usize] += w;
                                acc2[n][((m2 >> (n * 4)) & 0xf) as usize] += w;
                            }
                            if need_q1 {
                                let m1 = compact_even_bits_u128((a1 & db) ^ (da & b1));
                                for n in 0..16 {
                                    acc1[n][((m1 >> (n * 4)) & 0xf) as usize] += w;
                                }
                            }
                        }
                        (c_acc, acc0, acc1, acc2)
                    })
                    .reduce(
                        || {
                            (
                                vec![[Gf128::ZERO; 16]; 32],
                                vec![[Gf128::ZERO; 16]; 16],
                                if need_q1 {
                                    vec![[Gf128::ZERO; 16]; 16]
                                } else {
                                    Vec::new()
                                },
                                vec![[Gf128::ZERO; 16]; 16],
                            )
                        },
                        |(mut ca, mut a0, mut a1, mut a2), (cb, b0, b1, b2)| {
                            for n in 0..32 {
                                for nib in 0..16 {
                                    ca[n][nib] += cb[n][nib];
                                }
                            }
                            for n in 0..16 {
                                for nib in 0..16 {
                                    a0[n][nib] += b0[n][nib];
                                    a2[n][nib] += b2[n][nib];
                                    if need_q1 {
                                        a1[n][nib] += b1[n][nib];
                                    }
                                }
                            }
                            (ca, a0, a1, a2)
                        },
                    );
                let c_lo: &[[Gf128; 16]; 16] = c1_buckets[0..16].try_into().unwrap();
                let c_hi: &[[Gf128; 16]; 16] = c1_buckets[16..32].try_into().unwrap();
                unpack_nibble_buckets_64(c_lo, &mut c1_folded[0..64]);
                unpack_nibble_buckets_64(c_hi, &mut c1_folded[64..128]);
                let arr0: &[[Gf128; 16]; 16] = b0.as_slice().try_into().unwrap();
                let arr2: &[[Gf128; 16]; 16] = b2.as_slice().try_into().unwrap();
                let q0 = fold_nibble_buckets_64(arr0, &eq_hi);
                let q2 = fold_nibble_buckets_64(arr2, &eq_hi);
                let q1 = if need_q1 {
                    let arr1: &[[Gf128; 16]; 16] = b1.as_slice().try_into().unwrap();
                    fold_nibble_buckets_64(arr1, &eq_hi)
                } else {
                    Gf128::ZERO
                };
                (q0, q1, q2)
            }
            1 => {
                // Round 1 (32 pairs, ZERO `Gf128` multiplies per cycle via 3 degree-2 bit-masks in r0!)
                let r0 = r_row[0];
                let r0_sq = r0.square();
                let chunk_sz = 2048usize.min(t);
                let num_chunks = t / chunk_sz;
                let sums = (0..num_chunks)
                    .into_par_iter()
                    .map(|cid| {
                        let start = cid * chunk_sz;
                        let mut acc = vec![[Gf128::ZERO; 16]; if need_q1 { 9 * 8 } else { 6 * 8 }];
                        for cyc in start..start + chunk_sz {
                            let (a1, b1, _) = load_s1_bits(rom, trace, direct_segs, cyc);
                            let w = eq_cyc[cyc];
                            let a00 = compact_quad_bits_u128(a1);
                            let a01 = compact_quad_bits_u128(a1 >> 1);
                            let a10 = compact_quad_bits_u128(a1 >> 2);
                            let a11 = compact_quad_bits_u128(a1 >> 3);
                            let b00 = compact_quad_bits_u128(b1);
                            let b01 = compact_quad_bits_u128(b1 >> 1);
                            let b10 = compact_quad_bits_u128(b1 >> 2);
                            let b11 = compact_quad_bits_u128(b1 >> 3);

                            let da0 = a00 ^ a01;
                            let db0 = b00 ^ b01;
                            let d0 = a00 ^ a10;
                            let d1 = da0 ^ a10 ^ a11;
                            let e0 = b00 ^ b10;
                            let e1 = db0 ^ b10 ^ b11;

                            let masks = [
                                a00 & b00,
                                (a00 & db0) ^ (da0 & b00),
                                da0 & db0,
                                d0 & e0,
                                (d0 & e1) ^ (d1 & e0),
                                d1 & e1,
                            ];
                            for (mi, &m) in masks.iter().enumerate() {
                                let base = mi * 8;
                                for n in 0..8 {
                                    acc[base + n][((m >> (n * 4)) & 0xf) as usize] += w;
                                }
                            }
                            if need_q1 {
                                let q1_masks = [
                                    (a00 & e0) ^ (d0 & b00),
                                    (a00 & e1) ^ (da0 & e0) ^ (d0 & db0) ^ (d1 & b00),
                                    (da0 & e1) ^ (d1 & db0),
                                ];
                                for (mi, &m) in q1_masks.iter().enumerate() {
                                    let base = (6 + mi) * 8;
                                    for n in 0..8 {
                                        acc[base + n][((m >> (n * 4)) & 0xf) as usize] += w;
                                    }
                                }
                            }
                        }
                        acc
                    })
                    .reduce(
                        || vec![[Gf128::ZERO; 16]; if need_q1 { 9 * 8 } else { 6 * 8 }],
                        |mut a, b| {
                            for i in 0..a.len() {
                                for nib in 0..16 {
                                    a[i][nib] += b[i][nib];
                                }
                            }
                            a
                        },
                    );
                let eval_3 = |base_idx: usize| {
                    let s0 = fold_nibble_buckets_32(
                        sums[base_idx * 8..(base_idx + 1) * 8].try_into().unwrap(),
                        &eq_hi,
                    );
                    let s1 = fold_nibble_buckets_32(
                        sums[(base_idx + 1) * 8..(base_idx + 2) * 8]
                            .try_into()
                            .unwrap(),
                        &eq_hi,
                    );
                    let s2 = fold_nibble_buckets_32(
                        sums[(base_idx + 2) * 8..(base_idx + 3) * 8]
                            .try_into()
                            .unwrap(),
                        &eq_hi,
                    );
                    s0 + r0 * s1 + r0_sq * s2
                };
                let q0 = eval_3(0);
                let q2 = eval_3(3);
                let q1 = if need_q1 { eval_3(6) } else { Gf128::ZERO };
                (q0, q1, q2)
            }
            2 => {
                // Round 2 (16 pairs of 4-bit nibbles): 256-entry weighted product LUT -> ONLY 2 muls/cycle!
                let eq_r = eq_table(&r_row);
                let mut nib_lut = [Gf128::ZERO; 16];
                for b in 0..4 {
                    let bit = 1usize << b;
                    for prev in 0..bit {
                        nib_lut[prev | bit] = nib_lut[prev] + eq_r[b];
                    }
                }
                let mut w_prod_lut = vec![[Gf128::ZERO; 256]; 16];
                for p in 0..16 {
                    let wp = eq_hi[p];
                    for a in 0..16 {
                        let wa = wp * nib_lut[a];
                        for b in 0..16 {
                            w_prod_lut[p][(a << 4) | b] = wa * nib_lut[b];
                        }
                    }
                }
                let nc_t = t.div_ceil(1024);
                (0..nc_t)
                    .into_par_iter()
                    .map(|ci| {
                        let start = ci * 1024;
                        let end = (start + 1024).min(t);
                        let mut s0 = Gf128::ZERO;
                        let mut s1 = Gf128::ZERO;
                        let mut s2 = Gf128::ZERO;
                        for cyc in start..end {
                            let (a1, b1, _) = load_s1_bits(rom, trace, direct_segs, cyc);
                            let w = eq_cyc[cyc];
                            let a_bytes = a1.to_le_bytes();
                            let b_bytes = b1.to_le_bytes();
                            let mut t0 = Gf128::ZERO;
                            let mut t1 = Gf128::ZERO;
                            let mut t2 = Gf128::ZERO;
                            for p in 0..16 {
                                let ab = a_bytes[p] as usize;
                                let bb = b_bytes[p] as usize;
                                let a0 = ab & 0xf;
                                let a1_n = ab >> 4;
                                let b0 = bb & 0xf;
                                let b1_n = bb >> 4;
                                let lut = &w_prod_lut[p];
                                t0 += lut[(a0 << 4) | b0];
                                t2 += lut[((a0 ^ a1_n) << 4) | (b0 ^ b1_n)];
                                if need_q1 {
                                    t1 += lut[(a0 << 4) | (b0 ^ b1_n)]
                                        + lut[((a0 ^ a1_n) << 4) | b0];
                                }
                            }
                            s0 += w * t0;
                            s2 += w * t2;
                            if need_q1 {
                                s1 += w * t1;
                            }
                        }
                        (s0, s1, s2)
                    })
                    .reduce(
                        || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                        |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                    )
            }
            _ => {
                // Rounds 3..6 (`num_pairs` = 8, 4, 2, 1; group size = 1, 2, 4, 8 bytes)
                // Bake `eq_hi[p]` into per-pair `a_luts_w` (`<= 32 KiB` total!) -> ONLY 2 muls/pair!
                let eq_r = eq_table(&r_row);
                let b_lut = ByteBitLut::from_weights(&eq_r);
                let bytes_per_grp = 1usize << (round - 3);
                let a_luts_w: Vec<ByteBitLut> = (0..num_pairs)
                    .map(|p| {
                        let wp = eq_hi[p];
                        let scaled: Vec<Gf128> = eq_r.iter().map(|&v| v * wp).collect();
                        ByteBitLut::from_weights(&scaled)
                    })
                    .collect();
                let nc_t = t.div_ceil(1024);
                (0..nc_t)
                    .into_par_iter()
                    .map(|ci| {
                        let start = ci * 1024;
                        let end = (start + 1024).min(t);
                        let mut s0 = Gf128::ZERO;
                        let mut s1 = Gf128::ZERO;
                        let mut s2 = Gf128::ZERO;
                        for cyc in start..end {
                            let (a1, b1, _) = load_s1_bits(rom, trace, direct_segs, cyc);
                            let w = eq_cyc[cyc];
                            let a_bytes = a1.to_le_bytes();
                            let b_bytes = b1.to_le_bytes();
                            let mut t0 = Gf128::ZERO;
                            let mut t1 = Gf128::ZERO;
                            let mut t2 = Gf128::ZERO;
                            for p in 0..num_pairs {
                                let base0 = (2 * p) * bytes_per_grp;
                                let base1 = base0 + bytes_per_grp;
                                let alut = &a_luts_w[p];
                                let mut a0 = Gf128::ZERO;
                                let mut a1_v = Gf128::ZERO;
                                let mut b0 = Gf128::ZERO;
                                let mut b1_v = Gf128::ZERO;
                                for bi in 0..bytes_per_grp {
                                    let at = &alut.tables[bi];
                                    let bt = &b_lut.tables[bi];
                                    a0 += at[a_bytes[base0 + bi] as usize];
                                    a1_v += at[a_bytes[base1 + bi] as usize];
                                    b0 += bt[b_bytes[base0 + bi] as usize];
                                    b1_v += bt[b_bytes[base1 + bi] as usize];
                                }
                                let da = a0 + a1_v;
                                let db = b0 + b1_v;
                                t0 += a0 * b0;
                                t2 += da * db;
                                if need_q1 {
                                    t1 += a0 * db + da * b0;
                                }
                            }
                            s0 += w * t0;
                            s2 += w * t2;
                            if need_q1 {
                                s1 += w * t1;
                            }
                        }
                        (s0, s1, s2)
                    })
                    .reduce(
                        || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                        |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                    )
            }
        };

        // Linear `c1` contribution to `q0_raw` (and `q1_raw` if `tau_i == 0`).
        let mut c_q0 = Gf128::ZERO;
        let mut c_q1 = Gf128::ZERO;
        for p in 0..num_pairs {
            c_q0 += eq_hi[p] * c1_folded[2 * p];
            if need_q1 {
                c_q1 += eq_hi[p] * (c1_folded[2 * p] + c1_folded[2 * p + 1]);
            }
        }

        let rp = gruen_deg3_round(
            tau_i,
            claim,
            eq_prefix,
            ab_q0 + c_q0,
            ab_q2,
            ab_q1 + c_q1,
        );
        let (sent_rp, r) =
            ZkRoundMasker::opt_mask_round(masker.as_mut(), round, rp.clone(), transcript);
        claim = rp.eval_at(claim, r);
        eq_prefix *= Gf128::ONE + tau_i + r;
        rounds.push(sent_rp);
        r_row.push(r);
        fold_lsb_in_place(&mut c1_folded, r);
    }

    let eq_inv = eq_prefix.inv().unwrap();
    let final_s1_claim = claim * eq_inv;
    let claim_zv = masker.map(|m| {
        zk.unwrap()
            .finish_sumcheck(m, &r_row, claim)
            .scale(eq_inv)
    });
    (SumcheckProof { rounds }, r_row, final_s1_claim, claim_zv)
}

/// Phase 1B: 6 Gruen eq-factored row rounds on `s2` (64 packed rows), ZERO large allocations!
fn prove_s2_row_rounds(
    rom: &PreprocessedRom,
    trace: &CompactTrace,
    direct_segs: &[&[u64]; 8],
    bus_aux: Option<&[u64]>,
    eq_cyc: &[Gf128],
    tau_row_2: &[Gf128],
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (SumcheckProof, Vec<Gf128>, Gf128, Option<ZkVal>) {
    let t = trace.num_cycles;
    let rom_base = rom.rom_base;
    let ram_base = rom.ram_base;

    let mut masker = zk
        .as_deref_mut()
        .map(|z| z.begin_sumcheck(S2_LOG_ROWS, 3, Gf128::ZERO, &ZkLinear::zero(), transcript));

    let mut c2_folded = vec![Gf128::ZERO; S2_NUM_ROWS];
    let mut rounds = Vec::with_capacity(S2_LOG_ROWS);
    let mut r_row = Vec::with_capacity(S2_LOG_ROWS);
    let mut claim = Gf128::ZERO;
    let mut eq_prefix = Gf128::ONE;

    for round in 0..S2_LOG_ROWS {
        let tau_i = tau_row_2[round];
        let need_q1 = tau_i.is_zero();
        let eq_hi = eq_table(&tau_row_2[round + 1..]);
        let num_pairs = eq_hi.len();
        let grp_size = 1usize << round;
        let eq_r = eq_table(&r_row);

        let (ab_q0, ab_q1, ab_q2) = if round == 0 {
            // Fused Round 0 + `c2_six` accumulation in ONE single pass over `T`!
            let nc_t = t.div_ceil(1024);
            let (s0, s1, s2, c2_six) = (0..nc_t)
                .into_par_iter()
                .map(|ci| {
                    let start = ci * 1024;
                    let end = (start + 1024).min(t);
                    let mut s0 = Gf128::ZERO;
                    let mut s1 = Gf128::ZERO;
                    let mut s2 = Gf128::ZERO;
                    let mut c_acc = [Gf128::ZERO; 6];
                    for cyc in start..end {
                        let w = load_cycle_words(rom, trace, direct_segs, cyc);
                        let ba = bus_aux.map_or(0, |v| v[cyc]);
                        let (a_mask, b, c_vals) = eval_s2_cycle_u64(&w, ba, rom_base, ram_base);
                        let ew = eq_cyc[cyc];
                        for i in 0..6 {
                            if c_vals[i] != 0 {
                                c_acc[i] += ew.mul_u64(c_vals[i]);
                            }
                        }
                        const S2_PAIR_MASK: u64 =
                            0x5555_5555_5555_5555u64 & ((1u64 << S2_LIVE_ROWS) - 1);
                        let active_pairs = (a_mask | (a_mask >> 1)) & S2_PAIR_MASK;
                        let mut rem = active_pairs;
                        let mut t0 = Gf128::ZERO;
                        let mut t1 = Gf128::ZERO;
                        let mut t2 = Gf128::ZERO;
                        while rem != 0 {
                            let bit = rem.trailing_zeros() as usize;
                            rem &= rem - 1;
                            let p = bit >> 1;
                            let a0 = (a_mask >> bit) & 1;
                            let a1 = (a_mask >> (bit + 1)) & 1;
                            let b0 = b[bit];
                            let b1 = b[bit + 1];
                            let wp = eq_hi[p];
                            if a0 != 0 && b0 != 0 {
                                t0 += wp.mul_u64(b0);
                            }
                            if (a0 ^ a1) != 0 {
                                let db = b0 ^ b1;
                                if db != 0 {
                                    t2 += wp.mul_u64(db);
                                }
                            }
                            if need_q1 {
                                let mut term = 0u64;
                                if a0 != 0 {
                                    term ^= b0 ^ b1;
                                }
                                if (a0 ^ a1) != 0 {
                                    term ^= b0;
                                }
                                if term != 0 {
                                    t1 += wp.mul_u64(term);
                                }
                            }
                        }
                        s0 += ew * t0;
                        s2 += ew * t2;
                        if need_q1 {
                            s1 += ew * t1;
                        }
                    }
                    (s0, s1, s2, c_acc)
                })
                .reduce(
                    || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO, [Gf128::ZERO; 6]),
                    |(a0, a1, a2, mut ca), (b0, b1, b2, cb)| {
                        for i in 0..6 {
                            ca[i] += cb[i];
                        }
                        (a0 + b0, a1 + b1, a2 + b2, ca)
                    },
                );
            for (i, &row_idx) in S2_C_ROWS.iter().enumerate() {
                c2_folded[row_idx] = c2_six[i];
            }
            (s0, s1, s2)
        } else {
            // Rounds 1..5: bake `eq_hi[p]` directly into `eq_r_w[r]` (saves 2 muls/pair!)
            // AND use `S2B2Combiner` for `round >= 3` (`grp_size >= 8`) to collapse repeated `rd/alu_a/alu_b`!
            let grp_mask = grp_size - 1;
            let live_pairs = (S2_LIVE_ROWS + 2 * grp_size - 1) / (2 * grp_size);
            let mut eq_r_w = [Gf128::ZERO; S2_LIVE_ROWS];
            for r in 0..S2_LIVE_ROWS {
                let p = r >> (round + 1);
                eq_r_w[r] = eq_hi[p] * eq_r[r & grp_mask];
            }

            if round >= 4 {
                let combiners: Vec<(S2B2Combiner, S2B2Combiner)> = (0..live_pairs)
                    .map(|p| {
                        let base0 = (2 * p) * grp_size;
                        let base1 = base0 + grp_size;
                        (
                            S2B2Combiner::from_slice(&eq_r, base0, rom_base, ram_base),
                            S2B2Combiner::from_slice(&eq_r, base1, rom_base, ram_base),
                        )
                    })
                    .collect();
                let nc_t = t.div_ceil(1024);
                (0..nc_t)
                    .into_par_iter()
                    .map(|ci| {
                        let start = ci * 1024;
                        let end = (start + 1024).min(t);
                        let mut s0 = Gf128::ZERO;
                        let mut s1 = Gf128::ZERO;
                        let mut s2 = Gf128::ZERO;
                        for cyc in start..end {
                            let w = load_cycle_words(rom, trace, direct_segs, cyc);
                            let (a_mask, _) = eval_s2_a_mask_and_c(&w);
                            let ew = eq_cyc[cyc];
                            let mut a_grp = [Gf128::ZERO; 16];
                            let mut m = a_mask;
                            while m != 0 {
                                let r = m.trailing_zeros() as usize;
                                m &= m - 1;
                                a_grp[r >> round] += eq_r_w[r];
                            }
                            let mut t0 = Gf128::ZERO;
                            let mut t1 = Gf128::ZERO;
                            let mut t2 = Gf128::ZERO;
                            for p in 0..live_pairs {
                                let a0 = a_grp[2 * p];
                                let a1 = a_grp[2 * p + 1];
                                if a0.is_zero() && a1.is_zero() {
                                    continue;
                                }
                                let ba = bus_aux.map_or(0, |v| v[cyc]);
                                let b0 = combiners[p].0.eval(&w, ba);
                                let b1 = combiners[p].1.eval(&w, ba);
                                let da = a0 + a1;
                                let db = b0 + b1;
                                t0 += a0 * b0;
                                t2 += da * db;
                                if need_q1 {
                                    t1 += a0 * db + da * b0;
                                }
                            }
                            s0 += ew * t0;
                            s2 += ew * t2;
                            if need_q1 {
                                s1 += ew * t1;
                            }
                        }
                        (s0, s1, s2)
                    })
                    .reduce(
                        || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                        |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                    )
            } else {
                let nc_t = t.div_ceil(1024);
                (0..nc_t)
                    .into_par_iter()
                    .map(|ci| {
                        let start = ci * 1024;
                        let end = (start + 1024).min(t);
                        let mut s0 = Gf128::ZERO;
                        let mut s1 = Gf128::ZERO;
                        let mut s2 = Gf128::ZERO;
                        for cyc in start..end {
                            let w = load_cycle_words(rom, trace, direct_segs, cyc);
                            let ba = bus_aux.map_or(0, |v| v[cyc]);
                            let (a_mask, b, _) = eval_s2_cycle_u64(&w, ba, rom_base, ram_base);
                            let ew = eq_cyc[cyc];
                            let mut a_grp = [Gf128::ZERO; 32];
                            let mut m = a_mask;
                            while m != 0 {
                                let r = m.trailing_zeros() as usize;
                                m &= m - 1;
                                a_grp[r >> round] += eq_r_w[r];
                            }
                            let mut t0 = Gf128::ZERO;
                            let mut t1 = Gf128::ZERO;
                            let mut t2 = Gf128::ZERO;
                            for p in 0..live_pairs {
                                let a0 = a_grp[2 * p];
                                let a1 = a_grp[2 * p + 1];
                                if a0.is_zero() && a1.is_zero() {
                                    continue;
                                }
                                let base0 = (2 * p) * grp_size;
                                let end0 = (base0 + grp_size).min(S2_LIVE_ROWS);
                                let mut b0 = Gf128::ZERO;
                                for r in base0..end0 {
                                    if b[r] != 0 {
                                        b0 += eq_r[r - base0].mul_u64(b[r]);
                                    }
                                }
                                let base1 = base0 + grp_size;
                                let end1 = (base1 + grp_size).min(S2_LIVE_ROWS);
                                let mut b1 = Gf128::ZERO;
                                for r in base1..end1 {
                                    if b[r] != 0 {
                                        b1 += eq_r[r - base1].mul_u64(b[r]);
                                    }
                                }
                                let da = a0 + a1;
                                let db = b0 + b1;
                                t0 += a0 * b0;
                                t2 += da * db;
                                if need_q1 {
                                    t1 += a0 * db + da * b0;
                                }
                            }
                            s0 += ew * t0;
                            s2 += ew * t2;
                            if need_q1 {
                                s1 += ew * t1;
                            }
                        }
                        (s0, s1, s2)
                    })
                    .reduce(
                        || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                        |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                    )
            }
        };

        let mut c_q0 = Gf128::ZERO;
        let mut c_q1 = Gf128::ZERO;
        for p in 0..num_pairs {
            c_q0 += eq_hi[p] * c2_folded[2 * p];
            if need_q1 {
                c_q1 += eq_hi[p] * (c2_folded[2 * p] + c2_folded[2 * p + 1]);
            }
        }

        let rp = gruen_deg3_round(
            tau_i,
            claim,
            eq_prefix,
            ab_q0 + c_q0,
            ab_q2,
            ab_q1 + c_q1,
        );
        let (sent_rp, r) =
            ZkRoundMasker::opt_mask_round(masker.as_mut(), round, rp.clone(), transcript);
        claim = rp.eval_at(claim, r);
        eq_prefix *= Gf128::ONE + tau_i + r;
        rounds.push(sent_rp);
        r_row.push(r);
        fold_lsb_in_place(&mut c2_folded, r);
    }

    let eq_inv = eq_prefix.inv().unwrap();
    let final_s2_claim = claim * eq_inv;
    let claim_zv = masker.map(|m| {
        zk.unwrap()
            .finish_sumcheck(m, &r_row, claim)
            .scale(eq_inv)
    });
    (SumcheckProof { rounds }, r_row, final_s2_claim, claim_zv)
}

/// Evaluate `(a1, b1, a2, b2, c_comb)` at fixed `(r_row_1, r_row_2, gamma)` for ONE cycle
/// using `S2B2Combiner` (~3x faster than looping over all 52 rows!).
#[inline]
fn eval_cycle_outer_scalars(
    rom: &PreprocessedRom,
    trace: &CompactTrace,
    direct_segs: &[&[u64]; 8],
    bus_aux: Option<&[u64]>,
    s1_lut: &ByteBitLut,
    eq_r2: &[Gf128],
    b2_comb: &S2B2Combiner,
    gamma: Gf128,
    cyc: usize,
) -> (Gf128, Gf128, Gf128, Gf128, Gf128) {
    let w = load_cycle_words(rom, trace, direct_segs, cyc);
    let (a1_bits, b1_bits, c1_bits) = eval_s1_cycle_bits(&w);
    let a1 = s1_lut.eval_u128(a1_bits);
    let b1 = s1_lut.eval_u128(b1_bits);
    let c1 = s1_lut.eval_u128(c1_bits);

    let (a_mask, c2_six) = eval_s2_a_mask_and_c(&w);
    let mut a2 = Gf128::ZERO;
    let mut m = a_mask;
    while m != 0 {
        let r = m.trailing_zeros() as usize;
        m &= m - 1;
        a2 += eq_r2[r];
    }
    let ba = bus_aux.map_or(0, |v| v[cyc]);
    let b2 = b2_comb.eval(&w, ba);
    let mut c2 = Gf128::ZERO;
    for (i, &row_idx) in S2_C_ROWS.iter().enumerate() {
        if c2_six[i] != 0 {
            c2 += eq_r2[row_idx].mul_u64(c2_six[i]);
        }
    }
    (a1, b1, a2, b2, c1 + gamma * c2)
}

/// Phase 2: Combined `n`-round Gruen + Split-Eq cycle sum-check over `j in {0,1}^n`.
///
/// Uses single-pass materialization for `n < 20` (5 MiB at 2^16 -> 2x faster!)
/// and fused Round 0 half-size materialization for `n >= 20` (only 160 MiB at 2^22!).
fn prove_combined_cycle_rounds(
    rom: &PreprocessedRom,
    trace: &CompactTrace,
    direct_segs: &[&[u64]; 8],
    bus_aux: Option<&[u64]>,
    r_row_1: &[Gf128],
    r_row_2: &[Gf128],
    gamma: Gf128,
    tau_cyc: &[Gf128],
    initial_claim: Gf128,
    comb_claim_lin: Option<&ZkLinear>,
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (SumcheckProof, Vec<Gf128>, [Gf128; 5], Option<ZkVal>) {
    let n = tau_cyc.len();
    let t = 1usize << n;
    let half0 = t / 2;

    let mut masker = zk
        .as_deref_mut()
        .map(|z| z.begin_sumcheck(n, 3, initial_claim, comb_claim_lin.unwrap(), transcript));

    let eq_r1 = eq_table(r_row_1);
    let s1_lut = ByteBitLut::from_weights(&eq_r1);
    let eq_r2 = eq_table(r_row_2);
    let b2_comb = S2B2Combiner::from_slice(&eq_r2, 0, rom.rom_base, rom.ram_base);

    let mut rounds = Vec::with_capacity(n);
    let mut challenges = Vec::with_capacity(n);
    let mut claim = initial_claim;
    let mut eq_prefix = Gf128::ONE;

    let (mut a1, mut b1, mut a2, mut b2, mut cc, start_round) = if n < 23 {
        // Single-pass materialization into `T` arrays (`<= 320 MiB` up to `2^22` cycles -> 0 Round-0 recomputation!
        // `2^23..2^26` recursion uses the `else` fused Round-0 branch so peak RAM stays `0.5 * T`!)
        let mut a1: Vec<Gf128> = Vec::with_capacity(t);
        let mut b1: Vec<Gf128> = Vec::with_capacity(t);
        let mut a2: Vec<Gf128> = Vec::with_capacity(t);
        let mut b2: Vec<Gf128> = Vec::with_capacity(t);
        let mut cc: Vec<Gf128> = Vec::with_capacity(t);
        unsafe {
            a1.set_len(t);
            b1.set_len(t);
            a2.set_len(t);
            b2.set_len(t);
            cc.set_len(t);
        }
        (
            a1.par_chunks_mut(1024),
            b1.par_chunks_mut(1024),
            a2.par_chunks_mut(1024),
            b2.par_chunks_mut(1024),
            cc.par_chunks_mut(1024),
        )
            .into_par_iter()
            .enumerate()
            .for_each(|(blk, (ca1, cb1, ca2, cb2, ccc))| {
                let base = blk * 1024;
                for k in 0..ca1.len() {
                    let (u, v, x, y, z) = eval_cycle_outer_scalars(
                        rom,
                        trace,
                        direct_segs,
                        bus_aux,
                        &s1_lut,
                        &eq_r2,
                        &b2_comb,
                        gamma,
                        base + k,
                    );
                    ca1[k] = u;
                    cb1[k] = v;
                    ca2[k] = x;
                    cb2[k] = y;
                    ccc[k] = z;
                }
            });
        (a1, b1, a2, b2, cc, 0usize)
    } else {
        // Large trace (`n >= 20`): fuse Round 0 on the fly so peak allocation is only `T/2`!
        let tau_0 = tau_cyc[0];
        let need_q1_0 = tau_0.is_zero();
        let rem0 = &tau_cyc[1..];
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
                    let w = eq_lo0[i & lo_mask0] * eq_hi0[i >> lo_bits0];
                    let (a1_0, b1_0, a2_0, b2_0, c_0) = eval_cycle_outer_scalars(
                        rom,
                        trace,
                        direct_segs,
                        bus_aux,
                        &s1_lut,
                        &eq_r2,
                        &b2_comb,
                        gamma,
                        2 * i,
                    );
                    let (a1_1, b1_1, a2_1, b2_1, c_1) = eval_cycle_outer_scalars(
                        rom,
                        trace,
                        direct_segs,
                        bus_aux,
                        &s1_lut,
                        &eq_r2,
                        &b2_comb,
                        gamma,
                        2 * i + 1,
                    );
                    let da1 = a1_0 + a1_1;
                    let db1 = b1_0 + b1_1;
                    let da2 = a2_0 + a2_1;
                    let db2 = b2_0 + b2_1;
                    s0 += w * (a1_0 * b1_0 + gamma * (a2_0 * b2_0) + c_0);
                    s2 += w * (da1 * db1 + gamma * (da2 * db2));
                    if need_q1_0 {
                        let t1 = (a1_0 * db1 + da1 * b1_0)
                            + gamma * (a2_0 * db2 + da2 * b2_0)
                            + (c_0 + c_1);
                        s1 += w * t1;
                    }
                }
                (s0, s1, s2)
            })
            .reduce(
                || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
            );

        let rp0 = gruen_deg3_round(tau_0, claim, eq_prefix, q0_0, q2_0, q1_0);
        let (sent_rp0, r0) =
            ZkRoundMasker::opt_mask_round(masker.as_mut(), 0, rp0.clone(), transcript);
        claim = rp0.eval_at(claim, r0);
        eq_prefix *= Gf128::ONE + tau_0 + r0;
        rounds.push(sent_rp0);
        challenges.push(r0);

        let mut a1 = vec![Gf128::ZERO; half0];
        let mut b1 = vec![Gf128::ZERO; half0];
        let mut a2 = vec![Gf128::ZERO; half0];
        let mut b2 = vec![Gf128::ZERO; half0];
        let mut cc = vec![Gf128::ZERO; half0];
        (
            a1.par_chunks_mut(1024),
            b1.par_chunks_mut(1024),
            a2.par_chunks_mut(1024),
            b2.par_chunks_mut(1024),
            cc.par_chunks_mut(1024),
        )
            .into_par_iter()
            .enumerate()
            .for_each(|(blk, (ca1, cb1, ca2, cb2, ccc))| {
                let base = blk * 1024;
                for k in 0..ca1.len() {
                    let i = base + k;
                    let (u0, v0, x0, y0, z0) = eval_cycle_outer_scalars(
                        rom,
                        trace,
                        direct_segs,
                        bus_aux,
                        &s1_lut,
                        &eq_r2,
                        &b2_comb,
                        gamma,
                        2 * i,
                    );
                    let (u1, v1, x1, y1, z1) = eval_cycle_outer_scalars(
                        rom,
                        trace,
                        direct_segs,
                        bus_aux,
                        &s1_lut,
                        &eq_r2,
                        &b2_comb,
                        gamma,
                        2 * i + 1,
                    );
                    ca1[k] = u0 + r0 * (u0 + u1);
                    cb1[k] = v0 + r0 * (v0 + v1);
                    ca2[k] = x0 + r0 * (x0 + x1);
                    cb2[k] = y0 + r0 * (y0 + y1);
                    ccc[k] = z0 + r0 * (z0 + z1);
                }
            });
        (a1, b1, a2, b2, cc, 1usize)
    };

    let fx_gamma = crate::field::FixedGf128::new(gamma);

    // --- Rounds `start_round..n` (Split-Eq in-place folding) ---
    for round in start_round..n {
        let half = a1.len() / 2;
        let tau_i = tau_cyc[round];
        let need_q1 = tau_i.is_zero();
        let rem = &tau_cyc[round + 1..];
        let lo_bits = rem.len() / 2;
        let eq_lo = eq_table(&rem[..lo_bits]);
        let eq_hi = eq_table(&rem[lo_bits..]);
        let lo_mask = (1usize << lo_bits) - 1;

        let eval_range = |start: usize, end: usize| {
            let mut s0 = Gf128::ZERO;
            let mut s1 = Gf128::ZERO;
            let mut s2 = Gf128::ZERO;
            for i in start..end {
                let w = eq_lo[i & lo_mask] * eq_hi[i >> lo_bits];
                let u0 = a1[2 * i];
                let u1 = a1[2 * i + 1];
                let v0 = b1[2 * i];
                let v1 = b1[2 * i + 1];
                let x0 = a2[2 * i];
                let x1 = a2[2 * i + 1];
                let y0 = b2[2 * i];
                let y1 = b2[2 * i + 1];
                let z0 = cc[2 * i];
                let du = u0 + u1;
                let dv = v0 + v1;
                let dx = x0 + x1;
                let dy = y0 + y1;
                s0 += w * (u0 * v0 + fx_gamma.mul(x0 * y0) + z0);
                s2 += w * (du * dv + fx_gamma.mul(dx * dy));
                if need_q1 {
                    let z1 = cc[2 * i + 1];
                    s1 += w
                        * ((u0 * dv + du * v0) + fx_gamma.mul(x0 * dy + dx * y0) + (z0 + z1));
                }
            }
            (s0, s1, s2)
        };

        let (q0, q1, q2) = if half >= 4096 {
            let nc = half.div_ceil(1024);
            (0..nc)
                .into_par_iter()
                .map(|ci| eval_range(ci * 1024, ((ci + 1) * 1024).min(half)))
                .reduce(
                    || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                    |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                )
        } else {
            eval_range(0, half)
        };

        let rp = gruen_deg3_round(tau_i, claim, eq_prefix, q0, q2, q1);
        let (sent_rp, r) =
            ZkRoundMasker::opt_mask_round(masker.as_mut(), round, rp.clone(), transcript);
        claim = rp.eval_at(claim, r);
        eq_prefix *= Gf128::ONE + tau_i + r;
        rounds.push(sent_rp);
        challenges.push(r);

        fold_lsb_in_place(&mut a1, r);
        fold_lsb_in_place(&mut b1, r);
        fold_lsb_in_place(&mut a2, r);
        fold_lsb_in_place(&mut b2, r);
        fold_lsb_in_place(&mut cc, r);
    }

    let final_zv = masker.map(|m| zk.unwrap().finish_sumcheck(m, &challenges, claim));
    (
        SumcheckProof { rounds },
        challenges,
        [a1[0], b1[0], a2[0], b2[0], cc[0]],
        final_zv,
    )
}

/// Evaluate the combined base matrix vector `m_comb[0..2048]` and constant scalar `c_const`
/// for the Dual SIMD R1CS at `(r_row_1, r_row_2, alpha[0..5], gamma)` (~15 us!).
pub fn eval_combined_base_matrices(
    r1cs: &DualCpuR1cs,
    r_row_1: &[Gf128],
    r_row_2: &[Gf128],
    alpha: &[Gf128; 5],
    gamma: Gf128,
    _with_bus_aux: bool,
) -> (Vec<Gf128>, Gf128) {
    let eq_r1 = eq_table(r_row_1);
    let eq_r2 = eq_table(r_row_2);
    let out_len = 2048usize;
    let mut m_comb = vec![Gf128::ZERO; out_len];
    let mut c_const = Gf128::ZERO;

    let mut acc_terms = |terms: &[(u16, Gf128)], scale: Gf128| {
        if scale.is_zero() {
            return;
        }
        for &(col, coeff) in terms {
            let v = if coeff == Gf128::ONE {
                scale
            } else {
                scale * coeff
            };
            let c = col as usize;
            if c == COL_CONST_ONE {
                c_const += v;
            } else if c < out_len {
                m_comb[c] += v;
            }
        }
    };

    for (r, row) in r1cs.s1_rows.iter().enumerate() {
        let er = eq_r1[r];
        acc_terms(&row.a, alpha[0] * er);
        acc_terms(&row.b, alpha[1] * er);
        acc_terms(&row.c, alpha[4] * er);
    }
    let a4g = alpha[4] * gamma;
    for (r, row) in r1cs.s2_rows.iter().enumerate() {
        let er = eq_r2[r];
        acc_terms(&row.a, alpha[2] * er);
        acc_terms(&row.b, alpha[3] * er);
        acc_terms(&row.c, a4g * er);
    }

    (m_comb, c_const)
}

/// Fold ALL 18 witness segments (1,152 active bits, padded to 2,048) at `r_cyc` via L1/L2 nibble buckets (ZERO `Gf128` muls!).
fn fold_witness_at_r_cyc(
    rom: &PreprocessedRom,
    trace: &CompactTrace,
    direct_segs: &[&[u64]; 8],
    bus_aux: Option<&[u64]>,
    r_cyc: &[Gf128],
) -> Vec<Gf128> {
    let t = trace.num_cycles;
    let eq_r = eq_table(r_cyc);
    let n_segs = 18usize;
    let bucket_words = n_segs * 16;

    // 18 segments * 16 nibbles * 16 values * 16 B (~72 KiB per thread!)
    let buckets = (0..t)
        .into_par_iter()
        .fold(
            || vec![[Gf128::ZERO; 16]; bucket_words],
            |mut acc, cyc| {
                let mut w = load_cycle_words(rom, trace, direct_segs, cyc);
                if let Some(ba) = bus_aux {
                    w[16] = ba[cyc];
                }
                let ew = eq_r[cyc];
                for seg in 0..18 {
                    let word = w[seg];
                    if word == 0 {
                        continue;
                    }
                    let base = seg * 16;
                    let lo = word as u32;
                    if lo != 0 {
                        for n in 0..8 {
                            let nib = ((lo >> (n * 4)) & 0xf) as usize;
                            if nib != 0 {
                                acc[base + n][nib] += ew;
                            }
                        }
                    }
                    let hi = (word >> 32) as u32;
                    if hi != 0 {
                        for n in 0..8 {
                            let nib = ((hi >> (n * 4)) & 0xf) as usize;
                            if nib != 0 {
                                acc[base + 8 + n][nib] += ew;
                            }
                        }
                    }
                }
                acc
            },
        )
        .reduce(
            || vec![[Gf128::ZERO; 16]; bucket_words],
            |mut a, b| {
                for i in 0..bucket_words {
                    for nib in 0..16 {
                        a[i][nib] += b[i][nib];
                    }
                }
                a
            },
        );

    let mut w_eval = vec![Gf128::ZERO; 2048];
    for seg in 0..n_segs {
        let b_seg: &[[Gf128; 16]; 16] = buckets[seg * 16..(seg + 1) * 16].try_into().unwrap();
        unpack_nibble_buckets_64(b_seg, &mut w_eval[seg * 64..(seg + 1) * 64]);
    }
    w_eval
}

/// Segment boundary constraints for `prove_virtual_spartan_with_boundaries`
/// and `verify_virtual_spartan_with_boundaries`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtualSpartanBoundaries {
    /// Expected `micro_pc` at `j = 0`.
    pub init_mpc: u32,
    /// Expected `micro_pc` at `j = active_cycles - 1` (`j = T - 1` when `active_pad` is `None`).
    pub final_mpc: u32,
    /// Optional `(next_micro_pc, arch_first_u32)` constraining the transition OUT of the
    /// final active cycle (`j = active_cycles - 1` if `active_pad.is_some()`, else `j = T - 1`).
    pub next_after_end: Option<(u32, u32)>,
    /// Optional auto-aligned tail padding `(active_cycles, halt_mpc)` where `1 <= active_cycles < T`
    /// and cycles `active_cycles..T` are deterministically padded with self-looping `halt_mpc`.
    /// Requires `next_after_end.is_some()`.
    pub active_pad: Option<(usize, u32)>,
}

/// Phase 4: Cross-step PC Continuity (`n`-round deg-3 + `n`-round deg-2 shift sum-check).
#[allow(clippy::type_complexity)]
fn prove_pc_continuity(
    rom: &PreprocessedRom,
    trace: &CompactTrace,
    direct_segs: &[&[u64]; 8],
    next_after_end: Option<(u32, u32)>,
    active_pad: Option<(usize, u32)>,
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (
    SumcheckProof,
    Vec<Gf128>,
    [Gf128; 5],
    [Gf128; 5],
    Option<Vec<ZkVal>>,
    SumcheckProof,
    Vec<Gf128>,
    [Gf128; 2],
    [Gf128; 2],
    Option<Vec<ZkVal>>,
) {
    let n = trace.log_cycles;
    let t = trace.num_cycles;
    let half0 = t / 2;
    if let Some((a, _)) = active_pad {
        assert!(
            a >= 1 && a < t && next_after_end.is_some(),
            "active_pad requires 1 <= active_cycles < T and next_after_end.is_some()"
        );
    }

    let tau_pc = transcript.challenge_vec(n);
    let mut pc_masker = zk
        .as_deref_mut()
        .map(|z| z.begin_sumcheck(n, 3, Gf128::ZERO, &ZkLinear::zero(), transcript));
    let mut pc_claim = Gf128::ZERO;

    let mut w_pc_full = eq_table(&tau_pc);
    if next_after_end.is_none() {
        w_pc_full[t - 1] = Gf128::ZERO; // zero out last cycle `j = T - 1` when unconstrained
    }

    let ctrl_pc = direct_segs[7];
    // Precompute compact ROM table: `(is_jalr, mpc_v, af_v)` to avoid recomputing per cycle.
    let rom_meta: Vec<(u8, u32, u32)> = rom
        .entries
        .iter()
        .map(|e| {
            let is_jalr = ((e.flags >> F_IS_JALR) & 1) as u8;
            (is_jalr, e.micro_pc, e.arch_first_u32())
        })
        .collect();

    let (end_sm, end_sa) = next_after_end.unwrap_or((0, 0));
    let target_next = |cyc: usize| -> (u64, u64) {
        if let Some((a, halt_mpc)) = active_pad {
            if cyc + 1 == a {
                return (end_sm as u64, end_sa as u64);
            }
            if cyc + 1 == t {
                return (halt_mpc as u64, 0);
            }
            let (_, sm, sa) = rom_meta[trace.mpc[cyc + 1] as usize];
            (sm as u64, sa as u64)
        } else if cyc + 1 < t {
            let (_, sm, sa) = rom_meta[trace.mpc[cyc + 1] as usize];
            (sm as u64, sa as u64)
        } else {
            (end_sm as u64, end_sa as u64)
        }
    };
    let get_pc_quad = |cyc: usize| -> (u64, u64, u64) {
        let is_jalr = rom_meta[trace.mpc[cyc] as usize].0 as u64;
        let cp = ctrl_pc[cyc];
        let next_mpc = cp & 0xffff_ffff;
        // Upper 32 bits of `ctrl_pc`: when `is_jalr == 1`, R1CS rows 45 & 53 force
        // `ctrl_pc[55..64] == 0`, so `jalr_word == jalr_target[0..23]`!
        let jalr_word = cp >> 32;
        let (sh_mpc, sh_af) = target_next(cyc);
        let d0 = next_mpc ^ sh_mpc;
        let d1 = jalr_word ^ (1u64 << 31) ^ sh_af;
        (is_jalr, d0, d0 ^ d1)
    };

    let mut rounds = Vec::with_capacity(n);
    let mut r_pc = Vec::with_capacity(n);

    // Round 0 fused on the fly (fast-skips zero pairs: >95% of honest non-JALR cycles!)
    let nc_pc0 = half0.div_ceil(1024);
    let (c0_0, c2_0, c3_0) = (0..nc_pc0)
        .into_par_iter()
        .map(|ci| {
            let start = ci * 1024;
            let end = (start + 1024).min(half0);
            let mut s0 = Gf128::ZERO;
            let mut s2 = Gf128::ZERO;
            let mut s3 = Gf128::ZERO;
            for i in start..end {
                let c0_idx = 2 * i;
                let c1_idx = c0_idx + 1;
                let f0 = rom_meta[trace.mpc[c0_idx] as usize].0 as u64;
                let f1 = rom_meta[trace.mpc[c1_idx] as usize].0 as u64;
                let (sh0_mpc, sh0_af) = target_next(c0_idx);
                let (sh1_mpc, sh1_af) = target_next(c1_idx);
                let d0_0 = (ctrl_pc[c0_idx] & 0xffff_ffff) ^ sh0_mpc;
                let d0_1 = (ctrl_pc[c1_idx] & 0xffff_ffff) ^ sh1_mpc;
                if (f0 | f1 | d0_0 | d0_1) == 0 {
                    continue;
                }
                let w0 = w_pc_full[c0_idx];
                let w1 = w_pc_full[c1_idx];
                let dw = w0 + w1;
                if (f0 | f1) == 0 {
                    if d0_0 != 0 {
                        s0 += w0.mul_u64(d0_0);
                    }
                    let dd0 = d0_0 ^ d0_1;
                    if dd0 != 0 {
                        s2 += dw.mul_u64(dd0);
                    }
                    continue;
                }
                let g0 = d0_0 ^ (ctrl_pc[c0_idx] >> 32) ^ (1u64 << 31) ^ sh0_af;
                let g1 = d0_1 ^ (ctrl_pc[c1_idx] >> 32) ^ (1u64 << 31) ^ sh1_af;
                let df = f0 ^ f1;
                let dd0 = d0_0 ^ d0_1;
                let dg = g0 ^ g1;

                let q0 = d0_0 ^ (if f0 != 0 { g0 } else { 0 });
                let q1 = dd0 ^ (if f0 != 0 { dg } else { 0 }) ^ (if df != 0 { g0 } else { 0 });
                let q2 = if df != 0 { dg } else { 0 };

                if q0 != 0 {
                    s0 += w0.mul_u64(q0);
                }
                if q2 != 0 {
                    s2 += w0.mul_u64(q2);
                    s3 += dw.mul_u64(q2);
                }
                if q1 != 0 {
                    s2 += dw.mul_u64(q1);
                }
            }
            (s0, s2, s3)
        })
        .reduce(
            || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
            |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
        );

    let rp0 = RoundPoly {
        coeffs: vec![c0_0, c2_0, c3_0],
    };
    let (sent_rp0, r0) =
        ZkRoundMasker::opt_mask_round(pc_masker.as_mut(), 0, rp0.clone(), transcript);
    pc_claim = rp0.eval_at(pc_claim, r0);
    rounds.push(sent_rp0);
    r_pc.push(r0);

    // Fold into 4 half-size arrays (`w_arr, f_arr, d0_arr, g_arr`)
    let mut w_arr = vec![Gf128::ZERO; half0];
    let mut f_arr = vec![Gf128::ZERO; half0];
    let mut d0_arr = vec![Gf128::ZERO; half0];
    let mut g_arr = vec![Gf128::ZERO; half0];
    (
        w_arr.par_chunks_mut(1024),
        f_arr.par_chunks_mut(1024),
        d0_arr.par_chunks_mut(1024),
        g_arr.par_chunks_mut(1024),
    )
        .into_par_iter()
        .enumerate()
        .for_each(|(blk, (cw, cf, cd0, cg))| {
            let base = blk * 1024;
            for k in 0..cw.len() {
                let i = base + k;
                let w0 = w_pc_full[2 * i];
                let w1 = w_pc_full[2 * i + 1];
                cw[k] = w0 + r0 * (w0 + w1);
                let (f0, d0_0, g0) = get_pc_quad(2 * i);
                let (f1, d0_1, g1) = get_pc_quad(2 * i + 1);
                // `f0, f1` are in `{0, 1}` -> zero multiplications!
                if (f0 | f1) != 0 {
                    cf[k] = Gf128(f0 as u128) + if f0 != f1 { r0 } else { Gf128::ZERO };
                }
                if (d0_0 | d0_1) != 0 {
                    let dd = d0_0 ^ d0_1;
                    cd0[k] = if dd == 0 {
                        Gf128(d0_0 as u128)
                    } else {
                        Gf128(d0_0 as u128) + r0.mul_u64(dd)
                    };
                }
                let dg = g0 ^ g1;
                cg[k] = if dg == 0 {
                    Gf128(g0 as u128)
                } else {
                    Gf128(g0 as u128) + r0.mul_u64(dg)
                };
            }
        });
    drop(w_pc_full);

    // Rounds 1..n (zero-skip when `f0 == f1 == d0 == d1 == 0`!)
    for round_idx in 1..n {
        let half = w_arr.len() / 2;
        let eval_range = |start: usize, end: usize| {
            let mut s0 = Gf128::ZERO;
            let mut s2 = Gf128::ZERO;
            let mut s3 = Gf128::ZERO;
            for i in start..end {
                let f0 = f_arr[2 * i];
                let f1 = f_arr[2 * i + 1];
                let d0 = d0_arr[2 * i];
                let d1 = d0_arr[2 * i + 1];
                if (f0.0 | f1.0 | d0.0 | d1.0) == 0 {
                    continue;
                }
                let w0 = w_arr[2 * i];
                let dw = w0 + w_arr[2 * i + 1];
                if (f0.0 | f1.0) == 0 {
                    s0 += w0 * d0;
                    s2 += dw * (d0 + d1);
                    continue;
                }
                let df = f0 + f1;
                let dd0 = d0 + d1;
                let g0 = g_arr[2 * i];
                let dg = g0 + g_arr[2 * i + 1];

                let q0 = d0 + f0 * g0;
                let q1 = dd0 + f0 * dg + df * g0;
                let q2 = df * dg;
                s0 += w0 * q0;
                s2 += w0 * q2 + dw * q1;
                s3 += dw * q2;
            }
            (s0, s2, s3)
        };
        let (c0, c2, c3) = if half >= 4096 {
            let num_chunks = (half + 1023) / 1024;
            (0..num_chunks)
                .into_par_iter()
                .map(|cid| eval_range(cid * 1024, ((cid + 1) * 1024).min(half)))
                .reduce(
                    || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                    |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                )
        } else {
            eval_range(0, half)
        };
        let rp = RoundPoly {
            coeffs: vec![c0, c2, c3],
        };
        let (sent_rp, r) =
            ZkRoundMasker::opt_mask_round(pc_masker.as_mut(), round_idx, rp.clone(), transcript);
        pc_claim = rp.eval_at(pc_claim, r);
        rounds.push(sent_rp);
        r_pc.push(r);
        fold_lsb_in_place(&mut w_arr, r);
        fold_lsb_in_place(&mut f_arr, r);
        fold_lsb_in_place(&mut d0_arr, r);
        fold_lsb_in_place(&mut g_arr, r);
    }
    drop(w_arr);
    drop(f_arr);
    drop(d0_arr);
    drop(g_arr);

    // Evaluate the 5 individual polynomials at `r_pc` using `eq_r_pc`.
    let eq_r_pc = eq_table(&r_pc);
    let nc_pce = t.div_ceil(1024);
    let pc_cont_evals = (0..nc_pce)
        .into_par_iter()
        .map(|ci| {
            let start = ci * 1024;
            let end = (start + 1024).min(t);
            let mut v_jalr = Gf128::ZERO;
            let mut v_next = Gf128::ZERO;
            let mut v_jtgt = Gf128::ZERO;
            let mut v_smpc = Gf128::ZERO;
            let mut v_saf = Gf128::ZERO;
            for cyc in start..end {
                let ew = eq_r_pc[cyc];
                if rom_meta[trace.mpc[cyc] as usize].0 != 0 {
                    v_jalr += ew;
                }
                let cp = ctrl_pc[cyc];
                let nm = cp & 0xffff_ffff;
                let jt = cp >> 32;
                if nm != 0 {
                    v_next += ew.mul_u64(nm);
                }
                if jt != 0 {
                    v_jtgt += ew.mul_u64(jt);
                }
                if cyc + 1 < t {
                    let (_, sm, sa) = rom_meta[trace.mpc[cyc + 1] as usize];
                    if sm != 0 {
                        v_smpc += ew.mul_u64(sm as u64);
                    }
                    if sa != 0 {
                        v_saf += ew.mul_u64(sa as u64);
                    }
                }
            }
            [v_jalr, v_next, v_jtgt, v_smpc, v_saf]
        })
        .reduce(
            || [Gf128::ZERO; 5],
            |mut a, b| {
                for i in 0..5 {
                    a[i] += b[i];
                }
                a
            },
        );
    let pc_final_zv = pc_masker.map(|m| zk.as_deref_mut().unwrap().finish_sumcheck(m, &r_pc, pc_claim));
    let (pc_cont_sent, pc_cont_zvs) = if let Some(z) = zk.as_deref_mut() {
        let (sent_v, zvs) = z.blind_wires(&pc_cont_evals, b"pc-cont-evals", transcript);
        let (w_pc_eval, end_sm_term, end_sa_term) = if let Some((esm, esa)) = next_after_end {
            let eq_last = eq_eval_bool(&r_pc, t - 1);
            if let Some((a, halt_mpc)) = active_pad {
                let eq_cut = eq_eval_bool(&r_pc, a - 1);
                (
                    eq_eval(&tau_pc, &r_pc),
                    eq_cut.mul_u64((esm ^ halt_mpc) as u64) + eq_last.mul_u64(halt_mpc as u64),
                    eq_cut.mul_u64(esa as u64),
                )
            } else {
                (
                    eq_eval(&tau_pc, &r_pc),
                    eq_last.mul_u64(esm as u64),
                    eq_last.mul_u64(esa as u64),
                )
            }
        } else {
            (
                eq_eval(&tau_pc, &r_pc)
                    + eq_eval_bool(&tau_pc, t - 1) * eq_eval_bool(&r_pc, t - 1),
                Gf128::ZERO,
                Gf128::ZERO,
            )
        };
        let d0_zv = zvs[1].add(&zvs[3]).add_public(end_sm_term);
        let d1_zv = zvs[2].add(&zvs[4]).add_public(Gf128(1u128 << 31) + end_sa_term);
        let d_sum_zv = d0_zv.add(&d1_zv);
        let prod_zv = z.prove_product(&zvs[0], &d_sum_zv, transcript);
        let pc_rhs = d0_zv.lin.add(&prod_zv.lin).scale(w_pc_eval);
        z.assert_eq(&pc_final_zv.unwrap().lin, &pc_rhs);
        (sent_v.try_into().unwrap(), Some(zvs))
    } else {
        transcript.absorb_gf128_slice(b"pc-cont-evals", &pc_cont_evals);
        (pc_cont_evals, None)
    };

    // --- Shift sum-check: reduce `v_sh_mpc + beta * v_sh_af` via `inc(r_pc, y)` ---
    // Precompute tiny ROM lookup table for `comb_meta` AND fuse Round 0 directly from `eq_r_pc`
    // (avoids allocating BOTH full-size `inc_tbl` and `comb_meta` arrays — saves 128 MiB at 2^22!).
    let beta_sh = transcript.challenge_gf128();
    let mut sh_masker = zk.as_deref_mut().map(|z| {
        let zvs = pc_cont_zvs.as_ref().unwrap();
        let sc_val = pc_cont_evals[3] + beta_sh * pc_cont_evals[4];
        let sc_lin = zvs[3].lin.add(&zvs[4].lin.scale(beta_sh));
        z.begin_sumcheck(n, 2, sc_val, &sc_lin, transcript)
    });
    let rom_comb_meta: Vec<Gf128> = rom_meta
        .iter()
        .map(|&(_, sm, sa)| Gf128(sm as u128) + beta_sh.mul_u64(sa as u64))
        .collect();

    let nc_sh = half0.div_ceil(2048);
    let (sh_c0, sh_c2) = (0..nc_sh)
        .into_par_iter()
        .map(|ci| {
            let start = ci * 2048;
            let end = (start + 2048).min(half0);
            let mut s0 = Gf128::ZERO;
            let mut s2 = Gf128::ZERO;
            for i in start..end {
                let a0 = if i == 0 {
                    Gf128::ZERO
                } else {
                    eq_r_pc[2 * i - 1]
                };
                let a1 = eq_r_pc[2 * i];
                let b0 = rom_comb_meta[trace.mpc[2 * i] as usize];
                let b1 = rom_comb_meta[trace.mpc[2 * i + 1] as usize];
                s0 += a0 * b0;
                s2 += (a0 + a1) * (b0 + b1);
            }
            (s0, s2)
        })
        .reduce(
            || (Gf128::ZERO, Gf128::ZERO),
            |(a0, a2), (b0, b2)| (a0 + b0, a2 + b2),
        );
    let sh_rp0 = RoundPoly {
        coeffs: vec![sh_c0, sh_c2],
    };
    let (sent_sh_rp0, r_sh0) =
        ZkRoundMasker::opt_mask_round(sh_masker.as_mut(), 0, sh_rp0, transcript);

    let mut a_half = vec![Gf128::ZERO; half0];
    let mut b_half = vec![Gf128::ZERO; half0];
    a_half
        .par_chunks_mut(2048)
        .zip(b_half.par_chunks_mut(2048))
        .enumerate()
        .for_each(|(blk, (ac, bc))| {
            let base = blk * 2048;
            for k in 0..ac.len() {
                let i = base + k;
                let a0 = if i == 0 {
                    Gf128::ZERO
                } else {
                    eq_r_pc[2 * i - 1]
                };
                let a1 = eq_r_pc[2 * i];
                ac[k] = a0 + r_sh0 * (a0 + a1);
                let b0 = rom_comb_meta[trace.mpc[2 * i] as usize];
                let b1 = rom_comb_meta[trace.mpc[2 * i + 1] as usize];
                bc[k] = if b0 == b1 {
                    b0
                } else {
                    b0 + r_sh0 * (b0 + b1)
                };
            }
        });
    drop(eq_r_pc);

    let mut sh_rounds = Vec::with_capacity(n);
    sh_rounds.push(sent_sh_rp0);
    let mut r_sh = Vec::with_capacity(n);
    r_sh.push(r_sh0);
    prove_product2_with_opt_masker(
        &mut a_half,
        &mut b_half,
        1,
        n,
        sh_masker.as_mut(),
        &mut sh_rounds,
        &mut r_sh,
        transcript,
    );
    let sh_plain_final = a_half[0] * b_half[0];
    drop(a_half);
    drop(b_half);
    let sh_final_zv = sh_masker.map(|m| {
        zk.as_deref_mut()
            .unwrap()
            .finish_sumcheck(m, &r_sh, sh_plain_final)
    });
    let pc_shift_proof = SumcheckProof { rounds: sh_rounds };

    // Evaluate `micro_pc_packed(r_sh)` and `arch_first_packed(r_sh)`.
    // For compact ROMs (`<= 2048` entries -> 32 KiB L1), accumulate a zero-mul histogram!
    let eq_r_sh = eq_table(&r_sh);
    let (v_micro_pc_sh, v_arch_first_sh) = if rom_meta.len() <= 2048 {
        let rom_len = rom_meta.len();
        let nc_h = t.div_ceil(8192);
        let hist = (0..nc_h)
            .into_par_iter()
            .map(|ci| {
                let start = ci * 8192;
                let end = (start + 8192).min(t);
                let mut h = vec![Gf128::ZERO; rom_len];
                for y in start..end {
                    h[trace.mpc[y] as usize] += eq_r_sh[y];
                }
                h
            })
            .reduce(
                || vec![Gf128::ZERO; rom_len],
                |mut a, b| {
                    Gf128::xor_assign_slice(&mut a, &b);
                    a
                },
            );
        let mut sm = Gf128::ZERO;
        let mut sa = Gf128::ZERO;
        for (idx, &w) in hist.iter().enumerate() {
            if !w.is_zero() {
                let (_, mpc_v, af_v) = rom_meta[idx];
                if mpc_v != 0 {
                    sm += w.mul_u64(mpc_v as u64);
                }
                if af_v != 0 {
                    sa += w.mul_u64(af_v as u64);
                }
            }
        }
        (sm, sa)
    } else {
        let nc_h = t.div_ceil(1024);
        (0..nc_h)
            .into_par_iter()
            .map(|ci| {
                let start = ci * 1024;
                let end = (start + 1024).min(t);
                let mut sm = Gf128::ZERO;
                let mut sa = Gf128::ZERO;
                for y in start..end {
                    let ew = eq_r_sh[y];
                    let (_, mpc_v, af_v) = rom_meta[trace.mpc[y] as usize];
                    if mpc_v != 0 {
                        sm += ew.mul_u64(mpc_v as u64);
                    }
                    if af_v != 0 {
                        sa += ew.mul_u64(af_v as u64);
                    }
                }
                (sm, sa)
            })
            .reduce(
                || (Gf128::ZERO, Gf128::ZERO),
                |(a0, a1), (b0, b1)| (a0 + b0, a1 + b1),
            )
    };
    let pc_shift_evals = [v_micro_pc_sh, v_arch_first_sh];
    let (pc_shift_sent, pc_shift_zvs) = if let Some(z) = zk {
        let (sent_v, zvs) = z.blind_wires(&pc_shift_evals, b"pc-shift-evals", transcript);
        let inc_w = inc_eval(&r_pc, &r_sh);
        let sh_rhs = zvs[0].lin.add(&zvs[1].lin.scale(beta_sh)).scale(inc_w);
        z.assert_eq(&sh_final_zv.unwrap().lin, &sh_rhs);
        (sent_v.try_into().unwrap(), Some(zvs))
    } else {
        transcript.absorb_gf128_slice(b"pc-shift-evals", &pc_shift_evals);
        (pc_shift_evals, None)
    };

    (
        SumcheckProof { rounds },
        r_pc,
        pc_cont_evals,
        pc_cont_sent,
        pc_cont_zvs,
        pc_shift_proof,
        r_sh,
        pc_shift_evals,
        pc_shift_sent,
        pc_shift_zvs,
    )
}

/// Prove Virtual Spartan (Dual SIMD R1CS) + Cross-Step PC Continuity & Boundary State!
pub fn prove_virtual_spartan(
    rom: &PreprocessedRom,
    trace: &CompactTrace,
    direct_segs: &[&[u64]; 8],
    bus_aux: Option<&[u64]>,
    r1cs: &DualCpuR1cs,
    transcript: &mut Transcript,
) -> (VirtualSpartanProof, VirtualSpartanClaims) {
    prove_virtual_spartan_with_boundaries(
        rom,
        trace,
        direct_segs,
        bus_aux,
        VirtualSpartanBoundaries {
            init_mpc: rom.entry_mpc,
            final_mpc: rom.halt_mpc,
            next_after_end: None,
            active_pad: None,
        },
        r1cs,
        transcript,
    )
}

/// Prove Virtual Spartan with explicit segment boundary constraints `(init_mpc, final_mpc, next_after_end)`.
pub fn prove_virtual_spartan_with_boundaries(
    rom: &PreprocessedRom,
    trace: &CompactTrace,
    direct_segs: &[&[u64]; 8],
    bus_aux: Option<&[u64]>,
    boundaries: VirtualSpartanBoundaries,
    r1cs: &DualCpuR1cs,
    transcript: &mut Transcript,
) -> (VirtualSpartanProof, VirtualSpartanClaims) {
    let (proof, claims, _zk_opt) = prove_virtual_spartan_with_boundaries_inner(
        rom,
        trace,
        direct_segs,
        bus_aux,
        boundaries,
        r1cs,
        None,
        transcript,
    );
    (proof, claims)
}

/// Prove Virtual Spartan in Zero-Knowledge mode, masking all sumchecks & wire openings in `zk`.
pub(crate) fn prove_virtual_spartan_with_boundaries_zk(
    rom: &PreprocessedRom,
    trace: &CompactTrace,
    direct_segs: &[&[u64]; 8],
    bus_aux: Option<&[u64]>,
    boundaries: VirtualSpartanBoundaries,
    r1cs: &DualCpuR1cs,
    zk: &mut ZkProverCtx,
    transcript: &mut Transcript,
) -> (VirtualSpartanProof, VirtualSpartanClaims, VirtualSpartanZkClaims) {
    let (proof, claims, zk_opt) = prove_virtual_spartan_with_boundaries_inner(
        rom,
        trace,
        direct_segs,
        bus_aux,
        boundaries,
        r1cs,
        Some(zk),
        transcript,
    );
    (proof, claims, zk_opt.unwrap())
}

#[allow(clippy::too_many_arguments)]
fn prove_virtual_spartan_with_boundaries_inner(
    rom: &PreprocessedRom,
    trace: &CompactTrace,
    direct_segs: &[&[u64]; 8],
    bus_aux: Option<&[u64]>,
    boundaries: VirtualSpartanBoundaries,
    r1cs: &DualCpuR1cs,
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (
    VirtualSpartanProof,
    VirtualSpartanClaims,
    Option<VirtualSpartanZkClaims>,
) {
    if let Some(ba) = bus_aux {
        assert_eq!(ba.len(), trace.num_cycles);
    }
    let with_bus_aux = bus_aux.is_some();
    let n = trace.log_cycles;
    let tau_cyc = transcript.challenge_vec(n);
    let tau_row_1 = transcript.challenge_vec(S1_LOG_ROWS);
    let tau_row_2 = transcript.challenge_vec(S2_LOG_ROWS);

    let prof = std::env::var_os("MAGNETAR_PROFILE_VS").is_some();
    // Phase 1A & 1B share `eq_cyc` (dropped right after Phase 1B!).
    let t0 = std::time::Instant::now();
    let eq_cyc = eq_table(&tau_cyc);
    let t1 = std::time::Instant::now();
    let (s1_row_proof, r_row_1, claim_1, claim_1_zv) = prove_s1_row_rounds(
        rom,
        trace,
        direct_segs,
        &eq_cyc,
        &tau_row_1,
        zk.as_deref_mut(),
        transcript,
    );
    let t2 = std::time::Instant::now();
    let (s2_row_proof, r_row_2, claim_2, claim_2_zv) = prove_s2_row_rounds(
        rom,
        trace,
        direct_segs,
        bus_aux,
        &eq_cyc,
        &tau_row_2,
        zk.as_deref_mut(),
        transcript,
    );
    drop(eq_cyc);
    let t3 = std::time::Instant::now();

    // Phase 2: Combined n-round cycle sum-check
    let gamma = transcript.challenge_gf128();
    let comb_claim = claim_1 + gamma * claim_2;
    let comb_claim_lin = if zk.is_some() {
        Some(
            claim_1_zv
                .as_ref()
                .unwrap()
                .lin
                .add(&claim_2_zv.as_ref().unwrap().lin.scale(gamma)),
        )
    } else {
        None
    };
    let (cyc_proof, r_cyc, cyc_evals, cyc_final_zv) = prove_combined_cycle_rounds(
        rom,
        trace,
        direct_segs,
        bus_aux,
        &r_row_1,
        &r_row_2,
        gamma,
        &tau_cyc,
        comb_claim,
        comb_claim_lin.as_ref(),
        zk.as_deref_mut(),
        transcript,
    );
    let (cyc_evals_sent, cyc_zvs) = if let Some(z) = zk.as_deref_mut() {
        let (sent_v, zvs) = z.blind_wires(&cyc_evals, b"vs-cyc-evals", transcript);
        let p1 = z.prove_product(&zvs[0], &zvs[1], transcript);
        let p2 = z.prove_product(&zvs[2], &zvs[3], transcript);
        let rhs = p1
            .lin
            .add(&p2.lin.scale(gamma))
            .add(&zvs[4].lin)
            .scale(eq_eval(&tau_cyc, &r_cyc));
        z.assert_eq(&cyc_final_zv.unwrap().lin, &rhs);
        (sent_v.try_into().unwrap(), Some(zvs))
    } else {
        transcript.absorb_gf128_slice(b"vs-cyc-evals", &cyc_evals);
        (cyc_evals, None)
    };
    let t4 = std::time::Instant::now();

    // Phase 3: Inner witness fold + 6-round bit sum-check
    let alpha_v = transcript.challenge_vec(5);
    let alpha: [Gf128; 5] = alpha_v.try_into().unwrap();
    let (mut m_comb, c_const) =
        eval_combined_base_matrices(r1cs, &r_row_1, &r_row_2, &alpha, gamma, with_bus_aux);
    let mut w_eval = fold_witness_at_r_cyc(rom, trace, direct_segs, bus_aux, &r_cyc);
    let seg15_bits = w_eval[960..1024].to_vec();

    // Run 6 LSB-first rounds on `(m_comb, w_eval)` (len 1024->16 or len 2048->32)
    let mut inner_masker = zk.as_deref_mut().map(|z| {
        let zvs = cyc_zvs.as_ref().unwrap();
        let mut inner_val = c_const;
        let mut inner_lin = ZkLinear::public(c_const);
        for i in 0..5 {
            inner_val += alpha[i] * cyc_evals[i];
            inner_lin.add_scaled_in_place(&zvs[i].lin, alpha[i]);
        }
        inner_lin.simplify();
        z.begin_sumcheck(6, 2, inner_val, &inner_lin, transcript)
    });
    let mut inner_rounds = Vec::with_capacity(6);
    let mut r_bit = Vec::with_capacity(6);
    prove_product2_with_opt_masker(
        &mut m_comb,
        &mut w_eval,
        0,
        6,
        inner_masker.as_mut(),
        &mut inner_rounds,
        &mut r_bit,
        transcript,
    );
    let inner_plain_final = Gf128::dot(&m_comb, &w_eval);
    let inner_final_zv = inner_masker.map(|m| {
        zk.as_deref_mut()
            .unwrap()
            .finish_sumcheck(m, &r_bit, inner_plain_final)
    });
    let inner_bit_proof = SumcheckProof {
        rounds: inner_rounds,
    };

    // Extract the 15 full 64-bit segment evals + split `seg 15` into `bc_flags` (32b) & `ram_addr` (32b)
    // + optional `bus_aux` (`seg 16`, 64b) at `w_eval[16]` + `bc_meta_hi` (`seg 17`, 64b) at `w_eval[17]`.
    let seg_evals: [Gf128; 15] = w_eval[0..15].try_into().unwrap();
    let bc_flags_eval = crate::field::mle_eval(&seg15_bits[0..32], &r_bit[0..5]);
    let ram_addr_eval = crate::field::mle_eval(&seg15_bits[32..64], &r_bit[0..5]);
    let bus_aux_eval = if with_bus_aux { Some(w_eval[16]) } else { None };
    let bc_meta_hi_eval = w_eval[17];

    let (
        seg_evals_sent,
        bc_flags_sent,
        ram_addr_sent,
        bus_aux_sent,
        bc_meta_hi_sent,
        seg_zvs,
        bc_flags_zv,
        ram_addr_zv,
        bus_aux_zv,
        bc_meta_hi_zv,
    ) = if let Some(z) = zk.as_deref_mut() {
        let (s_sent, s_zvs) = z.blind_wires(&seg_evals, b"vs-seg-evals", transcript);
        let (bf_sent, bf_zv) = z.blind_wire(bc_flags_eval, b"vs-bc-flags", transcript);
        let (ra_sent, ra_zv) = z.blind_wire(ram_addr_eval, b"vs-ram-addr", transcript);
        let (ba_sent, ba_zv) = if let Some(ba) = bus_aux_eval {
            let (s, zv) = z.blind_wire(ba, b"vs-bus-aux", transcript);
            (Some(s), Some(zv))
        } else {
            (None, None)
        };
        let (mh_sent, mh_zv) = z.blind_wire(bc_meta_hi_eval, b"vs-bc-meta-hi", transcript);
        let mut expected_inner = s_zvs[0].lin.scale(m_comb[0]);
        for s in 1..15 {
            expected_inner.add_scaled_in_place(&s_zvs[s].lin, m_comb[s]);
        }
        let seg15_lin = bf_zv
            .lin
            .scale(Gf128::ONE + r_bit[5])
            .add(&ra_zv.lin.scale(r_bit[5]));
        expected_inner.add_scaled_in_place(&seg15_lin, m_comb[15]);
        if let Some(ref baz) = ba_zv {
            expected_inner.add_scaled_in_place(&baz.lin, m_comb[16]);
        }
        expected_inner.add_scaled_in_place(&mh_zv.lin, m_comb[17]);
        expected_inner.simplify();
        z.assert_eq(&inner_final_zv.unwrap().lin, &expected_inner);
        (
            s_sent.try_into().unwrap(),
            bf_sent,
            ra_sent,
            ba_sent,
            mh_sent,
            Some(s_zvs),
            Some(bf_zv),
            Some(ra_zv),
            ba_zv,
            Some(mh_zv),
        )
    } else {
        transcript.absorb_gf128_slice(b"vs-seg-evals", &seg_evals);
        transcript.absorb_gf128(b"vs-bc-flags", bc_flags_eval);
        transcript.absorb_gf128(b"vs-ram-addr", ram_addr_eval);
        if let Some(ba) = bus_aux_eval {
            transcript.absorb_gf128(b"vs-bus-aux", ba);
        }
        transcript.absorb_gf128(b"vs-bc-meta-hi", bc_meta_hi_eval);
        (
            seg_evals,
            bc_flags_eval,
            ram_addr_eval,
            bus_aux_eval,
            bc_meta_hi_eval,
            None,
            None,
            None,
            None,
            None,
        )
    };
    let t5 = std::time::Instant::now();

    // Phase 4: Cross-step PC continuity + boundary PC claims
    let (
        pc_cont_proof,
        r_pc,
        pc_cont_evals,
        pc_cont_sent,
        pc_cont_zvs,
        pc_shift_proof,
        r_sh,
        pc_shift_evals,
        pc_shift_sent,
        pc_shift_zvs,
    ) = prove_pc_continuity(
        rom,
        trace,
        direct_segs,
        boundaries.next_after_end,
        boundaries.active_pad,
        zk.as_deref_mut(),
        transcript,
    );
    let r_boundary_bit = transcript.challenge_vec(5);
    let t6 = std::time::Instant::now();
    if prof {
        eprintln!(
            "    [vs] eq={:.2}ms s1={:.2}ms s2={:.2}ms cyc={:.2}ms inner={:.2}ms pc={:.2}ms",
            (t1 - t0).as_secs_f64() * 1e3,
            (t2 - t1).as_secs_f64() * 1e3,
            (t3 - t2).as_secs_f64() * 1e3,
            (t4 - t3).as_secs_f64() * 1e3,
            (t5 - t4).as_secs_f64() * 1e3,
            (t6 - t5).as_secs_f64() * 1e3,
        );
    }

    let (_, c32) = pack32_point_and_scale();
    let c32_inv = c32.inv().unwrap();

    let init_mpc_pub = mle_u32_bits(boundaries.init_mpc, &r_boundary_bit);
    let final_mpc_pub = mle_u32_bits(boundaries.final_mpc, &r_boundary_bit);
    let final_mpc_cycle = boundaries
        .active_pad
        .map_or(trace.num_cycles - 1, |(a, _)| a - 1);
    let pad_mpc_pub = boundaries
        .active_pad
        .map(|(a, hm)| (a, mle_u32_bits(hm, &r_boundary_bit)));

    let zk_claims = if let Some(s_zvs) = seg_zvs {
        let pc_c = pc_cont_zvs.unwrap();
        let pc_s = pc_shift_zvs.unwrap();
        Some(VirtualSpartanZkClaims {
            r_bit: r_bit.clone(),
            r_cyc: r_cyc.clone(),
            direct_seg_evals: core::array::from_fn(|s| s_zvs[s].lin.clone()),
            reg_rs1: s_zvs[8].lin.clone(),
            reg_rs2: s_zvs[9].lin.clone(),
            reg_rd: s_zvs[10].lin.clone(),
            ram_old: s_zvs[11].lin.clone(),
            shift_out: s_zvs[12].lin.clone(),
            bc_imm: s_zvs[13].lin.clone(),
            bc_meta_lo: s_zvs[14].lin.clone(),
            bc_meta_hi: bc_meta_hi_zv.unwrap().lin,
            bc_flags: bc_flags_zv.unwrap().lin,
            ram_addr: ram_addr_zv.unwrap().lin,
            bus_aux: bus_aux_zv.map(|v| v.lin),
            r_pc: r_pc.clone(),
            ctrl_next_mpc_claim: pc_c[1].lin.scale(c32_inv),
            ctrl_jalr_tgt_claim: pc_c[2].lin.scale(c32_inv),
            pc_is_jalr_claim: pc_c[0].lin.clone(),
            r_sh: r_sh.clone(),
            sh_micro_pc_claim: pc_s[0].lin.scale(c32_inv),
            sh_arch_first_claim: pc_s[1].lin.scale(c32_inv),
            r_boundary_bit: r_boundary_bit.clone(),
            init_mpc_claim: ZkLinear::public(init_mpc_pub),
            final_mpc_cycle,
            final_mpc_claim: ZkLinear::public(final_mpc_pub),
            pad_mpc_claim: pad_mpc_pub.map(|(a, v)| (a, ZkLinear::public(v))),
        })
    } else {
        None
    };

    let claims = VirtualSpartanClaims {
        r_bit,
        r_cyc,
        direct_seg_evals: seg_evals[0..8].try_into().unwrap(),
        reg_rs1: seg_evals[8],
        reg_rs2: seg_evals[9],
        reg_rd: seg_evals[10],
        ram_old: seg_evals[11],
        shift_out: seg_evals[12],
        bc_imm: seg_evals[13],
        bc_meta_lo: seg_evals[14],
        bc_meta_hi: bc_meta_hi_eval,
        bc_flags: bc_flags_eval,
        ram_addr: ram_addr_eval,
        bus_aux: bus_aux_eval,
        r_pc,
        ctrl_next_mpc_claim: pc_cont_evals[1] * c32_inv,
        ctrl_jalr_tgt_claim: pc_cont_evals[2] * c32_inv,
        pc_is_jalr_claim: pc_cont_evals[0],
        r_sh,
        sh_micro_pc_claim: pc_shift_evals[0] * c32_inv,
        sh_arch_first_claim: pc_shift_evals[1] * c32_inv,
        init_mpc_claim: init_mpc_pub,
        final_mpc_cycle,
        final_mpc_claim: final_mpc_pub,
        pad_mpc_claim: pad_mpc_pub,
        r_boundary_bit,
    };

    let proof = VirtualSpartanProof {
        s1_row_proof,
        s2_row_proof,
        cyc_proof,
        cyc_evals: cyc_evals_sent,
        inner_bit_proof,
        seg_evals: seg_evals_sent,
        bc_flags_eval: bc_flags_sent,
        ram_addr_eval: ram_addr_sent,
        bus_aux_eval: bus_aux_sent,
        bc_meta_hi_eval: bc_meta_hi_sent,
        pc_cont_proof,
        pc_cont_evals: pc_cont_sent,
        pc_shift_proof,
        pc_shift_evals: pc_shift_sent,
    };

    (proof, claims, zk_claims)
}

/// Statement-only verifier for Virtual Spartan + Cross-Step PC Continuity!
pub fn verify_virtual_spartan(
    rom_base: u64,
    ram_base: u64,
    entry_mpc: u32,
    halt_mpc: u32,
    log_cycles: usize,
    expect_bus_aux: bool,
    r1cs: Option<&DualCpuR1cs>,
    proof: &VirtualSpartanProof,
    transcript: &mut Transcript,
) -> Result<VirtualSpartanClaims, VirtualSpartanError> {
    verify_virtual_spartan_with_boundaries(
        rom_base,
        ram_base,
        VirtualSpartanBoundaries {
            init_mpc: entry_mpc,
            final_mpc: halt_mpc,
            next_after_end: None,
            active_pad: None,
        },
        log_cycles,
        expect_bus_aux,
        r1cs,
        proof,
        transcript,
    )
}

/// Statement-only verifier for Virtual Spartan with explicit segment boundary constraints.
pub fn verify_virtual_spartan_with_boundaries(
    rom_base: u64,
    ram_base: u64,
    boundaries: VirtualSpartanBoundaries,
    log_cycles: usize,
    expect_bus_aux: bool,
    r1cs: Option<&DualCpuR1cs>,
    proof: &VirtualSpartanProof,
    transcript: &mut Transcript,
) -> Result<VirtualSpartanClaims, VirtualSpartanError> {
    let (claims_opt, _zk_opt) = verify_virtual_spartan_with_boundaries_inner(
        rom_base,
        ram_base,
        boundaries,
        log_cycles,
        expect_bus_aux,
        r1cs,
        proof,
        None,
        transcript,
    )?;
    Ok(claims_opt.unwrap())
}

/// Statement-only Zero-Knowledge verifier for Virtual Spartan + PC Continuity.
pub(crate) fn verify_virtual_spartan_with_boundaries_zk(
    rom_base: u64,
    ram_base: u64,
    boundaries: VirtualSpartanBoundaries,
    log_cycles: usize,
    expect_bus_aux: bool,
    r1cs: Option<&DualCpuR1cs>,
    proof: &VirtualSpartanProof,
    zk: &mut ZkVerifierCtx<'_>,
    transcript: &mut Transcript,
) -> Result<VirtualSpartanZkClaims, VirtualSpartanError> {
    let (_claims_opt, zk_opt) = verify_virtual_spartan_with_boundaries_inner(
        rom_base,
        ram_base,
        boundaries,
        log_cycles,
        expect_bus_aux,
        r1cs,
        proof,
        Some(zk),
        transcript,
    )?;
    Ok(zk_opt.unwrap())
}

#[allow(clippy::too_many_arguments)]
fn verify_virtual_spartan_with_boundaries_inner(
    rom_base: u64,
    ram_base: u64,
    boundaries: VirtualSpartanBoundaries,
    log_cycles: usize,
    expect_bus_aux: bool,
    r1cs: Option<&DualCpuR1cs>,
    proof: &VirtualSpartanProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    transcript: &mut Transcript,
) -> Result<(Option<VirtualSpartanClaims>, Option<VirtualSpartanZkClaims>), VirtualSpartanError> {
    if log_cycles == 0 || log_cycles > 30 {
        return Err(VirtualSpartanError::Verify("log_cycles out of valid range"));
    }
    if proof.bus_aux_eval.is_some() != expect_bus_aux {
        return Err(VirtualSpartanError::Verify(
            "bus_aux presence mismatch with public ROM",
        ));
    }
    let owned_r1cs;
    let r1cs = match r1cs {
        Some(r) => {
            if r.rom_base != rom_base || r.ram_base != ram_base {
                return Err(VirtualSpartanError::Verify(
                    "cached DualCpuR1cs base address mismatch",
                ));
            }
            r
        }
        None => {
            owned_r1cs = cached_dual_cpu_r1cs(rom_base, ram_base);
            owned_r1cs.as_ref()
        }
    };

    let n = log_cycles;
    let t = 1usize << n;
    if let Some((a, _)) = boundaries.active_pad {
        if a == 0 || a >= t || boundaries.next_after_end.is_none() {
            return Err(VirtualSpartanError::Verify(
                "invalid active_pad boundary parameters",
            ));
        }
    }
    let tau_cyc = transcript.challenge_vec(n);
    let tau_row_1 = transcript.challenge_vec(S1_LOG_ROWS);
    let tau_row_2 = transcript.challenge_vec(S2_LOG_ROWS);

    // Phase 1A & 1B: s1 (7) and s2 (6) row sumchecks
    let (r_row_1, s1_final, claim_1_lin) = if let Some(z) = zk.as_deref_mut() {
        let (r1, flin) = z
            .verify_sumcheck(
                &proof.s1_row_proof,
                &ZkLinear::zero(),
                S1_LOG_ROWS,
                3,
                transcript,
            )
            .map_err(VirtualSpartanError::Verify)?;
        let eq1_inv = eq_eval(&tau_row_1, &r1)
            .inv()
            .ok_or(VirtualSpartanError::Verify("zero eq(tau_row_1, r_row_1)"))?;
        (r1, Gf128::ZERO, Some(flin.scale(eq1_inv)))
    } else {
        let (r1, s1_f) = verify_sumcheck(
            &proof.s1_row_proof,
            Gf128::ZERO,
            S1_LOG_ROWS,
            3,
            transcript,
        )
        .ok_or(VirtualSpartanError::Verify("s1 row sumcheck failed"))?;
        let eq1_inv = eq_eval(&tau_row_1, &r1)
            .inv()
            .ok_or(VirtualSpartanError::Verify("zero eq(tau_row_1, r_row_1)"))?;
        (r1, s1_f * eq1_inv, None)
    };

    let (r_row_2, s2_final, claim_2_lin) = if let Some(z) = zk.as_deref_mut() {
        let (r2, flin) = z
            .verify_sumcheck(
                &proof.s2_row_proof,
                &ZkLinear::zero(),
                S2_LOG_ROWS,
                3,
                transcript,
            )
            .map_err(VirtualSpartanError::Verify)?;
        let eq2_inv = eq_eval(&tau_row_2, &r2)
            .inv()
            .ok_or(VirtualSpartanError::Verify("zero eq(tau_row_2, r_row_2)"))?;
        (r2, Gf128::ZERO, Some(flin.scale(eq2_inv)))
    } else {
        let (r2, s2_f) = verify_sumcheck(
            &proof.s2_row_proof,
            Gf128::ZERO,
            S2_LOG_ROWS,
            3,
            transcript,
        )
        .ok_or(VirtualSpartanError::Verify("s2 row sumcheck failed"))?;
        let eq2_inv = eq_eval(&tau_row_2, &r2)
            .inv()
            .ok_or(VirtualSpartanError::Verify("zero eq(tau_row_2, r_row_2)"))?;
        (r2, s2_f * eq2_inv, None)
    };

    // Phase 2: Combined n-round cycle sum-check
    let gamma = transcript.challenge_gf128();
    let (r_cyc, cyc_lins) = if let Some(z) = zk.as_deref_mut() {
        let comb_lin = claim_1_lin
            .unwrap()
            .add(&claim_2_lin.unwrap().scale(gamma));
        let (rc, cyc_final_lin) = z
            .verify_sumcheck(&proof.cyc_proof, &comb_lin, n, 3, transcript)
            .map_err(VirtualSpartanError::Verify)?;
        let clins = z
            .unblind_wires(&proof.cyc_evals, b"vs-cyc-evals", transcript)
            .map_err(VirtualSpartanError::Verify)?;
        let p1 = z
            .verify_product(&clins[0], &clins[1], transcript)
            .map_err(VirtualSpartanError::Verify)?;
        let p2 = z
            .verify_product(&clins[2], &clins[3], transcript)
            .map_err(VirtualSpartanError::Verify)?;
        let expected_lin = p1
            .add(&p2.scale(gamma))
            .add(&clins[4])
            .scale(eq_eval(&tau_cyc, &rc));
        z.assert_eq(&cyc_final_lin, &expected_lin);
        (rc, Some(clins))
    } else {
        let comb_claim = s1_final + gamma * s2_final;
        let (rc, cyc_final) = verify_sumcheck(&proof.cyc_proof, comb_claim, n, 3, transcript)
            .ok_or(VirtualSpartanError::Verify("cycle sumcheck failed"))?;
        let [va1, vb1, va2, vb2, vc_comb] = proof.cyc_evals;
        let expected_cyc =
            eq_eval(&tau_cyc, &rc) * (va1 * vb1 + gamma * (va2 * vb2) + vc_comb);
        if cyc_final != expected_cyc {
            return Err(VirtualSpartanError::Verify("cycle sumcheck final mismatch"));
        }
        transcript.absorb_gf128_slice(b"vs-cyc-evals", &proof.cyc_evals);
        (rc, None)
    };

    // Phase 3: 6-round bit inner sum-check
    let alpha_v = transcript.challenge_vec(5);
    let alpha: [Gf128; 5] = alpha_v.try_into().unwrap();
    let (mut m_comb, c_const) =
        eval_combined_base_matrices(r1cs, &r_row_1, &r_row_2, &alpha, gamma, expect_bus_aux);

    let (r_bit, seg_lins, bf_lin, ra_lin, ba_lin, mh_lin) = if let Some(z) = zk.as_deref_mut() {
        let clins = cyc_lins.unwrap();
        let mut inner_lin = ZkLinear::public(c_const);
        for i in 0..5 {
            inner_lin.add_scaled_in_place(&clins[i], alpha[i]);
        }
        inner_lin.simplify();
        let (rb, inner_final_lin) = z
            .verify_sumcheck(&proof.inner_bit_proof, &inner_lin, 6, 2, transcript)
            .map_err(VirtualSpartanError::Verify)?;
        for &r in &rb {
            fold_lsb_in_place(&mut m_comb, r);
        }
        let slins = z
            .unblind_wires(&proof.seg_evals, b"vs-seg-evals", transcript)
            .map_err(VirtualSpartanError::Verify)?;
        let bf = z
            .unblind_wire(proof.bc_flags_eval, b"vs-bc-flags", transcript)
            .map_err(VirtualSpartanError::Verify)?;
        let ra = z
            .unblind_wire(proof.ram_addr_eval, b"vs-ram-addr", transcript)
            .map_err(VirtualSpartanError::Verify)?;
        let ba = proof
            .bus_aux_eval
            .map(|v| z.unblind_wire(v, b"vs-bus-aux", transcript))
            .transpose()
            .map_err(VirtualSpartanError::Verify)?;
        let mh = z
            .unblind_wire(proof.bc_meta_hi_eval, b"vs-bc-meta-hi", transcript)
            .map_err(VirtualSpartanError::Verify)?;

        let mut expected_lin = slins[0].scale(m_comb[0]);
        for s in 1..15 {
            expected_lin.add_scaled_in_place(&slins[s], m_comb[s]);
        }
        let seg15_lin = bf.scale(Gf128::ONE + rb[5]).add(&ra.scale(rb[5]));
        expected_lin.add_scaled_in_place(&seg15_lin, m_comb[15]);
        if let Some(ref b) = ba {
            expected_lin.add_scaled_in_place(b, m_comb[16]);
        }
        expected_lin.add_scaled_in_place(&mh, m_comb[17]);
        expected_lin.simplify();
        z.assert_eq(&inner_final_lin, &expected_lin);
        (rb, Some(slins), Some(bf), Some(ra), ba, Some(mh))
    } else {
        let mut inner_claim = c_const;
        for i in 0..5 {
            inner_claim += alpha[i] * proof.cyc_evals[i];
        }
        let (rb, inner_final) =
            verify_sumcheck(&proof.inner_bit_proof, inner_claim, 6, 2, transcript)
                .ok_or(VirtualSpartanError::Verify("inner bit sumcheck failed"))?;
        for &r in &rb {
            fold_lsb_in_place(&mut m_comb, r);
        }
        let seg15_eval =
            (Gf128::ONE + rb[5]) * proof.bc_flags_eval + rb[5] * proof.ram_addr_eval;
        let mut expected_inner = m_comb[15] * seg15_eval;
        for s in 0..15 {
            expected_inner += m_comb[s] * proof.seg_evals[s];
        }
        if let Some(ba) = proof.bus_aux_eval {
            expected_inner += m_comb[16] * ba;
        }
        expected_inner += m_comb[17] * proof.bc_meta_hi_eval;
        if inner_final != expected_inner {
            return Err(VirtualSpartanError::Verify(
                "inner bit sumcheck final mismatch",
            ));
        }
        transcript.absorb_gf128_slice(b"vs-seg-evals", &proof.seg_evals);
        transcript.absorb_gf128(b"vs-bc-flags", proof.bc_flags_eval);
        transcript.absorb_gf128(b"vs-ram-addr", proof.ram_addr_eval);
        if let Some(ba) = proof.bus_aux_eval {
            transcript.absorb_gf128(b"vs-bus-aux", ba);
        }
        transcript.absorb_gf128(b"vs-bc-meta-hi", proof.bc_meta_hi_eval);
        (rb, None, None, None, None, None)
    };

    // Phase 4: Cross-step PC continuity + shift sum-check
    let tau_pc = transcript.challenge_vec(n);
    let compute_pc_weights = |r_pc: &[Gf128]| {
        if let Some((end_sm, end_sa)) = boundaries.next_after_end {
            let eq_last = eq_eval_bool(r_pc, t - 1);
            if let Some((a, halt_mpc)) = boundaries.active_pad {
                let eq_cut = eq_eval_bool(r_pc, a - 1);
                (
                    eq_eval(&tau_pc, r_pc),
                    eq_cut.mul_u64((end_sm ^ halt_mpc) as u64) + eq_last.mul_u64(halt_mpc as u64),
                    eq_cut.mul_u64(end_sa as u64),
                )
            } else {
                (
                    eq_eval(&tau_pc, r_pc),
                    eq_last.mul_u64(end_sm as u64),
                    eq_last.mul_u64(end_sa as u64),
                )
            }
        } else {
            (
                eq_eval(&tau_pc, r_pc)
                    + eq_eval_bool(&tau_pc, t - 1) * eq_eval_bool(r_pc, t - 1),
                Gf128::ZERO,
                Gf128::ZERO,
            )
        }
    };

    let (r_pc, pc_cont_lins, r_sh, pc_shift_lins) = if let Some(z) = zk.as_deref_mut() {
        let (rpc, pc_final_lin) = z
            .verify_sumcheck(&proof.pc_cont_proof, &ZkLinear::zero(), n, 3, transcript)
            .map_err(VirtualSpartanError::Verify)?;
        let pclins = z
            .unblind_wires(&proof.pc_cont_evals, b"pc-cont-evals", transcript)
            .map_err(VirtualSpartanError::Verify)?;
        let (w_pc_eval, end_sm_term, end_sa_term) = compute_pc_weights(&rpc);
        let d0_lin = pclins[1].add(&pclins[3]).add_public(end_sm_term);
        let d1_lin = pclins[2]
            .add(&pclins[4])
            .add_public(Gf128(1u128 << 31) + end_sa_term);
        let d_sum_lin = d0_lin.add(&d1_lin);
        let mul_lin = z
            .verify_product(&pclins[0], &d_sum_lin, transcript)
            .map_err(VirtualSpartanError::Verify)?;
        z.assert_eq(&pc_final_lin, &d0_lin.add(&mul_lin).scale(w_pc_eval));

        let beta_sh = transcript.challenge_gf128();
        let shift_claim_lin = pclins[3].add(&pclins[4].scale(beta_sh));
        let (rsh, shift_final_lin) = z
            .verify_sumcheck(&proof.pc_shift_proof, &shift_claim_lin, n, 2, transcript)
            .map_err(VirtualSpartanError::Verify)?;
        let pslins = z
            .unblind_wires(&proof.pc_shift_evals, b"pc-shift-evals", transcript)
            .map_err(VirtualSpartanError::Verify)?;
        let expected_sh = pslins[0]
            .add(&pslins[1].scale(beta_sh))
            .scale(inc_eval(&rpc, &rsh));
        z.assert_eq(&shift_final_lin, &expected_sh);
        (rpc, Some(pclins), rsh, Some(pslins))
    } else {
        let (rpc, pc_final) =
            verify_sumcheck(&proof.pc_cont_proof, Gf128::ZERO, n, 3, transcript)
                .ok_or(VirtualSpartanError::Verify("pc continuity sumcheck failed"))?;
        let [v_is_jalr, v_next_mpc, v_jalr_tgt, v_sh_mpc, v_sh_af] = proof.pc_cont_evals;
        let (w_pc_eval, end_sm_term, end_sa_term) = compute_pc_weights(&rpc);
        let d0_eval = v_next_mpc + v_sh_mpc + end_sm_term;
        let d1_eval = v_jalr_tgt + Gf128(1u128 << 31) + v_sh_af + end_sa_term;
        let expected_pc = w_pc_eval * (d0_eval + v_is_jalr * (d0_eval + d1_eval));
        if pc_final != expected_pc {
            return Err(VirtualSpartanError::Verify(
                "pc continuity final check failed",
            ));
        }
        transcript.absorb_gf128_slice(b"pc-cont-evals", &proof.pc_cont_evals);

        let beta_sh = transcript.challenge_gf128();
        let shift_claim = v_sh_mpc + beta_sh * v_sh_af;
        let (rsh, shift_final) =
            verify_sumcheck(&proof.pc_shift_proof, shift_claim, n, 2, transcript)
                .ok_or(VirtualSpartanError::Verify("pc shift sumcheck failed"))?;
        let [v_micro_pc_sh, v_arch_first_sh] = proof.pc_shift_evals;
        let expected_shift = inc_eval(&rpc, &rsh) * (v_micro_pc_sh + beta_sh * v_arch_first_sh);
        if shift_final != expected_shift {
            return Err(VirtualSpartanError::Verify("pc shift final check failed"));
        }
        transcript.absorb_gf128_slice(b"pc-shift-evals", &proof.pc_shift_evals);
        (rpc, None, rsh, None)
    };

    let r_boundary_bit = transcript.challenge_vec(5);
    let (_, c32) = pack32_point_and_scale();
    let c32_inv = c32.inv().unwrap();
    let init_mpc_pub = mle_u32_bits(boundaries.init_mpc, &r_boundary_bit);
    let final_mpc_pub = mle_u32_bits(boundaries.final_mpc, &r_boundary_bit);
    let final_mpc_cycle = boundaries.active_pad.map_or(t - 1, |(a, _)| a - 1);
    let pad_mpc_pub = boundaries
        .active_pad
        .map(|(a, hm)| (a, mle_u32_bits(hm, &r_boundary_bit)));

    if let Some(slins) = seg_lins {
        let pclins = pc_cont_lins.unwrap();
        let pslins = pc_shift_lins.unwrap();
        let zk_claims = VirtualSpartanZkClaims {
            r_bit,
            r_cyc,
            direct_seg_evals: core::array::from_fn(|s| slins[s].clone()),
            reg_rs1: slins[8].clone(),
            reg_rs2: slins[9].clone(),
            reg_rd: slins[10].clone(),
            ram_old: slins[11].clone(),
            shift_out: slins[12].clone(),
            bc_imm: slins[13].clone(),
            bc_meta_lo: slins[14].clone(),
            bc_meta_hi: mh_lin.unwrap(),
            bc_flags: bf_lin.unwrap(),
            ram_addr: ra_lin.unwrap(),
            bus_aux: ba_lin,
            r_pc,
            ctrl_next_mpc_claim: pclins[1].scale(c32_inv),
            ctrl_jalr_tgt_claim: pclins[2].scale(c32_inv),
            pc_is_jalr_claim: pclins[0].clone(),
            r_sh,
            sh_micro_pc_claim: pslins[0].scale(c32_inv),
            sh_arch_first_claim: pslins[1].scale(c32_inv),
            r_boundary_bit,
            init_mpc_claim: ZkLinear::public(init_mpc_pub),
            final_mpc_cycle,
            final_mpc_claim: ZkLinear::public(final_mpc_pub),
            pad_mpc_claim: pad_mpc_pub.map(|(a, v)| (a, ZkLinear::public(v))),
        };
        Ok((None, Some(zk_claims)))
    } else {
        let claims = VirtualSpartanClaims {
            r_bit,
            r_cyc,
            direct_seg_evals: proof.seg_evals[0..8].try_into().unwrap(),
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
            ctrl_next_mpc_claim: proof.pc_cont_evals[1] * c32_inv,
            ctrl_jalr_tgt_claim: proof.pc_cont_evals[2] * c32_inv,
            pc_is_jalr_claim: proof.pc_cont_evals[0],
            r_sh,
            sh_micro_pc_claim: proof.pc_shift_evals[0] * c32_inv,
            sh_arch_first_claim: proof.pc_shift_evals[1] * c32_inv,
            init_mpc_claim: init_mpc_pub,
            final_mpc_cycle,
            final_mpc_claim: final_mpc_pub,
            pad_mpc_claim: pad_mpc_pub,
            r_boundary_bit,
        };
        Ok((Some(claims), None))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::mle_eval;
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

    fn eval_bit_array(words: &[u64], r_bit: &[Gf128], r_cyc: &[Gf128]) -> Gf128 {
        let eq_c = eq_table(r_cyc);
        let eq_b = eq_table(r_bit);
        let bits = eq_b.len();
        let mut bit_sums = vec![Gf128::ZERO; bits];
        for (j, &w) in words.iter().enumerate() {
            let ew = eq_c[j];
            for b in 0..bits {
                if ((w >> b) & 1) != 0 {
                    bit_sums[b] += ew;
                }
            }
        }
        mle_eval(&bit_sums, r_bit)
    }

    #[test]
    fn virtual_spartan_prove_verify_and_tamper() {
        let ram_base = 0x1000_0000u64;
        let rom_base = 0x1000u64;
        let prog = vec![
            enc(Op::Lui, 10, 0, 0, 0x1000_0000, 0),
            enc(Op::Addi, 1, 0, 0, -5, 0),
            enc(Op::Addi, 2, 0, 0, 17, 0),
            enc(Op::Add, 3, 1, 2, 0, 0),
            enc(Op::Sll, 4, 2, 3, 0, 0),
            enc(Op::Sb, 0, 10, 2, 3, 0),
            enc(Op::Lb, 5, 10, 0, 3, 0),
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
            max_cycles: 256,
        };
        let rom = preprocess_rv64i(&image, &config, 16).unwrap();
        let trace = execute_compact(&rom, &[], 64).unwrap();
        let r1cs = build_dual_cpu_r1cs(rom.rom_base, rom.ram_base);

        // Materialize the 8 Direct segments (`T` words each)
        let mut direct_vecs: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; trace.num_cycles]).collect();
        for cyc in 0..trace.num_cycles {
            let w = cycle_witness_words(&rom, &trace, cyc);
            for s in 0..8 {
                direct_vecs[s][cyc] = w[s];
            }
        }
        let direct_refs: [&[u64]; 8] = [
            &direct_vecs[0],
            &direct_vecs[1],
            &direct_vecs[2],
            &direct_vecs[3],
            &direct_vecs[4],
            &direct_vecs[5],
            &direct_vecs[6],
            &direct_vecs[7],
        ];

        // 1. Honest prove + statement-only verify
        let mut pt = Transcript::new(b"vs-test");
        let (proof, p_claims) =
            prove_virtual_spartan(&rom, &trace, &direct_refs, None, &r1cs, &mut pt);

        let mut vt = Transcript::new(b"vs-test");
        let v_claims = verify_virtual_spartan(
            rom.rom_base,
            rom.ram_base,
            rom.entry_mpc,
            rom.halt_mpc,
            trace.log_cycles,
            false,
            Some(&r1cs),
            &proof,
            &mut vt,
        )
        .expect("honest Virtual Spartan must verify");

        assert_eq!(p_claims, v_claims);
        assert_eq!(pt.challenge_gf128(), vt.challenge_gf128());

        // 2. Check that EVERY emitted claim matches direct MLE evaluation of the trace!
        for s in 0..8 {
            assert_eq!(
                v_claims.direct_seg_evals[s],
                eval_bit_array(direct_refs[s], &v_claims.r_bit, &v_claims.r_cyc),
                "direct seg {s} claim mismatch"
            );
        }
        assert_eq!(
            v_claims.reg_rs1,
            eval_bit_array(&trace.rs1_val, &v_claims.r_bit, &v_claims.r_cyc)
        );
        assert_eq!(
            v_claims.reg_rd,
            eval_bit_array(&trace.rd_val, &v_claims.r_bit, &v_claims.r_cyc)
        );
        assert_eq!(
            v_claims.ram_old,
            eval_bit_array(&trace.ram_old, &v_claims.r_bit, &v_claims.r_cyc)
        );
        let ram_addr_u64: Vec<u64> = trace.ram_addr.iter().map(|&a| a as u64).collect();
        assert_eq!(
            v_claims.ram_addr,
            eval_bit_array(&ram_addr_u64, &v_claims.r_bit[0..5], &v_claims.r_cyc)
        );

        // Verify R_PACK32 bit-level claims on `seg 7` (`ctrl_pc`), `bc_meta_lo`, and `bc_meta_hi`!
        let (r_p32, _) = pack32_point_and_scale();
        let mut pt_lo = r_p32.to_vec();
        pt_lo.push(Gf128::ZERO);
        assert_eq!(
            v_claims.ctrl_next_mpc_claim,
            eval_bit_array(direct_refs[7], &pt_lo, &v_claims.r_pc)
        );
        let mut pt_hi = r_p32.to_vec();
        pt_hi.push(Gf128::ONE);
        assert_eq!(
            v_claims.ctrl_jalr_tgt_claim,
            eval_bit_array(direct_refs[7], &pt_hi, &v_claims.r_pc)
        );
        let bc_meta_lo_words: Vec<u64> = trace
            .mpc
            .iter()
            .map(|&m| rom.entries[m as usize].meta_lo_word())
            .collect();
        let bc_meta_hi_words: Vec<u64> = trace
            .mpc
            .iter()
            .map(|&m| rom.entries[m as usize].meta_hi_word())
            .collect();
        assert_eq!(
            v_claims.bc_meta_lo,
            eval_bit_array(&bc_meta_lo_words, &v_claims.r_bit, &v_claims.r_cyc)
        );
        assert_eq!(
            v_claims.bc_meta_hi,
            eval_bit_array(&bc_meta_hi_words, &v_claims.r_bit, &v_claims.r_cyc)
        );
        assert_eq!(
            v_claims.sh_micro_pc_claim,
            eval_bit_array(&bc_meta_lo_words, &pt_lo, &v_claims.r_sh)
        );
        assert_eq!(
            v_claims.sh_arch_first_claim,
            eval_bit_array(&bc_meta_hi_words, &pt_hi, &v_claims.r_sh)
        );

        // 3. Tamper tests: corrupting s1, s2, or PC continuity MUST FAIL!
        // (a) Corrupt `and_out` (violates `s1`)
        let mut bad_direct = direct_vecs.clone();
        bad_direct[3][2] ^= 1;
        let bad_refs: [&[u64]; 8] = [
            &bad_direct[0],
            &bad_direct[1],
            &bad_direct[2],
            &bad_direct[3],
            &bad_direct[4],
            &bad_direct[5],
            &bad_direct[6],
            &bad_direct[7],
        ];
        let mut pt_bad = Transcript::new(b"vs-bad-s1");
        let (bad_proof, _) =
            prove_virtual_spartan(&rom, &trace, &bad_refs, None, &r1cs, &mut pt_bad);
        let mut vt_bad = Transcript::new(b"vs-bad-s1");
        assert!(verify_virtual_spartan(
            rom.rom_base,
            rom.ram_base,
            rom.entry_mpc,
            rom.halt_mpc,
            trace.log_cycles,
            false,
            Some(&r1cs),
            &bad_proof,
            &mut vt_bad,
        )
        .is_err());

        // (b) Corrupt `ctrl_pc` `next_mpc` (violates `s2` AND PC continuity)
        let mut bad_direct2 = direct_vecs.clone();
        bad_direct2[7][0] ^= 1;
        let bad_refs2: [&[u64]; 8] = [
            &bad_direct2[0],
            &bad_direct2[1],
            &bad_direct2[2],
            &bad_direct2[3],
            &bad_direct2[4],
            &bad_direct2[5],
            &bad_direct2[6],
            &bad_direct2[7],
        ];
        let mut pt_bad2 = Transcript::new(b"vs-bad-s2");
        let (bad_proof2, _) =
            prove_virtual_spartan(&rom, &trace, &bad_refs2, None, &r1cs, &mut pt_bad2);
        let mut vt_bad2 = Transcript::new(b"vs-bad-s2");
        assert!(verify_virtual_spartan(
            rom.rom_base,
            rom.ram_base,
            rom.entry_mpc,
            rom.halt_mpc,
            trace.log_cycles,
            false,
            Some(&r1cs),
            &bad_proof2,
            &mut vt_bad2,
        )
        .is_err());
    }

    #[test]
    fn virtual_spartan_rv64im_bus_aux_roundtrip() {
        let ram_base = 0x1000_0000u64;
        let rom_base = 0x1000u64;
        let prog = vec![
            enc(Op::Addi, 1, 0, 0, -19, 0),
            enc(Op::Addi, 2, 0, 0, 11, 0),
            enc(Op::Mul, 3, 1, 2, 0, 0),
            enc(Op::Div, 4, 1, 2, 0, 0),
            enc(Op::Remu, 5, 1, 2, 0, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];
        let image = ProgramImage::new(rom_base, prog);
        let config = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1 << 19,
            stack_top: ram_base + (1 << 19),
            max_cycles: 64,
        };
        let rom = preprocess_rv64i(&image, &config, 16).unwrap();
        assert!(rom.uses_muldiv());
        let trace = execute_compact(&rom, &[], 32).unwrap();
        let r1cs = build_dual_cpu_r1cs(rom.rom_base, rom.ram_base);

        let mut direct_vecs: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; trace.num_cycles]).collect();
        let mut bus_aux = vec![0u64; trace.num_cycles];
        for cyc in 0..trace.num_cycles {
            let w = cycle_witness_words(&rom, &trace, cyc);
            for s in 0..8 {
                direct_vecs[s][cyc] = w[s];
            }
            if (rom.entries[trace.mpc[cyc] as usize].flags & (1u32 << crate::rv64i::F_RD_MULDIV)) != 0 {
                bus_aux[cyc] = trace.rd_val[cyc];
            }
        }
        let direct_refs: [&[u64]; 8] = [
            &direct_vecs[0],
            &direct_vecs[1],
            &direct_vecs[2],
            &direct_vecs[3],
            &direct_vecs[4],
            &direct_vecs[5],
            &direct_vecs[6],
            &direct_vecs[7],
        ];

        let mut pt = Transcript::new(b"vs-rv64im");
        let (proof, p_claims) =
            prove_virtual_spartan(&rom, &trace, &direct_refs, Some(&bus_aux), &r1cs, &mut pt);
        let mut vt = Transcript::new(b"vs-rv64im");
        let v_claims = verify_virtual_spartan(
            rom.rom_base,
            rom.ram_base,
            rom.entry_mpc,
            rom.halt_mpc,
            trace.log_cycles,
            true,
            Some(&r1cs),
            &proof,
            &mut vt,
        )
        .expect("honest RV64IM Virtual Spartan must verify");
        assert_eq!(p_claims, v_claims);
        assert_eq!(
            v_claims.bus_aux.unwrap(),
            eval_bit_array(&bus_aux, &v_claims.r_bit, &v_claims.r_cyc)
        );

        // Corrupting `bus_aux` must fail Row 57!
        let mut bad_bus_aux = bus_aux.clone();
        bad_bus_aux[2] ^= 1;
        let mut pt_bad = Transcript::new(b"vs-rv64im-bad");
        let (bad_proof, _) = prove_virtual_spartan(
            &rom,
            &trace,
            &direct_refs,
            Some(&bad_bus_aux),
            &r1cs,
            &mut pt_bad,
        );
        let mut vt_bad = Transcript::new(b"vs-rv64im-bad");
        assert!(verify_virtual_spartan(
            rom.rom_base,
            rom.ram_base,
            rom.entry_mpc,
            rom.halt_mpc,
            trace.log_cycles,
            true,
            Some(&r1cs),
            &bad_proof,
            &mut vt_bad,
        )
        .is_err());
    }

    #[test]
    fn virtual_spartan_zk_roundtrip_and_tamper() {
        use crate::rng::ZkRng;
        let ram_base = 0x1000_0000u64;
        let rom_base = 0x1000u64;
        let prog = vec![
            enc(Op::Lui, 10, 0, 0, 0x1000_0000, 0),
            enc(Op::Addi, 1, 0, 0, -5, 0),
            enc(Op::Addi, 2, 0, 0, 17, 0),
            enc(Op::Mul, 3, 1, 2, 0, 0),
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
            max_cycles: 128,
        };
        let rom = preprocess_rv64i(&image, &config, 16).unwrap();
        let trace = execute_compact(&rom, &[], 64).unwrap();
        let r1cs = build_dual_cpu_r1cs(rom.rom_base, rom.ram_base);

        let mut direct_vecs: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; trace.num_cycles]).collect();
        let mut bus_aux = vec![0u64; trace.num_cycles];
        for cyc in 0..trace.num_cycles {
            let w = cycle_witness_words(&rom, &trace, cyc);
            for s in 0..8 {
                direct_vecs[s][cyc] = w[s];
            }
            if (rom.entries[trace.mpc[cyc] as usize].flags & (1u32 << crate::rv64i::F_RD_MULDIV)) != 0 {
                bus_aux[cyc] = trace.rd_val[cyc];
            }
        }
        let direct_refs: [&[u64]; 8] = core::array::from_fn(|s| direct_vecs[s].as_slice());

        let mut rng = ZkRng::from_seed([0x51u8; 32]);
        let num_rand_slots = 512usize;
        let num_prods = 8usize;
        let mut zk_p = ZkProverCtx::new(num_rand_slots, num_prods, &mut rng);
        let cm_aux = zk_p.commitment();
        let aux_log_m = zk_p.log_m();

        let bounds = VirtualSpartanBoundaries {
            init_mpc: rom.entry_mpc,
            final_mpc: rom.halt_mpc,
            next_after_end: None,
            active_pad: None,
        };
        let mut pt = Transcript::new(b"vs-zk");
        let (proof, raw_claims, p_zk_claims) = prove_virtual_spartan_with_boundaries_zk(
            &rom,
            &trace,
            &direct_refs,
            Some(&bus_aux),
            bounds,
            &r1cs,
            &mut zk_p,
            &mut pt,
        );
        // Bind all output claims linearly to make sure `p_zk_claims` equals `raw_claims`
        zk_p.assert_eq(
            &p_zk_claims.reg_rs1,
            &ZkLinear::public(raw_claims.reg_rs1),
        );
        zk_p.assert_eq(
            &p_zk_claims.bus_aux.as_ref().unwrap(),
            &ZkLinear::public(raw_claims.bus_aux.unwrap()),
        );
        let (sc_inits, prods, aux_proof) = zk_p.finish(&mut rng, &mut pt);

        let verify_once = |tamper_seg0: bool| -> Result<(), &'static str> {
            let mut vt = Transcript::new(b"vs-zk");
            let mut zk_v = ZkVerifierCtx::new(
                cm_aux,
                aux_log_m,
                num_rand_slots,
                num_prods,
                &sc_inits,
                &prods,
            )?;
            let mut p_use = proof.clone();
            if tamper_seg0 {
                p_use.seg_evals[0] += Gf128::ONE;
            }
            let v_zk = verify_virtual_spartan_with_boundaries_zk(
                rom.rom_base,
                rom.ram_base,
                bounds,
                trace.log_cycles,
                true,
                Some(&r1cs),
                &p_use,
                &mut zk_v,
                &mut vt,
            )
            .map_err(|_| "vs verify failed")?;
            zk_v.assert_eq(&v_zk.reg_rs1, &ZkLinear::public(raw_claims.reg_rs1));
            zk_v.assert_eq(
                v_zk.bus_aux.as_ref().unwrap(),
                &ZkLinear::public(raw_claims.bus_aux.unwrap()),
            );
            zk_v.finish(&aux_proof, &mut vt)
        };
        verify_once(false).unwrap();
        assert!(verify_once(true).is_err());
    }
}

