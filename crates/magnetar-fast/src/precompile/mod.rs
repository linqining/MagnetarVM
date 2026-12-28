//! Shared hardware crypto precompile framework + GF(2^128) GKR Bus coprocessor engine.
//!
//! Hosts:
//! - [`gf128`] (`SYS_GF128_MUL = 0x0103`): `GF(2^128)` multiply (`512` bits/call, 4 `s2` rows)
//! - [`sha256`] (`SYS_SHA256_COMPRESS = 0x0101`): SHA-256 compression (`32,768` bits/call, CSA)
//! - [`keccak`] (`SYS_KECCAK_PERMUTE = 0x0102`): Keccak-f[1600] permutation (`65,536` bits/call)

pub mod blake3;
pub mod gf128;
pub mod gfb254;
pub mod keccak;
pub mod m31_mul;
pub mod mul32;
pub mod ntt_bfly;
pub mod sha256;
pub mod uint256;

use crate::bus::{
    prove_bus_leaf_inner, prove_grand_product_inner, verify_bus_leaf, verify_bus_leaf_inner,
    verify_grand_product, verify_grand_product_inner, BusError, BusLeafProof, GrandProductProof,
};
use crate::field::{
    clmul_u128_unreduced, eq_eval, eq_table, fold_lsb_in_place, mle_eval, reduce_gf128_256,
    ByteBitLut, Gf128,
};
use crate::mosaic::{BitClaim, ZkBitClaim, ZkVerifyBitClaim};
use crate::rv64i::SparseRow;
use crate::sumcheck::{gruen_deg3_round, verify_sumcheck, SumcheckProof};
use crate::transcript::Transcript;
use crate::zk_sumcheck::{
    prove_product2_rounds_opt, ZkLinear, ZkProverCtx, ZkRoundMasker, ZkVal, ZkVerifierCtx,
};
use magnetar_spec::ProgramImage;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const W_COPROC_CTRL: usize = 0;
pub const W_COPROC_CID: usize = 1;
pub const BIT_COPROC_EN: usize = 0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrecompileConfig {
    pub sha256: bool,
    pub keccak: bool,
    pub gf128: bool,
    #[serde(default)]
    pub gf128_dot: bool,
    #[serde(default)]
    pub gf128_mul16: bool,
    #[serde(default)]
    pub mul32_8: bool,
    #[serde(default)]
    pub ntt_bfly8: bool,
    #[serde(default)]
    pub blake3: bool,
    #[serde(default)]
    pub uint256: bool,
    #[serde(default)]
    pub m31_mul8: bool,
    #[serde(default)]
    pub gfb254_mul: bool,
    #[serde(default)]
    pub hint: bool,
    /// Bitmask of enabled pluggable custom Structured CCS coprocessor slots (`0..16`, `ecall 0x0200..=0x020F`).
    #[serde(default)]
    pub custom_ccs_mask: u16,
}

impl PrecompileConfig {
    #[inline]
    pub const fn has_custom_ccs(self, slot: u8) -> bool {
        slot < 16 && (self.custom_ccs_mask & (1u16 << slot)) != 0
    }

    #[inline]
    pub const fn none() -> Self {
        Self {
            sha256: false,
            keccak: false,
            gf128: false,
            gf128_dot: false,
            gf128_mul16: false,
            mul32_8: false,
            ntt_bfly8: false,
            blake3: false,
            uint256: false,
            m31_mul8: false,
            gfb254_mul: false,
            hint: false,
            custom_ccs_mask: 0,
        }
    }

    #[inline]
    pub const fn all() -> Self {
        Self {
            sha256: true,
            keccak: true,
            gf128: true,
            gf128_dot: true,
            gf128_mul16: true,
            mul32_8: true,
            ntt_bfly8: true,
            blake3: true,
            uint256: true,
            m31_mul8: true,
            gfb254_mul: true,
            hint: true,
            custom_ccs_mask: 0,
        }
    }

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

    /// Detect precompile/syscall IDs (`0x0101..0x0104`, `SYS_HINT`, `SYS_HINT_LEN`, `SYS_COMMIT`,
    /// `SYS_WRITE`, `SYS_READ`, `SYS_CLOCK`) reaching `ecall` in `x17 (a7)`.
    ///
    /// Tracks straight-line register constants (`Lui`, `Addi`/`Addiw`/`Ori`/`Xori`/`Andi`,
    /// register moves) across decoded instructions. If any `ecall` observes a dynamically
    /// computed `a7`, falls back to constants loaded into any register across ROM.
    pub fn auto(program: &ProgramImage) -> Self {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum RegVal {
            Unreached,
            Const(u64),
            Ids(u32),
            Unknown,
        }

        #[inline]
        fn id_to_bit(id: u64) -> u32 {
            match id {
                0x0101 => 1 << 0,
                0x0102 => 1 << 1,
                0x0103 => 1 << 2,
                0x0104 => 1 << 3,
                0x0105 => 1 << 4,
                0x0106 => 1 << 5,
                0x0107 => 1 << 6,
                0x0108 => 1 << 7,
                0x0109 => 1 << 8,
                0x010B => 1 << 9,
                63 | 64 | 1000 | 1001 | 1002 | 1003 | 1004 | 0x010A => 1 << 10,
                0x010C => 1 << 11,
                0x0200..=0x020F => 1u32 << (16 + (id - 0x0200) as usize),
                _ => 0,
            }
        }

        #[inline]
        fn apply_mask(cfg: &mut PrecompileConfig, mask: u32) {
            if (mask & (1 << 0)) != 0 {
                cfg.sha256 = true;
            }
            if (mask & (1 << 1)) != 0 {
                cfg.keccak = true;
            }
            if (mask & (1 << 2)) != 0 {
                cfg.gf128 = true;
            }
            if (mask & (1 << 3)) != 0 {
                cfg.gf128_dot = true;
            }
            if (mask & (1 << 4)) != 0 {
                cfg.mul32_8 = true;
            }
            if (mask & (1 << 5)) != 0 {
                cfg.ntt_bfly8 = true;
            }
            if (mask & (1 << 6)) != 0 {
                cfg.gf128_mul16 = true;
            }
            if (mask & (1 << 7)) != 0 {
                cfg.blake3 = true;
            }
            if (mask & (1 << 8)) != 0 {
                cfg.uint256 = true;
            }
            if (mask & (1 << 9)) != 0 {
                cfg.m31_mul8 = true;
            }
            if (mask & (1 << 10)) != 0 {
                cfg.hint = true;
            }
            if (mask & (1 << 11)) != 0 {
                cfg.gfb254_mul = true;
            }
            cfg.custom_ccs_mask |= (mask >> 16) as u16;
        }

        #[inline]
        fn meet_val(a: RegVal, b: RegVal) -> RegVal {
            match (a, b) {
                (RegVal::Unreached, x) | (x, RegVal::Unreached) => x,
                (RegVal::Const(x), RegVal::Const(y)) if x == y => RegVal::Const(x),
                (RegVal::Const(x), RegVal::Const(y)) => {
                    let mx = id_to_bit(x);
                    let my = id_to_bit(y);
                    if mx != 0 && my != 0 {
                        RegVal::Ids(mx | my)
                    } else {
                        RegVal::Unknown
                    }
                }
                (RegVal::Ids(m), RegVal::Const(x)) | (RegVal::Const(x), RegVal::Ids(m)) => {
                    let mx = id_to_bit(x);
                    if mx != 0 {
                        RegVal::Ids(m | mx)
                    } else {
                        RegVal::Unknown
                    }
                }
                (RegVal::Ids(m1), RegVal::Ids(m2)) => RegVal::Ids(m1 | m2),
                _ => RegVal::Unknown,
            }
        }

        #[inline]
        fn merge_regs(dst: &mut [RegVal; 32], src: &[RegVal; 32]) -> bool {
            let mut changed = false;
            for r in 1..32 {
                let m = meet_val(dst[r], src[r]);
                if m != dst[r] {
                    dst[r] = m;
                    changed = true;
                }
            }
            dst[0] = RegVal::Const(0);
            changed
        }

        let halfs = program.code_halfwords();
        if halfs.is_empty() {
            return Self::none();
        }
        let mut pos_to_insn = vec![u32::MAX; halfs.len()];
        let mut decoded = Vec::with_capacity(halfs.len() / 2 + 1);
        let mut pos = 0usize;
        while pos < halfs.len() {
            let lo = halfs[pos];
            let (step, instr_opt) = if (lo & 0x3) != 0x3 {
                let ins = if lo == 0x0000 {
                    Some(magnetar_spec::Instruction::new(magnetar_spec::Op::Ebreak))
                } else {
                    magnetar_spec::decode_compressed(lo).ok()
                };
                (1usize, ins)
            } else if pos + 1 < halfs.len() {
                let word = (lo as u32) | ((halfs[pos + 1] as u32) << 16);
                (2usize, magnetar_spec::decode(word).ok())
            } else {
                break;
            };
            if let Some(instr) = instr_opt {
                pos_to_insn[pos] = decoded.len() as u32;
                decoded.push((pos, step, instr, u32::MAX));
            }
            pos += step;
        }
        if decoded.is_empty() {
            return Self::none();
        }

        let mut join_slot = vec![u32::MAX; decoded.len()];
        join_slot[0] = 0;
        let mut num_joins = 1usize;
        for i in 0..decoded.len() {
            let (ipos, _, instr, _) = decoded[i];
            let target_off = match instr.op {
                magnetar_spec::Op::Jal
                | magnetar_spec::Op::Beq
                | magnetar_spec::Op::Bne
                | magnetar_spec::Op::Blt
                | magnetar_spec::Op::Bge
                | magnetar_spec::Op::Bltu
                | magnetar_spec::Op::Bgeu => Some(instr.imm),
                _ => None,
            };
            if let Some(off) = target_off {
                let dst = (ipos as i64).saturating_add(off / 2);
                if dst >= 0 && (dst as usize) < pos_to_insn.len() {
                    let tidx = pos_to_insn[dst as usize];
                    if tidx != u32::MAX {
                        decoded[i].3 = tidx;
                        if join_slot[tidx as usize] == u32::MAX {
                            join_slot[tidx as usize] = num_joins as u32;
                            num_joins += 1;
                        }
                    }
                }
            }
        }

        let mut join_states = vec![[RegVal::Unreached; 32]; num_joins];
        for s in &mut join_states {
            s[0] = RegVal::Const(0);
        }
        join_states[0] = [RegVal::Const(0); 32];

        let mut resolved_mask = 0u32;
        let mut seen_const_mask = 0u32;
        let mut seen_a7_mask = 0u32;
        let mut has_dynamic_ecall = false;
        let mut seeded_dead_joins = false;

        for _pass in 0..16 {
            let mut changed = false;
            let mut regs = [RegVal::Unreached; 32];
            regs[0] = RegVal::Const(0);
            let mut reachable = false;
            let mut expected_pos = 0usize;

            resolved_mask = 0;
            seen_const_mask = 0;
            seen_a7_mask = 0;
            has_dynamic_ecall = false;

            for &(ipos, step, instr, target_insn) in &decoded {
                let prev_terminated = !reachable || ipos != expected_pos;
                if ipos != expected_pos {
                    reachable = false;
                }
                expected_pos = ipos + step;

                // Resolve incoming register state at instruction `i`.
                let slot = join_slot[pos_to_insn[ipos] as usize];
                if slot != u32::MAX {
                    let s = slot as usize;
                    if reachable {
                        changed |= merge_regs(&mut join_states[s], &regs);
                    }
                    if join_states[s][1..].iter().any(|&v| v != RegVal::Unreached) {
                        regs = join_states[s];
                        reachable = true;
                    } else {
                        reachable = false;
                    }
                } else if prev_terminated {
                    // Root function entry not targeted by any direct branch/jump (e.g. indirect-only fn).
                    regs = [RegVal::Unknown; 32];
                    regs[0] = RegVal::Const(0);
                    reachable = true;
                }

                if !reachable {
                    continue;
                }

                let rd = instr.rd as usize;
                let rs1 = instr.rs1 as usize;
                let rs2 = instr.rs2 as usize;

                let mut record_const = |dst_rd: usize, val: u64, regs: &mut [RegVal; 32]| {
                    regs[dst_rd] = RegVal::Const(val);
                    let bit = id_to_bit(val);
                    seen_const_mask |= bit;
                    if dst_rd == 17 {
                        seen_a7_mask |= bit;
                    }
                };

                match instr.op {
                    magnetar_spec::Op::Lui if rd != 0 && rd < 32 => {
                        record_const(rd, instr.imm as u64, &mut regs);
                    }
                    magnetar_spec::Op::Addi if rd != 0 && rd < 32 && rs1 < 32 => {
                        if instr.imm == 0 {
                            regs[rd] = regs[rs1];
                            if let RegVal::Const(val) = regs[rd] {
                                if rd == 17 {
                                    seen_a7_mask |= id_to_bit(val);
                                }
                            }
                        } else if let RegVal::Const(base) = regs[rs1] {
                            record_const(rd, base.wrapping_add(instr.imm as u64), &mut regs);
                        } else {
                            regs[rd] = RegVal::Unknown;
                        }
                    }
                    magnetar_spec::Op::Addiw if rd != 0 && rd < 32 && rs1 < 32 => {
                        if let RegVal::Const(base) = regs[rs1] {
                            let val = ((base.wrapping_add(instr.imm as u64)) as i32 as i64) as u64;
                            record_const(rd, val, &mut regs);
                        } else {
                            regs[rd] = RegVal::Unknown;
                        }
                    }
                    magnetar_spec::Op::Ori if rd != 0 && rd < 32 && rs1 < 32 => {
                        if instr.imm == 0 {
                            regs[rd] = regs[rs1];
                        } else if let RegVal::Const(base) = regs[rs1] {
                            record_const(rd, base | (instr.imm as u64), &mut regs);
                        } else {
                            regs[rd] = RegVal::Unknown;
                        }
                    }
                    magnetar_spec::Op::Xori if rd != 0 && rd < 32 && rs1 < 32 => {
                        if instr.imm == 0 {
                            regs[rd] = regs[rs1];
                        } else if let RegVal::Const(base) = regs[rs1] {
                            record_const(rd, base ^ (instr.imm as u64), &mut regs);
                        } else {
                            regs[rd] = RegVal::Unknown;
                        }
                    }
                    magnetar_spec::Op::Andi if rd != 0 && rd < 32 && rs1 < 32 => {
                        if let RegVal::Const(base) = regs[rs1] {
                            record_const(rd, base & (instr.imm as u64), &mut regs);
                        } else {
                            regs[rd] = RegVal::Unknown;
                        }
                    }
                    magnetar_spec::Op::Slli if rd != 0 && rd < 32 && rs1 < 32 => {
                        if let RegVal::Const(base) = regs[rs1] {
                            record_const(rd, base << (instr.shamt & 63), &mut regs);
                        } else {
                            regs[rd] = RegVal::Unknown;
                        }
                    }
                    magnetar_spec::Op::Srli if rd != 0 && rd < 32 && rs1 < 32 => {
                        if let RegVal::Const(base) = regs[rs1] {
                            record_const(rd, base >> (instr.shamt & 63), &mut regs);
                        } else {
                            regs[rd] = RegVal::Unknown;
                        }
                    }
                    magnetar_spec::Op::Add if rd != 0 && rd < 32 && rs1 < 32 && rs2 < 32 => {
                        if rs1 == 0 {
                            regs[rd] = regs[rs2];
                        } else if rs2 == 0 {
                            regs[rd] = regs[rs1];
                        } else if let (RegVal::Const(a), RegVal::Const(b)) = (regs[rs1], regs[rs2])
                        {
                            record_const(rd, a.wrapping_add(b), &mut regs);
                        } else {
                            regs[rd] = RegVal::Unknown;
                        }
                    }
                    magnetar_spec::Op::Or if rd != 0 && rd < 32 && rs1 < 32 && rs2 < 32 => {
                        if rs1 == 0 {
                            regs[rd] = regs[rs2];
                        } else if rs2 == 0 {
                            regs[rd] = regs[rs1];
                        } else if let (RegVal::Const(a), RegVal::Const(b)) = (regs[rs1], regs[rs2])
                        {
                            record_const(rd, a | b, &mut regs);
                        } else {
                            regs[rd] = RegVal::Unknown;
                        }
                    }
                    magnetar_spec::Op::Xor if rd != 0 && rd < 32 && rs1 < 32 && rs2 < 32 => {
                        if rs1 == 0 {
                            regs[rd] = regs[rs2];
                        } else if rs2 == 0 {
                            regs[rd] = regs[rs1];
                        } else if let (RegVal::Const(a), RegVal::Const(b)) = (regs[rs1], regs[rs2])
                        {
                            record_const(rd, a ^ b, &mut regs);
                        } else {
                            regs[rd] = RegVal::Unknown;
                        }
                    }
                    magnetar_spec::Op::Beq
                    | magnetar_spec::Op::Bne
                    | magnetar_spec::Op::Blt
                    | magnetar_spec::Op::Bge
                    | magnetar_spec::Op::Bltu
                    | magnetar_spec::Op::Bgeu => {
                        if target_insn != u32::MAX {
                            let tslot = join_slot[target_insn as usize] as usize;
                            changed |= merge_regs(&mut join_states[tslot], &regs);
                        }
                    }
                    magnetar_spec::Op::Jal => {
                        if target_insn != u32::MAX {
                            let mut out_regs = regs;
                            if rd != 0 && rd < 32 {
                                out_regs[rd] = RegVal::Unknown;
                            }
                            let tslot = join_slot[target_insn as usize] as usize;
                            changed |= merge_regs(&mut join_states[tslot], &out_regs);
                        }
                        if rd == 0 {
                            reachable = false;
                        } else if rd == 5 {
                            regs[5] = RegVal::Unknown;
                        } else {
                            for r in [
                                1usize, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31,
                            ] {
                                regs[r] = RegVal::Unknown;
                            }
                            if rd < 32 {
                                regs[rd] = RegVal::Unknown;
                            }
                        }
                    }
                    magnetar_spec::Op::Jalr => {
                        if rd == 0 {
                            reachable = false;
                        } else {
                            for r in [
                                1usize, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31,
                            ] {
                                regs[r] = RegVal::Unknown;
                            }
                            if rd < 32 {
                                regs[rd] = RegVal::Unknown;
                            }
                        }
                    }
                    magnetar_spec::Op::Ebreak => {
                        reachable = false;
                    }
                    magnetar_spec::Op::Ecall => {
                        match regs[17] {
                            RegVal::Const(id) => {
                                resolved_mask |= id_to_bit(id);
                                if id == 93 {
                                    reachable = false;
                                }
                            }
                            RegVal::Ids(m) => {
                                resolved_mask |= m;
                            }
                            RegVal::Unknown | RegVal::Unreached => {
                                has_dynamic_ecall = true;
                            }
                        }
                        regs[10] = RegVal::Unknown;
                    }
                    op if op.writes_rd() && rd != 0 && rd < 32 => {
                        regs[rd] = RegVal::Unknown;
                    }
                    _ => {}
                }
            }

            if !changed {
                if !seeded_dead_joins {
                    seeded_dead_joins = true;
                    let mut any_unreached = false;
                    for s in 0..num_joins {
                        if join_states[s][1..].iter().all(|&v| v == RegVal::Unreached) {
                            join_states[s] = [RegVal::Unknown; 32];
                            join_states[s][0] = RegVal::Const(0);
                            any_unreached = true;
                        }
                    }
                    if any_unreached {
                        continue;
                    }
                }
                break;
            }
        }

        let mut cfg = Self::none();
        apply_mask(&mut cfg, resolved_mask);
        if has_dynamic_ecall {
            let fallback = if seen_a7_mask != 0 {
                seen_a7_mask
            } else {
                seen_const_mask
            };
            apply_mask(&mut cfg, fallback);
        }
        cfg
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum PrecompileKind {
    Sha256 = 0,
    Keccak = 1,
    Gf128 = 2,
    Gf128Dot = 3,
    Mul32x8 = 4,
    NttBfly8 = 5,
    Gf128Mul16 = 6,
    Blake3 = 7,
    Uint256 = 8,
    M31Mul8 = 9,
    Gfb254Mul = 10,
}

/// Wide sparse R1CS row supporting `> 65,535` witness columns (e.g., `UINT256_MODMUL` `2^18` bits).
#[derive(Clone, Debug)]
pub struct WideSparseRow {
    pub a: Vec<(u32, Gf128)>,
    pub b: Vec<(u32, Gf128)>,
    pub c: Vec<(u32, Gf128)>,
}

#[derive(Debug, Error)]
pub enum PrecompileError {
    #[error("Coprocessor verification failed: {0}")]
    Verify(&'static str),
    #[error(transparent)]
    Bus(#[from] BusError),
}

/// Flat CSR representation of an `F_2` R1CS matrix (`s1_rows` or `s1_wide`).
/// Zero per-row heap allocations and zero `Gf128` weights; duplicate columns are XOR-cancelled.
#[derive(Clone, Debug)]
pub(crate) struct FlatF2Csr {
    pub num_rows: usize,
    pub a_off: Vec<u32>,
    pub a_cols: Vec<u32>,
    pub b_off: Vec<u32>,
    pub b_cols: Vec<u32>,
    pub c_off: Vec<u32>,
    pub c_cols: Vec<u32>,
}

impl FlatF2Csr {
    pub fn from_sparse_rows(rows: &[SparseRow]) -> Self {
        let mut a_off = Vec::with_capacity(rows.len() + 1);
        let mut a_cols = Vec::new();
        let mut b_off = Vec::with_capacity(rows.len() + 1);
        let mut b_cols = Vec::new();
        let mut c_off = Vec::with_capacity(rows.len() + 1);
        let mut c_cols = Vec::new();
        let mut tmp = Vec::new();
        a_off.push(0);
        b_off.push(0);
        c_off.push(0);
        for row in rows {
            tmp.extend(row.a.iter().map(|&(c, _)| c as u32));
            Self::push_xor_dedup(&mut a_cols, &mut tmp);
            a_off.push(a_cols.len() as u32);

            tmp.extend(row.b.iter().map(|&(c, _)| c as u32));
            Self::push_xor_dedup(&mut b_cols, &mut tmp);
            b_off.push(b_cols.len() as u32);

            tmp.extend(row.c.iter().map(|&(c, _)| c as u32));
            Self::push_xor_dedup(&mut c_cols, &mut tmp);
            c_off.push(c_cols.len() as u32);
        }
        Self {
            num_rows: rows.len(),
            a_off,
            a_cols,
            b_off,
            b_cols,
            c_off,
            c_cols,
        }
    }

    fn push_xor_dedup(dst: &mut Vec<u32>, src: &mut Vec<u32>) {
        if src.is_empty() {
            return;
        }
        src.sort_unstable();
        let mut i = 0;
        while i < src.len() {
            let v = src[i];
            let mut j = i + 1;
            while j < src.len() && src[j] == v {
                j += 1;
            }
            if ((j - i) & 1) == 1 {
                dst.push(v);
            }
            i = j;
        }
        src.clear();
    }

    pub fn from_spec(spec: &CoprocSpec) -> Self {
        let mut a_off = Vec::new();
        let mut a_cols = Vec::new();
        let mut b_off = Vec::new();
        let mut b_cols = Vec::new();
        let mut c_off = Vec::new();
        let mut c_cols = Vec::new();
        let mut tmp = Vec::new();

        a_off.push(0);
        b_off.push(0);
        c_off.push(0);

        let num_rows = if !spec.s1_wide.is_empty() {
            debug_assert!(spec.s1_rows.is_empty());
            a_off.reserve(spec.s1_wide.len());
            b_off.reserve(spec.s1_wide.len());
            c_off.reserve(spec.s1_wide.len());
            for row in &spec.s1_wide {
                tmp.extend(row.a.iter().map(|&(c, _)| c));
                Self::push_xor_dedup(&mut a_cols, &mut tmp);
                a_off.push(a_cols.len() as u32);

                tmp.extend(row.b.iter().map(|&(c, _)| c));
                Self::push_xor_dedup(&mut b_cols, &mut tmp);
                b_off.push(b_cols.len() as u32);

                tmp.extend(row.c.iter().map(|&(c, _)| c));
                Self::push_xor_dedup(&mut c_cols, &mut tmp);
                c_off.push(c_cols.len() as u32);
            }
            spec.s1_wide.len()
        } else {
            a_off.reserve(spec.s1_rows.len());
            b_off.reserve(spec.s1_rows.len());
            c_off.reserve(spec.s1_rows.len());
            for row in &spec.s1_rows {
                tmp.extend(row.a.iter().map(|&(c, _)| c as u32));
                Self::push_xor_dedup(&mut a_cols, &mut tmp);
                a_off.push(a_cols.len() as u32);

                tmp.extend(row.b.iter().map(|&(c, _)| c as u32));
                Self::push_xor_dedup(&mut b_cols, &mut tmp);
                b_off.push(b_cols.len() as u32);

                tmp.extend(row.c.iter().map(|&(c, _)| c as u32));
                Self::push_xor_dedup(&mut c_cols, &mut tmp);
                c_off.push(c_cols.len() as u32);
            }
            spec.s1_rows.len()
        };

        Self {
            num_rows,
            a_off,
            a_cols,
            b_off,
            b_cols,
            c_off,
            c_cols,
        }
    }

    #[inline(always)]
    pub fn a_row(&self, r: usize) -> &[u32] {
        &self.a_cols[self.a_off[r] as usize..self.a_off[r + 1] as usize]
    }

    #[inline(always)]
    pub fn b_row(&self, r: usize) -> &[u32] {
        &self.b_cols[self.b_off[r] as usize..self.b_off[r + 1] as usize]
    }

    #[inline(always)]
    pub fn c_row(&self, r: usize) -> &[u32] {
        &self.c_cols[self.c_off[r] as usize..self.c_off[r + 1] as usize]
    }
}

/// Flat CSR representation of a `GF(2^128)` R1CS matrix (`s2_rows` or `s2_wide`).
#[derive(Clone, Debug)]
pub(crate) struct FlatGf128Csr {
    pub num_rows: usize,
    pub a_off: Vec<u32>,
    pub a_terms: Vec<(u32, Gf128)>,
    pub b_off: Vec<u32>,
    pub b_terms: Vec<(u32, Gf128)>,
    pub c_off: Vec<u32>,
    pub c_terms: Vec<(u32, Gf128)>,
}

impl FlatGf128Csr {
    pub fn from_sparse_rows(rows: &[SparseRow]) -> Self {
        let mut a_off = Vec::with_capacity(rows.len() + 1);
        let mut a_terms = Vec::new();
        let mut b_off = Vec::with_capacity(rows.len() + 1);
        let mut b_terms = Vec::new();
        let mut c_off = Vec::with_capacity(rows.len() + 1);
        let mut c_terms = Vec::new();
        let mut tmp = Vec::new();
        a_off.push(0);
        b_off.push(0);
        c_off.push(0);
        for row in rows {
            tmp.extend(row.a.iter().map(|&(c, v)| (c as u32, v)));
            Self::push_merged(&mut a_terms, &mut tmp);
            a_off.push(a_terms.len() as u32);

            tmp.extend(row.b.iter().map(|&(c, v)| (c as u32, v)));
            Self::push_merged(&mut b_terms, &mut tmp);
            b_off.push(b_terms.len() as u32);

            tmp.extend(row.c.iter().map(|&(c, v)| (c as u32, v)));
            Self::push_merged(&mut c_terms, &mut tmp);
            c_off.push(c_terms.len() as u32);
        }
        Self {
            num_rows: rows.len(),
            a_off,
            a_terms,
            b_off,
            b_terms,
            c_off,
            c_terms,
        }
    }

    fn push_merged(dst: &mut Vec<(u32, Gf128)>, src: &mut Vec<(u32, Gf128)>) {
        if src.is_empty() {
            return;
        }
        src.sort_unstable_by_key(|&(c, _)| c);
        let mut i = 0;
        while i < src.len() {
            let col = src[i].0;
            let mut acc = src[i].1;
            let mut j = i + 1;
            while j < src.len() && src[j].0 == col {
                acc += src[j].1;
                j += 1;
            }
            if !acc.is_zero() {
                dst.push((col, acc));
            }
            i = j;
        }
        src.clear();
    }

    pub fn from_spec(spec: &CoprocSpec) -> Self {
        let mut a_off = Vec::new();
        let mut a_terms = Vec::new();
        let mut b_off = Vec::new();
        let mut b_terms = Vec::new();
        let mut c_off = Vec::new();
        let mut c_terms = Vec::new();
        let mut tmp = Vec::new();

        a_off.push(0);
        b_off.push(0);
        c_off.push(0);

        let num_rows = if !spec.s2_wide.is_empty() {
            debug_assert!(spec.s2_rows.is_empty());
            for row in &spec.s2_wide {
                tmp.extend_from_slice(&row.a);
                Self::push_merged(&mut a_terms, &mut tmp);
                a_off.push(a_terms.len() as u32);

                tmp.extend_from_slice(&row.b);
                Self::push_merged(&mut b_terms, &mut tmp);
                b_off.push(b_terms.len() as u32);

                tmp.extend_from_slice(&row.c);
                Self::push_merged(&mut c_terms, &mut tmp);
                c_off.push(c_terms.len() as u32);
            }
            spec.s2_wide.len()
        } else {
            for row in &spec.s2_rows {
                tmp.extend(row.a.iter().map(|&(c, v)| (c as u32, v)));
                Self::push_merged(&mut a_terms, &mut tmp);
                a_off.push(a_terms.len() as u32);

                tmp.extend(row.b.iter().map(|&(c, v)| (c as u32, v)));
                Self::push_merged(&mut b_terms, &mut tmp);
                b_off.push(b_terms.len() as u32);

                tmp.extend(row.c.iter().map(|&(c, v)| (c as u32, v)));
                Self::push_merged(&mut c_terms, &mut tmp);
                c_off.push(c_terms.len() as u32);
            }
            spec.s2_rows.len()
        };

        Self {
            num_rows,
            a_off,
            a_terms,
            b_off,
            b_terms,
            c_off,
            c_terms,
        }
    }

    #[inline(always)]
    pub fn a_row(&self, r: usize) -> &[(u32, Gf128)] {
        &self.a_terms[self.a_off[r] as usize..self.a_off[r + 1] as usize]
    }

    #[inline(always)]
    pub fn b_row(&self, r: usize) -> &[(u32, Gf128)] {
        &self.b_terms[self.b_off[r] as usize..self.b_off[r + 1] as usize]
    }

    #[inline(always)]
    pub fn c_row(&self, r: usize) -> &[(u32, Gf128)] {
        &self.c_terms[self.c_off[r] as usize..self.c_off[r + 1] as usize]
    }
}

/// Static Dual-R1CS + GKR-Bus schema for any Phase 4 coprocessor.
#[derive(Clone, Debug)]
pub struct CoprocSpec {
    pub kind: PrecompileKind,
    pub tag: u64,
    pub row_log_bits: usize,
    pub bus_col_log_bits: usize,
    pub s1_log_rows: usize,
    pub s2_log_rows: usize,
    pub s1_rows: Vec<SparseRow>,
    pub s2_rows: Vec<SparseRow>,
    pub s1_wide: Vec<WideSparseRow>,
    pub s2_wide: Vec<WideSparseRow>,
    pub in_log_beats: usize,
    pub in_beat_valid: Vec<u8>,
    pub in_beat_word_cols: Vec<Option<usize>>,
    pub out_log_beats: usize,
    pub out_beat_valid: Vec<u8>,
    pub out_beat_word_cols: Vec<Option<usize>>,
    pub(crate) flat_s1: std::sync::Arc<std::sync::OnceLock<FlatF2Csr>>,
    pub(crate) flat_s2: std::sync::Arc<std::sync::OnceLock<FlatGf128Csr>>,
}

impl CoprocSpec {
    #[inline]
    pub(crate) fn flat_s1(&self) -> &FlatF2Csr {
        self.flat_s1.get_or_init(|| FlatF2Csr::from_spec(self))
    }

    #[inline]
    pub(crate) fn flat_s2(&self) -> &FlatGf128Csr {
        self.flat_s2.get_or_init(|| FlatGf128Csr::from_spec(self))
    }

    #[inline]
    pub fn row_bits(&self) -> usize {
        1usize << self.row_log_bits
    }

    #[inline]
    pub fn row_u64_words(&self) -> usize {
        self.row_bits() / 64
    }

    #[inline]
    pub fn col_const_one(&self) -> usize {
        self.row_bits()
    }

    #[inline]
    pub fn has_s1(&self) -> bool {
        !self.s1_rows.is_empty() || !self.s1_wide.is_empty()
    }

    #[inline]
    pub fn has_s2(&self) -> bool {
        !self.s2_rows.is_empty() || !self.s2_wide.is_empty()
    }
}

/// One GKR Grand-Product + BusLeaf + bus-column binding half (`IN` or `OUT`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoprocBusHalfProof {
    pub gp_proof: GrandProductProof,
    pub leaf_proof: BusLeafProof,
    pub bus_col_proof: SumcheckProof,
    pub bus_col_eval: Gf128,
}

/// Standalone Dual-R1CS proof (`s1` over `F_2` + `s2` over `GF(2^128)`) for a row table.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoprocR1csProof {
    pub log_rows: usize,
    pub s1_row_proof: Option<SumcheckProof>,
    pub s2_row_proof: Option<SumcheckProof>,
    pub cyc_proof: SumcheckProof,
    pub cyc_evals: [Gf128; 5],
    pub inner_col_proof: SumcheckProof,
    pub row_w_eval: Gf128,
}

/// Prove ONLY the Dual-R1CS `s1 + s2` relations for `flat_rows` (`2^log_rows` rows).
///
/// **Fiat–Shamir requirement**: Standalone callers MUST absorb the `MosaicPCS` commitment root
/// (and public statement) into `transcript` prior to invoking this function.
pub fn prove_coproc_r1cs(
    spec: &CoprocSpec,
    comp_id: usize,
    flat_rows: &[u64],
    log_rows: usize,
    transcript: &mut Transcript,
) -> (CoprocR1csProof, BitClaim) {
    transcript.absorb_u64(b"coproc-r1cs-tag", spec.tag);
    transcript.absorb_u64(b"coproc-r1cs-cid", comp_id as u64);
    transcript.absorb_u64(b"coproc-r1cs-log-rows", log_rows as u64);
    let (proof, claim, _) =
        prove_coproc_r1cs_inner(spec, comp_id, flat_rows, log_rows, None, transcript);
    (proof, claim)
}

/// Prove ONLY the Dual-R1CS `s1 + s2` relations in 120-bit ZK mode (standalone custom-gate mode,
/// no RV64I CPU / RAM Twist / Bytecode Shout overhead).
///
/// **Fiat–Shamir requirement**: Standalone callers MUST absorb both the `MosaicPCS` commitment root
/// and `zk.commitment()` into `transcript` prior to invoking this function.
pub fn prove_coproc_r1cs_zk(
    spec: &CoprocSpec,
    comp_id: usize,
    flat_rows: &[u64],
    log_rows: usize,
    zk: &mut ZkProverCtx,
    transcript: &mut Transcript,
) -> (CoprocR1csProof, ZkBitClaim) {
    transcript.absorb_u64(b"coproc-r1cs-tag", spec.tag);
    transcript.absorb_u64(b"coproc-r1cs-cid", comp_id as u64);
    transcript.absorb_u64(b"coproc-r1cs-log-rows", log_rows as u64);
    let (proof, _, zk_claim) =
        prove_coproc_r1cs_inner(spec, comp_id, flat_rows, log_rows, Some(zk), transcript);
    (proof, zk_claim.expect("zk mode emits ZkBitClaim"))
}

/// Compute `out[c] = sum_{j=0..t_m-1} weights[j] * bit(flat_rows[j], c)` for `c in 0..row_bits`,
/// plus `out[row_bits] = sum_{j} weights[j]` (for `col_const_one`).
/// Cache-local: tiles columns into 32-word (2,048-bit) chunks so each thread stays inside L1/L2
/// with zero cross-thread reduction.
pub(crate) fn fold_bits_weighted(
    flat_rows: &[u64],
    row_words: usize,
    weights: &[Gf128],
) -> Vec<Gf128> {
    let t_m = weights.len();
    let row_bits = row_words * 64;
    let mut out = vec![Gf128::ZERO; row_bits + 1];
    let mut sum_w = Gf128::ZERO;
    for &ew in weights {
        sum_w += ew;
    }
    out[row_bits] = sum_w;

    const TILE_WORDS: usize = 32;
    if t_m <= 64 {
        out[..row_bits]
            .par_chunks_mut(TILE_WORDS * 64)
            .enumerate()
            .for_each(|(tile_idx, out_tile)| {
                let w_start = tile_idx * TILE_WORDS;
                let w_len = out_tile.len() / 64;
                for j in 0..t_m {
                    let ew = weights[j];
                    if ew.is_zero() {
                        continue;
                    }
                    let row = &flat_rows[j * row_words + w_start..j * row_words + w_start + w_len];
                    for (local_w, &word) in row.iter().enumerate() {
                        let mut x = word;
                        let base = local_w * 64;
                        while x != 0 {
                            let b = x.trailing_zeros() as usize;
                            out_tile[base + b] += ew;
                            x &= x - 1;
                        }
                    }
                }
            });
    } else {
        // Nibble buckets: 32 words * 16 nibbles * 16 Gf128 = 128 KiB per tile (L2-resident).
        out[..row_bits]
            .par_chunks_mut(TILE_WORDS * 64)
            .enumerate()
            .for_each(|(tile_idx, out_tile)| {
                let w_start = tile_idx * TILE_WORDS;
                let w_len = out_tile.len() / 64;
                let mut buckets = vec![[Gf128::ZERO; 16]; w_len * 16];
                for j in 0..t_m {
                    let ew = weights[j];
                    if ew.is_zero() {
                        continue;
                    }
                    let row = &flat_rows[j * row_words + w_start..j * row_words + w_start + w_len];
                    for (seg, &word) in row.iter().enumerate() {
                        if word == 0 {
                            continue;
                        }
                        let base = seg * 16;
                        for n in 0..16 {
                            let nib = ((word >> (n * 4)) & 0xf) as usize;
                            if nib != 0 {
                                buckets[base + n][nib] += ew;
                            }
                        }
                    }
                }
                for seg in 0..w_len {
                    for n in 0..16 {
                        let b = &buckets[seg * 16 + n];
                        for bit in 0..4 {
                            let mask = 1usize << bit;
                            let mut acc = Gf128::ZERO;
                            for nib in 1..16 {
                                if (nib & mask) != 0 {
                                    acc += b[nib];
                                }
                            }
                            out_tile[seg * 64 + n * 4 + bit] = acc;
                        }
                    }
                }
            });
    }
    out
}

/// Evaluate `s1` A/B bit matrices using 64-call bit-slicing over `FlatF2Csr`.
/// Returns flat contiguous `(a_masks_flat, b_masks_flat)` of length `t_m * s1_bytes`
/// (eliminating `2 * t_m` individual heap `Vec` allocations!).
pub(crate) fn build_s1_masks_bitsliced(
    s1: &FlatF2Csr,
    s1_bytes: usize,
    flat_rows: &[u64],
    row_words: usize,
    c1: usize,
    t_m: usize,
) -> (Vec<u8>, Vec<u8>) {
    let mut a_masks_flat = vec![0u8; t_m * s1_bytes];
    let mut b_masks_flat = vec![0u8; t_m * s1_bytes];
    let row_bits = row_words * 64;
    let num_s1 = s1.num_rows;
    let active_bytes = (num_s1 + 7) / 8;

    let fill_chunk = |j_base: usize, a_dst: &mut [u8], b_dst: &mut [u8], par_inner: bool| {
        let chunk_len = a_dst.len() / s1_bytes;
        let full_mask = if chunk_len == 64 {
            u64::MAX
        } else {
            (1u64 << chunk_len) - 1
        };

        // 1. Transpose `flat_rows[j_base..j_base+chunk_len]` into `col_bits[0..row_bits+1]`.
        let mut col_bits = vec![0u64; row_bits + 1];
        col_bits[c1] = full_mask;
        if par_inner {
            col_bits[..row_bits]
                .par_chunks_mut(64 * 64)
                .enumerate()
                .for_each(|(tile_idx, cb_tile)| {
                    let w_start = tile_idx * 64;
                    let w_len = cb_tile.len() / 64;
                    for local_j in 0..chunk_len {
                        let bit_j = 1u64 << local_j;
                        let row = &flat_rows[(j_base + local_j) * row_words + w_start
                            ..(j_base + local_j) * row_words + w_start + w_len];
                        for (local_w, &word) in row.iter().enumerate() {
                            let mut x = word;
                            let base = local_w * 64;
                            while x != 0 {
                                let b = x.trailing_zeros() as usize;
                                cb_tile[base + b] |= bit_j;
                                x &= x - 1;
                            }
                        }
                    }
                });
        } else {
            for local_j in 0..chunk_len {
                let bit_j = 1u64 << local_j;
                let row =
                    &flat_rows[(j_base + local_j) * row_words..(j_base + local_j + 1) * row_words];
                for (wi, &word) in row.iter().enumerate() {
                    let mut x = word;
                    let base = wi * 64;
                    while x != 0 {
                        let b = x.trailing_zeros() as usize;
                        col_bits[base + b] |= bit_j;
                        x &= x - 1;
                    }
                }
            }
        }

        // 2. Evaluate & transpose 8 rows x chunk_len calls into `a_dst` / `b_dst`.
        if par_inner {
            let ab_bytes: Vec<[u64; 8]> = (0..active_bytes)
                .into_par_iter()
                .map(|bi| {
                    let r_base = bi * 8;
                    let r_end = (r_base + 8).min(num_s1);
                    let mut masks = [0u64; 8];
                    for r in r_base..r_end {
                        let mut am = 0u64;
                        for &col in s1.a_row(r) {
                            am ^= col_bits[col as usize];
                        }
                        masks[r - r_base] = am;
                    }
                    masks
                })
                .collect();
            let bb_bytes: Vec<[u64; 8]> = (0..active_bytes)
                .into_par_iter()
                .map(|bi| {
                    let r_base = bi * 8;
                    let r_end = (r_base + 8).min(num_s1);
                    let mut masks = [0u64; 8];
                    for r in r_base..r_end {
                        let mut bm = 0u64;
                        for &col in s1.b_row(r) {
                            bm ^= col_bits[col as usize];
                        }
                        masks[r - r_base] = bm;
                    }
                    masks
                })
                .collect();
            a_dst
                .par_chunks_mut(s1_bytes)
                .zip(b_dst.par_chunks_mut(s1_bytes))
                .enumerate()
                .for_each(|(local_j, (ab, bb))| {
                    let shift = local_j;
                    for bi in 0..active_bytes {
                        let am = &ab_bytes[bi];
                        let bm = &bb_bytes[bi];
                        let mut a_byte = 0u8;
                        let mut b_byte = 0u8;
                        for k in 0..8 {
                            a_byte |= (((am[k] >> shift) & 1) as u8) << k;
                            b_byte |= (((bm[k] >> shift) & 1) as u8) << k;
                        }
                        ab[bi] = a_byte;
                        bb[bi] = b_byte;
                    }
                });
        } else {
            // Single-threaded chunk path: zero intermediate Vecs, L1-resident!
            for bi in 0..active_bytes {
                let r_base = bi * 8;
                let r_end = (r_base + 8).min(num_s1);
                let mut am = [0u64; 8];
                let mut bm = [0u64; 8];
                for r in r_base..r_end {
                    let mut a_acc = 0u64;
                    for &col in s1.a_row(r) {
                        a_acc ^= col_bits[col as usize];
                    }
                    am[r - r_base] = a_acc;
                    let mut b_acc = 0u64;
                    for &col in s1.b_row(r) {
                        b_acc ^= col_bits[col as usize];
                    }
                    bm[r - r_base] = b_acc;
                }
                for local_j in 0..chunk_len {
                    let a_byte = ((am[0] >> local_j) & 1) as u8
                        | ((((am[1] >> local_j) & 1) as u8) << 1)
                        | ((((am[2] >> local_j) & 1) as u8) << 2)
                        | ((((am[3] >> local_j) & 1) as u8) << 3)
                        | ((((am[4] >> local_j) & 1) as u8) << 4)
                        | ((((am[5] >> local_j) & 1) as u8) << 5)
                        | ((((am[6] >> local_j) & 1) as u8) << 6)
                        | ((((am[7] >> local_j) & 1) as u8) << 7);
                    let b_byte = ((bm[0] >> local_j) & 1) as u8
                        | ((((bm[1] >> local_j) & 1) as u8) << 1)
                        | ((((bm[2] >> local_j) & 1) as u8) << 2)
                        | ((((bm[3] >> local_j) & 1) as u8) << 3)
                        | ((((bm[4] >> local_j) & 1) as u8) << 4)
                        | ((((bm[5] >> local_j) & 1) as u8) << 5)
                        | ((((bm[6] >> local_j) & 1) as u8) << 6)
                        | ((((bm[7] >> local_j) & 1) as u8) << 7);
                    a_dst[local_j * s1_bytes + bi] = a_byte;
                    b_dst[local_j * s1_bytes + bi] = b_byte;
                }
            }
        }
    };

    if t_m >= 128 {
        a_masks_flat
            .par_chunks_mut(64 * s1_bytes)
            .zip(b_masks_flat.par_chunks_mut(64 * s1_bytes))
            .enumerate()
            .for_each(|(c_idx, (ad, bd))| fill_chunk(c_idx * 64, ad, bd, false));
    } else {
        for (c_idx, (ad, bd)) in a_masks_flat
            .chunks_mut(64 * s1_bytes)
            .zip(b_masks_flat.chunks_mut(64 * s1_bytes))
            .enumerate()
        {
            fill_chunk(c_idx * 64, ad, bd, true);
        }
    }

    (a_masks_flat, b_masks_flat)
}

#[inline(always)]
pub(crate) fn eval_flat_s2_ab(s2: &FlatGf128Csr, r: usize, w: &[u64], c1: usize) -> (Gf128, Gf128) {
    let eval_vec = |terms: &[(u32, Gf128)]| -> Gf128 {
        let mut acc = Gf128::ZERO;
        for &(col, coeff) in terms {
            let c = col as usize;
            let bit = if c == c1 {
                1u64
            } else {
                (w[c >> 6] >> (c & 63)) & 1
            };
            if bit != 0 {
                acc += coeff;
            }
        }
        acc
    };
    (eval_vec(s2.a_row(r)), eval_vec(s2.b_row(r)))
}

/// Inner coprocessor R1CS prover with optional shared ZK prover context.
pub(crate) fn prove_coproc_r1cs_inner(
    spec: &CoprocSpec,
    comp_id: usize,
    flat_rows: &[u64],
    log_rows: usize,
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (CoprocR1csProof, BitClaim, Option<ZkBitClaim>) {
    assert!(
        (1..=28).contains(&log_rows),
        "coprocessor log_rows {log_rows} must be in 1..=28"
    );
    let t_m = 1usize << log_rows;
    let row_words = spec.row_u64_words();
    let row_bits = spec.row_bits();
    let c1 = spec.col_const_one();
    assert_eq!(flat_rows.len(), t_m * row_words);

    let has_s1 = spec.has_s1();
    let has_s2 = spec.has_s2();
    assert!(has_s1 || has_s2);

    let prof = std::env::var_os("MAGNETAR_PROFILE_ALL").is_some();
    let tp0 = std::time::Instant::now();
    let tau_cyc = transcript.challenge_vec(log_rows);
    let eq_cyc = eq_table(&tau_cyc);

    // Pre-fold `flat_rows` along `eq_cyc` ONCE for O(nnz(C)) `c1_folded` & `c2_folded`!
    let w_folded = fold_bits_weighted(flat_rows, row_words, &eq_cyc);
    let tp_wfold = tp0.elapsed().as_secs_f64() * 1e3;

    let mut va1_vb1_flat: Option<(Vec<Gf128>, Vec<Gf128>)> = None;
    let mut tp_bitslice = 0.0f64;
    let (s1_row_proof, r_row_1, claim_1_cyc, claim_1_lin) = if has_s1 {
        let s1 = spec.flat_s1();
        let tau_row_1 = transcript.challenge_vec(spec.s1_log_rows);
        let s1_rows_padded = 1usize << spec.s1_log_rows;
        let s1_bytes = s1_rows_padded / 8;
        assert!(spec.s1_log_rows >= 3);

        // 1. 64-call bit-sliced evaluation of `s1` A/B matrices into flat contiguous buffers.
        let tbs = std::time::Instant::now();
        let (mut a_masks_flat, mut b_masks_flat) =
            build_s1_masks_bitsliced(s1, s1_bytes, flat_rows, row_words, c1, t_m);
        tp_bitslice = tbs.elapsed().as_secs_f64() * 1e3;

        // 2. O(nnz(C1)) `c1_folded` via linearity of `w_folded`.
        let mut c1_folded = vec![Gf128::ZERO; s1_rows_padded];
        c1_folded[..s1.num_rows]
            .par_iter_mut()
            .enumerate()
            .for_each(|(r, dst)| {
                let mut acc = Gf128::ZERO;
                for &col in s1.c_row(r) {
                    acc += w_folded[col as usize];
                }
                *dst = acc;
            });

        // Deeper `GF(2)` deferred materialization: defer materializing `Gf128` vectors until at least
        // `fold_round >= 4` (when `s1_log_rows >= 5`, otherwise `3`) AND `<= 64 MiB` total!
        const S1_FOLD_MEM_CAP: usize = 64 * 1024 * 1024;
        let mut fold_round = if spec.s1_log_rows >= 5 {
            4usize
        } else {
            3usize
        };
        while fold_round < spec.s1_log_rows {
            let elems = s1_rows_padded >> fold_round;
            let bytes = t_m.saturating_mul(elems).saturating_mul(32);
            if bytes <= S1_FOLD_MEM_CAP {
                break;
            }
            fold_round += 1;
        }
        // Flat contiguous `(a_fold_flat, b_fold_flat, cur_stride)` (zero per-call `Vec` overhead!).
        let mut s1_folded: Option<(Vec<Gf128>, Vec<Gf128>, usize)> = None;

        let mut s1_masker = zk.as_deref_mut().map(|z| {
            z.begin_sumcheck(
                spec.s1_log_rows,
                3,
                Gf128::ZERO,
                &ZkLinear::zero(),
                transcript,
            )
        });
        let mut rounds = Vec::with_capacity(spec.s1_log_rows);
        let mut r_row = Vec::with_capacity(spec.s1_log_rows);
        let mut claim = Gf128::ZERO;
        let mut eq_prefix = Gf128::ONE;

        let gpu_s1 = if spec.s1_log_rows >= 6 && t_m.saturating_mul(s1_bytes) >= 131_072 {
            let init_state = (
                transcript.clone(),
                s1_masker.clone(),
                claim,
                eq_prefix,
                Vec::with_capacity(spec.s1_log_rows),
                Vec::with_capacity(spec.s1_log_rows),
            );
            crate::gpu::prove_coproc_s1_bitmask_with_cb_cuda(
                &a_masks_flat,
                &b_masks_flat,
                &c1_folded,
                &eq_cyc,
                &tau_row_1,
                t_m,
                spec.s1_log_rows,
                init_state,
                |(t_loc, m_loc, c_loc, eq_loc, rv, cv), round_idx, q0, q1, q2| {
                    let tau_i = tau_row_1[round_idx];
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
        } else {
            None
        };

        if let Some(((t_after, m_after, c_after, eq_after, r_vec, c_vec), va1, vb1)) = gpu_s1 {
            *transcript = t_after;
            s1_masker = m_after;
            claim = c_after;
            eq_prefix = eq_after;
            rounds = r_vec;
            r_row = c_vec;
            a_masks_flat.clear();
            a_masks_flat.shrink_to_fit();
            b_masks_flat.clear();
            b_masks_flat.shrink_to_fit();
            va1_vb1_flat = Some((va1, vb1));
        } else {
            for round in 0..spec.s1_log_rows {
                let tau_i = tau_row_1[round];
                let need_q1 = tau_i.is_zero();
                let eq_hi = eq_table(&tau_row_1[round + 1..]);
                let num_pairs = eq_hi.len();

                let (ab_q0, ab_q1, ab_q2) = if let Some((ref a_flat, ref b_flat, cur_stride)) =
                    s1_folded
                {
                    debug_assert_eq!(cur_stride, num_pairs * 2);
                    if t_m < 16 && num_pairs >= 256 {
                        let mut t0 = Gf128::ZERO;
                        let mut t1 = Gf128::ZERO;
                        let mut t2 = Gf128::ZERO;
                        for j in 0..t_m {
                            let w_cyc = eq_cyc[j];
                            let aa = &a_flat[j * cur_stride..(j + 1) * cur_stride];
                            let bb = &b_flat[j * cur_stride..(j + 1) * cur_stride];
                            let (lt0, lt1, lt2) = (0..num_pairs)
                                .into_par_iter()
                                .with_min_len(256)
                                .fold(
                                    || ([0u128; 2], [0u128; 2], [0u128; 2]),
                                    |(mut s0, mut s1, mut s2), p| {
                                        let a0 = aa[2 * p];
                                        let a1 = aa[2 * p + 1];
                                        if a0.is_zero() && a1.is_zero() {
                                            return (s0, s1, s2);
                                        }
                                        let b0 = bb[2 * p];
                                        let b1 = bb[2 * p + 1];
                                        if b0.is_zero() && b1.is_zero() {
                                            return (s0, s1, s2);
                                        }
                                        let wp = eq_hi[p].0;
                                        let da = a0 + a1;
                                        let db = b0 + b1;
                                        let p0 = (a0 * b0).0;
                                        let p2 = (da * db).0;
                                        let (l0, h0) = clmul_u128_unreduced(wp, p0);
                                        let (l2, h2) = clmul_u128_unreduced(wp, p2);
                                        s0[0] ^= l0;
                                        s0[1] ^= h0;
                                        s2[0] ^= l2;
                                        s2[1] ^= h2;
                                        if need_q1 {
                                            let p1 = (a0 * db + da * b0).0;
                                            let (l1, h1) = clmul_u128_unreduced(wp, p1);
                                            s1[0] ^= l1;
                                            s1[1] ^= h1;
                                        }
                                        (s0, s1, s2)
                                    },
                                )
                                .reduce(
                                    || ([0u128; 2], [0u128; 2], [0u128; 2]),
                                    |(a0, a1, a2), (b0, b1, b2)| {
                                        (
                                            [a0[0] ^ b0[0], a0[1] ^ b0[1]],
                                            [a1[0] ^ b1[0], a1[1] ^ b1[1]],
                                            [a2[0] ^ b2[0], a2[1] ^ b2[1]],
                                        )
                                    },
                                );
                            t0 += w_cyc * Gf128(reduce_gf128_256(lt0[0], lt0[1]));
                            t2 += w_cyc * Gf128(reduce_gf128_256(lt2[0], lt2[1]));
                            if need_q1 {
                                t1 += w_cyc * Gf128(reduce_gf128_256(lt1[0], lt1[1]));
                            }
                        }
                        (t0, t1, t2)
                    } else {
                        (0..t_m)
                            .into_par_iter()
                            .map(|j| {
                                let w_cyc = eq_cyc[j];
                                let aa = &a_flat[j * cur_stride..(j + 1) * cur_stride];
                                let bb = &b_flat[j * cur_stride..(j + 1) * cur_stride];
                                let mut s0 = [0u128; 2];
                                let mut s1 = [0u128; 2];
                                let mut s2 = [0u128; 2];
                                for p in 0..num_pairs {
                                    let a0 = aa[2 * p];
                                    let a1 = aa[2 * p + 1];
                                    if a0.is_zero() && a1.is_zero() {
                                        continue;
                                    }
                                    let b0 = bb[2 * p];
                                    let b1 = bb[2 * p + 1];
                                    if b0.is_zero() && b1.is_zero() {
                                        continue;
                                    }
                                    let wp = eq_hi[p].0;
                                    let da = a0 + a1;
                                    let db = b0 + b1;
                                    let (l0, h0) = clmul_u128_unreduced(wp, (a0 * b0).0);
                                    let (l2, h2) = clmul_u128_unreduced(wp, (da * db).0);
                                    s0[0] ^= l0;
                                    s0[1] ^= h0;
                                    s2[0] ^= l2;
                                    s2[1] ^= h2;
                                    if need_q1 {
                                        let (l1, h1) =
                                            clmul_u128_unreduced(wp, (a0 * db + da * b0).0);
                                        s1[0] ^= l1;
                                        s1[1] ^= h1;
                                    }
                                }
                                let t0 = Gf128(reduce_gf128_256(s0[0], s0[1]));
                                let t2 = Gf128(reduce_gf128_256(s2[0], s2[1]));
                                let t1 = if need_q1 {
                                    Gf128(reduce_gf128_256(s1[0], s1[1]))
                                } else {
                                    Gf128::ZERO
                                };
                                (w_cyc * t0, w_cyc * t1, w_cyc * t2)
                            })
                            .reduce(
                                || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                                |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                            )
                    }
                } else if round == 0 {
                    // Round 0: Pure `GF(2)` boolean bit-AND + XOR accumulation (ZERO `pmull`s per byte!)
                    let eval_byte_range = |ab: &[u8], bb: &[u8], range: std::ops::Range<usize>| {
                        let mut t0 = Gf128::ZERO;
                        let mut t1 = Gf128::ZERO;
                        let mut t2 = Gf128::ZERO;
                        for bi in range {
                            let a_byte = ab[bi];
                            let b_byte = bb[bi];
                            if a_byte == 0 || b_byte == 0 {
                                continue;
                            }
                            let ea = a_byte & 0x55;
                            let oa = (a_byte >> 1) & 0x55;
                            let eb = b_byte & 0x55;
                            let ob = (b_byte >> 1) & 0x55;
                            let da = ea ^ oa;
                            let db = eb ^ ob;
                            let p0_bits = ea & eb;
                            let p2_bits = da & db;
                            let p1_bits = if need_q1 { (ea & db) ^ (da & eb) } else { 0 };
                            if (p0_bits | p2_bits | p1_bits) == 0 {
                                continue;
                            }
                            let base = bi * 4;
                            if (p0_bits & 0x01) != 0 {
                                t0 += eq_hi[base];
                            }
                            if (p0_bits & 0x04) != 0 {
                                t0 += eq_hi[base + 1];
                            }
                            if (p0_bits & 0x10) != 0 {
                                t0 += eq_hi[base + 2];
                            }
                            if (p0_bits & 0x40) != 0 {
                                t0 += eq_hi[base + 3];
                            }
                            if (p2_bits & 0x01) != 0 {
                                t2 += eq_hi[base];
                            }
                            if (p2_bits & 0x04) != 0 {
                                t2 += eq_hi[base + 1];
                            }
                            if (p2_bits & 0x10) != 0 {
                                t2 += eq_hi[base + 2];
                            }
                            if (p2_bits & 0x40) != 0 {
                                t2 += eq_hi[base + 3];
                            }
                            if need_q1 && p1_bits != 0 {
                                if (p1_bits & 0x01) != 0 {
                                    t1 += eq_hi[base];
                                }
                                if (p1_bits & 0x04) != 0 {
                                    t1 += eq_hi[base + 1];
                                }
                                if (p1_bits & 0x10) != 0 {
                                    t1 += eq_hi[base + 2];
                                }
                                if (p1_bits & 0x40) != 0 {
                                    t1 += eq_hi[base + 3];
                                }
                            }
                        }
                        (t0, t1, t2)
                    };
                    if t_m < 16 && s1_bytes >= 256 {
                        let mut s0_tot = Gf128::ZERO;
                        let mut s1_tot = Gf128::ZERO;
                        let mut s2_tot = Gf128::ZERO;
                        let nc = s1_bytes.div_ceil(256);
                        for j in 0..t_m {
                            let w_cyc = eq_cyc[j];
                            let ab = &a_masks_flat[j * s1_bytes..(j + 1) * s1_bytes];
                            let bb = &b_masks_flat[j * s1_bytes..(j + 1) * s1_bytes];
                            let (t0, t1, t2) = (0..nc)
                                .into_par_iter()
                                .map(|ci| {
                                    eval_byte_range(
                                        ab,
                                        bb,
                                        ci * 256..((ci + 1) * 256).min(s1_bytes),
                                    )
                                })
                                .reduce(
                                    || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                                    |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                                );
                            s0_tot += w_cyc * t0;
                            s1_tot += w_cyc * t1;
                            s2_tot += w_cyc * t2;
                        }
                        (s0_tot, s1_tot, s2_tot)
                    } else {
                        (0..t_m)
                            .into_par_iter()
                            .map(|j| {
                                let w_cyc = eq_cyc[j];
                                let ab = &a_masks_flat[j * s1_bytes..(j + 1) * s1_bytes];
                                let bb = &b_masks_flat[j * s1_bytes..(j + 1) * s1_bytes];
                                let (t0, t1, t2) = eval_byte_range(ab, bb, 0..s1_bytes);
                                (w_cyc * t0, w_cyc * t1, w_cyc * t2)
                            })
                            .reduce(
                                || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                                |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                            )
                    }
                } else if round == 1 {
                    // Round 1: Precomputed L1 256-entry nibble-pair product LUT (`8 KiB`, zero `a0*b0` muls!)
                    let eq_r = eq_table(&r_row);
                    let mut val2 = [Gf128::ZERO; 4];
                    val2[1] = eq_r[0];
                    val2[2] = eq_r[1];
                    val2[3] = eq_r[0] + eq_r[1];
                    let mut lut1_p0 = [Gf128::ZERO; 256];
                    let mut lut1_p1 = [Gf128::ZERO; 256];
                    let mut lut1_p2 = [Gf128::ZERO; 256];
                    for an in 1..16usize {
                        let a0 = val2[an & 3];
                        let da = a0 + val2[an >> 2];
                        for bn in 1..16usize {
                            let b0 = val2[bn & 3];
                            let db = b0 + val2[bn >> 2];
                            let idx = (an << 4) | bn;
                            lut1_p0[idx] = a0 * b0;
                            lut1_p2[idx] = da * db;
                            if need_q1 {
                                lut1_p1[idx] = a0 * db + da * b0;
                            }
                        }
                    }
                    let eval_r1_bytes = |ab: &[u8], bb: &[u8], range: std::ops::Range<usize>| {
                        let mut s0 = [0u128; 2];
                        let mut s1 = [0u128; 2];
                        let mut s2 = [0u128; 2];
                        for bi in range {
                            let a_byte = ab[bi];
                            let b_byte = bb[bi];
                            if a_byte == 0 || b_byte == 0 {
                                continue;
                            }
                            let an0 = (a_byte & 0x0f) as usize;
                            let bn0 = (b_byte & 0x0f) as usize;
                            if an0 != 0 && bn0 != 0 {
                                let idx = (an0 << 4) | bn0;
                                let wp = eq_hi[2 * bi].0;
                                let (l0, h0) = clmul_u128_unreduced(wp, lut1_p0[idx].0);
                                let (l2, h2) = clmul_u128_unreduced(wp, lut1_p2[idx].0);
                                s0[0] ^= l0;
                                s0[1] ^= h0;
                                s2[0] ^= l2;
                                s2[1] ^= h2;
                                if need_q1 {
                                    let (l1, h1) = clmul_u128_unreduced(wp, lut1_p1[idx].0);
                                    s1[0] ^= l1;
                                    s1[1] ^= h1;
                                }
                            }
                            let an1 = (a_byte >> 4) as usize;
                            let bn1 = (b_byte >> 4) as usize;
                            if an1 != 0 && bn1 != 0 {
                                let idx = (an1 << 4) | bn1;
                                let wp = eq_hi[2 * bi + 1].0;
                                let (l0, h0) = clmul_u128_unreduced(wp, lut1_p0[idx].0);
                                let (l2, h2) = clmul_u128_unreduced(wp, lut1_p2[idx].0);
                                s0[0] ^= l0;
                                s0[1] ^= h0;
                                s2[0] ^= l2;
                                s2[1] ^= h2;
                                if need_q1 {
                                    let (l1, h1) = clmul_u128_unreduced(wp, lut1_p1[idx].0);
                                    s1[0] ^= l1;
                                    s1[1] ^= h1;
                                }
                            }
                        }
                        (
                            Gf128(reduce_gf128_256(s0[0], s0[1])),
                            if need_q1 {
                                Gf128(reduce_gf128_256(s1[0], s1[1]))
                            } else {
                                Gf128::ZERO
                            },
                            Gf128(reduce_gf128_256(s2[0], s2[1])),
                        )
                    };
                    if t_m < 16 && s1_bytes >= 256 {
                        let mut s0_tot = Gf128::ZERO;
                        let mut s1_tot = Gf128::ZERO;
                        let mut s2_tot = Gf128::ZERO;
                        let nc = s1_bytes.div_ceil(256);
                        for j in 0..t_m {
                            let w_cyc = eq_cyc[j];
                            let ab = &a_masks_flat[j * s1_bytes..(j + 1) * s1_bytes];
                            let bb = &b_masks_flat[j * s1_bytes..(j + 1) * s1_bytes];
                            let (t0, t1, t2) = (0..nc)
                                .into_par_iter()
                                .map(|ci| {
                                    eval_r1_bytes(ab, bb, ci * 256..((ci + 1) * 256).min(s1_bytes))
                                })
                                .reduce(
                                    || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                                    |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                                );
                            s0_tot += w_cyc * t0;
                            s1_tot += w_cyc * t1;
                            s2_tot += w_cyc * t2;
                        }
                        (s0_tot, s1_tot, s2_tot)
                    } else {
                        (0..t_m)
                            .into_par_iter()
                            .map(|j| {
                                let w_cyc = eq_cyc[j];
                                let ab = &a_masks_flat[j * s1_bytes..(j + 1) * s1_bytes];
                                let bb = &b_masks_flat[j * s1_bytes..(j + 1) * s1_bytes];
                                let (t0, t1, t2) = eval_r1_bytes(ab, bb, 0..s1_bytes);
                                (w_cyc * t0, w_cyc * t1, w_cyc * t2)
                            })
                            .reduce(
                                || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                                |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                            )
                    }
                } else if round == 2 {
                    // Round 2: 16-entry nibble LUT + unreduced 256-bit accumulation (`pairs_per_byte == 1`)
                    let eq_r = eq_table(&r_row);
                    let mut val_lut = [Gf128::ZERO; 16];
                    for bits in 1..16usize {
                        let mut acc = Gf128::ZERO;
                        for b in 0..4 {
                            if ((bits >> b) & 1) != 0 {
                                acc += eq_r[b];
                            }
                        }
                        val_lut[bits] = acc;
                    }
                    let eval_r2_bytes = |ab: &[u8], bb: &[u8], range: std::ops::Range<usize>| {
                        let mut s0 = [0u128; 2];
                        let mut s1 = [0u128; 2];
                        let mut s2 = [0u128; 2];
                        for bi in range {
                            let a_byte = ab[bi];
                            let b_byte = bb[bi];
                            if a_byte == 0 || b_byte == 0 {
                                continue;
                            }
                            let a0 = val_lut[(a_byte & 0x0f) as usize];
                            let a1 = val_lut[(a_byte >> 4) as usize];
                            let b0 = val_lut[(b_byte & 0x0f) as usize];
                            let b1 = val_lut[(b_byte >> 4) as usize];
                            let wp = eq_hi[bi].0;
                            let da = a0 + a1;
                            let db = b0 + b1;
                            let (l0, h0) = clmul_u128_unreduced(wp, (a0 * b0).0);
                            let (l2, h2) = clmul_u128_unreduced(wp, (da * db).0);
                            s0[0] ^= l0;
                            s0[1] ^= h0;
                            s2[0] ^= l2;
                            s2[1] ^= h2;
                            if need_q1 {
                                let (l1, h1) = clmul_u128_unreduced(wp, (a0 * db + da * b0).0);
                                s1[0] ^= l1;
                                s1[1] ^= h1;
                            }
                        }
                        (
                            Gf128(reduce_gf128_256(s0[0], s0[1])),
                            if need_q1 {
                                Gf128(reduce_gf128_256(s1[0], s1[1]))
                            } else {
                                Gf128::ZERO
                            },
                            Gf128(reduce_gf128_256(s2[0], s2[1])),
                        )
                    };
                    if t_m < 16 && s1_bytes >= 256 {
                        let mut s0_tot = Gf128::ZERO;
                        let mut s1_tot = Gf128::ZERO;
                        let mut s2_tot = Gf128::ZERO;
                        let nc = s1_bytes.div_ceil(256);
                        for j in 0..t_m {
                            let w_cyc = eq_cyc[j];
                            let ab = &a_masks_flat[j * s1_bytes..(j + 1) * s1_bytes];
                            let bb = &b_masks_flat[j * s1_bytes..(j + 1) * s1_bytes];
                            let (t0, t1, t2) = (0..nc)
                                .into_par_iter()
                                .map(|ci| {
                                    eval_r2_bytes(ab, bb, ci * 256..((ci + 1) * 256).min(s1_bytes))
                                })
                                .reduce(
                                    || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                                    |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                                );
                            s0_tot += w_cyc * t0;
                            s1_tot += w_cyc * t1;
                            s2_tot += w_cyc * t2;
                        }
                        (s0_tot, s1_tot, s2_tot)
                    } else {
                        (0..t_m)
                            .into_par_iter()
                            .map(|j| {
                                let w_cyc = eq_cyc[j];
                                let ab = &a_masks_flat[j * s1_bytes..(j + 1) * s1_bytes];
                                let bb = &b_masks_flat[j * s1_bytes..(j + 1) * s1_bytes];
                                let (t0, t1, t2) = eval_r2_bytes(ab, bb, 0..s1_bytes);
                                (w_cyc * t0, w_cyc * t1, w_cyc * t2)
                            })
                            .reduce(
                                || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                                |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                            )
                    }
                } else {
                    // Rounds `3 .. fold_round`: fast raw-byte zero skip BEFORE LUT evaluation + unreduced 256-bit accumulation!
                    let eq_r = eq_table(&r_row);
                    let b_shift = round - 3;
                    let stride = 1usize << b_shift;
                    let mut byte_luts = vec![Gf128::ZERO; stride * 256];
                    for s_off in 0..stride {
                        let lut = &mut byte_luts[s_off * 256..(s_off + 1) * 256];
                        for b in 0..8usize {
                            let w = eq_r[(s_off << 3) + b];
                            let bit = 1usize << b;
                            for prev in 0..bit {
                                lut[prev | bit] = lut[prev] + w;
                            }
                        }
                    }
                    let eval_slice = |bytes: &[u8], off: usize| -> Gf128 {
                        let mut acc = Gf128::ZERO;
                        for s_off in 0..stride {
                            let byte = bytes[off + s_off];
                            if byte != 0 {
                                acc += byte_luts[(s_off << 8) + byte as usize];
                            }
                        }
                        acc
                    };
                    (0..t_m)
                        .into_par_iter()
                        .map(|j| {
                            let w_cyc = eq_cyc[j];
                            let ab = &a_masks_flat[j * s1_bytes..(j + 1) * s1_bytes];
                            let bb = &b_masks_flat[j * s1_bytes..(j + 1) * s1_bytes];
                            let mut s0 = [0u128; 2];
                            let mut s1 = [0u128; 2];
                            let mut s2 = [0u128; 2];
                            for p in 0..num_pairs {
                                let off0 = (2 * p) * stride;
                                let off1 = off0 + stride;
                                let a0 = eval_slice(ab, off0);
                                let a1 = eval_slice(ab, off1);
                                if a0.is_zero() && a1.is_zero() {
                                    continue;
                                }
                                let b0 = eval_slice(bb, off0);
                                let b1 = eval_slice(bb, off1);
                                if b0.is_zero() && b1.is_zero() {
                                    continue;
                                }
                                let wp = eq_hi[p].0;
                                let da = a0 + a1;
                                let db = b0 + b1;
                                let (l0, h0) = clmul_u128_unreduced(wp, (a0 * b0).0);
                                let (l2, h2) = clmul_u128_unreduced(wp, (da * db).0);
                                s0[0] ^= l0;
                                s0[1] ^= h0;
                                s2[0] ^= l2;
                                s2[1] ^= h2;
                                if need_q1 {
                                    let (l1, h1) = clmul_u128_unreduced(wp, (a0 * db + da * b0).0);
                                    s1[0] ^= l1;
                                    s1[1] ^= h1;
                                }
                            }
                            let t0 = Gf128(reduce_gf128_256(s0[0], s0[1]));
                            let t2 = Gf128(reduce_gf128_256(s2[0], s2[1]));
                            let t1 = if need_q1 {
                                Gf128(reduce_gf128_256(s1[0], s1[1]))
                            } else {
                                Gf128::ZERO
                            };
                            (w_cyc * t0, w_cyc * t1, w_cyc * t2)
                        })
                        .reduce(
                            || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                            |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                        )
                };
                let mut c_q0 = Gf128::ZERO;
                let mut c_q1 = Gf128::ZERO;
                for p in 0..num_pairs {
                    c_q0 += eq_hi[p] * c1_folded[2 * p];
                    if need_q1 {
                        c_q1 += eq_hi[p] * (c1_folded[2 * p] + c1_folded[2 * p + 1]);
                    }
                }
                let rp =
                    gruen_deg3_round(tau_i, claim, eq_prefix, ab_q0 + c_q0, ab_q2, ab_q1 + c_q1);
                let (sent_rp, r) = ZkRoundMasker::opt_mask_round(
                    s1_masker.as_mut(),
                    round,
                    rp.clone(),
                    transcript,
                );
                claim = rp.eval_at(claim, r);
                eq_prefix *= Gf128::ONE + tau_i + r;
                rounds.push(sent_rp);
                r_row.push(r);
                fold_lsb_in_place(&mut c1_folded, r);

                if let Some((ref mut a_flat, ref mut b_flat, ref mut cur_stride)) = s1_folded {
                    fold_lsb_in_place(a_flat, r);
                    fold_lsb_in_place(b_flat, r);
                    *cur_stride /= 2;
                } else if round + 1 == fold_round {
                    // Materialize flat contiguous `(a_fold_flat, b_fold_flat)` in ONE pass and drop `a_masks_flat`/`b_masks_flat`!
                    let eq_r = eq_table(&r_row);
                    let out_len = s1_rows_padded >> fold_round;
                    let stride = 1usize << (fold_round - 3);
                    let mut a_flat = vec![Gf128::ZERO; t_m * out_len];
                    let mut b_flat = vec![Gf128::ZERO; t_m * out_len];
                    let mut byte_luts = vec![Gf128::ZERO; stride * 256];
                    for s_off in 0..stride {
                        let lut = &mut byte_luts[s_off * 256..(s_off + 1) * 256];
                        for b in 0..8usize {
                            let w = eq_r[(s_off << 3) + b];
                            let bit = 1usize << b;
                            for prev in 0..bit {
                                lut[prev | bit] = lut[prev] + w;
                            }
                        }
                    }
                    a_flat
                        .par_chunks_mut(out_len)
                        .zip(b_flat.par_chunks_mut(out_len))
                        .enumerate()
                        .for_each(|(j, (aa, b_out))| {
                            let ab = &a_masks_flat[j * s1_bytes..(j + 1) * s1_bytes];
                            let bb = &b_masks_flat[j * s1_bytes..(j + 1) * s1_bytes];
                            if stride == 1 {
                                for i in 0..out_len {
                                    aa[i] = byte_luts[ab[i] as usize];
                                    b_out[i] = byte_luts[bb[i] as usize];
                                }
                            } else {
                                for i in 0..out_len {
                                    let off = i * stride;
                                    let mut a_acc = Gf128::ZERO;
                                    let mut b_acc = Gf128::ZERO;
                                    for s_off in 0..stride {
                                        let abyte = ab[off + s_off];
                                        if abyte != 0 {
                                            a_acc += byte_luts[(s_off << 8) + abyte as usize];
                                        }
                                        let bbyte = bb[off + s_off];
                                        if bbyte != 0 {
                                            b_acc += byte_luts[(s_off << 8) + bbyte as usize];
                                        }
                                    }
                                    aa[i] = a_acc;
                                    b_out[i] = b_acc;
                                }
                            }
                        });
                    a_masks_flat.clear();
                    a_masks_flat.shrink_to_fit();
                    b_masks_flat.clear();
                    b_masks_flat.shrink_to_fit();
                    s1_folded = Some((a_flat, b_flat, out_len));
                }
            }
            if let Some((af, bf, st)) = s1_folded {
                debug_assert_eq!(st, 1);
                va1_vb1_flat = Some((af, bf));
            } else {
                // `fold_round == spec.s1_log_rows`: evaluate terminal `1`-element projection per call!
                let eq_r = eq_table(&r_row);
                let mut byte_luts = vec![Gf128::ZERO; s1_bytes * 256];
                for s_off in 0..s1_bytes {
                    let lut = &mut byte_luts[s_off * 256..(s_off + 1) * 256];
                    for b in 0..8usize {
                        let w = eq_r[(s_off << 3) + b];
                        let bit = 1usize << b;
                        for prev in 0..bit {
                            lut[prev | bit] = lut[prev] + w;
                        }
                    }
                }
                let mut af = vec![Gf128::ZERO; t_m];
                let mut bf = vec![Gf128::ZERO; t_m];
                af.par_iter_mut()
                    .zip(bf.par_iter_mut())
                    .enumerate()
                    .for_each(|(j, (da, db))| {
                        let ab = &a_masks_flat[j * s1_bytes..(j + 1) * s1_bytes];
                        let bb = &b_masks_flat[j * s1_bytes..(j + 1) * s1_bytes];
                        let mut a_acc = Gf128::ZERO;
                        let mut b_acc = Gf128::ZERO;
                        for s_off in 0..s1_bytes {
                            let abyte = ab[s_off];
                            if abyte != 0 {
                                a_acc += byte_luts[(s_off << 8) + abyte as usize];
                            }
                            let bbyte = bb[s_off];
                            if bbyte != 0 {
                                b_acc += byte_luts[(s_off << 8) + bbyte as usize];
                            }
                        }
                        *da = a_acc;
                        *db = b_acc;
                    });
                va1_vb1_flat = Some((af, bf));
            }
        }
        let eq1_inv = eq_prefix.inv().unwrap();
        let claim_cyc = claim * eq1_inv;
        let final_zv = s1_masker.map(|m_sk| {
            zk.as_deref_mut()
                .unwrap()
                .finish_sumcheck(m_sk, &r_row, claim)
        });
        (
            Some(SumcheckProof { rounds }),
            r_row,
            claim_cyc,
            final_zv.map(|z| z.lin.scale(eq1_inv)),
        )
    } else {
        (
            None,
            Vec::new(),
            Gf128::ZERO,
            zk.is_some().then(ZkLinear::zero),
        )
    };

    let mut va2_vb2_flat: Option<(Vec<Gf128>, Vec<Gf128>)> = None;
    let (s2_row_proof, r_row_2, claim_2_cyc, claim_2_lin) = if has_s2 {
        let s2 = spec.flat_s2();
        let tau_row_2 = transcript.challenge_vec(spec.s2_log_rows);
        let s2_rows_padded = 1usize << spec.s2_log_rows;
        let mut a2_flat = vec![Gf128::ZERO; t_m * s2_rows_padded];
        let mut b2_flat = vec![Gf128::ZERO; t_m * s2_rows_padded];
        a2_flat
            .par_chunks_mut(s2_rows_padded)
            .zip(b2_flat.par_chunks_mut(s2_rows_padded))
            .enumerate()
            .for_each(|(j, (aa, bb))| {
                let w = &flat_rows[j * row_words..(j + 1) * row_words];
                for r in 0..s2.num_rows {
                    let (sa, sb) = eval_flat_s2_ab(s2, r, w, c1);
                    aa[r] = sa;
                    bb[r] = sb;
                }
            });
        // O(nnz(C2)) `c2_folded` via linearity of `w_folded`!
        let mut c2_folded = vec![Gf128::ZERO; s2_rows_padded];
        c2_folded[..s2.num_rows]
            .par_iter_mut()
            .enumerate()
            .for_each(|(r, dst)| {
                let mut acc = Gf128::ZERO;
                for &(col, coeff) in s2.c_row(r) {
                    acc += coeff * w_folded[col as usize];
                }
                *dst = acc;
            });

        let mut s2_masker = zk.as_deref_mut().map(|z| {
            z.begin_sumcheck(
                spec.s2_log_rows,
                3,
                Gf128::ZERO,
                &ZkLinear::zero(),
                transcript,
            )
        });
        let mut rounds = Vec::with_capacity(spec.s2_log_rows);
        let mut r_row = Vec::with_capacity(spec.s2_log_rows);
        let mut claim = Gf128::ZERO;
        let mut eq_prefix = Gf128::ONE;
        let mut cur_s2_stride = s2_rows_padded;
        for round in 0..spec.s2_log_rows {
            let tau_i = tau_row_2[round];
            let need_q1 = tau_i.is_zero();
            let eq_hi = eq_table(&tau_row_2[round + 1..]);
            let num_pairs = eq_hi.len();
            debug_assert_eq!(cur_s2_stride, num_pairs * 2);
            let (ab_q0, ab_q1, ab_q2) = (0..t_m)
                .into_par_iter()
                .map(|j| {
                    let w_cyc = eq_cyc[j];
                    let aa = &a2_flat[j * cur_s2_stride..(j + 1) * cur_s2_stride];
                    let bb = &b2_flat[j * cur_s2_stride..(j + 1) * cur_s2_stride];
                    let mut s0 = [0u128; 2];
                    let mut s1 = [0u128; 2];
                    let mut s2_acc = [0u128; 2];
                    for p in 0..num_pairs {
                        let a0 = aa[2 * p];
                        let a1 = aa[2 * p + 1];
                        if a0.is_zero() && a1.is_zero() {
                            continue;
                        }
                        let b0 = bb[2 * p];
                        let b1 = bb[2 * p + 1];
                        if b0.is_zero() && b1.is_zero() {
                            continue;
                        }
                        let wp = eq_hi[p].0;
                        let da = a0 + a1;
                        let db = b0 + b1;
                        let (l0, h0) = clmul_u128_unreduced(wp, (a0 * b0).0);
                        let (l2, h2) = clmul_u128_unreduced(wp, (da * db).0);
                        s0[0] ^= l0;
                        s0[1] ^= h0;
                        s2_acc[0] ^= l2;
                        s2_acc[1] ^= h2;
                        if need_q1 {
                            let (l1, h1) = clmul_u128_unreduced(wp, (a0 * db + da * b0).0);
                            s1[0] ^= l1;
                            s1[1] ^= h1;
                        }
                    }
                    let t0 = Gf128(reduce_gf128_256(s0[0], s0[1]));
                    let t2 = Gf128(reduce_gf128_256(s2_acc[0], s2_acc[1]));
                    let t1 = if need_q1 {
                        Gf128(reduce_gf128_256(s1[0], s1[1]))
                    } else {
                        Gf128::ZERO
                    };
                    (w_cyc * t0, w_cyc * t1, w_cyc * t2)
                })
                .reduce(
                    || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                    |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                );
            let mut c_q0 = Gf128::ZERO;
            let mut c_q1 = Gf128::ZERO;
            for p in 0..num_pairs {
                c_q0 += eq_hi[p] * c2_folded[2 * p];
                if need_q1 {
                    c_q1 += eq_hi[p] * (c2_folded[2 * p] + c2_folded[2 * p + 1]);
                }
            }
            let rp = gruen_deg3_round(tau_i, claim, eq_prefix, ab_q0 + c_q0, ab_q2, ab_q1 + c_q1);
            let (sent_rp, r) =
                ZkRoundMasker::opt_mask_round(s2_masker.as_mut(), round, rp.clone(), transcript);
            claim = rp.eval_at(claim, r);
            eq_prefix *= Gf128::ONE + tau_i + r;
            rounds.push(sent_rp);
            r_row.push(r);
            fold_lsb_in_place(&mut a2_flat, r);
            fold_lsb_in_place(&mut b2_flat, r);
            cur_s2_stride /= 2;
            fold_lsb_in_place(&mut c2_folded, r);
        }
        debug_assert_eq!(cur_s2_stride, 1);
        va2_vb2_flat = Some((a2_flat, b2_flat));
        let eq2_inv = eq_prefix.inv().unwrap();
        let claim_cyc = claim * eq2_inv;
        let final_zv = s2_masker.map(|m_sk| {
            zk.as_deref_mut()
                .unwrap()
                .finish_sumcheck(m_sk, &r_row, claim)
        });
        (
            Some(SumcheckProof { rounds }),
            r_row,
            claim_cyc,
            final_zv.map(|z| z.lin.scale(eq2_inv)),
        )
    } else {
        (
            None,
            Vec::new(),
            Gf128::ZERO,
            zk.is_some().then(ZkLinear::zero),
        )
    };
    drop(w_folded);
    drop(eq_cyc);
    let tp_s12 = tp0.elapsed().as_secs_f64() * 1e3;

    let gamma_sc = transcript.challenge_gf128();
    let mut comb_claim = claim_1_cyc + gamma_sc * claim_2_cyc;
    let comb_lin = if zk.is_some() {
        let mut l = claim_1_lin.unwrap();
        l.add_scaled_in_place(&claim_2_lin.unwrap(), gamma_sc);
        Some(l)
    } else {
        None
    };

    // Eliminate the 3rd full matrix pass!
    // `va1/vb1` and `va2/vb2` are ALREADY flat `Vec<Gf128>` buffers of length `t_m` (zero copy!)!
    let eq_r1 = if has_s1 {
        eq_table(&r_row_1)
    } else {
        Vec::new()
    };
    let eq_r2 = if has_s2 {
        eq_table(&r_row_2)
    } else {
        Vec::new()
    };
    let mut col_w_c = vec![Gf128::ZERO; row_bits + 1];
    if has_s1 {
        let s1 = spec.flat_s1();
        for r in 0..s1.num_rows {
            let er = eq_r1[r];
            for &col in s1.c_row(r) {
                col_w_c[col as usize] += er;
            }
        }
    }
    if has_s2 {
        let s2 = spec.flat_s2();
        for r in 0..s2.num_rows {
            let er = gamma_sc * eq_r2[r];
            for &(col, coeff) in s2.c_row(r) {
                col_w_c[col as usize] += er * coeff;
            }
        }
    }
    let c_const_comb = col_w_c[c1];
    let (mut ca1, mut cb1) =
        va1_vb1_flat.unwrap_or_else(|| (vec![Gf128::ZERO; t_m], vec![Gf128::ZERO; t_m]));
    let (mut ca2, mut cb2) =
        va2_vb2_flat.unwrap_or_else(|| (vec![Gf128::ZERO; t_m], vec![Gf128::ZERO; t_m]));
    let mut cc_comb: Vec<Gf128> = (0..t_m)
        .into_par_iter()
        .map(|j| {
            let w = &flat_rows[j * row_words..(j + 1) * row_words];
            let mut acc = c_const_comb;
            for (seg, &word) in w.iter().enumerate() {
                let mut x = word;
                let base = seg * 64;
                while x != 0 {
                    let b = x.trailing_zeros() as usize;
                    acc += col_w_c[base + b];
                    x &= x - 1;
                }
            }
            acc
        })
        .collect();

    let mut cyc_masker = zk.as_deref_mut().map(|z| {
        z.begin_sumcheck(
            log_rows,
            3,
            comb_claim,
            comb_lin.as_ref().unwrap(),
            transcript,
        )
    });
    let mut cyc_rounds = Vec::with_capacity(log_rows);
    let mut r_cyc = Vec::with_capacity(log_rows);
    let mut eq_prefix = Gf128::ONE;
    crate::zk_sumcheck::prove_dual_r1cs_gruen_with_opt_masker(
        &mut ca1,
        &mut cb1,
        &mut ca2,
        &mut cb2,
        &mut cc_comb,
        gamma_sc,
        &tau_cyc[..log_rows],
        0,
        &mut comb_claim,
        &mut eq_prefix,
        cyc_masker.as_mut(),
        &mut cyc_rounds,
        &mut r_cyc,
        transcript,
    );
    let cyc_evals = [ca1[0], cb1[0], ca2[0], cb2[0], cc_comb[0]];
    let cyc_final_zv = cyc_masker.map(|m_sk| {
        zk.as_deref_mut()
            .unwrap()
            .finish_sumcheck(m_sk, &r_cyc, comb_claim)
    });

    let (sent_cyc_evals, cyc_zvs) = if let Some(z) = zk.as_deref_mut() {
        let (sent_ce, ce_zvs) = z.blind_wires(&cyc_evals, b"cp-cyc-evals", transcript);
        let prod1 = z.prove_product(&ce_zvs[0], &ce_zvs[1], transcript);
        let prod2 = z.prove_product(&ce_zvs[2], &ce_zvs[3], transcript);
        let mut rhs_lin = prod1.lin.add(&ce_zvs[4].lin);
        rhs_lin.add_scaled_in_place(&prod2.lin, gamma_sc);
        z.assert_eq(
            &cyc_final_zv.unwrap().lin,
            &rhs_lin.scale(eq_eval(&tau_cyc, &r_cyc)),
        );
        (
            [sent_ce[0], sent_ce[1], sent_ce[2], sent_ce[3], sent_ce[4]],
            Some(ce_zvs),
        )
    } else {
        transcript.absorb_gf128_slice(b"cp-cyc-evals", &cyc_evals);
        (cyc_evals, None)
    };

    let alpha_v = transcript.challenge_vec(5);
    let alpha: [Gf128; 5] = alpha_v.try_into().unwrap();
    let (mut m_comb, c_const) =
        eval_combined_coproc_matrices(spec, &r_row_1, &r_row_2, &alpha, gamma_sc);
    let mut inner_claim = c_const;
    for i in 0..5 {
        inner_claim += alpha[i] * cyc_evals[i];
    }
    let inner_lin = cyc_zvs.as_ref().map(|zvs| {
        let mut l = ZkLinear::public(c_const);
        for i in 0..5 {
            l.add_scaled_in_place(&zvs[i].lin, alpha[i]);
        }
        l
    });
    let mut w_eval = fold_coproc_row_at_r_cyc(flat_rows, row_words, &r_cyc);
    let (inner_rounds, r_col, inner_final_zv) = prove_product2_rounds_opt(
        &mut m_comb,
        &mut w_eval,
        spec.row_log_bits,
        Some(inner_claim),
        inner_lin.as_ref(),
        zk.as_deref_mut(),
        transcript,
    );
    let row_w_eval = w_eval[0];
    let (sent_row_w_eval, row_w_zv) = if let Some(z) = zk.as_deref_mut() {
        let (sent_rw, rw_zv) = z.blind_wire(row_w_eval, b"cp-row-w", transcript);
        z.assert_eq(&inner_final_zv.unwrap().lin, &rw_zv.lin.scale(m_comb[0]));
        (sent_rw, Some(rw_zv))
    } else {
        transcript.absorb_gf128(b"cp-row-w", row_w_eval);
        (row_w_eval, None)
    };

    let mut pt = Vec::with_capacity(spec.row_log_bits + log_rows);
    pt.extend_from_slice(&r_col);
    pt.extend_from_slice(&r_cyc);
    if prof {
        let tp_end = tp0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "    [coproc {:?} log_rows={log_rows} row_bits={}] wfold={tp_wfold:.1}ms bitslice={tp_bitslice:.1}ms s12_sc={:.1}ms cyc+inner={:.1}ms total={tp_end:.1}ms",
            spec.kind,
            spec.row_log_bits,
            tp_s12 - tp_wfold - tp_bitslice,
            tp_end - tp_s12,
        );
    }
    let zk_claim = row_w_zv.map(|value| ZkBitClaim {
        comp_id,
        point: pt.clone(),
        value,
    });
    (
        CoprocR1csProof {
            log_rows,
            s1_row_proof,
            s2_row_proof,
            cyc_proof: SumcheckProof { rounds: cyc_rounds },
            cyc_evals: sent_cyc_evals,
            inner_col_proof: SumcheckProof {
                rounds: inner_rounds,
            },
            row_w_eval: sent_row_w_eval,
        },
        BitClaim {
            comp_id,
            point: pt,
            value: row_w_eval,
        },
        zk_claim,
    )
}

/// Statement-only verifier for `CoprocR1csProof` -> `MosaicPCS` `BitClaim`.
///
/// **Fiat–Shamir requirement**: Standalone callers MUST absorb the `MosaicPCS` commitment root
/// into `transcript` prior to invoking this function.
pub fn verify_coproc_r1cs(
    spec: &CoprocSpec,
    comp_id: usize,
    proof: &CoprocR1csProof,
    transcript: &mut Transcript,
) -> Result<BitClaim, PrecompileError> {
    transcript.absorb_u64(b"coproc-r1cs-tag", spec.tag);
    transcript.absorb_u64(b"coproc-r1cs-cid", comp_id as u64);
    transcript.absorb_u64(b"coproc-r1cs-log-rows", proof.log_rows as u64);
    let (claim, _) = verify_coproc_r1cs_inner(spec, comp_id, proof, None, transcript)?;
    Ok(claim)
}

/// Statement-only 120-bit ZK verifier for `CoprocR1csProof` -> `MosaicPCS` `ZkVerifyBitClaim`.
///
/// **Fiat–Shamir requirement**: Standalone callers MUST absorb both the `MosaicPCS` commitment root
/// and `cm_zk_aux` into `transcript` prior to invoking this function.
pub fn verify_coproc_r1cs_zk(
    spec: &CoprocSpec,
    comp_id: usize,
    proof: &CoprocR1csProof,
    zk: &mut ZkVerifierCtx<'_>,
    transcript: &mut Transcript,
) -> Result<ZkVerifyBitClaim, PrecompileError> {
    transcript.absorb_u64(b"coproc-r1cs-tag", spec.tag);
    transcript.absorb_u64(b"coproc-r1cs-cid", comp_id as u64);
    transcript.absorb_u64(b"coproc-r1cs-log-rows", proof.log_rows as u64);
    let (_, zk_claim) = verify_coproc_r1cs_inner(spec, comp_id, proof, Some(zk), transcript)?;
    Ok(zk_claim.expect("zk mode emits ZkVerifyBitClaim"))
}

/// Inner coprocessor R1CS verifier with optional shared ZK verifier context.
pub(crate) fn verify_coproc_r1cs_inner(
    spec: &CoprocSpec,
    comp_id: usize,
    proof: &CoprocR1csProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    transcript: &mut Transcript,
) -> Result<(BitClaim, Option<ZkVerifyBitClaim>), PrecompileError> {
    let n = proof.log_rows;
    if n == 0 || n > 28 {
        return Err(PrecompileError::Verify("coproc log_rows out of range"));
    }
    let has_s1 = spec.has_s1();
    let has_s2 = spec.has_s2();
    if proof.s1_row_proof.is_some() != has_s1 || proof.s2_row_proof.is_some() != has_s2 {
        return Err(PrecompileError::Verify("s1/s2 subproof presence mismatch"));
    }

    let tau_cyc = transcript.challenge_vec(n);

    if let Some(z) = zk.as_deref_mut() {
        let (r_row_1, claim_1_lin) = if let Some(ref s1p) = proof.s1_row_proof {
            let tau_row_1 = transcript.challenge_vec(spec.s1_log_rows);
            let (r1, f1_lin) = z
                .verify_sumcheck(s1p, &ZkLinear::zero(), spec.s1_log_rows, 3, transcript)
                .map_err(PrecompileError::Verify)?;
            let inv1 = eq_eval(&tau_row_1, &r1)
                .inv()
                .ok_or(PrecompileError::Verify("zero eq1"))?;
            (r1, f1_lin.scale(inv1))
        } else {
            (Vec::new(), ZkLinear::zero())
        };

        let (r_row_2, claim_2_lin) = if let Some(ref s2p) = proof.s2_row_proof {
            let tau_row_2 = transcript.challenge_vec(spec.s2_log_rows);
            let (r2, f2_lin) = z
                .verify_sumcheck(s2p, &ZkLinear::zero(), spec.s2_log_rows, 3, transcript)
                .map_err(PrecompileError::Verify)?;
            let inv2 = eq_eval(&tau_row_2, &r2)
                .inv()
                .ok_or(PrecompileError::Verify("zero eq2"))?;
            (r2, f2_lin.scale(inv2))
        } else {
            (Vec::new(), ZkLinear::zero())
        };

        let gamma_sc = transcript.challenge_gf128();
        let mut comb_lin = claim_1_lin;
        comb_lin.add_scaled_in_place(&claim_2_lin, gamma_sc);
        let (r_cyc, cyc_final_lin) = z
            .verify_sumcheck(&proof.cyc_proof, &comb_lin, n, 3, transcript)
            .map_err(PrecompileError::Verify)?;
        let cyc_lins = z
            .unblind_wires(&proof.cyc_evals, b"cp-cyc-evals", transcript)
            .map_err(PrecompileError::Verify)?;
        let prod1 = z
            .verify_product(&cyc_lins[0], &cyc_lins[1], transcript)
            .map_err(PrecompileError::Verify)?;
        let prod2 = z
            .verify_product(&cyc_lins[2], &cyc_lins[3], transcript)
            .map_err(PrecompileError::Verify)?;
        let mut rhs_cyc = prod1.add(&cyc_lins[4]);
        rhs_cyc.add_scaled_in_place(&prod2, gamma_sc);
        z.assert_eq(&cyc_final_lin, &rhs_cyc.scale(eq_eval(&tau_cyc, &r_cyc)));

        let alpha_v = transcript.challenge_vec(5);
        let alpha: [Gf128; 5] = alpha_v.try_into().unwrap();
        let (m_comb, c_const) =
            eval_combined_coproc_matrices(spec, &r_row_1, &r_row_2, &alpha, gamma_sc);
        let mut inner_lin = ZkLinear::public(c_const);
        for i in 0..5 {
            inner_lin.add_scaled_in_place(&cyc_lins[i], alpha[i]);
        }
        let (r_col, inner_final_lin) = z
            .verify_sumcheck(
                &proof.inner_col_proof,
                &inner_lin,
                spec.row_log_bits,
                2,
                transcript,
            )
            .map_err(PrecompileError::Verify)?;
        let row_w_lin = z
            .unblind_wire(proof.row_w_eval, b"cp-row-w", transcript)
            .map_err(PrecompileError::Verify)?;
        z.assert_eq(
            &inner_final_lin,
            &row_w_lin.scale(mle_eval(&m_comb, &r_col)),
        );

        let mut pt = Vec::with_capacity(spec.row_log_bits + n);
        pt.extend_from_slice(&r_col);
        pt.extend_from_slice(&r_cyc);
        let dummy = BitClaim {
            comp_id,
            point: pt.clone(),
            value: Gf128::ZERO,
        };
        return Ok((
            dummy,
            Some(ZkVerifyBitClaim {
                comp_id,
                point: pt,
                value_lin: row_w_lin,
            }),
        ));
    }

    let (r_row_1, claim_1_cyc) = if let Some(ref s1p) = proof.s1_row_proof {
        let tau_row_1 = transcript.challenge_vec(spec.s1_log_rows);
        let (r1, f1) = verify_sumcheck(s1p, Gf128::ZERO, spec.s1_log_rows, 3, transcript)
            .ok_or(PrecompileError::Verify("coproc s1 row sumcheck failed"))?;
        let inv1 = eq_eval(&tau_row_1, &r1)
            .inv()
            .ok_or(PrecompileError::Verify("zero eq1"))?;
        (r1, f1 * inv1)
    } else {
        (Vec::new(), Gf128::ZERO)
    };

    let (r_row_2, claim_2_cyc) = if let Some(ref s2p) = proof.s2_row_proof {
        let tau_row_2 = transcript.challenge_vec(spec.s2_log_rows);
        let (r2, f2) = verify_sumcheck(s2p, Gf128::ZERO, spec.s2_log_rows, 3, transcript)
            .ok_or(PrecompileError::Verify("coproc s2 row sumcheck failed"))?;
        let inv2 = eq_eval(&tau_row_2, &r2)
            .inv()
            .ok_or(PrecompileError::Verify("zero eq2"))?;
        (r2, f2 * inv2)
    } else {
        (Vec::new(), Gf128::ZERO)
    };

    let gamma_sc = transcript.challenge_gf128();
    let comb_claim = claim_1_cyc + gamma_sc * claim_2_cyc;
    let (r_cyc, cyc_final) = verify_sumcheck(&proof.cyc_proof, comb_claim, n, 3, transcript)
        .ok_or(PrecompileError::Verify("coproc cyc sumcheck failed"))?;
    let [va1, vb1, va2, vb2, vc_comb] = proof.cyc_evals;
    let expected_cyc = eq_eval(&tau_cyc, &r_cyc) * (va1 * vb1 + gamma_sc * (va2 * vb2) + vc_comb);
    if cyc_final != expected_cyc {
        return Err(PrecompileError::Verify("coproc cyc final mismatch"));
    }
    transcript.absorb_gf128_slice(b"cp-cyc-evals", &proof.cyc_evals);

    let alpha_v = transcript.challenge_vec(5);
    let alpha: [Gf128; 5] = alpha_v.try_into().unwrap();
    let (mut m_comb, c_const) =
        eval_combined_coproc_matrices(spec, &r_row_1, &r_row_2, &alpha, gamma_sc);
    let mut inner_claim = c_const;
    for i in 0..5 {
        inner_claim += alpha[i] * proof.cyc_evals[i];
    }
    let (r_col, inner_final) = verify_sumcheck(
        &proof.inner_col_proof,
        inner_claim,
        spec.row_log_bits,
        2,
        transcript,
    )
    .ok_or(PrecompileError::Verify("coproc inner col sumcheck failed"))?;
    for &r in &r_col {
        fold_lsb_in_place(&mut m_comb, r);
    }
    if inner_final != m_comb[0] * proof.row_w_eval {
        return Err(PrecompileError::Verify("coproc inner col final mismatch"));
    }
    transcript.absorb_gf128(b"cp-row-w", proof.row_w_eval);

    let mut pt = Vec::with_capacity(spec.row_log_bits + n);
    pt.extend_from_slice(&r_col);
    pt.extend_from_slice(&r_cyc);
    Ok((
        BitClaim {
            comp_id,
            point: pt,
            value: proof.row_w_eval,
        },
        None,
    ))
}

/// Complete Dual-R1CS + Split (IN/OUT) GKR-Bus proof for one precompile coprocessor instance.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoprocProof {
    pub log_rows: usize,
    pub s1_row_proof: Option<SumcheckProof>,
    pub s2_row_proof: Option<SumcheckProof>,
    pub cyc_proof: SumcheckProof,
    pub cyc_evals: [Gf128; 5],
    pub inner_col_proof: SumcheckProof,
    pub row_w_eval: Gf128,
    pub in_bus: CoprocBusHalfProof,
    pub out_bus: CoprocBusHalfProof,
}

#[inline(always)]
fn eval_s1_bit_row(row: &SparseRow, w: &[u64], c1: usize) -> (u8, u8, u8) {
    let parity = |terms: &[(u16, Gf128)]| -> u8 {
        let mut p = 0u64;
        for &(col, _) in terms {
            let c = col as usize;
            let b = if c == c1 {
                1u64
            } else {
                (w[c >> 6] >> (c & 63)) & 1
            };
            p ^= b;
        }
        (p & 1) as u8
    };
    (parity(&row.a), parity(&row.b), parity(&row.c))
}

#[inline(always)]
fn eval_sparse_row(row: &SparseRow, w: &[u64], c1: usize) -> (Gf128, Gf128, Gf128) {
    let eval_vec = |terms: &[(u16, Gf128)]| -> Gf128 {
        let mut acc = Gf128::ZERO;
        for &(col, coeff) in terms {
            let c = col as usize;
            let bit = if c == c1 {
                1u64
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

#[inline(always)]
fn eval_s1_wide_bit_row(row: &WideSparseRow, w: &[u64], c1: usize) -> (u8, u8, u8) {
    let parity = |terms: &[(u32, Gf128)]| -> u8 {
        let mut p = 0u64;
        for &(col, _) in terms {
            let c = col as usize;
            let b = if c == c1 {
                1u64
            } else {
                (w[c >> 6] >> (c & 63)) & 1
            };
            p ^= b;
        }
        (p & 1) as u8
    };
    (parity(&row.a), parity(&row.b), parity(&row.c))
}

#[inline(always)]
fn eval_wide_sparse_row(row: &WideSparseRow, w: &[u64], c1: usize) -> (Gf128, Gf128, Gf128) {
    let eval_vec = |terms: &[(u32, Gf128)]| -> Gf128 {
        let mut acc = Gf128::ZERO;
        for &(col, coeff) in terms {
            let c = col as usize;
            let bit = if c == c1 {
                1u64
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

/// Check every R1CS constraint of `spec` across all packed rows (used by unit tests).
pub fn check_coproc_r1cs(spec: &CoprocSpec, flat_rows: &[u64]) -> Result<(), String> {
    let w_words = spec.row_u64_words();
    let c1 = spec.col_const_one();
    assert_eq!(flat_rows.len() % w_words, 0);
    let n_rows = flat_rows.len() / w_words;
    for (idx, w) in flat_rows.chunks_exact(w_words).enumerate() {
        for (r, row) in spec.s1_rows.iter().enumerate() {
            let (a, b, c) = eval_s1_bit_row(row, w, c1);
            if (a & b) != c {
                return Err(format!(
                    "{:?} s1 row {r} failed at instance {idx}/{n_rows}: a={a} b={b} c={c}",
                    spec.kind
                ));
            }
        }
        for (r, row) in spec.s1_wide.iter().enumerate() {
            let (a, b, c) = eval_s1_wide_bit_row(row, w, c1);
            if (a & b) != c {
                return Err(format!(
                    "{:?} s1_wide row {r} failed at instance {idx}/{n_rows}: a={a} b={b} c={c}",
                    spec.kind
                ));
            }
        }
        for (r, row) in spec.s2_rows.iter().enumerate() {
            let (a, b, c) = eval_sparse_row(row, w, c1);
            if a * b != c {
                return Err(format!(
                    "{:?} s2 row {r} failed at instance {idx}/{n_rows}",
                    spec.kind
                ));
            }
        }
        for (r, row) in spec.s2_wide.iter().enumerate() {
            let (a, b, c) = eval_wide_sparse_row(row, w, c1);
            if a * b != c {
                return Err(format!(
                    "{:?} s2_wide row {r} failed at instance {idx}/{n_rows}",
                    spec.kind
                ));
            }
        }
    }
    Ok(())
}

/// Copy `flat_rows` (`2^log_rows * row_u64_words` u64s) into a `MosaicPCS` slice.
pub fn pack_coproc_component(
    spec: &CoprocSpec,
    flat_rows: &[u64],
    log_rows: usize,
    packed_dst: &mut [Gf128],
) {
    let w_words = spec.row_u64_words();
    let t_m = 1usize << log_rows;
    assert_eq!(flat_rows.len(), t_m * w_words);
    let dst_u64: &mut [u64] = bytemuck::cast_slice_mut(packed_dst);
    assert!(dst_u64.len() >= flat_rows.len());
    dst_u64[..flat_rows.len()].copy_from_slice(flat_rows);
}

fn eval_combined_coproc_matrices(
    spec: &CoprocSpec,
    r_row_1: &[Gf128],
    r_row_2: &[Gf128],
    alpha: &[Gf128; 5],
    gamma: Gf128,
) -> (Vec<Gf128>, Gf128) {
    let c1 = spec.col_const_one();
    let mut m_comb = vec![Gf128::ZERO; spec.row_bits()];
    let mut c_const = Gf128::ZERO;

    if spec.has_s1() {
        let eq_r1 = eq_table(r_row_1);
        let s1 = spec.flat_s1();
        for r in 0..s1.num_rows {
            let er = eq_r1[r];
            let sa = alpha[0] * er;
            if !sa.is_zero() {
                for &col in s1.a_row(r) {
                    let c = col as usize;
                    if c == c1 {
                        c_const += sa;
                    } else {
                        m_comb[c] += sa;
                    }
                }
            }
            let sb = alpha[1] * er;
            if !sb.is_zero() {
                for &col in s1.b_row(r) {
                    let c = col as usize;
                    if c == c1 {
                        c_const += sb;
                    } else {
                        m_comb[c] += sb;
                    }
                }
            }
            let sc = alpha[4] * er;
            if !sc.is_zero() {
                for &col in s1.c_row(r) {
                    let c = col as usize;
                    if c == c1 {
                        c_const += sc;
                    } else {
                        m_comb[c] += sc;
                    }
                }
            }
        }
    }

    if spec.has_s2() {
        let eq_r2 = eq_table(r_row_2);
        let s2 = spec.flat_s2();
        let a4g = alpha[4] * gamma;
        let mut acc_terms = |terms: &[(u32, Gf128)], scale: Gf128| {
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
                if c == c1 {
                    c_const += v;
                } else {
                    m_comb[c] += v;
                }
            }
        };
        for r in 0..s2.num_rows {
            let er = eq_r2[r];
            acc_terms(s2.a_row(r), alpha[2] * er);
            acc_terms(s2.b_row(r), alpha[3] * er);
            acc_terms(s2.c_row(r), a4g * er);
        }
    }

    (m_comb, c_const)
}

fn fold_coproc_row_at_r_cyc(
    flat_rows: &[u64],
    row_u64_words: usize,
    r_cyc: &[Gf128],
) -> Vec<Gf128> {
    let eq_c = eq_table(r_cyc);
    let mut out = fold_bits_weighted(flat_rows, row_u64_words, &eq_c);
    out.pop(); // drop `col_const_one` slot
    out
}

fn build_coproc_half_bus_weights(
    tag: u64,
    log_beats: usize,
    beat_valid: &[u8],
    beat_word_cols: &[Option<usize>],
    bus_col_log_bits: usize,
    r_bus_bit: &[Gf128],
    r_beat: &[Gf128],
    beta_bus: &[Gf128; 4],
    gamma_bus: Gf128,
) -> (Vec<Gf128>, Gf128, Gf128) {
    let eq_b = eq_table(r_beat);
    let eq_bus = eq_table(r_bus_bit);
    let b_len = 1usize << log_beats;
    let mut bv = Gf128::ZERO;
    let mut beat_idx_mix = Gf128::ZERO;
    for b in 0..b_len {
        if beat_valid[b] != 0 {
            bv += eq_b[b];
            if b != 0 {
                beat_idx_mix += eq_b[b].mul_u64(b as u64);
            }
        }
    }

    let mut w = vec![Gf128::ZERO; 1usize << bus_col_log_bits];
    let cid_scale = bv * beta_bus[2];
    for (k, &eb) in eq_bus.iter().enumerate() {
        w[W_COPROC_CID * 64 + k] += cid_scale * eb;
    }
    for b in 0..b_len {
        if let Some(word_idx) = beat_word_cols[b] {
            let scale = beta_bus[3] * eq_b[b];
            if !scale.is_zero() {
                let base = word_idx * 64;
                for (k, &eb) in eq_bus.iter().enumerate() {
                    w[base + k] += scale * eb;
                }
            }
        }
    }
    let const_term = bv * (gamma_bus + beta_bus[0].mul_u64(tag)) + beta_bus[1] * beat_idx_mix;
    (w, const_term, bv)
}

fn eval_coproc_bus_cols_at_rj(spec: &CoprocSpec, flat_rows: &[u64], r_row: &[Gf128]) -> Vec<Gf128> {
    let row_words = spec.row_u64_words();
    let bus_words = (1usize << spec.bus_col_log_bits) / 64;
    let t_m = 1usize << r_row.len();
    let eq_j = eq_table(r_row);
    let n_buckets = bus_words * 16;
    let buckets = (0..t_m)
        .into_par_iter()
        .fold(
            || vec![[Gf128::ZERO; 16]; n_buckets],
            |mut acc, j| {
                let ew = eq_j[j];
                let w = &flat_rows[j * row_words..j * row_words + bus_words];
                for seg in 0..bus_words {
                    let word = w[seg];
                    if word == 0 {
                        continue;
                    }
                    let base = seg * 16;
                    for n in 0..16 {
                        let nib = ((word >> (n * 4)) & 0xf) as usize;
                        if nib != 0 {
                            acc[base + n][nib] += ew;
                        }
                    }
                }
                acc
            },
        )
        .reduce(
            || vec![[Gf128::ZERO; 16]; n_buckets],
            |mut a, b| {
                for i in 0..n_buckets {
                    for nib in 0..16 {
                        a[i][nib] += b[i][nib];
                    }
                }
                a
            },
        );
    let mut out = vec![Gf128::ZERO; bus_words * 64];
    for seg in 0..bus_words {
        for n in 0..16 {
            let b = &buckets[seg * 16 + n];
            for bit in 0..4 {
                let mask = 1usize << bit;
                let mut acc = Gf128::ZERO;
                for nib in 1..16 {
                    if (nib & mask) != 0 {
                        acc += b[nib];
                    }
                }
                out[seg * 64 + n * 4 + bit] = acc;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn prove_half_bus_inner(
    spec: &CoprocSpec,
    comp_id: usize,
    flat_rows: &[u64],
    log_rows: usize,
    log_beats: usize,
    beat_valid: &[u8],
    beat_word_cols: &[Option<usize>],
    r_bus_bit: &[Gf128],
    beta_bus: &[Gf128; 4],
    gamma_bus: Gf128,
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (
    CoprocBusHalfProof,
    [BitClaim; 2],
    Option<(ZkVal, [ZkBitClaim; 2])>,
) {
    let t_m = 1usize << log_rows;
    let row_words = spec.row_u64_words();
    let n_beats_pow2 = 1usize << log_beats;
    let total_leaves = n_beats_pow2 * t_m;
    let eq_bus6 = eq_table(r_bus_bit);
    let bus_lut = ByteBitLut::from_weights(&eq_bus6);

    let row_bus_data: Vec<(Vec<u8>, Vec<Gf128>, Vec<Gf128>)> = (0..t_m)
        .into_par_iter()
        .map(|r_idx| {
            let w = &flat_rows[r_idx * row_words..(r_idx + 1) * row_words];
            let en = ((w[W_COPROC_CTRL] >> BIT_COPROC_EN) & 1) as u8;
            let cid_eval = bus_lut.eval_u64(w[W_COPROC_CID]);
            let mut eb = Vec::with_capacity(n_beats_pow2);
            let mut hv = Vec::with_capacity(n_beats_pow2);
            let mut lv = Vec::with_capacity(n_beats_pow2);
            for b in 0..n_beats_pow2 {
                let active = en & beat_valid[b];
                let h = if let Some(w_idx) = beat_word_cols[b] {
                    gamma_bus
                        + beta_bus[0].mul_u64(spec.tag)
                        + beta_bus[1].mul_u64(b as u64)
                        + beta_bus[2] * cid_eval
                        + beta_bus[3] * bus_lut.eval_u64(w[w_idx])
                } else {
                    Gf128::ZERO
                };
                eb.push(active);
                hv.push(h);
                lv.push(if active != 0 { h } else { Gf128::ONE });
            }
            (eb, hv, lv)
        })
        .collect();
    let mut en_bits = Vec::with_capacity(total_leaves);
    let mut h_vals = Vec::with_capacity(total_leaves);
    let mut leaves = Vec::with_capacity(total_leaves);
    for (eb, hv, lv) in row_bus_data {
        en_bits.extend(eb);
        h_vals.extend(hv);
        leaves.extend(lv);
    }

    let (gp_proof, r_gp_leaf, v_gp_leaf, gp_zk) =
        prove_grand_product_inner(leaves, zk.as_deref_mut(), transcript);
    let (v_gp_leaf_lin, gp_root_zv) = match gp_zk {
        Some((vl, r)) => (Some(vl.lin), Some(r)),
        None => (None, None),
    };
    let (leaf_proof, r_leaf_prime, leaf_zk) = prove_bus_leaf_inner(
        &en_bits,
        &h_vals,
        &r_gp_leaf,
        v_gp_leaf,
        v_gp_leaf_lin.as_ref(),
        zk.as_deref_mut(),
        transcript,
    );
    let (en_zv, h_zv) = match leaf_zk {
        Some((ez, hz)) => (Some(ez), Some(hz)),
        None => (None, None),
    };
    let r_beat = &r_leaf_prime[..log_beats];
    let r_row = &r_leaf_prime[log_beats..];

    let (mut w_col_bus, const_term, bv) = build_coproc_half_bus_weights(
        spec.tag,
        log_beats,
        beat_valid,
        beat_word_cols,
        spec.bus_col_log_bits,
        r_bus_bit,
        r_beat,
        beta_bus,
        gamma_bus,
    );
    let bus_claim_plain = h_zv.as_ref().map(|hz| hz.val + const_term);
    let bus_claim_lin = h_zv
        .as_ref()
        .map(|hz| hz.lin.add(&ZkLinear::public(const_term)));
    let mut row_bus_eval = eval_coproc_bus_cols_at_rj(spec, flat_rows, r_row);
    let (bus_rounds, r_col_bus, bus_final_zv) = prove_product2_rounds_opt(
        &mut w_col_bus,
        &mut row_bus_eval,
        spec.bus_col_log_bits,
        bus_claim_plain,
        bus_claim_lin.as_ref(),
        zk.as_deref_mut(),
        transcript,
    );
    let bus_col_eval = row_bus_eval[0];
    let (sent_bus_col_eval, bus_col_zv) = if let Some(z) = zk.as_deref_mut() {
        let (sent_bc, bc_zv) = z.blind_wire(bus_col_eval, b"cp-bus-col", transcript);
        z.assert_eq(&bus_final_zv.unwrap().lin, &bc_zv.lin.scale(w_col_bus[0]));
        (sent_bc, Some(bc_zv))
    } else {
        transcript.absorb_gf128(b"cp-bus-col", bus_col_eval);
        (bus_col_eval, None)
    };

    let bv_inv = bv.inv().unwrap();
    let en_row_eval = leaf_proof.en_eval * bv_inv;
    let mut pt_en = vec![Gf128::ZERO; spec.row_log_bits];
    pt_en.extend_from_slice(r_row);
    let mut pt_col = Vec::with_capacity(spec.row_log_bits + log_rows);
    pt_col.extend_from_slice(&r_col_bus);
    pt_col.resize(spec.row_log_bits, Gf128::ZERO);
    pt_col.extend_from_slice(r_row);

    let zk_out = gp_root_zv.map(|root_zv| {
        let ez = en_zv.unwrap();
        let en_row_zv = ZkVal {
            val: ez.val * bv_inv,
            lin: ez.lin.scale(bv_inv),
        };
        (
            root_zv,
            [
                ZkBitClaim {
                    comp_id,
                    point: pt_en.clone(),
                    value: en_row_zv,
                },
                ZkBitClaim {
                    comp_id,
                    point: pt_col.clone(),
                    value: bus_col_zv.unwrap(),
                },
            ],
        )
    });

    (
        CoprocBusHalfProof {
            gp_proof,
            leaf_proof,
            bus_col_proof: SumcheckProof { rounds: bus_rounds },
            bus_col_eval: sent_bus_col_eval,
        },
        [
            BitClaim {
                comp_id,
                point: pt_en,
                value: en_row_eval,
            },
            BitClaim {
                comp_id,
                point: pt_col,
                value: bus_col_eval,
            },
        ],
        zk_out,
    )
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn verify_half_bus_inner(
    spec: &CoprocSpec,
    comp_id: usize,
    log_rows: usize,
    log_beats: usize,
    beat_valid: &[u8],
    beat_word_cols: &[Option<usize>],
    r_bus_bit: &[Gf128],
    beta_bus: &[Gf128; 4],
    gamma_bus: Gf128,
    half: &CoprocBusHalfProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    transcript: &mut Transcript,
) -> Result<
    (
        Gf128,
        [BitClaim; 2],
        Option<(ZkLinear, [ZkVerifyBitClaim; 2])>,
    ),
    PrecompileError,
> {
    if let Some(z) = zk.as_deref_mut() {
        let (r_gp_leaf, _, gp_zk) =
            verify_grand_product_inner(log_beats + log_rows, &half.gp_proof, Some(z), transcript)?;
        let (v_gp_leaf_lin, gp_root_lin) = gp_zk.unwrap();
        let (r_leaf_prime, leaf_zk) = verify_bus_leaf_inner(
            &r_gp_leaf,
            Gf128::ZERO,
            Some(&v_gp_leaf_lin),
            &half.leaf_proof,
            Some(z),
            transcript,
        )?;
        let (en_lin, h_lin) = leaf_zk.unwrap();
        let r_beat = &r_leaf_prime[..log_beats];
        let r_row = &r_leaf_prime[log_beats..];

        let (mut w_col_bus, const_term, bv) = build_coproc_half_bus_weights(
            spec.tag,
            log_beats,
            beat_valid,
            beat_word_cols,
            spec.bus_col_log_bits,
            r_bus_bit,
            r_beat,
            beta_bus,
            gamma_bus,
        );
        let bv_inv = bv
            .inv()
            .ok_or(PrecompileError::Verify("zero beat_valid_mle"))?;
        let en_row_lin = en_lin.scale(bv_inv);

        let bus_lin = h_lin.add(&ZkLinear::public(const_term));
        let (r_col_bus, bus_final_lin) = z
            .verify_sumcheck(
                &half.bus_col_proof,
                &bus_lin,
                spec.bus_col_log_bits,
                2,
                transcript,
            )
            .map_err(PrecompileError::Verify)?;
        for &r in &r_col_bus {
            fold_lsb_in_place(&mut w_col_bus, r);
        }
        let bus_col_lin = z
            .unblind_wire(half.bus_col_eval, b"cp-bus-col", transcript)
            .map_err(PrecompileError::Verify)?;
        z.assert_eq(&bus_final_lin, &bus_col_lin.scale(w_col_bus[0]));

        let mut pt_en = vec![Gf128::ZERO; spec.row_log_bits];
        pt_en.extend_from_slice(r_row);
        let mut pt_col = Vec::with_capacity(spec.row_log_bits + log_rows);
        pt_col.extend_from_slice(&r_col_bus);
        pt_col.resize(spec.row_log_bits, Gf128::ZERO);
        pt_col.extend_from_slice(r_row);

        let zk_claims = [
            ZkVerifyBitClaim {
                comp_id,
                point: pt_en.clone(),
                value_lin: en_row_lin,
            },
            ZkVerifyBitClaim {
                comp_id,
                point: pt_col.clone(),
                value_lin: bus_col_lin,
            },
        ];
        let dummy = [
            BitClaim {
                comp_id,
                point: pt_en,
                value: Gf128::ZERO,
            },
            BitClaim {
                comp_id,
                point: pt_col,
                value: Gf128::ZERO,
            },
        ];
        return Ok((Gf128::ZERO, dummy, Some((gp_root_lin, zk_claims))));
    }

    let (r_gp_leaf, v_gp_leaf) =
        verify_grand_product(log_beats + log_rows, &half.gp_proof, transcript)?;
    let r_leaf_prime = verify_bus_leaf(&r_gp_leaf, v_gp_leaf, &half.leaf_proof, transcript)?;
    let r_beat = &r_leaf_prime[..log_beats];
    let r_row = &r_leaf_prime[log_beats..];

    let (mut w_col_bus, const_term, bv) = build_coproc_half_bus_weights(
        spec.tag,
        log_beats,
        beat_valid,
        beat_word_cols,
        spec.bus_col_log_bits,
        r_bus_bit,
        r_beat,
        beta_bus,
        gamma_bus,
    );
    let bv_inv = bv
        .inv()
        .ok_or(PrecompileError::Verify("zero beat_valid_mle"))?;
    let en_row_eval = half.leaf_proof.en_eval * bv_inv;

    let expected_bus_sc_claim = half.leaf_proof.h_eval + const_term;
    let (r_col_bus, bus_final) = verify_sumcheck(
        &half.bus_col_proof,
        expected_bus_sc_claim,
        spec.bus_col_log_bits,
        2,
        transcript,
    )
    .ok_or(PrecompileError::Verify("coproc bus col sumcheck failed"))?;
    for &r in &r_col_bus {
        fold_lsb_in_place(&mut w_col_bus, r);
    }
    if bus_final != w_col_bus[0] * half.bus_col_eval {
        return Err(PrecompileError::Verify("coproc bus col final mismatch"));
    }
    transcript.absorb_gf128(b"cp-bus-col", half.bus_col_eval);

    let mut pt_en = vec![Gf128::ZERO; spec.row_log_bits];
    pt_en.extend_from_slice(r_row);
    let mut pt_col = Vec::with_capacity(spec.row_log_bits + log_rows);
    pt_col.extend_from_slice(&r_col_bus);
    pt_col.resize(spec.row_log_bits, Gf128::ZERO);
    pt_col.extend_from_slice(r_row);

    Ok((
        half.gp_proof.root_prod,
        [
            BitClaim {
                comp_id,
                point: pt_en,
                value: en_row_eval,
            },
            BitClaim {
                comp_id,
                point: pt_col,
                value: half.bus_col_eval,
            },
        ],
        None,
    ))
}

/// Prove one precompile coprocessor instance (Dual R1CS + Split IN/OUT GKR Bus).
///
/// **Fiat–Shamir requirement**: Callers MUST absorb the `MosaicPCS` commitment root and
/// coprocessor `log_rows` into `transcript` prior to sampling `(r_in_bit, beta_in, gamma_in, ...)`,
/// as `prove_magnetar` / `verify_magnetar` do via `init_magnetar_transcript`.
pub fn prove_coproc_bus(
    spec: &CoprocSpec,
    comp_id: usize,
    flat_rows: &[u64],
    log_rows: usize,
    r_in_bit: &[Gf128],
    beta_in: &[Gf128; 4],
    gamma_in: Gf128,
    r_out_bit: &[Gf128],
    beta_out: &[Gf128; 4],
    gamma_out: Gf128,
    transcript: &mut Transcript,
) -> (CoprocProof, Vec<BitClaim>) {
    let (proof, claims, _) = prove_coproc_bus_inner(
        spec, comp_id, flat_rows, log_rows, r_in_bit, beta_in, gamma_in, r_out_bit, beta_out,
        gamma_out, None, transcript,
    );
    (proof, claims)
}

/// Inner coprocessor R1CS + Split IN/OUT GKR Bus prover with optional shared ZK prover context.
/// In ZK mode returns `Some((in_root_zv, out_root_zv, zk_bit_claims))`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn prove_coproc_bus_inner(
    spec: &CoprocSpec,
    comp_id: usize,
    flat_rows: &[u64],
    log_rows: usize,
    r_in_bit: &[Gf128],
    beta_in: &[Gf128; 4],
    gamma_in: Gf128,
    r_out_bit: &[Gf128],
    beta_out: &[Gf128; 4],
    gamma_out: Gf128,
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (
    CoprocProof,
    Vec<BitClaim>,
    Option<(ZkVal, ZkVal, Vec<ZkBitClaim>)>,
) {
    assert_eq!(r_in_bit.len(), 6);
    assert_eq!(r_out_bit.len(), 6);

    let (r1cs_proof, row_claim, row_zk) = prove_coproc_r1cs_inner(
        spec,
        comp_id,
        flat_rows,
        log_rows,
        zk.as_deref_mut(),
        transcript,
    );

    let (in_bus, in_claims, in_zk) = prove_half_bus_inner(
        spec,
        comp_id,
        flat_rows,
        log_rows,
        spec.in_log_beats,
        &spec.in_beat_valid,
        &spec.in_beat_word_cols,
        r_in_bit,
        beta_in,
        gamma_in,
        zk.as_deref_mut(),
        transcript,
    );
    let (out_bus, out_claims, out_zk) = prove_half_bus_inner(
        spec,
        comp_id,
        flat_rows,
        log_rows,
        spec.out_log_beats,
        &spec.out_beat_valid,
        &spec.out_beat_word_cols,
        r_out_bit,
        beta_out,
        gamma_out,
        zk.as_deref_mut(),
        transcript,
    );

    let mut claims = Vec::with_capacity(5);
    claims.push(row_claim);
    claims.extend(in_claims);
    claims.extend(out_claims);

    let zk_out = if let (Some(r_z), Some((in_root, in_zc)), Some((out_root, out_zc))) =
        (row_zk, in_zk, out_zk)
    {
        let mut zcs = Vec::with_capacity(5);
        zcs.push(r_z);
        zcs.extend(in_zc);
        zcs.extend(out_zc);
        Some((in_root, out_root, zcs))
    } else {
        None
    };

    (
        CoprocProof {
            log_rows: r1cs_proof.log_rows,
            s1_row_proof: r1cs_proof.s1_row_proof,
            s2_row_proof: r1cs_proof.s2_row_proof,
            cyc_proof: r1cs_proof.cyc_proof,
            cyc_evals: r1cs_proof.cyc_evals,
            inner_col_proof: r1cs_proof.inner_col_proof,
            row_w_eval: r1cs_proof.row_w_eval,
            in_bus,
            out_bus,
        },
        claims,
        zk_out,
    )
}

/// Statement-only verifier for `CoprocProof` -> `(in_root_prod, out_root_prod, MosaicPCS BitClaims)`.
pub fn verify_coproc_bus(
    spec: &CoprocSpec,
    comp_id: usize,
    r_in_bit: &[Gf128],
    beta_in: &[Gf128; 4],
    gamma_in: Gf128,
    r_out_bit: &[Gf128],
    beta_out: &[Gf128; 4],
    gamma_out: Gf128,
    proof: &CoprocProof,
    transcript: &mut Transcript,
) -> Result<(Gf128, Gf128, Vec<BitClaim>), PrecompileError> {
    let (in_root, out_root, claims, _) = verify_coproc_bus_inner(
        spec, comp_id, r_in_bit, beta_in, gamma_in, r_out_bit, beta_out, gamma_out, proof, None,
        transcript,
    )?;
    Ok((in_root, out_root, claims))
}

/// Inner verifier for `CoprocProof` with optional shared ZK verifier context.
/// In ZK mode returns `Some((in_root_lin, out_root_lin, zk_verify_bit_claims))`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn verify_coproc_bus_inner(
    spec: &CoprocSpec,
    comp_id: usize,
    r_in_bit: &[Gf128],
    beta_in: &[Gf128; 4],
    gamma_in: Gf128,
    r_out_bit: &[Gf128],
    beta_out: &[Gf128; 4],
    gamma_out: Gf128,
    proof: &CoprocProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    transcript: &mut Transcript,
) -> Result<
    (
        Gf128,
        Gf128,
        Vec<BitClaim>,
        Option<(ZkLinear, ZkLinear, Vec<ZkVerifyBitClaim>)>,
    ),
    PrecompileError,
> {
    if r_in_bit.len() != 6 || r_out_bit.len() != 6 {
        return Err(PrecompileError::Verify("r_bus_bit len != 6"));
    }
    let n = proof.log_rows;
    let r1cs = CoprocR1csProof {
        log_rows: proof.log_rows,
        s1_row_proof: proof.s1_row_proof.clone(),
        s2_row_proof: proof.s2_row_proof.clone(),
        cyc_proof: proof.cyc_proof.clone(),
        cyc_evals: proof.cyc_evals,
        inner_col_proof: proof.inner_col_proof.clone(),
        row_w_eval: proof.row_w_eval,
    };
    let (row_claim, row_zk) =
        verify_coproc_r1cs_inner(spec, comp_id, &r1cs, zk.as_deref_mut(), transcript)?;

    let (in_root, in_claims, in_zk) = verify_half_bus_inner(
        spec,
        comp_id,
        n,
        spec.in_log_beats,
        &spec.in_beat_valid,
        &spec.in_beat_word_cols,
        r_in_bit,
        beta_in,
        gamma_in,
        &proof.in_bus,
        zk.as_deref_mut(),
        transcript,
    )?;
    let (out_root, out_claims, out_zk) = verify_half_bus_inner(
        spec,
        comp_id,
        n,
        spec.out_log_beats,
        &spec.out_beat_valid,
        &spec.out_beat_word_cols,
        r_out_bit,
        beta_out,
        gamma_out,
        &proof.out_bus,
        zk,
        transcript,
    )?;

    let mut claims = Vec::with_capacity(5);
    claims.push(row_claim);
    claims.extend(in_claims);
    claims.extend(out_claims);

    let zk_out = if let (Some(rz), Some((in_lin, in_zc)), Some((out_lin, out_zc))) =
        (row_zk, in_zk, out_zk)
    {
        let mut zcs = Vec::with_capacity(5);
        zcs.push(rz);
        zcs.extend(in_zc);
        zcs.extend(out_zc);
        Some((in_lin, out_lin, zcs))
    } else {
        None
    };

    Ok((in_root, out_root, claims, zk_out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mosaic::{
        commit_mosaic_zk, open_mosaic_zk_with_ctx, verify_mosaic_zk_with_ctx, warm_up_ring_switch,
        MosaicLayout,
    };
    use crate::precompile::gf128::{
        gf128_coproc_spec, pack_gf128_rows, Gf128Event, GF128_ROW_LOG_BITS,
    };
    use crate::rng::ZkRng;

    #[test]
    fn coproc_zk_roundtrip_and_tamper() {
        warm_up_ring_switch();
        let mut rng = ZkRng::from_seed([0x66u8; 32]);
        let events: Vec<Gf128Event> = (0..4)
            .map(|i| {
                Gf128Event::eval(
                    (i + 1) as u64,
                    0x1111_0001 + i as u64,
                    0x2222_0002 + i as u64,
                    0x3333_0003 + i as u64,
                    0x4444_0004 + i as u64,
                )
            })
            .collect();
        let log_rows = 2;
        let flat_rows = pack_gf128_rows(&events, log_rows);
        let spec = gf128_coproc_spec();

        let layout = MosaicLayout::from_log_bits_zk(&[log_rows + GF128_ROW_LOG_BITS]).unwrap();
        let mut packed_g = vec![Gf128::ZERO; layout.packed_len()];
        pack_coproc_component(
            &spec,
            &flat_rows,
            log_rows,
            &mut packed_g[layout.components[0].word_offset
                ..layout.components[0].word_offset + layout.components[0].word_len()],
        );
        let committed = commit_mosaic_zk(layout.clone(), packed_g, &mut rng).unwrap();
        let commitment = committed.commitment().clone();

        let r_in_bit: Vec<Gf128> = (0..6).map(|i| Gf128(10 + i * 3)).collect();
        let beta_in = [Gf128(11), Gf128(22), Gf128(33), Gf128(44)];
        let gamma_in = Gf128(0xabc1);
        let r_out_bit: Vec<Gf128> = (0..6).map(|i| Gf128(70 + i * 5)).collect();
        let beta_out = [Gf128(55), Gf128(66), Gf128(77), Gf128(88)];
        let gamma_out = Gf128(0xdef2);

        let mut ctx = ZkProverCtx::new(2048, 32, &mut rng);
        let cm_zk = ctx.commitment();
        let log_m = ctx.log_m();
        let num_rand = ctx.num_rand_slots;
        let num_prod = ctx.num_prods;

        let mut pt = Transcript::new(b"cp-zk");
        pt.absorb_hash(b"zk-aux-cm", &cm_zk);
        let (cp_proof, _, cp_zk) = prove_coproc_bus_inner(
            &spec,
            0,
            &flat_rows,
            log_rows,
            &r_in_bit,
            &beta_in,
            gamma_in,
            &r_out_bit,
            &beta_out,
            gamma_out,
            Some(&mut ctx),
            &mut pt,
        );
        let (_in_zv, _out_zv, bit_claims) = cp_zk.unwrap();
        let mosaic_proof =
            open_mosaic_zk_with_ctx(committed, &bit_claims, &mut ctx, &mut rng, &mut pt)
                .expect("open_mosaic_zk_with_ctx must succeed");
        let (sc_masked_inits, zk_products, aux_proof) = ctx.finish(&mut rng, &mut pt);

        let run_verify = |flip_w: bool| -> Result<(), String> {
            let mut vt = Transcript::new(b"cp-zk");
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
            let mut bad_cp = cp_proof.clone();
            if flip_w {
                bad_cp.row_w_eval += Gf128::ONE;
            }
            let (_, _, _, v_zk) = verify_coproc_bus_inner(
                &spec,
                0,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                &bad_cp,
                Some(&mut vctx),
                &mut vt,
            )
            .map_err(|e| e.to_string())?;
            let (_, _, v_claims) = v_zk.unwrap();
            verify_mosaic_zk_with_ctx(
                &layout,
                &commitment,
                &v_claims,
                &mosaic_proof,
                &mut vctx,
                &mut vt,
            )
            .map_err(|e| e.to_string())?;
            vctx.finish(&aux_proof, &mut vt).map_err(|e| e.to_string())
        };

        run_verify(false).expect("ZK CoprocBus + Mosaic must verify");
        assert!(run_verify(true).is_err(), "tampered row_w_eval must fail");
    }

    #[test]
    fn precompile_auto_detects_wrappers_and_avoids_false_positives() {
        use magnetar_spec::{Instruction, Op, ProgramImage};
        let enc = |op, rd, rs1, rs2, imm| {
            Instruction {
                op,
                rd,
                rs1,
                rs2,
                imm,
                shamt: 0,
            }
            .encode()
        };

        // 1. Plain exit `li a7, 93; ecall` -> none
        let prog_exit = ProgramImage::new(
            0x1000,
            vec![enc(Op::Addi, 17, 0, 0, 93), enc(Op::Ecall, 0, 0, 0, 0)],
        );
        assert_eq!(PrecompileConfig::auto(&prog_exit), PrecompileConfig::none());

        // 2. False positive check: `addi a7, a0, 1000` (with non-zero rs1, not followed by dynamic ecall)
        // must NOT trigger hint!
        let prog_arith = ProgramImage::new(
            0x1000,
            vec![
                enc(Op::Addi, 10, 0, 0, 5),
                enc(Op::Addi, 17, 10, 0, 1000),
                enc(Op::Addi, 17, 0, 0, 93),
                enc(Op::Ecall, 0, 0, 0, 0),
            ],
        );
        assert_eq!(
            PrecompileConfig::auto(&prog_arith),
            PrecompileConfig::none()
        );

        // 3. Syscall wrapper `li a0, 0x0101; jal ra, helper; ... helper: mv a7, a0; ecall`
        let prog_wrap = ProgramImage::new(
            0x1000,
            vec![
                enc(Op::Addi, 10, 0, 0, 0x0101),
                enc(Op::Jal, 1, 0, 0, 8),
                enc(Op::Addi, 17, 0, 0, 93),
                enc(Op::Ecall, 0, 0, 0, 0),
                // helper:
                enc(Op::Addi, 17, 10, 0, 0),
                enc(Op::Ecall, 0, 0, 0, 0),
                enc(Op::Jalr, 0, 1, 0, 0),
            ],
        );
        let cfg = PrecompileConfig::auto(&prog_wrap);
        assert!(cfg.sha256);
        assert!(!cfg.keccak);

        // 4. Scratch write to x17 (`li a7, 64`) overwritten before bare-metal `ecall` (`li a7, 1`)
        // must NOT falsely enable `cfg.hint`!
        let prog_overwritten_a7 = ProgramImage::new(
            0x1000,
            vec![
                enc(Op::Addi, 17, 0, 0, 64),
                enc(Op::Addi, 17, 0, 0, 1),
                enc(Op::Ecall, 0, 0, 0, 0),
            ],
        );
        assert_eq!(
            PrecompileConfig::auto(&prog_overwritten_a7),
            PrecompileConfig::none()
        );

        // 5. Shift-synthesized (`li s0, 1; slli s0, s0, 8; addi a7, s0, 3; ecall`) and
        // `xori` + `mv` (`add a7, x0, t0`) across a branch target must detect `gf128` and `sha256`!
        let enc_sh = |op, rd, rs1, shamt| {
            Instruction {
                op,
                rd,
                rs1,
                rs2: 0,
                imm: 0,
                shamt,
            }
            .encode()
        };
        let prog_shift_and_xori = ProgramImage::new(
            0x1000,
            vec![
                enc(Op::Addi, 8, 0, 0, 1),
                enc_sh(Op::Slli, 8, 8, 8),
                enc(Op::Addi, 17, 8, 0, 3), // 0x0103 = SYS_GF128_MUL
                enc(Op::Ecall, 0, 0, 0, 0),
                enc(Op::Addi, 5, 0, 0, 0x0100),
                enc(Op::Xori, 5, 5, 0, 1), // 0x0101 = SYS_SHA256_COMPRESS
                enc(Op::Jal, 0, 0, 0, 4),
                enc(Op::Add, 17, 0, 5, 0), // mv a7, t0 after branch target
                enc(Op::Ecall, 0, 0, 0, 0),
            ],
        );
        let cfg_sx = PrecompileConfig::auto(&prog_shift_and_xori);
        assert!(cfg_sx.gf128);
        assert!(cfg_sx.sha256);

        // 6. Loop-hoisted `li a7, 0x0103` across rotated loop (`j .Lcheck; .Lbody: ecall; .Lcheck: bne .Lbody`)
        // alongside unrelated arithmetic constant `0x0102` (258 = SYS_KECCAK_PERMUTE) in `t2`
        // MUST resolve `gf128` precisely and MUST NOT falsely enable `keccak`!
        let prog_hoisted_loop = ProgramImage::new(
            0x1000,
            vec![
                enc(Op::Addi, 7, 0, 0, 0x0102),  // unrelated constant 258 in t2
                enc(Op::Addi, 6, 0, 0, 4),       // loop counter in t1
                enc(Op::Addi, 17, 0, 0, 0x0103), // hoisted SYS_GF128_MUL in a7
                enc(Op::Jal, 0, 0, 0, 12),       // j .Lcheck (+3 insns = +12 bytes)
                // .Lbody:
                enc(Op::Ecall, 0, 0, 0, 0),
                enc(Op::Addi, 6, 6, 0, -1),
                // .Lcheck:
                enc(Op::Bne, 0, 6, 0, -8), // bne x0, t1, .Lbody (-2 insns = -8 bytes)
                enc(Op::Addi, 17, 0, 0, 93),
                enc(Op::Ecall, 0, 0, 0, 0),
            ],
        );
        let cfg_loop = PrecompileConfig::auto(&prog_hoisted_loop);
        assert!(cfg_loop.gf128);
        assert!(
            !cfg_loop.keccak,
            "unrelated 0x0102 in t2 must not falsely enable keccak"
        );
    }
}
