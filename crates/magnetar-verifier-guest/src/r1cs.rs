//! Streaming Dual-R1CS matrix combiners (`s1` over `F_2`, `s2` over `GF(2^128)`) and
//! coprocessor bus metadata for `#![no_std]` MagnetarVM verification.
//!
//! Instead of materializing thousands of `SparseRow` structs in heap memory (which would
//! allocate megabytes inside a constrained zkVM guest), every circuit streams its rows
//! straight into [`R1csCombAccum`], keeping peak RAM proportional to `row_bits`.

use alloc::vec;
use alloc::vec::Vec;

use crate::bus::{
    TAG_BLAKE3, TAG_GF128, TAG_GF128_DOT, TAG_GF128_MUL16, TAG_GFB254_MUL, TAG_KECCAK,
    TAG_M31_MUL8, TAG_MUL32_8, TAG_NTT_BFLY8, TAG_SHA256, TAG_UINT256,
};
use crate::field::{eq_table, mle_eval, mle_eval_with_eq};
use crate::GuestGf128;

// ============================================================================
// Shared Streaming R1CS Combiner
// ============================================================================

pub struct R1csCombResult {
    pub m_comb: Vec<GuestGf128>,
    pub a1_acc: Vec<GuestGf128>,
    pub b1_acc: Vec<GuestGf128>,
    pub c1_acc: Vec<GuestGf128>,
    pub alpha: [GuestGf128; 5],
    pub c_const: GuestGf128,
}

impl R1csCombResult {
    #[inline(never)]
    fn from_dense(dense: (Vec<GuestGf128>, GuestGf128), alpha: [GuestGf128; 5]) -> Self {
        Self {
            m_comb: dense.0,
            a1_acc: Vec::new(),
            b1_acc: Vec::new(),
            c1_acc: Vec::new(),
            alpha,
            c_const: dense.1,
        }
    }

    #[inline(never)]
    pub fn eval_at(&self, r_col: &[GuestGf128]) -> GuestGf128 {
        if r_col.len() >= 8 {
            let lo_bits = r_col.len() / 2;
            let eq_lo = eq_table(&r_col[..lo_bits]);
            let eq_hi = eq_table(&r_col[lo_bits..]);
            let mut acc = mle_eval_with_eq(&self.m_comb, &eq_lo, &eq_hi);
            if !self.a1_acc.is_empty() {
                acc += self.alpha[0] * mle_eval_with_eq(&self.a1_acc, &eq_lo, &eq_hi);
                acc += self.alpha[1] * mle_eval_with_eq(&self.b1_acc, &eq_lo, &eq_hi);
                acc += self.alpha[4] * mle_eval_with_eq(&self.c1_acc, &eq_lo, &eq_hi);
            }
            return acc;
        }
        let mut acc = mle_eval(&self.m_comb, r_col);
        if !self.a1_acc.is_empty() {
            acc += self.alpha[0] * mle_eval(&self.a1_acc, r_col);
            acc += self.alpha[1] * mle_eval(&self.b1_acc, r_col);
            acc += self.alpha[4] * mle_eval(&self.c1_acc, r_col);
        }
        acc
    }

    #[inline(never)]
    pub fn into_dense(mut self) -> (Vec<GuestGf128>, GuestGf128) {
        if !self.a1_acc.is_empty() {
            let a0 = self.alpha[0];
            let a1 = self.alpha[1];
            let a4 = self.alpha[4];
            for i in 0..self.m_comb.len() {
                let va = self.a1_acc[i];
                let vb = self.b1_acc[i];
                let vc = self.c1_acc[i];
                if !va.is_zero() {
                    let mut prod = a0;
                    crate::sys_gf128_mul(&mut prod.0, &va.0);
                    self.m_comb[i] += prod;
                }
                if !vb.is_zero() {
                    let mut prod = a1;
                    crate::sys_gf128_mul(&mut prod.0, &vb.0);
                    self.m_comb[i] += prod;
                }
                if !vc.is_zero() {
                    let mut prod = a4;
                    crate::sys_gf128_mul(&mut prod.0, &vc.0);
                    self.m_comb[i] += prod;
                }
            }
        }
        (self.m_comb, self.c_const)
    }
}

#[inline(never)]
fn acc_f2_into(
    acc: &mut [GuestGf128],
    c_const: &mut GuestGf128,
    col_c1: usize,
    cols: &[u16],
    er: GuestGf128,
) {
    let out_len = acc.len();
    for &col in cols {
        let cu = col as usize;
        if cu == col_c1 {
            *c_const += er;
        } else if cu < out_len {
            acc[cu] += er;
        }
    }
}

pub(crate) struct R1csCombAccum {
    eq_r1: Vec<GuestGf128>,
    eq_r2: Vec<GuestGf128>,
    alpha: [GuestGf128; 5],
    a4_gamma: GuestGf128,
    col_const_one: usize,
    out_len: usize,
    s1_idx: usize,
    s2_idx: usize,
    m_comb: Vec<GuestGf128>,
    c_const: GuestGf128,
    a1_acc: Vec<GuestGf128>,
    b1_acc: Vec<GuestGf128>,
    c1_acc: Vec<GuestGf128>,
    a1_const: GuestGf128,
    b1_const: GuestGf128,
    c1_const: GuestGf128,
}

#[inline(always)]
fn gf128_mul_x(v: GuestGf128) -> GuestGf128 {
    let carry = ((v.0[1] as i64) >> 63) as u64;
    GuestGf128([
        (v.0[0] << 1) ^ (carry & 0x87),
        (v.0[1] << 1) | (v.0[0] >> 63),
    ])
}

impl R1csCombAccum {
    pub(crate) fn new_with_weights(
        out_len: usize,
        col_const_one: usize,
        eq_r1: Vec<GuestGf128>,
        eq_r2: Vec<GuestGf128>,
        alpha: [GuestGf128; 5],
        gamma: GuestGf128,
    ) -> Self {
        let (a1_acc, b1_acc, c1_acc) = if eq_r1.is_empty() {
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            (
                vec![GuestGf128::ZERO; out_len],
                vec![GuestGf128::ZERO; out_len],
                vec![GuestGf128::ZERO; out_len],
            )
        };
        Self {
            eq_r1,
            eq_r2,
            alpha,
            a4_gamma: alpha[4] * gamma,
            col_const_one,
            out_len,
            s1_idx: 0,
            s2_idx: 0,
            m_comb: vec![GuestGf128::ZERO; out_len],
            c_const: GuestGf128::ZERO,
            a1_acc,
            b1_acc,
            c1_acc,
            a1_const: GuestGf128::ZERO,
            b1_const: GuestGf128::ZERO,
            c1_const: GuestGf128::ZERO,
        }
    }

    pub(crate) fn new(
        out_len: usize,
        col_const_one: usize,
        r_row_1: &[GuestGf128],
        r_row_2: &[GuestGf128],
        alpha: [GuestGf128; 5],
        gamma: GuestGf128,
    ) -> Self {
        let eq_r1 = if r_row_1.is_empty() {
            Vec::new()
        } else {
            eq_table(r_row_1)
        };
        let eq_r2 = if r_row_2.is_empty() {
            Vec::new()
        } else {
            eq_table(r_row_2)
        };
        Self::new_with_weights(out_len, col_const_one, eq_r1, eq_r2, alpha, gamma)
    }

    #[inline(never)]
    fn acc_col(&mut self, col: usize, v: GuestGf128) {
        if col == self.col_const_one {
            self.c_const += v;
        } else if col < self.out_len {
            self.m_comb[col] += v;
        }
    }

    #[inline(never)]
    fn acc_f2_slice(&mut self, cols: &[u16], scale: GuestGf128) {
        if scale.is_zero() {
            return;
        }
        for &c in cols {
            self.acc_col(c as usize, scale);
        }
    }

    #[inline(never)]
    fn push_s1_1bit(&mut self, a: u16, b: u16, c: u16) {
        self.push_s1(&[a], &[b], &[c]);
    }

    #[inline(never)]
    pub(crate) fn push_s1(&mut self, a: &[u16], b: &[u16], c: &[u16]) {
        let er = self.eq_r1[self.s1_idx];
        self.s1_idx += 1;
        if er.is_zero() {
            return;
        }
        let col_c1 = self.col_const_one;
        acc_f2_into(&mut self.a1_acc, &mut self.a1_const, col_c1, a, er);
        acc_f2_into(&mut self.b1_acc, &mut self.b1_const, col_c1, b, er);
        acc_f2_into(&mut self.c1_acc, &mut self.c1_const, col_c1, c, er);
    }

    #[inline(never)]
    fn acc_packed_word(&mut self, base_col: usize, bits: usize, scale: GuestGf128) {
        if scale.is_zero() || bits == 0 {
            return;
        }
        let mut v = scale;
        let end = (base_col + bits).min(self.out_len);
        for col in base_col..end {
            self.m_comb[col] += v;
            v = gf128_mul_x(v);
        }
    }

    #[inline(never)]
    fn acc_gf_slice(&mut self, terms: &[(u16, GuestGf128)], scale: GuestGf128) {
        if scale.is_zero() {
            return;
        }
        let mut prev_coeff = GuestGf128::ZERO;
        let mut prev_val = GuestGf128::ZERO;
        for &(c, coeff) in terms {
            let v = if coeff == GuestGf128::ONE {
                scale
            } else if (prev_coeff.0[1] >> 63) == 0
                && coeff.0[0] == (prev_coeff.0[0] << 1)
                && coeff.0[1] == ((prev_coeff.0[1] << 1) | (prev_coeff.0[0] >> 63))
                && !prev_coeff.is_zero()
            {
                gf128_mul_x(prev_val)
            } else {
                let mut prod = scale;
                crate::sys_gf128_mul(&mut prod.0, &coeff.0);
                prod
            };
            prev_coeff = coeff;
            prev_val = v;
            self.acc_col(c as usize, v);
        }
    }

    #[inline(never)]
    fn push_s2(&mut self, a: &[(u16, GuestGf128)], b: &[(u16, GuestGf128)], c: &[(u16, GuestGf128)]) {
        let er = self.eq_r2[self.s2_idx];
        self.s2_idx += 1;
        if er.is_zero() {
            return;
        }
        self.acc_gf_slice(a, self.alpha[2] * er);
        self.acc_gf_slice(b, self.alpha[3] * er);
        self.acc_gf_slice(c, self.a4_gamma * er);
    }

    #[inline(never)]
    fn push_s2_u(&mut self, a: &[u16], b: &[(u16, GuestGf128)], c: &[(u16, GuestGf128)]) {
        let er = self.eq_r2[self.s2_idx];
        self.s2_idx += 1;
        if er.is_zero() {
            return;
        }
        self.acc_f2_slice(a, self.alpha[2] * er);
        self.acc_gf_slice(b, self.alpha[3] * er);
        self.acc_gf_slice(c, self.a4_gamma * er);
    }

    #[inline(never)]
    fn push_s2_bits(&mut self, a: &[u16], b: &[u16], c: &[u16]) {
        let er = self.eq_r2[self.s2_idx];
        self.s2_idx += 1;
        if er.is_zero() {
            return;
        }
        self.acc_f2_slice(a, self.alpha[2] * er);
        self.acc_f2_slice(b, self.alpha[3] * er);
        self.acc_f2_slice(c, self.a4_gamma * er);
    }

    #[inline(never)]
    fn push_s2_gate_u(&mut self, gate: u16, b: &[(u16, GuestGf128)]) {
        self.push_s2_u(&[gate], b, &[]);
    }

    #[inline(never)]
    fn push_s2_gate_eq(&mut self, gate: u16, w1: usize, w2: usize, bits: usize) {
        self.push_s2_packed_eq(&[gate], w1, bits, Some((w2, bits)), &[]);
    }

    #[inline(never)]
    fn push_s2_packed_eq(
        &mut self,
        a: &[u16],
        w1: usize,
        bits1: usize,
        w2: Option<(usize, usize)>,
        extra: &[(u16, GuestGf128)],
    ) {
        let er = self.eq_r2[self.s2_idx];
        self.s2_idx += 1;
        if er.is_zero() {
            return;
        }
        self.acc_f2_slice(a, self.alpha[2] * er);
        let sb = self.alpha[3] * er;
        self.acc_gf_slice(extra, sb);
        self.acc_packed_word(w1, bits1, sb);
        if let Some((col2, bits2)) = w2 {
            self.acc_packed_word(col2, bits2, sb);
        }
    }

    #[inline(never)]
    fn push_s2_mux(&mut self, sel_col: usize, lo: usize, hi: usize, out: usize, bits: usize) {
        let er = self.eq_r2[self.s2_idx];
        self.s2_idx += 1;
        if er.is_zero() {
            return;
        }
        self.acc_col(sel_col, self.alpha[2] * er);
        let sb = self.alpha[3] * er;
        self.acc_packed_word(lo, bits, sb);
        self.acc_packed_word(hi, bits, sb);
        let sc = self.a4_gamma * er;
        self.acc_packed_word(out, bits, sc);
        self.acc_packed_word(lo, bits, sc);
    }

    fn finish_comb(self) -> R1csCombResult {
        let c_const = if self.eq_r1.is_empty() {
            self.c_const
        } else {
            self.c_const
                + self.alpha[0] * self.a1_const
                + self.alpha[1] * self.b1_const
                + self.alpha[4] * self.c1_const
        };
        R1csCombResult {
            m_comb: self.m_comb,
            a1_acc: self.a1_acc,
            b1_acc: self.b1_acc,
            c1_acc: self.c1_acc,
            alpha: self.alpha,
            c_const,
        }
    }

    pub(crate) fn finish(self) -> (Vec<GuestGf128>, GuestGf128) {
        self.finish_comb().into_dense()
    }
}

// ============================================================================
// 1. Dual CPU R1CS Constants & Evaluator
// ============================================================================

pub const TOTAL_WITNESS_BITS: usize = 1024;
pub const S1_LOG_ROWS: usize = 7;
pub const S2_LOG_ROWS: usize = 6;
pub const REG_ADDR_BITS: usize = 6;
pub const DMA_OP_HINT_READ: u16 = ((6u16) << 8) | (1u16 << 7);
pub const DMA_OP_HINT_LEN: u16 = ((6u16) << 8) | (1u16 << 7) | 1;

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

const COL_ALU_A: usize = 0;
const COL_ALU_B: usize = 64;
const COL_ADDER_CARRY: usize = 128;
const COL_AND_OUT: usize = 192;
const COL_MEM_OLD_COPY: usize = 256;
const COL_RS2_COPY: usize = 320;
const COL_W32: usize = 384;
const COL_W16: usize = 384 + 32;
const COL_W8: usize = 384 + 48;
const COL_LOW_ADDR: usize = 384 + 56;
const COL_LT_SIGNED: usize = 384 + 59;
const COL_BRANCH_TAKEN: usize = 384 + 60;
const COL_COND_SHIFT_BIT: usize = 384 + 61;
const COL_RD_SIGN_BIT: usize = 384 + 62;
const COL_CSHIFT_EN: usize = 384 + 63;
const COL_NEXT_MPC: usize = 448;
const COL_JALR_TARGET: usize = 448 + 32;
const COL_CSHIFT_MASK: usize = 448 + 55;
const COL_ALIGN_MASK: usize = 448 + 61;
const COL_REG_RS1: usize = 512;
const COL_REG_RS2: usize = 576;
const COL_REG_RD: usize = 640;
const COL_RAM_OLD: usize = 704;
const COL_SHIFT_OUT: usize = 768;
const COL_BC_IMM: usize = 832;
const COL_FALLTHROUGH_MPC: usize = 896 + 32;
const COL_BC_FLAGS: usize = 960;
const COL_RAM_ADDR: usize = 992;
const COL_BUS_AUX: usize = 1024;
const COL_BRANCH_MPC: usize = 1088;
const COL_CONST_ONE: usize = 2048;
const ROM_PAGE_BITS: u32 = 24;

#[inline(never)]
fn push_packed_word(
    terms: &mut Vec<(u16, GuestGf128)>,
    start_col: usize,
    bits: usize,
    shift: usize,
) {
    for i in 0..bits {
        terms.push(((start_col + i) as u16, GuestGf128::bit(shift + i)));
    }
}

#[inline(never)]
fn push_adder_sum_packed(terms: &mut Vec<(u16, GuestGf128)>, start_bit: usize, num_bits: usize) {
    for i in 0..num_bits {
        let b = start_bit + i;
        let w = GuestGf128::bit(i);
        terms.push(((COL_ALU_A + b) as u16, w));
        terms.push(((COL_ALU_B + b) as u16, w));
        if b == 0 {
            terms.push(((COL_BC_FLAGS + F_CIN) as u16, w));
        } else {
            terms.push(((COL_ADDER_CARRY + b - 1) as u16, w));
        }
    }
}

fn mask_bits_gf128(from_bit: usize, to_bit: usize) -> GuestGf128 {
    let mut m = 0u128;
    for i in from_bit..to_bit {
        m |= 1u128 << i;
    }
    GuestGf128::from_u128(m)
}

#[inline(never)]
pub fn eval_dual_cpu_matrices(
    rom_base: u64,
    ram_base: u64,
    r_row_1: &[GuestGf128],
    r_row_2: &[GuestGf128],
    alpha: &[GuestGf128; 5],
    gamma: GuestGf128,
    with_bus_aux: bool,
) -> (Vec<GuestGf128>, GuestGf128) {
    let acc = R1csCombAccum::new(2048, COL_CONST_ONE, r_row_1, r_row_2, *alpha, gamma);
    eval_dual_cpu_matrices_acc(rom_base, ram_base, acc, with_bus_aux)
}

#[inline(never)]
pub fn eval_dual_cpu_matrices_with_weights(
    rom_base: u64,
    ram_base: u64,
    eq_r1: Vec<GuestGf128>,
    eq_r2: Vec<GuestGf128>,
    alpha: &[GuestGf128; 5],
    gamma: GuestGf128,
    with_bus_aux: bool,
) -> (Vec<GuestGf128>, GuestGf128) {
    let acc = R1csCombAccum::new_with_weights(2048, COL_CONST_ONE, eq_r1, eq_r2, *alpha, gamma);
    eval_dual_cpu_matrices_acc(rom_base, ram_base, acc, with_bus_aux)
}

#[inline(never)]
fn eval_dual_cpu_matrices_acc(
    rom_base: u64,
    ram_base: u64,
    mut acc: R1csCombAccum,
    _with_bus_aux: bool,
) -> (Vec<GuestGf128>, GuestGf128) {

    // s1 (128 rows)
    for i in 0..64 {
        let cin_col = if i == 0 {
            (COL_BC_FLAGS + F_CIN) as u16
        } else {
            (COL_ADDER_CARRY + i - 1) as u16
        };
        let cout_col = (COL_ADDER_CARRY + i) as u16;
        acc.push_s1(
            &[(COL_ALU_A + i) as u16, cin_col],
            &[(COL_ALU_B + i) as u16, cin_col],
            &[cout_col, cin_col],
        );
    }
    for i in 0..64 {
        acc.push_s1(
            &[(COL_ALU_A + i) as u16],
            &[(COL_ALU_B + i) as u16],
            &[(COL_AND_OUT + i) as u16],
        );
    }

    // s2 (58 live rows)
    const C1: u16 = COL_CONST_ONE as u16;
    const fn flc(bit: usize) -> u16 {
        (COL_BC_FLAGS + bit) as u16
    }
    const COUT_COL: u16 = (COL_ADDER_CARRY + 63) as u16;
    const FL_A_NONE: &[u16] = &[C1, flc(F_A_RS1), flc(F_A_EQ)];
    const FL_B_NONE: &[u16] = &[C1, flc(F_B_RS2), flc(F_B_NOT_RS2), flc(F_B_IMM), flc(F_B_NOT_IMM)];
    const FL_SEXT_NONE: &[u16] = &[
        C1,
        flc(F_RD_SUMW),
        flc(F_SEXT_W32),
        flc(F_SEXT_W16),
        flc(F_SEXT_W8),
    ];
    const FL_BR_NONE: &[u16] = &[
        C1,
        flc(F_BR_CARRY),
        flc(F_BR_NOT_CARRY),
        flc(F_BR_LTS),
        flc(F_BR_GES),
    ];
    const FL_RD_NONE: &[u16] = &[
        C1,
        flc(F_RD_SUM),
        flc(F_RD_SUMW),
        flc(F_RD_AND),
        flc(F_RD_XOR),
        flc(F_RD_OR),
        flc(F_RD_LTU),
        flc(F_RD_LTS),
        flc(F_RD_SHIFT),
        flc(F_RD_COND_SHIFT),
        flc(F_RD_IMM),
        flc(F_RD_LD),
        flc(F_RD_LW),
        flc(F_RD_LH),
        flc(F_RD_LB),
        flc(F_RD_MULDIV),
    ];
    const B_CASES: &[(usize, usize, bool)] = &[
        (F_B_RS2, COL_REG_RS2, false),
        (F_B_NOT_RS2, COL_REG_RS2, true),
        (F_B_IMM, COL_BC_IMM, false),
        (F_B_NOT_IMM, COL_BC_IMM, true),
    ];
    const SEXT_CASES: &[(usize, usize)] = &[
        (F_SEXT_W32, COL_W32 + 31),
        (F_SEXT_W16, COL_W16 + 15),
        (F_SEXT_W8, COL_W8 + 7),
    ];
    const RD_EXT_CASES: &[(usize, usize, usize)] = &[
        (F_RD_IMM, COL_BC_IMM, 64),
        (F_RD_LD, COL_MEM_OLD_COPY, 64),
        (F_RD_LW, COL_W32, 32),
        (F_RD_LH, COL_W16, 16),
        (F_RD_LB, COL_W8, 8),
    ];
    let all_ones_64 = GuestGf128::from_u128(u64::MAX as u128);
    let mut scratch: Vec<(u16, GuestGf128)> = Vec::with_capacity(256);

    // 1. ALU A selection (3 rows)
    acc.push_s2_gate_eq(flc(F_A_RS1), COL_ALU_A, COL_REG_RS1, 64);
    scratch.clear();
    scratch.push((C1, all_ones_64));
    push_packed_word(&mut scratch, COL_ALU_A, 64, 0);
    push_packed_word(&mut scratch, COL_REG_RS1, 64, 0);
    push_packed_word(&mut scratch, COL_REG_RS2, 64, 0);
    acc.push_s2_gate_u(flc(F_A_EQ), &scratch);
    acc.push_s2_packed_eq(FL_A_NONE, COL_ALU_A, 64, None, &[]);

    // 2. ALU B selection (5 rows)
    let ones_term = [(C1, all_ones_64)];
    for &(flag, src_col, invert) in B_CASES {
        acc.push_s2_packed_eq(
            &[flc(flag)],
            COL_ALU_B,
            64,
            Some((src_col, 64)),
            if invert { &ones_term } else { &[] },
        );
    }
    acc.push_s2_packed_eq(FL_B_NONE, COL_ALU_B, 64, None, &[]);

    // 3. Direct copies + low_addr + RAM address binding (5 rows)
    acc.push_s2_gate_eq(C1, COL_MEM_OLD_COPY, COL_RAM_OLD, 64);
    acc.push_s2_gate_eq(C1, COL_RS2_COPY, COL_REG_RS2, 64);
    scratch.clear();
    push_packed_word(&mut scratch, COL_LOW_ADDR, 3, 0);
    push_adder_sum_packed(&mut scratch, 0, 3);
    acc.push_s2_gate_u(C1, &scratch);
    scratch.clear();
    scratch.push((C1, GuestGf128::from_u128((ram_base >> 3) as u128)));
    push_packed_word(&mut scratch, COL_RAM_ADDR, 32, 0);
    push_adder_sum_packed(&mut scratch, 3, 61);
    acc.push_s2_gate_u(flc(F_IS_MEM), &scratch);
    acc.push_s2_packed_eq(&[C1, flc(F_IS_MEM)], COL_RAM_ADDR, 32, None, &[]);

    // 4. Sub-word load lane extraction muxes (3 rows)
    acc.push_s2_mux(COL_LOW_ADDR + 2, COL_MEM_OLD_COPY, COL_MEM_OLD_COPY + 32, COL_W32, 32);
    acc.push_s2_mux(COL_LOW_ADDR + 1, COL_W32, COL_W32 + 16, COL_W16, 16);
    acc.push_s2_mux(COL_LOW_ADDR, COL_W16, COL_W16 + 8, COL_W8, 8);

    // 5. Sign extension bit `rd_sign_bit` (5 rows)
    scratch.clear();
    scratch.push((COL_RD_SIGN_BIT as u16, GuestGf128::ONE));
    push_adder_sum_packed(&mut scratch, 31, 1);
    acc.push_s2_gate_u(flc(F_RD_SUMW), &scratch);
    for &(flag, bit_col) in SEXT_CASES {
        acc.push_s2_bits(&[flc(flag)], &[COL_RD_SIGN_BIT as u16, bit_col as u16], &[]);
    }
    acc.push_s2_bits(FL_SEXT_NONE, &[COL_RD_SIGN_BIT as u16], &[]);

    // 6. Signed comparison `lt_signed` (1 row)
    acc.push_s2_bits(
        &[(COL_ALU_A + 63) as u16, (COL_ALU_B + 63) as u16],
        &[(COL_ALU_A + 63) as u16, C1, COUT_COL],
        &[COL_LT_SIGNED as u16, (COL_ALU_A + 63) as u16],
    );

    // 7. Branch condition `branch_taken` (3 rows)
    acc.push_s2_bits(
        &[flc(F_BR_CARRY), flc(F_BR_NOT_CARRY)],
        &[COL_BRANCH_TAKEN as u16, COUT_COL, flc(F_BR_NOT_CARRY)],
        &[],
    );
    acc.push_s2_bits(
        &[flc(F_BR_LTS), flc(F_BR_GES)],
        &[COL_BRANCH_TAKEN as u16, COL_LT_SIGNED as u16, flc(F_BR_GES)],
        &[],
    );
    acc.push_s2_bits(FL_BR_NONE, &[COL_BRANCH_TAKEN as u16, flc(F_IS_JAL)], &[]);

    // 8. `next_mpc` and `jalr_target` (2 rows)
    acc.push_s2_mux(COL_BRANCH_TAKEN, COL_FALLTHROUGH_MPC, COL_BRANCH_MPC, COL_NEXT_MPC, 32);
    scratch.clear();
    scratch.push((
        C1,
        GuestGf128::from_u128(((rom_base >> ROM_PAGE_BITS) as u128) << 23),
    ));
    push_packed_word(&mut scratch, COL_JALR_TARGET, 23, 0);
    push_adder_sum_packed(&mut scratch, 1, 63);
    acc.push_s2_gate_u(flc(F_IS_JALR), &scratch);

    // 9. `rd_val` selection (17 rows)
    scratch.clear();
    push_packed_word(&mut scratch, COL_REG_RD, 64, 0);
    push_adder_sum_packed(&mut scratch, 0, 64);
    acc.push_s2_gate_u(flc(F_RD_SUM), &scratch);
    scratch.clear();
    scratch.push((COL_RD_SIGN_BIT as u16, mask_bits_gf128(32, 64)));
    push_packed_word(&mut scratch, COL_REG_RD, 64, 0);
    push_adder_sum_packed(&mut scratch, 0, 32);
    acc.push_s2_gate_u(flc(F_RD_SUMW), &scratch);
    acc.push_s2_gate_eq(flc(F_RD_AND), COL_REG_RD, COL_AND_OUT, 64);
    scratch.clear();
    push_packed_word(&mut scratch, COL_REG_RD, 64, 0);
    push_packed_word(&mut scratch, COL_ALU_A, 64, 0);
    push_packed_word(&mut scratch, COL_ALU_B, 64, 0);
    acc.push_s2_gate_u(flc(F_RD_XOR), &scratch);
    push_packed_word(&mut scratch, COL_AND_OUT, 64, 0);
    acc.push_s2_gate_u(flc(F_RD_OR), &scratch);
    let one = GuestGf128::ONE;
    acc.push_s2_packed_eq(&[flc(F_RD_LTU)], COL_REG_RD, 64, None, &[(C1, one), (COUT_COL, one)]);
    acc.push_s2_packed_eq(&[flc(F_RD_LTS)], COL_REG_RD, 64, None, &[(COL_LT_SIGNED as u16, one)]);
    acc.push_s2_gate_eq(flc(F_RD_SHIFT), COL_REG_RD, COL_SHIFT_OUT, 64);
    acc.push_s2_bits(&[flc(F_RD_COND_SHIFT)], &[COL_COND_SHIFT_BIT as u16], &[COL_CSHIFT_EN as u16]);
    acc.push_s2_gate_eq(COL_CSHIFT_EN as u16, COL_REG_RD, COL_SHIFT_OUT, 64);
    acc.push_s2_packed_eq(
        &[flc(F_RD_COND_SHIFT), COL_CSHIFT_EN as u16],
        COL_REG_RD,
        64,
        Some((COL_REG_RS1, 64)),
        &[],
    );
    for &(flag, src_col, bits) in RD_EXT_CASES {
        let sign_ext = [(COL_RD_SIGN_BIT as u16, mask_bits_gf128(bits, 64))];
        let extra: &[(u16, GuestGf128)] = if bits < 64 { &sign_ext } else { &[] };
        acc.push_s2_packed_eq(&[flc(flag)], COL_REG_RD, 64, Some((src_col, bits)), extra);
    }
    acc.push_s2_packed_eq(FL_RD_NONE, COL_REG_RD, 64, None, &[]);

    // 10. Conditional shift selector mask & `cond_shift_bit` (8 rows)
    acc.push_s2_gate_eq(flc(F_RD_COND_SHIFT), COL_CSHIFT_MASK, COL_BRANCH_MPC, 6);
    acc.push_s2_packed_eq(&[C1, flc(F_RD_COND_SHIFT)], COL_CSHIFT_MASK, 6, None, &[]);
    for s in 0..6 {
        acc.push_s2_bits(
            &[(COL_CSHIFT_MASK + s) as u16],
            &[COL_COND_SHIFT_BIT as u16, (COL_REG_RS2 + s) as u16],
            &[],
        );
    }

    // 11. Memory alignment enforcement (5 rows)
    acc.push_s2_gate_eq(flc(F_IS_MEM), COL_ALIGN_MASK, COL_BRANCH_MPC, 3);
    acc.push_s2_packed_eq(&[C1, flc(F_IS_MEM)], COL_ALIGN_MASK, 3, None, &[]);
    for s in 0..3 {
        acc.push_s2_bits(&[(COL_ALIGN_MASK + s) as u16], &[(COL_LOW_ADDR + s) as u16], &[]);
    }

    // 12. RV64M GKR bus output bridge (row 57)
    acc.push_s2_gate_eq(flc(F_RD_MULDIV), COL_REG_RD, COL_BUS_AUX, 64);

    acc.finish()
}

// ============================================================================
// 2. Shift & Store BinaryRouter Table Evaluators
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum GuestShiftOp {
    None = 0,
    Sll64 = 1,
    Srl64 = 2,
    Sra64 = 3,
    Sll32 = 4,
    Srl32 = 5,
    Sra32 = 6,
}

impl GuestShiftOp {
    #[inline]
    pub fn to_routing_pair(self, shamt: u8) -> Option<(u8, u8)> {
        let k = match self {
            Self::None => return None,
            Self::Sll64 => 0u8,
            Self::Srl64 => 1u8,
            Self::Sra64 => 2u8,
            Self::Sll32 => 3u8,
            Self::Srl32 => 4u8,
            Self::Sra32 => 5u8,
        };
        let s = match self {
            Self::Sll32 | Self::Srl32 | Self::Sra32 => shamt & 31,
            _ => shamt & 63,
        };
        Some((s & 15, k * 4 + (s >> 4)))
    }

    #[inline]
    pub fn from_routing_pair(h_lo: u8, h_hi: u8) -> Option<(Self, u8)> {
        let k = h_hi / 4;
        let s_hi = h_hi % 4;
        let shamt = (s_hi << 4) | (h_lo & 15);
        let op = match k {
            0 => Self::Sll64,
            1 => Self::Srl64,
            2 => Self::Sra64,
            3 => {
                if shamt >= 32 {
                    return None;
                }
                Self::Sll32
            }
            4 => {
                if shamt >= 32 {
                    return None;
                }
                Self::Srl32
            }
            5 => {
                if shamt >= 32 {
                    return None;
                }
                Self::Sra32
            }
            _ => return None,
        };
        Some((op, shamt))
    }

    #[inline]
    pub fn source_bit(self, shamt: u8, o: usize) -> Option<usize> {
        let s = shamt as usize;
        match self {
            Self::None => None,
            Self::Sll64 => (o >= s).then(|| o - s),
            Self::Srl64 => (o + s < 64).then(|| o + s),
            Self::Sra64 => Some((o + s).min(63)),
            Self::Sll32 => {
                let eff_o = o.min(31);
                (eff_o >= s).then(|| eff_o - s)
            }
            Self::Srl32 => {
                let eff_o = o.min(31);
                (eff_o + s < 32).then(|| eff_o + s)
            }
            Self::Sra32 => {
                let eff_o = o.min(31);
                Some((eff_o + s).min(31))
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum GuestStoreKind {
    None = 0,
    Sb = 1,
    Sh = 2,
    Sw = 3,
    Sd = 4,
}

impl GuestStoreKind {
    #[inline]
    pub fn active_idx(self) -> Option<u8> {
        match self {
            Self::None => None,
            Self::Sb => Some(0),
            Self::Sh => Some(1),
            Self::Sw => Some(2),
            Self::Sd => Some(3),
        }
    }
}

#[inline]
pub fn rom_q_lo_val(op: GuestShiftOp, shamt: u8, eq_hlo: &[GuestGf128]) -> GuestGf128 {
    match op.to_routing_pair(shamt) {
        Some((lo, _)) => eq_hlo[lo as usize],
        None => GuestGf128::ZERO,
    }
}

#[inline]
pub fn rom_q_hi_val(op: GuestShiftOp, shamt: u8, eq_hhi: &[GuestGf128]) -> GuestGf128 {
    match op.to_routing_pair(shamt) {
        Some((_, hi)) => eq_hhi[hi as usize],
        None => GuestGf128::ZERO,
    }
}

#[inline]
pub fn rom_q_st_val(sk: GuestStoreKind, eq_h: &[GuestGf128]) -> GuestGf128 {
    match sk.active_idx() {
        Some(h) => eq_h[h as usize],
        None => GuestGf128::ZERO,
    }
}

#[inline(never)]
pub fn eval_shift_table_at(
    r_bit: &[GuestGf128],
    r_u: &[GuestGf128],
    r_hlo: &[GuestGf128],
    r_hhi: &[GuestGf128],
) -> GuestGf128 {
    let eq_o = eq_table(r_bit);
    let eq_u = eq_table(r_u);
    let eq_hlo = eq_table(r_hlo);
    let eq_hhi = eq_table(r_hhi);
    let mut suf_o = [GuestGf128::ZERO; 65];
    for o in (0..64).rev() {
        suf_o[o] = suf_o[o + 1] + eq_o[o];
    }
    let hi32_sum = suf_o[32];

    let mut total = GuestGf128::ZERO;
    for h_hi in 0..32u8 {
        let w_hi = eq_hhi[h_hi as usize];
        for h_lo in 0..16u8 {
            if let Some((op, shamt)) = GuestShiftOp::from_routing_pair(h_lo, h_hi) {
                let s = shamt as usize;
                let mode_sum = match op {
                    GuestShiftOp::None => GuestGf128::ZERO,
                    GuestShiftOp::Sll64 => crate::field::dot(&eq_o[s..64], &eq_u[..64 - s]),
                    GuestShiftOp::Srl64 => crate::field::dot(&eq_o[..64 - s], &eq_u[s..64]),
                    GuestShiftOp::Sra64 => {
                        crate::field::dot(&eq_o[..64 - s], &eq_u[s..64]) + suf_o[64 - s] * eq_u[63]
                    }
                    GuestShiftOp::Sll32 => {
                        crate::field::dot(&eq_o[s..32], &eq_u[..32 - s]) + hi32_sum * eq_u[31 - s]
                    }
                    GuestShiftOp::Srl32 => {
                        let mut acc = crate::field::dot(&eq_o[..32 - s], &eq_u[s..32]);
                        if s == 0 {
                            acc += hi32_sum * eq_u[31];
                        }
                        acc
                    }
                    GuestShiftOp::Sra32 => {
                        crate::field::dot(&eq_o[..32 - s], &eq_u[s..32]) + suf_o[32 - s] * eq_u[31]
                    }
                };
                total += (w_hi * eq_hlo[h_lo as usize]) * mode_sum;
            }
        }
    }
    total
}

#[inline(never)]
pub fn eval_store_table_at(
    r_bit: &[GuestGf128],
    r_u: &[GuestGf128],
    r_sel: GuestGf128,
    r_h: &[GuestGf128],
    r_off: &[GuestGf128],
) -> GuestGf128 {
    let eq_o = eq_table(r_bit);
    let eq_u = eq_table(r_u);
    let eq_h = eq_table(r_h);
    let eq_off = eq_table(r_off);
    let w_sel0 = GuestGf128::ONE + r_sel;
    let w_sel1 = r_sel;
    let dot = crate::field::dot;
    let sd_dot = dot(&eq_o[..64], &eq_u[..64]);
    let mut off_sum = GuestGf128::ZERO;
    let mut total = GuestGf128::ZERO;
    for off in 0..8usize {
        let wo = eq_off[off];
        off_sum += wo;
        let o_start = off << 3;
        for (h, &span) in [1usize, 2, 4].iter().enumerate() {
            let o_end = (o_start + (span << 3)).min(64);
            let len = o_end - o_start;
            let s0 = dot(&eq_o[o_start..o_end], &eq_u[o_start..o_end]);
            let s1 = dot(&eq_o[o_start..o_end], &eq_u[..len]);
            total += (wo * eq_h[h]) * (w_sel0 * s0 + w_sel1 * s1);
        }
    }
    total + (off_sum * eq_h[3]) * sd_dot
}

// ============================================================================
// 3. MulDiv R1CS Evaluator (Streaming)
// ============================================================================

pub const MULDIV_ROW_BITS: usize = 16_384;
pub const MULDIV_ROW_LOG_BITS: usize = 14;
const MULDIV_COL_CONST_ONE: usize = MULDIV_ROW_BITS;
pub const MULDIV_S1_LOG_ROWS: usize = 14;
pub const MULDIV_S2_LOG_ROWS: usize = 7;

const W_CTRL: usize = 0;
const W_A: usize = 1;
const W_B: usize = 2;
const W_RD: usize = 3;
const W_EFF_A: usize = 4;
const W_EFF_B: usize = 5;
const W_A_ABS: usize = 6;
const W_B_ABS: usize = 7;
const W_UX: usize = 8;
const W_UY: usize = 9;
const W_PLO: usize = 10;
const W_PHI: usize = 11;
const W_SLO: usize = 12;
const W_SHI: usize = 13;
const W_QU: usize = 14;
const W_RU: usize = 15;
const W_QS: usize = 16;
const W_RS: usize = 17;
const W_CAR_AABS: usize = 18;
const W_CAR_BABS: usize = 19;
const W_CAR_SLO: usize = 20;
const W_CAR_SHI: usize = 21;
const W_CAR_QS: usize = 22;
const W_CAR_RS: usize = 23;
const W_CAR_DIVSUM: usize = 24;
const W_CAR_DIVLT: usize = 25;
const W_CAR_BZERO: usize = 26;
const W_DECODE_TMP: usize = 27;

const DT_LO_BASE: usize = 0;
const DT_HI_BASE: usize = 4;
const DT_FORBID_OP_BASE: usize = 8;
const DT_Q_Z: usize = 12;
const DT_Q64_NZ: usize = 13;
const DT_QW_NZ: usize = 14;
const DT_R64_Z: usize = 15;
const DT_RW_Z: usize = 16;
const DT_R64_NZ: usize = 17;
const DT_RW_NZ: usize = 18;

const M_BIT_OP: usize = 0;
pub const MULDIV_BIT_EN: usize = 4;
const M_BIT_OH: usize = 5;
const M_BIT_IS_MUL: usize = 18;
const M_BIT_IS_DIV: usize = 19;
const M_BIT_IS_WORD: usize = 20;
const M_BIT_WORD_U: usize = 21;
const M_BIT_WORD_S: usize = 22;
const M_BIT_A_SIGNED: usize = 23;
const M_BIT_B_SIGNED: usize = 24;
const M_BIT_B_IS_ZERO: usize = 25;
const M_BIT_DIV_NZ: usize = 26;
const M_BIT_A_NEG: usize = 27;
const M_BIT_B_NEG: usize = 28;
const M_BIT_P_NEG: usize = 29;
const M_BIT_Q_NEG: usize = 30;
const M_BIT_R_NEG: usize = 31;
const M_BIT_SLO_COUT: usize = 32;
const M_BIT_EFF_A_S31: usize = 33;
const M_BIT_EFF_B_S31: usize = 34;
const M_BIT_RD_S31: usize = 35;

const W_PP_BASE: usize = 32;
const W_L0_SUM_LO: usize = 96;
const W_L0_CAR_LO: usize = 128;
const W_L0_SUM64: usize = 160;
const W_L0_CAR64: usize = 161;
const W_L0_COUT: usize = 162;
const W_L1_SUM_LO: usize = 163;
const W_L1_CAR_LO: usize = 179;
const W_L1_TOP: usize = 195;
const W_L2_SUM_LO: usize = 198;
const W_L2_SUM_HI: usize = 206;
const W_L2_CAR_LO: usize = 208;
const W_L2_CAR_HI: usize = 216;
const W_L3_SUM_LO: usize = 218;
const W_L3_SUM_HI: usize = 222;
const W_L3_CAR_LO: usize = 226;
const W_L3_CAR_HI: usize = 230;
const W_L4_SUM_LO: usize = 234;
const W_L4_SUM_HI: usize = 236;
const W_L4_CAR_LO: usize = 238;
const W_L4_CAR_HI: usize = 240;
const W_L5_CAR_LO: usize = 242;
const W_L5_CAR_HI: usize = 243;

#[inline]
const fn md_col(word: usize, bit: usize) -> u16 {
    (word * 64 + bit) as u16
}

#[inline(always)]
fn push_packed_mul(
    dst: &mut Vec<(u16, GuestGf128)>,
    word: usize,
    start_bit: usize,
    num_bits: usize,
    gf_shift: usize,
) {
    push_packed_word(dst, word * 64 + start_bit, num_bits, gf_shift);
}

fn muldiv_tree_bit(lvl: usize, car: bool, t: usize, b: usize) -> usize {
    match lvl {
        0 => {
            if b < 64 {
                (if car { W_L0_CAR_LO } else { W_L0_SUM_LO } + t) * 64 + b
            } else if b == 64 {
                (if car { W_L0_CAR64 } else { W_L0_SUM64 }) * 64 + t
            } else {
                W_L0_COUT * 64 + t
            }
        }
        1 => {
            if b < 64 {
                (if car { W_L1_CAR_LO } else { W_L1_SUM_LO } + t) * 64 + b
            } else if b < 68 {
                (if car { W_L1_TOP + 1 } else { W_L1_TOP }) * 64 + t * 4 + (b - 64)
            } else {
                (W_L1_TOP + 2) * 64 + t
            }
        }
        2 => {
            if b < 64 {
                (if car { W_L2_CAR_LO } else { W_L2_SUM_LO } + t) * 64 + b
            } else {
                (if car { W_L2_CAR_HI } else { W_L2_SUM_HI } + t / 4) * 64 + (t % 4) * 16 + (b - 64)
            }
        }
        3 => {
            if b < 64 {
                (if car { W_L3_CAR_LO } else { W_L3_SUM_LO } + t) * 64 + b
            } else {
                (if car { W_L3_CAR_HI } else { W_L3_SUM_HI } + t) * 64 + (b - 64)
            }
        }
        _ => {
            if b < 64 {
                (if car { W_L4_CAR_LO } else { W_L4_SUM_LO } + t) * 64 + b
            } else {
                (if car { W_L4_CAR_HI } else { W_L4_SUM_HI } + t) * 64 + (b - 64)
            }
        }
    }
}

#[inline(never)]
fn push_muldiv_ripple_step(
    acc: &mut R1csCombAccum,
    a: Option<usize>,
    b: Option<usize>,
    cin: Option<usize>,
    cout: usize,
) {
    let mut ta = [0u16; 3];
    let mut tb = [0u16; 3];
    let mut tc = [0u16; 3];
    let mut na = 0usize;
    let mut nb = 0usize;
    let mut nc = 0usize;
    tc[nc] = cout as u16;
    nc += 1;
    if let Some(ca) = a {
        ta[na] = ca as u16;
        na += 1;
    }
    if let Some(cb) = b {
        tb[nb] = cb as u16;
        nb += 1;
    }
    if let Some(ci) = cin {
        ta[na] = ci as u16;
        na += 1;
        tb[nb] = ci as u16;
        nb += 1;
        tc[nc] = ci as u16;
        nc += 1;
    }
    acc.push_s1(&ta[..na], &tb[..nb], &tc[..nc]);
}

#[inline(never)]
fn push_muldiv_neg_carries(
    acc: &mut R1csCombAccum,
    src_w: usize,
    flag_bit: usize,
    cin_opt: Option<usize>,
    car_w: usize,
) {
    for i in 0..64 {
        let mut sa = [md_col(src_w, i), md_col(W_CTRL, flag_bit), 0];
        let mut na = 2;
        let mut sb = [0u16; 1];
        let mut nb = 0;
        let mut sc = [md_col(car_w, i), 0];
        let mut nc = 1;
        if let Some(ci) = if i == 0 { cin_opt } else { Some(car_w * 64 + i - 1) } {
            sa[na] = ci as u16;
            na += 1;
            sb[nb] = ci as u16;
            nb += 1;
            sc[nc] = ci as u16;
            nc += 1;
        }
        acc.push_s1(&sa[..na], &sb[..nb], &sc[..nc]);
    }
}

#[inline(never)]
fn push_sum_bits_gf(
    dst: &mut Vec<(u16, GuestGf128)>,
    lvl: usize,
    car: bool,
    t: usize,
    len: usize,
    shift: usize,
) {
    for b in 0..len {
        dst.push((muldiv_tree_bit(lvl, car, t, b) as u16, GuestGf128::bit(shift + b)));
    }
}

#[inline(never)]
fn push_muldiv_oh_sum_check(acc: &mut R1csCombAccum, c1: u16, flag_bit: usize, mask: u16) {
    let mut b = [0u16; 14];
    b[0] = md_col(W_CTRL, flag_bit);
    let mut n = 1usize;
    for o in 0..13usize {
        if (mask & (1u16 << o)) != 0 {
            b[n] = md_col(W_CTRL, M_BIT_OH + o);
            n += 1;
        }
    }
    acc.push_s2_bits(&[c1], &b[..n], &[]);
}

#[inline(never)]
fn push_muldiv_eff_checks(
    acc: &mut R1csCombAccum,
    c1: u16,
    raw_w: usize,
    eff_w: usize,
    word_s31_bit: usize,
) {
    acc.push_s2_packed_eq(
        &[c1, md_col(W_CTRL, M_BIT_IS_WORD)],
        eff_w * 64,
        64,
        Some((raw_w * 64, 64)),
        &[],
    );
    acc.push_s2_packed_eq(
        &[md_col(W_CTRL, M_BIT_WORD_U)],
        eff_w * 64,
        64,
        Some((raw_w * 64, 32)),
        &[],
    );
    acc.push_s2_packed_eq(
        &[md_col(W_CTRL, M_BIT_WORD_S)],
        eff_w * 64,
        64,
        Some((raw_w * 64, 32)),
        &[(md_col(W_CTRL, word_s31_bit), GuestGf128::from_u128(0xffff_ffff_0000_0000))],
    );
}

#[inline(never)]
fn push_muldiv_cond_neg_sum(
    acc: &mut R1csCombAccum,
    c1: u16,
    out_w: usize,
    src_w: usize,
    flag_bit: usize,
    cin_bit: usize,
    car_w: usize,
) {
    let mut b = vec![
        (md_col(W_CTRL, flag_bit), GuestGf128::from_u128(u64::MAX as u128)),
        (md_col(W_CTRL, cin_bit), GuestGf128::ONE),
    ];
    push_packed_mul(&mut b, out_w, 0, 64, 0);
    push_packed_mul(&mut b, src_w, 0, 64, 0);
    push_packed_mul(&mut b, car_w, 0, 63, 1);
    acc.push_s2_gate_u(c1, &b);
}

#[inline(never)]
pub fn eval_muldiv_matrices_comb(
    r_row_1: &[GuestGf128],
    r_row_2: &[GuestGf128],
    alpha: &[GuestGf128; 5],
    gamma: GuestGf128,
) -> R1csCombResult {
    let mut acc = R1csCombAccum::new(
        MULDIV_ROW_BITS,
        MULDIV_COL_CONST_ONE,
        r_row_1,
        r_row_2,
        *alpha,
        gamma,
    );
    let c1 = MULDIV_COL_CONST_ONE as u16;

    // s1 1. Partial products
    for k in 0..64 {
        for i in 0..64 {
            acc.push_s1_1bit(md_col(W_UX, i), md_col(W_UY, k), md_col(W_PP_BASE + k, i));
        }
    }

    // s1 2. Adder tree ripple carries L0..L5
    for t in 0..32 {
        for b in 0..65 {
            let va = (b < 64).then(|| (W_PP_BASE + 2 * t) * 64 + b);
            let vb = (b >= 1).then(|| (W_PP_BASE + 2 * t + 1) * 64 + (b - 1));
            let cin = (b > 0).then(|| muldiv_tree_bit(0, true, t, b - 1));
            push_muldiv_ripple_step(&mut acc, va, vb, cin, muldiv_tree_bit(0, true, t, b));
        }
    }
    const TREE_LEVELS: [(usize, usize, usize, usize, usize); 4] = [
        (16, 68, 66, 2, 69),
        (8, 73, 69, 4, 74),
        (4, 81, 74, 8, 82),
        (2, 97, 82, 16, 98),
    ];
    for (idx, &(cnt, car_steps, in_len, sh_b, _out_len)) in TREE_LEVELS.iter().enumerate() {
        for t in 0..cnt {
            for b in 0..car_steps {
                let va = (b < in_len).then(|| muldiv_tree_bit(idx, false, 2 * t, b));
                let vb = (b >= sh_b).then(|| muldiv_tree_bit(idx, false, 2 * t + 1, b - sh_b));
                let cin = (b > 0).then(|| muldiv_tree_bit(idx + 1, true, t, b - 1));
                push_muldiv_ripple_step(&mut acc, va, vb, cin, muldiv_tree_bit(idx + 1, true, t, b));
            }
        }
    }
    for b in 0..128 {
        let va = (b < 98).then(|| muldiv_tree_bit(4, false, 0, b));
        let vb = (b >= 32).then(|| muldiv_tree_bit(4, false, 1, b - 32));
        let cin = (b > 0).then(|| {
            if b - 1 < 64 {
                W_L5_CAR_LO * 64 + (b - 1)
            } else {
                W_L5_CAR_HI * 64 + (b - 65)
            }
        });
        let cout = if b < 64 {
            W_L5_CAR_LO * 64 + b
        } else {
            W_L5_CAR_HI * 64 + (b - 64)
        };
        push_muldiv_ripple_step(&mut acc, va, vb, cin, cout);
    }

    // s1 3. 1-of-13 opcode decoder
    let b0 = md_col(W_CTRL, M_BIT_OP);
    let b1 = md_col(W_CTRL, M_BIT_OP + 1);
    let b2 = md_col(W_CTRL, M_BIT_OP + 2);
    let b3 = md_col(W_CTRL, M_BIT_OP + 3);
    for &(ba, bb, dt_base) in &[(b0, b1, DT_LO_BASE), (b2, b3, DT_HI_BASE)] {
        for idx in 0..4usize {
            let a_arr = [c1, ba];
            let b_arr = [c1, bb];
            let a_s = if (idx & 1) != 0 { &a_arr[1..] } else { &a_arr[..] };
            let b_s = if (idx & 2) != 0 { &b_arr[1..] } else { &b_arr[..] };
            acc.push_s1(a_s, b_s, &[md_col(W_DECODE_TMP, dt_base + idx)]);
        }
    }
    for op_code in 0..16usize {
        let dst = if op_code < 13 {
            md_col(W_CTRL, M_BIT_OH + op_code)
        } else {
            md_col(W_DECODE_TMP, DT_FORBID_OP_BASE + (op_code - 13))
        };
        acc.push_s1_1bit(
            md_col(W_DECODE_TMP, DT_LO_BASE + (op_code & 3)),
            md_col(W_DECODE_TMP, DT_HI_BASE + (op_code >> 2)),
            dst,
        );
    }
    acc.push_s1(&[md_col(W_CTRL, M_BIT_IS_DIV)], &[c1, md_col(W_CTRL, M_BIT_B_IS_ZERO)], &[md_col(W_CTRL, M_BIT_DIV_NZ)]);
    acc.push_s1_1bit(md_col(W_CTRL, M_BIT_A_SIGNED), md_col(W_EFF_A, 63), md_col(W_CTRL, M_BIT_A_NEG));
    acc.push_s1_1bit(md_col(W_CTRL, M_BIT_B_SIGNED), md_col(W_EFF_B, 63), md_col(W_CTRL, M_BIT_B_NEG));
    acc.push_s1(&[md_col(W_CTRL, M_BIT_IS_DIV)], &[md_col(W_CTRL, M_BIT_A_NEG), md_col(W_CTRL, M_BIT_B_NEG)], &[md_col(W_CTRL, M_BIT_Q_NEG)]);
    acc.push_s1_1bit(md_col(W_CTRL, M_BIT_IS_DIV), md_col(W_CTRL, M_BIT_A_NEG), md_col(W_CTRL, M_BIT_R_NEG));
    acc.push_s1_1bit(md_col(W_CTRL, M_BIT_WORD_S), md_col(W_A, 31), md_col(W_CTRL, M_BIT_EFF_A_S31));
    acc.push_s1_1bit(md_col(W_CTRL, M_BIT_WORD_S), md_col(W_B, 31), md_col(W_CTRL, M_BIT_EFF_B_S31));

    // s1 4. 64-bit ripple adders
    const NEG_SPECS: [(usize, usize, usize, usize, usize); 6] = [
        (W_A_ABS, W_EFF_A, M_BIT_A_NEG, M_BIT_A_NEG, W_CAR_AABS),
        (W_B_ABS, W_EFF_B, M_BIT_B_NEG, M_BIT_B_NEG, W_CAR_BABS),
        (W_SLO, W_PLO, M_BIT_P_NEG, M_BIT_P_NEG, W_CAR_SLO),
        (W_SHI, W_PHI, M_BIT_P_NEG, M_BIT_SLO_COUT, W_CAR_SHI),
        (W_QS, W_QU, M_BIT_Q_NEG, M_BIT_Q_NEG, W_CAR_QS),
        (W_RS, W_RU, M_BIT_R_NEG, M_BIT_R_NEG, W_CAR_RS),
    ];
    for &(_, src_w, flag_bit, cin_bit, car_w) in &NEG_SPECS {
        push_muldiv_neg_carries(&mut acc, src_w, flag_bit, Some(W_CTRL * 64 + cin_bit), car_w);
    }

    for i in 0..64 {
        let cin = (i > 0).then(|| W_CAR_DIVSUM * 64 + i - 1);
        push_muldiv_ripple_step(&mut acc, Some(W_PLO * 64 + i), Some(W_RU * 64 + i), cin, W_CAR_DIVSUM * 64 + i);
    }
    for i in 0..64 {
        let cin = if i == 0 { MULDIV_COL_CONST_ONE } else { W_CAR_DIVLT * 64 + i - 1 } as u16;
        let cout = md_col(W_CAR_DIVLT, i);
        acc.push_s1(&[md_col(W_RU, i), cin], &[c1, md_col(W_B_ABS, i), cin], &[cout, cin]);
    }
    for i in 0..64 {
        let cin = if i == 0 { MULDIV_COL_CONST_ONE } else { W_CAR_BZERO * 64 + i - 1 } as u16;
        let cout = md_col(W_CAR_BZERO, i);
        acc.push_s1(&[c1, md_col(W_EFF_B, i), cin], &[cin], &[cout, cin]);
    }
    acc.push_s1(
        &[md_col(W_CTRL, M_BIT_OH + 5), md_col(W_CTRL, M_BIT_OH + 6), md_col(W_CTRL, M_BIT_OH + 9), md_col(W_CTRL, M_BIT_OH + 10)],
        &[md_col(W_CTRL, M_BIT_B_IS_ZERO)],
        &[md_col(W_DECODE_TMP, DT_Q_Z)],
    );
    const DIV_SEL_S1: [(usize, usize, bool, usize); 6] = [
        (5, 6, true, DT_Q64_NZ),
        (9, 10, true, DT_QW_NZ),
        (7, 8, false, DT_R64_Z),
        (11, 12, false, DT_RW_Z),
        (7, 8, true, DT_R64_NZ),
        (11, 12, true, DT_RW_NZ),
    ];
    let b_zero_arr = [c1, md_col(W_CTRL, M_BIT_B_IS_ZERO)];
    for &(o0, o1, inv, dt) in &DIV_SEL_S1 {
        let b_s = if inv { &b_zero_arr[..] } else { &b_zero_arr[1..] };
        acc.push_s1(
            &[md_col(W_CTRL, M_BIT_OH + o0), md_col(W_CTRL, M_BIT_OH + o1)],
            b_s,
            &[md_col(W_DECODE_TMP, dt)],
        );
    }

    // s2 1. L0..L5
    let mut r_buf: Vec<(u16, GuestGf128)> = Vec::with_capacity(450);
    for t in 0..32 {
        r_buf.clear();
        push_sum_bits_gf(&mut r_buf, 0, false, t, 66, 0);
        for b in 0..64 {
            r_buf.push((((W_PP_BASE + 2 * t) * 64 + b) as u16, GuestGf128::bit(b)));
            r_buf.push((((W_PP_BASE + 2 * t + 1) * 64 + b) as u16, GuestGf128::bit(b + 1)));
        }
        push_sum_bits_gf(&mut r_buf, 0, true, t, 65, 1);
        acc.push_s2_gate_u(c1, &r_buf);
    }
    for (idx, &(cnt, car_steps, in_len, sh_b, out_len)) in TREE_LEVELS.iter().enumerate() {
        for t in 0..cnt {
            r_buf.clear();
            push_sum_bits_gf(&mut r_buf, idx + 1, false, t, out_len, 0);
            push_sum_bits_gf(&mut r_buf, idx, false, 2 * t, in_len, 0);
            push_sum_bits_gf(&mut r_buf, idx, false, 2 * t + 1, in_len, sh_b);
            push_sum_bits_gf(&mut r_buf, idx + 1, true, t, car_steps, 1);
            acc.push_s2_gate_u(c1, &r_buf);
        }
    }
    {
        r_buf.clear();
        push_packed_mul(&mut r_buf, W_PLO, 0, 64, 0);
        push_packed_mul(&mut r_buf, W_PHI, 0, 64, 64);
        push_sum_bits_gf(&mut r_buf, 4, false, 0, 98, 0);
        push_sum_bits_gf(&mut r_buf, 4, false, 1, 96, 32);
        for b in 0..63 {
            r_buf.push(((W_L5_CAR_LO * 64 + b) as u16, GuestGf128::bit(b + 1)));
        }
        for b in 0..64 {
            let car = if b == 0 { W_L5_CAR_LO * 64 + 63 } else { W_L5_CAR_HI * 64 + (b - 1) };
            r_buf.push((car as u16, GuestGf128::bit(64 + b)));
        }
        acc.push_s2_gate_u(c1, &r_buf);
    }

    // s2 2. Forbid >= 13 & linear control flags
    for k in 0..3 {
        acc.push_s2_bits(&[c1], &[md_col(W_DECODE_TMP, DT_FORBID_OP_BASE + k)], &[]);
    }
    const OH_SUM_SPECS: [(usize, u16); 7] = [
        (M_BIT_IS_MUL, (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)),
        (M_BIT_IS_DIV, (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11) | (1 << 12)),
        (M_BIT_IS_WORD, (1 << 4) | (1 << 9) | (1 << 10) | (1 << 11) | (1 << 12)),
        (M_BIT_WORD_U, (1 << 4) | (1 << 10) | (1 << 12)),
        (M_BIT_WORD_S, (1 << 9) | (1 << 11)),
        (M_BIT_A_SIGNED, (1 << 1) | (1 << 2) | (1 << 5) | (1 << 7) | (1 << 9) | (1 << 11)),
        (M_BIT_B_SIGNED, (1 << 1) | (1 << 5) | (1 << 7) | (1 << 9) | (1 << 11)),
    ];
    for &(flag_bit, mask) in &OH_SUM_SPECS {
        push_muldiv_oh_sum_check(&mut acc, c1, flag_bit, mask);
    }

    acc.push_s2_bits(
        &[c1],
        &[md_col(W_CTRL, M_BIT_P_NEG), md_col(W_CTRL, M_BIT_A_NEG), md_col(W_CTRL, M_BIT_B_NEG)],
        &[],
    );
    acc.push_s2_bits(
        &[md_col(W_CTRL, M_BIT_P_NEG)],
        &[md_col(W_CAR_SLO, 63)],
        &[md_col(W_CTRL, M_BIT_SLO_COUT)],
    );
    acc.push_s2_bits(&[c1], &[md_col(W_CTRL, M_BIT_B_IS_ZERO), md_col(W_CAR_BZERO, 63)], &[]);

    // s2 3. eff_a & eff_b checks
    push_muldiv_eff_checks(&mut acc, c1, W_A, W_EFF_A, M_BIT_EFF_A_S31);
    push_muldiv_eff_checks(&mut acc, c1, W_B, W_EFF_B, M_BIT_EFF_B_S31);

    // s2 4. Conditional negations
    for &(out_w, src_w, flag_bit, cin_bit, car_w) in &NEG_SPECS {
        push_muldiv_cond_neg_sum(&mut acc, c1, out_w, src_w, flag_bit, cin_bit, car_w);
    }

    // s2 5. Multiplier input routing
    acc.push_s2_gate_eq(c1, W_UY * 64, W_B_ABS * 64, 64);
    acc.push_s2_gate_eq(md_col(W_CTRL, M_BIT_IS_MUL), W_UX * 64, W_A_ABS * 64, 64);
    acc.push_s2_gate_eq(md_col(W_CTRL, M_BIT_IS_DIV), W_UX * 64, W_QU * 64, 64);

    // s2 6. Division verification
    acc.push_s2_packed_eq(&[md_col(W_CTRL, M_BIT_DIV_NZ)], W_PHI * 64, 64, None, &[]);
    {
        r_buf.clear();
        push_packed_mul(&mut r_buf, W_PLO, 0, 64, 0);
        push_packed_mul(&mut r_buf, W_RU, 0, 64, 0);
        push_packed_mul(&mut r_buf, W_A_ABS, 0, 64, 0);
        push_packed_mul(&mut r_buf, W_CAR_DIVSUM, 0, 64, 1);
        acc.push_s2_gate_u(md_col(W_CTRL, M_BIT_DIV_NZ), &r_buf);
    }
    acc.push_s2_bits(&[md_col(W_CTRL, M_BIT_DIV_NZ)], &[md_col(W_CAR_DIVLT, 63)], &[]);

    // s2 7. rd output selection
    acc.push_s2_gate_eq(md_col(W_CTRL, M_BIT_OH), W_RD * 64, W_SLO * 64, 64);
    acc.push_s2_packed_eq(
        &[
            md_col(W_CTRL, M_BIT_OH + 1),
            md_col(W_CTRL, M_BIT_OH + 2),
            md_col(W_CTRL, M_BIT_OH + 3),
        ],
        W_RD * 64,
        64,
        Some((W_SHI * 64, 64)),
        &[],
    );
    let sign_hi_32 = GuestGf128::from_u128(0xffff_ffff_0000_0000);
    let sign_extra = [(md_col(W_CTRL, M_BIT_RD_S31), sign_hi_32)];
    acc.push_s2_packed_eq(
        &[md_col(W_CTRL, M_BIT_OH + 4)],
        W_RD * 64,
        64,
        Some((W_PLO * 64, 32)),
        &sign_extra,
    );
    acc.push_s2_bits(
        &[md_col(W_CTRL, M_BIT_IS_WORD)],
        &[md_col(W_CTRL, M_BIT_RD_S31), md_col(W_RD, 31)],
        &[],
    );
    acc.push_s2_packed_eq(
        &[md_col(W_DECODE_TMP, DT_Q_Z)],
        W_RD * 64,
        64,
        None,
        &[(c1, GuestGf128::from_u128(u64::MAX as u128))],
    );
    const RD_DIV_SPECS: [(usize, usize, bool); 6] = [
        (DT_Q64_NZ, W_QS, false),
        (DT_QW_NZ, W_QS, true),
        (DT_R64_Z, W_EFF_A, false),
        (DT_RW_Z, W_EFF_A, true),
        (DT_R64_NZ, W_RS, false),
        (DT_RW_NZ, W_RS, true),
    ];
    for &(dt, src_w, is_w32) in &RD_DIV_SPECS {
        let (bits, extra): (usize, &[(u16, GuestGf128)]) =
            if is_w32 { (32, &sign_extra) } else { (64, &[]) };
        acc.push_s2_packed_eq(
            &[md_col(W_DECODE_TMP, dt)],
            W_RD * 64,
            64,
            Some((src_w * 64, bits)),
            extra,
        );
    }

    acc.finish_comb()
}

pub fn eval_muldiv_matrices(
    r_row_1: &[GuestGf128],
    r_row_2: &[GuestGf128],
    alpha: &[GuestGf128; 5],
    gamma: GuestGf128,
) -> (Vec<GuestGf128>, GuestGf128) {
    eval_muldiv_matrices_comb(r_row_1, r_row_2, alpha, gamma).into_dense()
}

pub fn build_muldiv_bus_col_weights(
    r_bus_bit: &[GuestGf128],
    beta_bus: &[GuestGf128; 5],
) -> Vec<GuestGf128> {
    let eq_b6 = eq_table(r_bus_bit);
    let mut w = vec![GuestGf128::ZERO; 256];
    for b in 0..4 {
        w[b] = beta_bus[1] * GuestGf128::from_u128(1u128 << b);
    }
    for i in 0..64 {
        w[64 + i] = beta_bus[2] * eq_b6[i];
        w[128 + i] = beta_bus[3] * eq_b6[i];
        w[192 + i] = beta_bus[4] * eq_b6[i];
    }
    w
}

// ============================================================================
// 4. Coprocessor Metadata & Streaming R1CS Evaluators (SHA256 / Keccak / GF128 / GF128Dot)
// ============================================================================

pub const W_COPROC_CTRL: usize = 0;
pub const W_COPROC_CID: usize = 1;
pub const BIT_COPROC_EN: usize = 0;

pub const SHA256_ROW_LOG_BITS: usize = 15;
pub const KECCAK_ROW_LOG_BITS: usize = 16;
pub const GF128_ROW_LOG_BITS: usize = 9;
pub const GF128_DOT_ROW_LOG_BITS: usize = 13;
pub const GF128_MUL16_ROW_LOG_BITS: usize = 13;
pub const MUL32_8_ROW_LOG_BITS: usize = 15;
pub const NTT_BFLY8_ROW_LOG_BITS: usize = 15;
pub const BLAKE3_ROW_LOG_BITS: usize = 15;
pub const UINT256_ROW_LOG_BITS: usize = 17;
pub const M31_MUL8_ROW_LOG_BITS: usize = 15;
pub const GFB254_MUL_ROW_LOG_BITS: usize = 11;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestCoprocKind {
    Sha256,
    Keccak,
    Gf128,
    Gf128Dot,
    Gf128Mul16,
    Mul32x8,
    NttBfly8,
    Blake3,
    Uint256,
    M31Mul8,
    Gfb254Mul,
}

pub enum CoprocMatrixEval {
    Sha256 { c_const: GuestGf128 },
    #[cfg(not(feature = "verifier_core_only"))]
    Keccak { c_const: GuestGf128 },
    #[cfg(not(feature = "verifier_core_only"))]
    Blake3 { c_const: GuestGf128 },
    #[cfg(not(feature = "verifier_core_only"))]
    Uint256 { c_const: GuestGf128, gamma: GuestGf128 },
    Comb(R1csCombResult),
}

impl GuestCoprocKind {
    pub const fn tag(self) -> u64 {
        match self {
            Self::Sha256 => TAG_SHA256,
            Self::Keccak => TAG_KECCAK,
            Self::Gf128 => TAG_GF128,
            Self::Gf128Dot => TAG_GF128_DOT,
            Self::Gf128Mul16 => TAG_GF128_MUL16,
            Self::Mul32x8 => TAG_MUL32_8,
            Self::NttBfly8 => TAG_NTT_BFLY8,
            Self::Blake3 => TAG_BLAKE3,
            Self::Uint256 => TAG_UINT256,
            Self::M31Mul8 => TAG_M31_MUL8,
            Self::Gfb254Mul => TAG_GFB254_MUL,
        }
    }

    pub const fn row_log_bits(self) -> usize {
        match self {
            Self::Sha256 => SHA256_ROW_LOG_BITS,
            Self::Keccak => KECCAK_ROW_LOG_BITS,
            Self::Gf128 => GF128_ROW_LOG_BITS,
            Self::Gf128Dot => GF128_DOT_ROW_LOG_BITS,
            Self::Gf128Mul16 => GF128_MUL16_ROW_LOG_BITS,
            Self::Mul32x8 => MUL32_8_ROW_LOG_BITS,
            Self::NttBfly8 => NTT_BFLY8_ROW_LOG_BITS,
            Self::Blake3 => BLAKE3_ROW_LOG_BITS,
            Self::Uint256 => UINT256_ROW_LOG_BITS,
            Self::M31Mul8 => M31_MUL8_ROW_LOG_BITS,
            Self::Gfb254Mul => GFB254_MUL_ROW_LOG_BITS,
        }
    }

    pub const fn bus_col_log_bits(self) -> usize {
        match self {
            Self::Sha256 | Self::Blake3 | Self::Uint256 => 11,
            Self::Keccak => 12,
            Self::Gf128 => GF128_ROW_LOG_BITS,
            Self::Gf128Dot => GF128_DOT_ROW_LOG_BITS,
            Self::Gf128Mul16 => GF128_MUL16_ROW_LOG_BITS,
            Self::Mul32x8 => MUL32_8_ROW_LOG_BITS,
            Self::NttBfly8 => NTT_BFLY8_ROW_LOG_BITS,
            Self::M31Mul8 => M31_MUL8_ROW_LOG_BITS,
            Self::Gfb254Mul => GFB254_MUL_ROW_LOG_BITS,
        }
    }

    pub const fn s1_log_rows(self) -> usize {
        match self {
            Self::Sha256 | Self::Mul32x8 => 15,
            Self::Keccak | Self::Uint256 => 16,
            Self::NttBfly8 | Self::Blake3 | Self::M31Mul8 => 14,
            Self::Gf128 | Self::Gf128Dot | Self::Gf128Mul16 | Self::Gfb254Mul => 0,
        }
    }

    pub const fn s2_log_rows(self) -> usize {
        match self {
            Self::Sha256 | Self::Mul32x8 | Self::M31Mul8 => 8,
            Self::Keccak => 0,
            Self::Gf128 => 2,
            Self::Gf128Dot => 5,
            Self::Gf128Mul16 | Self::Gfb254Mul => 4,
            Self::NttBfly8 => 9,
            Self::Blake3 => 7,
            Self::Uint256 => 10,
        }
    }

    pub const fn has_s1(self) -> bool {
        matches!(
            self,
            Self::Sha256
                | Self::Keccak
                | Self::Mul32x8
                | Self::NttBfly8
                | Self::Blake3
                | Self::Uint256
                | Self::M31Mul8
        )
    }

    pub const fn has_s2(self) -> bool {
        matches!(
            self,
            Self::Sha256
                | Self::Gf128
                | Self::Gf128Dot
                | Self::Gf128Mul16
                | Self::Mul32x8
                | Self::NttBfly8
                | Self::Blake3
                | Self::Uint256
                | Self::M31Mul8
                | Self::Gfb254Mul
        )
    }

    pub const fn in_log_beats(self) -> usize {
        match self {
            Self::Sha256 | Self::NttBfly8 | Self::Blake3 | Self::Uint256 => 4,
            Self::Keccak => 5,
            Self::Gf128 => 2,
            Self::Gf128Dot => 7,
            Self::Gf128Mul16 => 6,
            Self::Mul32x8 | Self::M31Mul8 | Self::Gfb254Mul => 3,
        }
    }

    pub const fn out_log_beats(self) -> usize {
        match self {
            Self::Sha256 | Self::Uint256 | Self::M31Mul8 | Self::Gfb254Mul => 2,
            Self::Keccak | Self::Gf128Mul16 => 5,
            Self::Gf128 | Self::Gf128Dot => 1,
            Self::Mul32x8 | Self::NttBfly8 | Self::Blake3 => 3,
        }
    }

    #[inline]
    pub const fn beat_word_col(self, is_out: bool, beat: usize) -> Option<usize> {
        match (self, is_out) {
            (Self::Sha256, false) => {
                if beat < 12 {
                    Some(2 + beat)
                } else {
                    None
                }
            }
            (Self::Sha256, true) => {
                if beat < 4 {
                    Some(14 + beat)
                } else {
                    None
                }
            }
            (Self::Keccak, false) => {
                if beat < 25 {
                    Some(2 + beat)
                } else {
                    None
                }
            }
            (Self::Keccak, true) => {
                if beat < 25 {
                    Some(27 + beat)
                } else {
                    None
                }
            }
            (Self::Gf128, false) => {
                if beat < 4 {
                    Some(2 + beat)
                } else {
                    None
                }
            }
            (Self::Gf128, true) => {
                if beat < 2 {
                    Some(6 + beat)
                } else {
                    None
                }
            }
            (Self::Gf128Dot, false) => {
                if beat < 66 {
                    Some(2 + beat)
                } else {
                    None
                }
            }
            (Self::Gf128Dot, true) => {
                if beat < 2 {
                    Some(100 + beat)
                } else {
                    None
                }
            }
            (Self::Gf128Mul16, false) => {
                if beat < 64 {
                    Some(2 + beat)
                } else {
                    None
                }
            }
            (Self::Gf128Mul16, true) => {
                if beat < 32 {
                    Some(66 + beat)
                } else {
                    None
                }
            }
            (Self::Mul32x8, false) => {
                if beat < 8 {
                    Some(2 + beat)
                } else {
                    None
                }
            }
            (Self::Mul32x8, true) => {
                if beat < 8 {
                    Some(10 + beat)
                } else {
                    None
                }
            }
            (Self::NttBfly8, false) => {
                if beat < 13 {
                    Some(2 + beat)
                } else {
                    None
                }
            }
            (Self::NttBfly8, true) => {
                if beat < 8 {
                    Some(15 + beat)
                } else {
                    None
                }
            }
            (Self::Blake3, false) => {
                if beat < 16 {
                    Some(2 + beat)
                } else {
                    None
                }
            }
            (Self::Blake3, true) => {
                if beat < 8 {
                    Some(18 + beat)
                } else {
                    None
                }
            }
            (Self::Uint256, false) => {
                if beat < 12 {
                    Some(2 + beat)
                } else {
                    None
                }
            }
            (Self::Uint256, true) => {
                if beat < 4 {
                    Some(14 + beat)
                } else {
                    None
                }
            }
            (Self::M31Mul8, false) | (Self::Gfb254Mul, false) => {
                if beat < 8 {
                    Some(2 + beat)
                } else {
                    None
                }
            }
            (Self::M31Mul8, true) | (Self::Gfb254Mul, true) => {
                if beat < 4 {
                    Some(10 + beat)
                } else {
                    None
                }
            }
        }
    }

    #[inline(never)]
    pub fn eval_combined_matrices_comb(
        self,
        r_row_1: &[GuestGf128],
        r_row_2: &[GuestGf128],
        alpha: &[GuestGf128; 5],
        gamma: GuestGf128,
    ) -> CoprocMatrixEval {
        match self {
            Self::Sha256 => CoprocMatrixEval::Sha256 {
                c_const: sha256_c_const(r_row_2, alpha),
            },
            #[cfg(not(feature = "verifier_core_only"))]
            Self::Keccak => CoprocMatrixEval::Keccak {
                c_const: keccak_c_const(r_row_1, alpha),
            },
            Self::Gf128 => CoprocMatrixEval::Comb(R1csCombResult::from_dense(
                eval_gf128_matrices(r_row_1, r_row_2, alpha, gamma),
                *alpha,
            )),
            Self::Gf128Dot => CoprocMatrixEval::Comb(R1csCombResult::from_dense(
                eval_gf128_dot_matrices(r_row_1, r_row_2, alpha, gamma),
                *alpha,
            )),
            Self::Gf128Mul16 => CoprocMatrixEval::Comb(R1csCombResult::from_dense(
                eval_gf128_mul16_matrices(r_row_1, r_row_2, alpha, gamma),
                *alpha,
            )),
            #[cfg(not(feature = "verifier_core_only"))]
            Self::Mul32x8 => CoprocMatrixEval::Comb(eval_mul32_8_matrices_comb(
                r_row_1, r_row_2, alpha, gamma,
            )),
            #[cfg(not(feature = "verifier_core_only"))]
            Self::NttBfly8 => CoprocMatrixEval::Comb(eval_ntt_bfly8_matrices_comb(
                r_row_1, r_row_2, alpha, gamma,
            )),
            #[cfg(not(feature = "verifier_core_only"))]
            Self::Blake3 => CoprocMatrixEval::Blake3 {
                c_const: blake3_c_const(r_row_2, alpha),
            },
            #[cfg(not(feature = "verifier_core_only"))]
            Self::Uint256 => CoprocMatrixEval::Uint256 {
                c_const: uint256_c_const(r_row_2, alpha),
                gamma,
            },
            #[cfg(not(feature = "verifier_core_only"))]
            Self::M31Mul8 => CoprocMatrixEval::Comb(eval_m31_mul8_matrices_comb(
                r_row_1, r_row_2, alpha, gamma,
            )),
            #[cfg(not(feature = "verifier_core_only"))]
            Self::Gfb254Mul => CoprocMatrixEval::Comb(R1csCombResult::from_dense(
                eval_gfb254_mul_matrices(r_row_1, r_row_2, alpha, gamma),
                *alpha,
            )),
            #[cfg(feature = "verifier_core_only")]
            Self::Keccak
            | Self::Mul32x8
            | Self::NttBfly8
            | Self::Blake3
            | Self::Uint256
            | Self::M31Mul8
            | Self::Gfb254Mul => {
                unreachable!()
            }
        }
    }
}

// --- SHA-256 ---

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[derive(Clone, Copy)]
struct KTerms {
    len: u8,
    cols: [u16; 16],
}

impl KTerms {
    const EMPTY: Self = Self {
        len: 0,
        cols: [0; 16],
    };

    #[inline(always)]
    fn as_slice(&self) -> &[u16] {
        &self.cols[..self.len as usize]
    }
}

#[inline(never)]
fn xor_kterms(a: &[u16], b: &[u16]) -> KTerms {
    let mut out = KTerms::EMPTY;
    let mut n = 0usize;
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let va = a[i];
        let vb = b[j];
        if va < vb {
            out.cols[n] = va;
            n += 1;
            i += 1;
        } else if vb < va {
            out.cols[n] = vb;
            n += 1;
            j += 1;
        } else {
            i += 1;
            j += 1;
        }
    }
    while i < a.len() {
        out.cols[n] = a[i];
        n += 1;
        i += 1;
    }
    while j < b.len() {
        out.cols[n] = b[j];
        n += 1;
        j += 1;
    }
    out.len = n as u8;
    out
}

type Word32Val = [GuestGf128; 32];

#[inline(never)]
fn sigma_val(w: &Word32Val, r1: usize, r2: usize, r3: usize, is_shr3: bool, out: &mut Word32Val) {
    for b in 0..32 {
        let e3 = if is_shr3 && b + r3 >= 32 {
            GuestGf128::ZERO
        } else {
            w[(b + r3) & 31]
        };
        out[b] = w[(b + r1) & 31] + w[(b + r2) & 31] + e3;
    }
}

#[inline(never)]
fn const_w32_val(k: u32, en_val: GuestGf128, out: &mut Word32Val) {
    for i in 0..32 {
        out[i] = if ((k >> i) & 1) != 0 {
            en_val
        } else {
            GuestGf128::ZERO
        };
    }
}

struct ShaEvalStream {
    next_bit: usize,
    eq_col: Vec<GuestGf128>,
    eq_r1_lo: [GuestGf128; 16],
    eq_r1_hi: Vec<GuestGf128>,
    eq_r2: Vec<GuestGf128>,
    pow2_32: [GuestGf128; 32],
    s1_idx: usize,
    s2_idx: usize,
    buf_a: [GuestGf128; 16],
    buf_b: [GuestGf128; 16],
    buf_c: [GuestGf128; 16],
    acc_a1: GuestGf128,
    acc_b1: GuestGf128,
    acc_c1: GuestGf128,
    acc_s2_b: GuestGf128,
}

impl ShaEvalStream {
    fn alloc_bits(&mut self, n: usize) -> usize {
        let off = self.next_bit;
        self.next_bit += n;
        off
    }

    #[inline(never)]
    fn alloc_word32_into(&mut self, out: &mut Word32Val) {
        let off = self.alloc_bits(32);
        out.copy_from_slice(&self.eq_col[off..off + 32]);
    }

    #[inline(always)]
    fn push_s1(&mut self, va: GuestGf128, vb: GuestGf128, vc: GuestGf128) {
        let slot = self.s1_idx & 15;
        unsafe {
            *self.buf_a.get_unchecked_mut(slot) = va;
            *self.buf_b.get_unchecked_mut(slot) = vb;
            *self.buf_c.get_unchecked_mut(slot) = vc;
        }
        self.s1_idx += 1;
        if slot == 15 {
            self.flush_n(16);
        }
    }

    #[inline(never)]
    fn flush_n(&mut self, n: usize) {
        let hi = self.eq_r1_hi[(self.s1_idx - n) >> 4];
        let eq_lo = &self.eq_r1_lo[..n];
        for (buf, acc) in [
            (&self.buf_a, &mut self.acc_a1),
            (&self.buf_b, &mut self.acc_b1),
            (&self.buf_c, &mut self.acc_c1),
        ] {
            let mut p = crate::field::dot(&buf[..n], eq_lo);
            crate::sys_gf128_mul(&mut p.0, &hi.0);
            *acc += p;
        }
    }

    fn flush_s1(&mut self) {
        let rem = self.s1_idx & 15;
        if rem > 0 {
            self.flush_n(rem);
        }
    }

    #[inline(never)]
    fn emit_csa(
        &mut self,
        x: &Word32Val,
        y: &Word32Val,
        z: &Word32Val,
        u: &mut Word32Val,
        v_shifted: &mut Word32Val,
    ) {
        for i in 0..32 {
            u[i] = x[i] + y[i] + z[i];
        }
        let v_off = self.alloc_bits(31);
        assert!(v_off + 31 <= self.eq_col.len());
        for i in 0..31 {
            let xi = x[i];
            let vi = unsafe { *self.eq_col.get_unchecked(v_off + i) };
            self.push_s1(xi + y[i], z[i] + xi, xi + vi);
        }
        v_shifted[0] = GuestGf128::ZERO;
        v_shifted[1..32].copy_from_slice(&self.eq_col[v_off..v_off + 31]);
    }

    #[inline(never)]
    fn emit_ripple_add_into(&mut self, x: &Word32Val, y: &Word32Val, out: &Word32Val) {
        let car_off = self.alloc_bits(31);
        assert!(car_off + 31 <= self.eq_col.len());
        let mut diff = [GuestGf128::ZERO; 32];
        let mut cin = GuestGf128::ZERO;
        for i in 0..31 {
            let co = unsafe { *self.eq_col.get_unchecked(car_off + i) };
            self.push_s1(x[i] + cin, y[i] + cin, co + cin);
            diff[i] = out[i] + x[i] + y[i] + cin;
            cin = co;
        }
        diff[31] = out[31] + x[31] + y[31] + cin;
        let row_b = crate::field::dot(&diff, &self.pow2_32);
        let mut term = self.eq_r2[self.s2_idx];
        crate::sys_gf128_mul(&mut term.0, &row_b.0);
        self.acc_s2_b += term;
        self.s2_idx += 1;
    }

    #[inline(never)]
    fn emit_ripple_add_buf(&mut self, x: &Word32Val, y: &Word32Val, out: &mut Word32Val) {
        self.alloc_word32_into(out);
        self.emit_ripple_add_into(x, y, out);
    }

    #[inline(never)]
    fn emit_ch(&mut self, e: &Word32Val, f: &Word32Val, g: &Word32Val, out: &mut Word32Val) {
        self.alloc_word32_into(out);
        for i in 0..32 {
            self.push_s1(e[i], f[i] + g[i], out[i] + g[i]);
        }
    }

    #[inline(never)]
    fn emit_maj(&mut self, a: &Word32Val, b: &Word32Val, c: &Word32Val, out: &mut Word32Val) {
        self.alloc_word32_into(out);
        for i in 0..32 {
            self.push_s1(a[i] + b[i], c[i] + a[i], out[i] + a[i]);
        }
    }
}

#[inline(never)]
pub fn sha256_c_const(r_row_2: &[GuestGf128], alpha: &[GuestGf128; 5]) -> GuestGf128 {
    let eq_r2 = eq_table(r_row_2);
    let mut sum = GuestGf128::ZERO;
    for &e in &eq_r2[..248] {
        sum += e;
    }
    alpha[2] * sum
}

#[inline(never)]
pub fn eval_sha256_at(
    r_row_1: &[GuestGf128],
    r_row_2: &[GuestGf128],
    r_col: &[GuestGf128],
    alpha: &[GuestGf128; 5],
) -> GuestGf128 {
    let col_en = W_COPROC_CTRL * 64 + BIT_COPROC_EN;
    let eq_col = eq_table(r_col);
    let mut eq_r1_lo = [GuestGf128::ZERO; 16];
    crate::field::eq_table_into(&r_row_1[..4], &mut eq_r1_lo);
    let eq_r1_hi = eq_table(&r_row_1[4..]);
    let eq_r2 = eq_table(r_row_2);
    let mut pow2_32 = [GuestGf128::ONE; 32];
    for i in 1..32 {
        pow2_32[i] = GuestGf128::from_u128(1u128 << i);
    }
    let en_val = eq_col[col_en];

    let mut s = ShaEvalStream {
        next_bit: 18 * 64,
        eq_col,
        eq_r1_lo,
        eq_r1_hi,
        eq_r2,
        pow2_32,
        s1_idx: 0,
        s2_idx: 0,
        buf_a: [GuestGf128::ZERO; 16],
        buf_b: [GuestGf128::ZERO; 16],
        buf_c: [GuestGf128::ZERO; 16],
        acc_a1: GuestGf128::ZERO,
        acc_b1: GuestGf128::ZERO,
        acc_c1: GuestGf128::ZERO,
        acc_s2_b: GuestGf128::ZERO,
    };

    // Single heap buffer: 0..64 = w_sched, 64..72 = state_in, 72..80 = reg, 80..93 = scratch.
    let mut buf: Vec<Word32Val> = vec![[GuestGf128::ZERO; 32]; 93];
    for i in 0..8 {
        let w_idx = 2 + (i / 2);
        let bit_off = (i & 1) * 32;
        for b in 0..32 {
            let v = s.eq_col[w_idx * 64 + bit_off + b];
            buf[64 + i][b] = v;
            buf[72 + i][b] = v;
        }
    }
    for t in 0..16 {
        let w_idx = 6 + (t / 2);
        let u32_off = (t & 1) * 32;
        for bit in 0..32 {
            let be_byte = bit >> 3;
            let le_byte = 3 - be_byte;
            let col = w_idx * 64 + u32_off + le_byte * 8 + (bit & 7);
            buf[t][bit] = s.eq_col[col];
        }
    }

    let (w_sched, rest) = buf.split_at_mut(64);
    let (state_in, rest) = rest.split_at_mut(8);
    let (reg, scr) = rest.split_at_mut(8);
    let [s0, s1, u1, v1, u2, v2, u3, v3, kt, ch, maj, t1, tmp_out] = scr else {
        unreachable!()
    };

    for t in 16..64 {
        sigma_val(&w_sched[t - 15], 7, 18, 3, true, s0);
        sigma_val(&w_sched[t - 2], 17, 19, 10, true, s1);
        s.emit_csa(s1, &w_sched[t - 7], s0, u1, v1);
        s.emit_csa(u1, v1, &w_sched[t - 16], u2, v2);
        s.emit_ripple_add_buf(u2, v2, &mut w_sched[t]);
    }

    let mut off = 0usize;
    for t in 0..64 {
        let ia = off;
        let ib = (off + 1) & 7;
        let ic = (off + 2) & 7;
        let id = (off + 3) & 7;
        let ie = (off + 4) & 7;
        let if_ = (off + 5) & 7;
        let ig = (off + 6) & 7;
        let ih = (off + 7) & 7;

        sigma_val(&reg[ie], 6, 11, 25, false, s1);
        s.emit_ch(&reg[ie], &reg[if_], &reg[ig], ch);
        sigma_val(&reg[ia], 2, 13, 22, false, s0);
        s.emit_maj(&reg[ia], &reg[ib], &reg[ic], maj);

        s.emit_csa(&reg[ih], s1, ch, u1, v1);
        s.emit_csa(u1, v1, &w_sched[t], u2, v2);
        const_w32_val(K256[t], en_val, kt);
        s.emit_csa(u2, v2, kt, u3, v3);
        s.emit_ripple_add_buf(u3, v3, t1);
        s.emit_ripple_add_buf(&reg[id], t1, tmp_out);
        reg[id] = *tmp_out;
        s.emit_csa(t1, s0, maj, u1, v1);
        s.emit_ripple_add_buf(u1, v1, tmp_out);
        reg[ih] = *tmp_out;
        off = ih;
    }

    for i in 0..8 {
        let w_idx = 14 + (i / 2);
        let bit_off = (i & 1) * 32;
        for b in 0..32 {
            tmp_out[b] = s.eq_col[w_idx * 64 + bit_off + b];
        }
        s.emit_ripple_add_into(&state_in[i], &reg[(off + i) & 7], tmp_out);
    }

    s.flush_s1();
    alpha[0] * s.acc_a1 + alpha[1] * s.acc_b1 + alpha[4] * s.acc_c1 + alpha[3] * s.acc_s2_b
}

// --- Keccak-f[1600] ---

const KECCAK_RC: [u64; 24] = [
    0x0000_0000_0000_0001, 0x0000_0000_0000_8082, 0x8000_0000_0000_808a, 0x8000_0000_8000_8000,
    0x0000_0000_0000_808b, 0x0000_0000_8000_0001, 0x8000_0000_8000_8081, 0x8000_0000_0000_8009,
    0x0000_0000_0000_008a, 0x0000_0000_0000_0088, 0x0000_0000_8000_8009, 0x0000_0000_8000_000a,
    0x0000_0000_8000_808b, 0x8000_0000_0000_008b, 0x8000_0000_0000_8089, 0x8000_0000_0000_8003,
    0x8000_0000_0000_8002, 0x8000_0000_0000_0080, 0x0000_0000_0000_800a, 0x8000_0000_8000_000a,
    0x8000_0000_8000_8081, 0x8000_0000_0000_8080, 0x0000_0000_8000_0001, 0x8000_0000_8000_8008,
];

const RHO_OFFSETS: [u32; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

#[inline]
fn keccak_round_word_base(rnd: usize) -> usize {
    if rnd < 23 {
        52 + rnd * 25
    } else {
        27
    }
}

#[inline(always)]
fn keccak_bit(base_word: usize, lane: usize, z: usize) -> u16 {
    ((base_word + lane) * 64 + z) as u16
}

const KECCAK_PREV5: [usize; 5] = [4, 0, 1, 2, 3];
const KECCAK_NEXT5: [usize; 5] = [1, 2, 3, 4, 0];
const KECCAK_NEXT5_2: [usize; 5] = [2, 3, 4, 0, 1];
const KECCAK_PI_NIDX: [usize; 25] = [
    0, 10, 20, 5, 15,
    16, 1, 11, 21, 6,
    7, 17, 2, 12, 22,
    23, 8, 18, 3, 13,
    14, 24, 9, 19, 4,
];

/// Closed-form `c_const = alpha[0] * sum_{i=0}^{38_399} eq(r_row_1, i)`.
/// Since `38_400 = 75 * 512` (`75 << 9`) and `sum_{lo < 512} eq(r_row_1[..9], lo) == 1`,
/// this reduces to `75` additions over `eq_table(&r_row_1[9..])`!
#[inline(never)]
pub fn keccak_c_const(r_row_1: &[GuestGf128], alpha: &[GuestGf128; 5]) -> GuestGf128 {
    if r_row_1.len() >= 9 {
        let eq_hi = eq_table(&r_row_1[9..]);
        let mut sum = GuestGf128::ZERO;
        for &e in &eq_hi[..75] {
            sum += e;
        }
        alpha[0] * sum
    } else {
        let eq_r1 = eq_table(r_row_1);
        let mut sum = GuestGf128::ZERO;
        for &e in &eq_r1[..38_400.min(eq_r1.len())] {
            sum += e;
        }
        alpha[0] * sum
    }
}

/// Streaming `SYS_GF128_DOT16`-accelerated bilinear evaluator for `Keccak-f[1600]` R1CS (`~375x`
/// fewer cycles and `320x` less heap than materializing 65,536-column `eval_keccak_matrices`!).
#[inline(never)]
pub fn eval_keccak_at(
    r_row_1: &[GuestGf128],
    r_col: &[GuestGf128],
    alpha: &[GuestGf128; 5],
) -> GuestGf128 {
    let col_en = W_COPROC_CTRL * 64 + BIT_COPROC_EN;
    let eq_col = eq_table(r_col);
    let mut eq_r1_lo = [GuestGf128::ZERO; 16];
    crate::field::eq_table_into(&r_row_1[..4], &mut eq_r1_lo);
    let eq_r1_hi = eq_table(&r_row_1[4..]);
    let en_val = eq_col[col_en];

    // Single flat heap buffer for `cur` (25*64), `b` (25*64), `c` (5*64), `d` (5*64) = 3,840 Gf128s (60 KiB)!
    let mut lanes: Vec<[GuestGf128; 64]> = vec![[GuestGf128::ZERO; 64]; 60];
    let (cur, rest) = lanes.split_at_mut(25);
    let (b_state, rest) = rest.split_at_mut(25);
    let (c_par, d_par) = rest.split_at_mut(5);

    for idx in 0..25 {
        let base = (2 + idx) * 64;
        cur[idx].copy_from_slice(&eq_col[base..base + 64]);
    }

    let mut buf_a = [GuestGf128::ZERO; 16];
    let mut buf_b = [GuestGf128::ZERO; 16];
    let mut buf_c = [GuestGf128::ZERO; 16];
    let mut acc_a1 = GuestGf128::ZERO;
    let mut acc_b1 = GuestGf128::ZERO;
    let mut acc_c1 = GuestGf128::ZERO;
    let mut hi_idx = 0usize;

    for rnd in 0..24 {
        for x in 0..5 {
            for z in 0..64 {
                c_par[x][z] =
                    cur[x][z] + cur[x + 5][z] + cur[x + 10][z] + cur[x + 15][z] + cur[x + 20][z];
            }
        }
        for x in 0..5 {
            let p = KECCAK_PREV5[x];
            let n = KECCAK_NEXT5[x];
            for z in 0..64 {
                let rz = (z + 63) & 63;
                d_par[x][z] = c_par[p][z] + c_par[n][rz];
            }
        }
        for y in 0..5 {
            for x in 0..5 {
                let idx = x + 5 * y;
                let r = RHO_OFFSETS[idx] as usize;
                let nidx = KECCAK_PI_NIDX[idx];
                let dx = &d_par[x];
                let c_lane = &cur[idx];
                let b_dst = &mut b_state[nidx];
                for z in 0..64 {
                    b_dst[(z + r) & 63] = c_lane[z] + dx[z];
                }
            }
        }

        let out_base = keccak_round_word_base(rnd);
        let rc = KECCAK_RC[rnd];
        for y in 0..5 {
            let y5 = 5 * y;
            for x in 0..5 {
                let idx = x + y5;
                let idx1 = KECCAK_NEXT5[x] + y5;
                let idx2 = KECCAK_NEXT5_2[x] + y5;
                let out_off = (out_base + idx) * 64;
                let out_slice = &eq_col[out_off..out_off + 64];

                // Process 64 bits in 4 chunks of 16 bits (`SYS_GF128_DOT16`!)
                for chunk in 0..4 {
                    let z0 = chunk * 16;
                    for lane in 0..16 {
                        let z = z0 + lane;
                        let out_val = out_slice[z];
                        buf_a[lane] = b_state[idx1][z];
                        buf_b[lane] = b_state[idx2][z];
                        let mut vc = b_state[idx][z] + out_val;
                        if idx == 0 && ((rc >> z) & 1) != 0 {
                            vc += en_val;
                        }
                        buf_c[lane] = vc;
                    }
                    let hi = eq_r1_hi[hi_idx];
                    hi_idx += 1;

                    let mut pa = crate::field::dot(&buf_a, &eq_r1_lo);
                    crate::sys_gf128_mul(&mut pa.0, &hi.0);
                    acc_a1 += pa;

                    let mut pb = crate::field::dot(&buf_b, &eq_r1_lo);
                    crate::sys_gf128_mul(&mut pb.0, &hi.0);
                    acc_b1 += pb;

                    let mut pc = crate::field::dot(&buf_c, &eq_r1_lo);
                    crate::sys_gf128_mul(&mut pc.0, &hi.0);
                    acc_c1 += pc;
                }
                cur[idx].copy_from_slice(out_slice);
            }
        }
    }

    alpha[0] * acc_a1 + alpha[1] * acc_b1 + alpha[4] * acc_c1
}

#[inline(never)]
pub fn eval_keccak_matrices(
    r_row_1: &[GuestGf128],
    r_row_2: &[GuestGf128],
    alpha: &[GuestGf128; 5],
    gamma: GuestGf128,
) -> (Vec<GuestGf128>, GuestGf128) {
    let row_bits = 1usize << KECCAK_ROW_LOG_BITS;
    // Keccak witness bits only occupy 0..40,128 (< u16::MAX), so u16::MAX is a non-aliasing
    // constant-1 sentinel avoiding `65536 as u16 == 0 == col_en` wrap-around!
    let col_const_one: u16 = u16::MAX;
    let col_en = (W_COPROC_CTRL * 64 + BIT_COPROC_EN) as u16;
    let mut acc = R1csCombAccum::new(row_bits, col_const_one as usize, r_row_1, r_row_2, *alpha, gamma);

    let mut cur_in_base = 2usize;
    let mut c = vec![[0u16; 5]; 5 * 64];
    let mut d = vec![KTerms::EMPTY; 5 * 64];
    let mut b = vec![KTerms::EMPTY; 25 * 64];

    for rnd in 0..24 {
        for x in 0..5 {
            for z in 0..64 {
                c[x * 64 + z] = [
                    keccak_bit(cur_in_base, x, z),
                    keccak_bit(cur_in_base, x + 5, z),
                    keccak_bit(cur_in_base, x + 10, z),
                    keccak_bit(cur_in_base, x + 15, z),
                    keccak_bit(cur_in_base, x + 20, z),
                ];
            }
        }
        for x in 0..5 {
            let p = (x + 4) % 5;
            let n = (x + 1) % 5;
            for z in 0..64 {
                let rz = (z + 63) & 63;
                d[x * 64 + z] = xor_kterms(&c[p * 64 + z], &c[n * 64 + rz]);
            }
        }
        for y in 0..5 {
            for x in 0..5 {
                let idx = x + 5 * y;
                let r = RHO_OFFSETS[idx] as usize;
                let nidx = y + 5 * ((2 * x + 3 * y) % 5);
                for z in 0..64 {
                    let nz = (z + r) & 63;
                    b[nidx * 64 + nz] =
                        xor_kterms(&[keccak_bit(cur_in_base, idx, z)], d[x * 64 + z].as_slice());
                }
            }
        }
        let out_base = keccak_round_word_base(rnd);
        let rc = KECCAK_RC[rnd];
        for y in 0..5 {
            for x in 0..5 {
                let idx = x + 5 * y;
                let idx1 = ((x + 1) % 5) + 5 * y;
                let idx2 = ((x + 2) % 5) + 5 * y;
                for z in 0..64 {
                    let out_col = keccak_bit(out_base, idx, z);
                    let b0 = b[idx * 64 + z].as_slice();
                    let b1 = b[idx1 * 64 + z].as_slice();
                    let b2 = b[idx2 * 64 + z].as_slice();
                    let mut a_terms = [0u16; 17];
                    a_terms[0] = col_const_one;
                    a_terms[1..1 + b1.len()].copy_from_slice(b1);
                    let mut c_cols = xor_kterms(b0, &[out_col]);
                    if x == 0 && y == 0 && ((rc >> z) & 1) != 0 {
                        c_cols = xor_kterms(c_cols.as_slice(), &[col_en]);
                    }
                    acc.push_s1(&a_terms[..1 + b1.len()], b2, c_cols.as_slice());
                }
            }
        }
        cur_in_base = out_base;
    }

    acc.finish()
}

// --- GF(2^128) & GF(2^128) DOT16 ---

// trailing helper cleanup

#[inline(never)]
fn fill_128_terms(dst: &mut Vec<(u16, GuestGf128)>, start_word: usize) {
    dst.clear();
    let base = start_word * 64;
    for i in 0..128 {
        dst.push(((base + i) as u16, GuestGf128::from_u128(1u128 << i)));
    }
}

#[inline(never)]
pub fn eval_gf128_matrices(
    r_row_1: &[GuestGf128],
    r_row_2: &[GuestGf128],
    alpha: &[GuestGf128; 5],
    gamma: GuestGf128,
) -> (Vec<GuestGf128>, GuestGf128) {
    let row_bits = 1usize << GF128_ROW_LOG_BITS;
    let c1 = row_bits as u16;
    let col_en = (W_COPROC_CTRL * 64 + BIT_COPROC_EN) as u16;
    let one = GuestGf128::ONE;
    let mut acc = R1csCombAccum::new(row_bits, row_bits, r_row_1, r_row_2, *alpha, gamma);

    let mut a_t = Vec::with_capacity(128);
    let mut b_t = Vec::with_capacity(128);
    let mut c_t = Vec::with_capacity(128);
    fill_128_terms(&mut a_t, 2);
    fill_128_terms(&mut b_t, 4);
    fill_128_terms(&mut c_t, 6);
    let inactive = [(c1, one), (col_en, one)];
    acc.push_s2(&a_t, &b_t, &c_t);
    acc.push_s2(&inactive, &a_t, &[]);
    acc.push_s2(&inactive, &b_t, &[]);
    acc.push_s2(&inactive, &c_t, &[]);
    acc.finish()
}

#[inline(never)]
pub fn eval_gf128_dot_matrices(
    r_row_1: &[GuestGf128],
    r_row_2: &[GuestGf128],
    alpha: &[GuestGf128; 5],
    gamma: GuestGf128,
) -> (Vec<GuestGf128>, GuestGf128) {
    let row_bits = 1usize << GF128_DOT_ROW_LOG_BITS;
    let c1 = row_bits as u16;
    let col_en = (W_COPROC_CTRL * 64 + BIT_COPROC_EN) as u16;
    let one = GuestGf128::ONE;
    let mut acc = R1csCombAccum::new(row_bits, row_bits, r_row_1, r_row_2, *alpha, gamma);

    let mut acc_rhs = Vec::with_capacity(128 * 17);
    fill_128_terms(&mut acc_rhs, 2);
    let mut a_t = Vec::with_capacity(128);
    let mut b_t = Vec::with_capacity(128);
    let mut p_t = Vec::with_capacity(128);
    for i in 0..16 {
        fill_128_terms(&mut a_t, 4 + 2 * i);
        fill_128_terms(&mut b_t, 36 + 2 * i);
        fill_128_terms(&mut p_t, 68 + 2 * i);
        acc_rhs.extend_from_slice(&p_t);
        acc.push_s2(&a_t, &b_t, &p_t);
    }
    fill_128_terms(&mut a_t, 100);
    acc.push_s2(&[(col_en, one)], &acc_rhs, &a_t);
    let inactive = [(c1, one), (col_en, one)];
    fill_128_terms(&mut b_t, 2);
    acc.push_s2(&inactive, &b_t, &[]);
    acc.push_s2(&inactive, &a_t, &[]);
    acc.finish()
}

#[inline(never)]
pub fn eval_gf128_mul16_matrices(
    r_row_1: &[GuestGf128],
    r_row_2: &[GuestGf128],
    alpha: &[GuestGf128; 5],
    gamma: GuestGf128,
) -> (Vec<GuestGf128>, GuestGf128) {
    let row_bits = 1usize << GF128_MUL16_ROW_LOG_BITS;
    let mut acc = R1csCombAccum::new(row_bits, row_bits, r_row_1, r_row_2, *alpha, gamma);
    let mut a_t = Vec::with_capacity(128);
    let mut b_t = Vec::with_capacity(128);
    let mut c_t = Vec::with_capacity(128);
    for i in 0..16 {
        fill_128_terms(&mut a_t, 2 + 2 * i);
        fill_128_terms(&mut b_t, 34 + 2 * i);
        fill_128_terms(&mut c_t, 66 + 2 * i);
        acc.push_s2(&a_t, &b_t, &c_t);
    }
    acc.finish()
}

#[cfg(not(feature = "verifier_core_only"))]
#[inline]
const fn gfb127_reduce_karatsuba_guest(p_lo: u128, p_hi: u128, p_mid: u128) -> u128 {
    const MASK127: u128 = (1u128 << 127) - 1;
    let mid = p_mid ^ p_lo ^ p_hi;
    let w_lo = p_lo ^ (mid << 64);
    let w_hi = p_hi ^ (mid >> 64);
    let h = (w_hi << 1) | (w_lo >> 127);
    let t0 = (w_lo & MASK127) ^ h ^ ((h << 63) & MASK127);
    let h2 = h >> 64;
    (t0 ^ h2 ^ (h2 << 63)) & MASK127
}

#[cfg(not(feature = "verifier_core_only"))]
#[inline]
const fn gfb127_trinomial_bit_coeff_guest(which: usize, bit: usize) -> u128 {
    let b = 1u128 << bit;
    match which {
        0 => gfb127_reduce_karatsuba_guest(b, 0, 0),
        1 => gfb127_reduce_karatsuba_guest(0, b, 0),
        _ => gfb127_reduce_karatsuba_guest(0, 0, b),
    }
}

#[cfg(not(feature = "verifier_core_only"))]
#[inline(never)]
pub fn eval_gfb254_mul_matrices(
    r_row_1: &[GuestGf128],
    r_row_2: &[GuestGf128],
    alpha: &[GuestGf128; 5],
    gamma: GuestGf128,
) -> (Vec<GuestGf128>, GuestGf128) {
    let row_bits = 1usize << GFB254_MUL_ROW_LOG_BITS;
    let c1 = row_bits as u16;
    let col_en = (W_COPROC_CTRL * 64 + BIT_COPROC_EN) as u16;
    let one = GuestGf128::ONE;
    let mut acc = R1csCombAccum::new(row_bits, row_bits, r_row_1, r_row_2, *alpha, gamma);

    let pack_n = |start_word: usize, n_bits: usize| -> Vec<(u16, GuestGf128)> {
        let base = start_word * 64;
        (0..n_bits)
            .map(|i| ((base + i) as u16, GuestGf128::from_u128(1u128 << i)))
            .collect()
    };
    let concat2 = |x: &[(u16, GuestGf128)], y: &[(u16, GuestGf128)]| -> Vec<(u16, GuestGf128)> {
        let mut out = Vec::with_capacity(x.len() + y.len());
        out.extend_from_slice(x);
        out.extend_from_slice(y);
        out
    };
    let tri_terms = |p_start_word: usize| -> Vec<(u16, GuestGf128)> {
        let mut out = Vec::with_capacity(384);
        for which in 0..3 {
            let base = (p_start_word + 2 * which) * 64;
            for bit in 0..128 {
                let coeff = gfb127_trinomial_bit_coeff_guest(which, bit);
                if coeff != 0 {
                    out.push(((base + bit) as u16, GuestGf128::from_u128(coeff)));
                }
            }
        }
        out
    };

    let a0_lo = pack_n(2, 64);
    let a0_hi = pack_n(3, 63);
    let a1_lo = pack_n(4, 64);
    let a1_hi = pack_n(5, 63);

    let b0_lo = pack_n(6, 64);
    let b0_hi = pack_n(7, 63);
    let b1_lo = pack_n(8, 64);
    let b1_hi = pack_n(9, 63);

    let a01_lo = concat2(&a0_lo, &a1_lo);
    let a01_hi = concat2(&a0_hi, &a1_hi);
    let b01_lo = concat2(&b0_lo, &b1_lo);
    let b01_hi = concat2(&b0_hi, &b1_hi);

    // Rows 0..2: t0
    acc.push_s2(&a0_lo, &b0_lo, &pack_n(14, 128));
    acc.push_s2(&a0_hi, &b0_hi, &pack_n(16, 128));
    acc.push_s2(&concat2(&a0_lo, &a0_hi), &concat2(&b0_lo, &b0_hi), &pack_n(18, 128));
    // Rows 3..5: t1
    acc.push_s2(&a1_lo, &b1_lo, &pack_n(20, 128));
    acc.push_s2(&a1_hi, &b1_hi, &pack_n(22, 128));
    acc.push_s2(&concat2(&a1_lo, &a1_hi), &concat2(&b1_lo, &b1_hi), &pack_n(24, 128));
    // Rows 6..8: t2
    acc.push_s2(&a01_lo, &b01_lo, &pack_n(26, 128));
    acc.push_s2(&a01_hi, &b01_hi, &pack_n(28, 128));
    acc.push_s2(&concat2(&a01_lo, &a01_hi), &concat2(&b01_lo, &b01_hi), &pack_n(30, 128));

    // Rows 9..10: c0 = en * (t0 + t1), c1 = en * (t2 + t0)
    let t0_tri = tri_terms(14);
    let t1_tri = tri_terms(20);
    let t2_tri = tri_terms(26);
    let en_term = [(col_en, one)];
    acc.push_s2(&en_term, &concat2(&t0_tri, &t1_tri), &pack_n(10, 128));
    acc.push_s2(&en_term, &concat2(&t2_tri, &t0_tri), &pack_n(12, 128));

    // Rows 11..14: inactive input zeroing
    let inactive = [(c1, one), (col_en, one)];
    for w_pair in [2usize, 4, 6, 8] {
        acc.push_s2(&inactive, &pack_n(w_pair, 128), &[]);
    }

    acc.finish()
}

// --- Shared Binary Adder-Tree Streaming R1CS Builder for MUL32_8 & NTT_BFLY8 ---

#[derive(Clone, Copy)]
enum BitRef {
    Zero,
    Col(u16),
    Xor2(u16, u16),
}

#[inline(never)]
fn push_bitref(dst: &mut [u16; 3], len: &mut usize, r: BitRef) {
    match r {
        BitRef::Zero => {}
        BitRef::Col(c) => {
            dst[*len] = c;
            *len += 1;
        }
        BitRef::Xor2(a, b) => {
            dst[*len] = a;
            dst[*len + 1] = b;
            *len += 2;
        }
    }
}

#[inline(never)]
fn acc_bitref(acc: &mut R1csCombAccum, r: BitRef, scale: GuestGf128) {
    match r {
        BitRef::Zero => {}
        BitRef::Col(c) => acc.acc_col(c as usize, scale),
        BitRef::Xor2(a, b) => {
            acc.acc_col(a as usize, scale);
            acc.acc_col(b as usize, scale);
        }
    }
}

#[inline(never)]
fn fill_col_refs(dst: &mut [BitRef], base: usize) {
    for (i, slot) in dst.iter_mut().enumerate() {
        *slot = BitRef::Col((base + i) as u16);
    }
}

struct GuestBitAdder<'a> {
    next_bit: usize,
    acc: &'a mut R1csCombAccum,
    col_c1: u16,
}

impl<'a> GuestBitAdder<'a> {
    #[inline(never)]
    fn alloc(&mut self, n: usize) -> usize {
        let off = self.next_bit;
        self.next_bit += n;
        off
    }

    #[inline(never)]
    fn emit_and(&mut self, a: u16, b: u16) -> u16 {
        let out = self.alloc(1) as u16;
        self.acc.push_s1_1bit(a, b, out);
        out
    }

    #[inline(never)]
    fn emit_mul_tree(&mut self, a_base: usize, b_base: usize, bits: usize) -> (Vec<BitRef>, Vec<BitRef>) {
        let mut cur: Vec<Vec<BitRef>> = Vec::with_capacity(bits);
        for k in 0..bits {
            let bk = (b_base + k) as u16;
            let mut row_cols = Vec::with_capacity(bits);
            for j in 0..bits {
                row_cols.push(BitRef::Col(self.emit_and((a_base + j) as u16, bk)));
            }
            cur.push(row_cols);
        }
        let mut shift = 1usize;
        while cur.len() > 2 {
            let pairs = cur.len() / 2;
            let has_odd = (cur.len() & 1) != 0;
            let mut next = Vec::with_capacity(pairs + has_odd as usize);
            for t in 0..pairs {
                next.push(self.emit_add_shifted(&cur[2 * t], &cur[2 * t + 1], shift, None));
            }
            if has_odd {
                next.push(cur.pop().unwrap());
            }
            cur = next;
            shift <<= 1;
        }
        let r1 = cur.pop().unwrap();
        let r0 = cur.pop().unwrap();
        (r0, r1)
    }

    #[inline(never)]
    fn emit_bfly_mod(
        &mut self,
        lhs_a: &[BitRef; 28],
        lhs_b: &[BitRef; 28],
        rhs_lo: &[BitRef; 28],
        c_flag: u16,
        col_m: u16,
    ) {
        let cm = self.emit_and(c_flag, col_m);
        let dm = dm_gated_bits(c_flag, cm);
        let sum = self.emit_add_shifted(lhs_a, lhs_b, 0, None);
        let mut rhs = [BitRef::Zero; 29];
        rhs[..28].copy_from_slice(rhs_lo);
        rhs[28] = BitRef::Col(c_flag);
        self.emit_add_shifted(&sum, &dm, 0, Some((&rhs, true)));
    }

    #[inline(never)]
    fn emit_add_shifted(
        &mut self,
        x: &[BitRef],
        y: &[BitRef],
        shift: usize,
        out_fixed: Option<(&[BitRef], bool)>,
    ) -> Vec<BitRef> {
        let max_w = x.len().max(shift + y.len());
        let (active_hi, has_cout_msb, check_zero_cout) = match out_fixed {
            Some((target, zc)) => (target.len(), false, zc),
            None => (max_w, true, false),
        };
        let active_len = active_hi - shift;
        let num_carries = if has_cout_msb || check_zero_cout {
            active_len
        } else {
            active_len - 1
        };
        let car_off = self.alloc(num_carries);

        let mut alloc_cols: Vec<BitRef> = Vec::new();
        let out_slice: &[BitRef] = match out_fixed {
            Some((target, _)) => target,
            None => {
                let sum_off = self.alloc(active_len);
                alloc_cols.reserve(max_w + 1);
                alloc_cols.extend_from_slice(&x[..shift]);
                for k in 0..active_len {
                    alloc_cols.push(BitRef::Col((sum_off + k) as u16));
                }
                alloc_cols.push(BitRef::Col((car_off + num_carries - 1) as u16));
                &alloc_cols
            }
        };

        for k in 0..num_carries {
            let xb = x.get(shift + k).copied().unwrap_or(BitRef::Zero);
            let yb = y.get(k).copied().unwrap_or(BitRef::Zero);
            let cout = (car_off + k) as u16;
            let mut a_buf = [0u16; 3];
            let mut b_buf = [0u16; 3];
            let mut na = 0usize;
            let mut nb = 0usize;
            push_bitref(&mut a_buf, &mut na, xb);
            push_bitref(&mut b_buf, &mut nb, yb);
            if k == 0 {
                self.acc.push_s1(&a_buf[..na], &b_buf[..nb], &[cout]);
            } else {
                let cin = (car_off + k - 1) as u16;
                a_buf[na] = cin;
                na += 1;
                b_buf[nb] = cin;
                nb += 1;
                self.acc.push_s1(&a_buf[..na], &b_buf[..nb], &[cout, cin]);
            }
        }

        let er = self.acc.eq_r2[self.acc.s2_idx];
        self.acc.s2_idx += 1;
        if !er.is_zero() {
            self.acc
                .acc_col(self.col_c1 as usize, self.acc.alpha[2] * er);
            let mut scale = self.acc.alpha[3] * er;
            let start_check = if out_fixed.is_some() { 0 } else { shift };
            for bit in start_check..active_hi {
                acc_bitref(self.acc, out_slice[bit], scale);
                if let Some(&xb) = x.get(bit) {
                    acc_bitref(self.acc, xb, scale);
                }
                if bit >= shift {
                    let k = bit - shift;
                    if let Some(&yb) = y.get(k) {
                        acc_bitref(self.acc, yb, scale);
                    }
                    if k > 0 {
                        self.acc.acc_col(car_off + k - 1, scale);
                    }
                }
                scale = gf128_mul_x(scale);
            }
            if check_zero_cout {
                self.acc.acc_col(car_off + num_carries - 1, scale);
            }
        }
        alloc_cols
    }

    #[inline(never)]
    fn emit_lt_q(&mut self, val: &[BitRef; 28], dm: &[BitRef; 17]) -> u16 {
        let car_off = self.alloc(28);
        for k in 0..28 {
            let cout = (car_off + k) as u16;
            let mut a_buf = [0u16; 3];
            let mut b_buf = [0u16; 3];
            let mut na = 0usize;
            let mut nb = 0usize;
            push_bitref(&mut a_buf, &mut na, val[k]);
            if k == 0 {
                push_bitref(&mut b_buf, &mut nb, dm[0]);
                self.acc.push_s1(&a_buf[..na], &b_buf[..nb], &[cout]);
            } else if k < 17 {
                let cin = (car_off + k - 1) as u16;
                a_buf[na] = cin;
                na += 1;
                push_bitref(&mut b_buf, &mut nb, dm[k]);
                b_buf[nb] = cin;
                nb += 1;
                self.acc.push_s1(&a_buf[..na], &b_buf[..nb], &[cout, cin]);
            } else {
                let cin = (car_off + k - 1) as u16;
                self.acc.push_s1(&a_buf[..na], &[cin], &[cout]);
            }
        }
        (car_off + 27) as u16
    }
}

#[inline(never)]
fn dm_gated_bits(g: u16, gm: u16) -> [BitRef; 17] {
    let mut out = [BitRef::Col(g); 17];
    let mut bit = 13;
    while bit < 16 {
        out[bit] = BitRef::Xor2(g, gm);
        bit += 1;
    }
    out[16] = BitRef::Col(gm);
    out
}

#[inline(never)]
pub fn eval_mul32_8_matrices_comb(
    r_row_1: &[GuestGf128],
    r_row_2: &[GuestGf128],
    alpha: &[GuestGf128; 5],
    gamma: GuestGf128,
) -> R1csCombResult {
    let row_bits = 1usize << MUL32_8_ROW_LOG_BITS;
    let col_c1 = row_bits as u16;
    let col_en = (W_COPROC_CTRL * 64 + BIT_COPROC_EN) as u16;
    let mut acc = R1csCombAccum::new(row_bits, row_bits, r_row_1, r_row_2, *alpha, gamma);
    {
        let mut gb = GuestBitAdder {
            next_bit: 18 * 64,
            acc: &mut acc,
            col_c1,
        };
        let mut c_cols = [BitRef::Zero; 64];
        for lane in 0..8usize {
            let a_base = (2 + (lane >> 1)) * 64 + (lane & 1) * 32;
            let b_base = (6 + (lane >> 1)) * 64 + (lane & 1) * 32;
            let c_base = (10 + lane) * 64;
            let (r0, r1) = gb.emit_mul_tree(a_base, b_base, 32);
            fill_col_refs(&mut c_cols, c_base);
            gb.emit_add_shifted(&r0, &r1, 16, Some((&c_cols, false)));
        }
    }
    let inactive = [col_c1, col_en];
    for pair in 0..8usize {
        let start_w = 2 + 2 * pair;
        acc.push_s2_packed_eq(&inactive, start_w * 64, 128, None, &[]);
    }
    acc.finish_comb()
}

#[inline(never)]
pub fn eval_m31_mul8_matrices_comb(
    r_row_1: &[GuestGf128],
    r_row_2: &[GuestGf128],
    alpha: &[GuestGf128; 5],
    gamma: GuestGf128,
) -> R1csCombResult {
    let row_bits = 1usize << M31_MUL8_ROW_LOG_BITS;
    let col_c1 = row_bits as u16;
    let col_en = (W_COPROC_CTRL * 64 + BIT_COPROC_EN) as u16;
    let mut acc = R1csCombAccum::new(row_bits, row_bits, r_row_1, r_row_2, *alpha, gamma);
    {
        let mut gb = GuestBitAdder {
            next_bit: 14 * 64,
            acc: &mut acc,
            col_c1,
        };
        let mut target_62 = [BitRef::Zero; 62];
        for lane in 0..8usize {
            let a_base = (2 + (lane >> 1)) * 64 + (lane & 1) * 32;
            let b_base = (6 + (lane >> 1)) * 64 + (lane & 1) * 32;
            let c_base = (10 + (lane >> 1)) * 64 + (lane & 1) * 32;

            let q_off = gb.alloc(31);
            let mut q_refs = [BitRef::Zero; 31];
            fill_col_refs(&mut q_refs, q_off);

            let mut cur: Vec<Vec<BitRef>> = Vec::with_capacity(31);
            for k in 0..31 {
                let bk = (b_base + k) as u16;
                let mut row_cols = Vec::with_capacity(31);
                for j in 0..31 {
                    row_cols.push(BitRef::Col(gb.emit_and((a_base + j) as u16, bk)));
                }
                cur.push(row_cols);
            }
            cur[0] = gb.emit_add_shifted(&cur[0], &q_refs, 0, None);

            let mut shift = 1usize;
            while cur.len() > 2 {
                let pairs = cur.len() / 2;
                let has_odd = (cur.len() & 1) != 0;
                let mut next = Vec::with_capacity(pairs + has_odd as usize);
                for t in 0..pairs {
                    next.push(gb.emit_add_shifted(&cur[2 * t], &cur[2 * t + 1], shift, None));
                }
                if has_odd {
                    next.push(cur.pop().unwrap());
                }
                cur = next;
                shift <<= 1;
            }
            fill_col_refs(&mut target_62[..31], c_base);
            fill_col_refs(&mut target_62[31..62], q_off);
            gb.emit_add_shifted(&cur[0], &cur[1], 16, Some((&target_62, true)));

            let and_off = gb.alloc(29);
            gb.acc
                .push_s1_1bit(c_base as u16, (c_base + 1) as u16, and_off as u16);
            for k in 1..29 {
                gb.acc.push_s1_1bit(
                    (and_off + k - 1) as u16,
                    (c_base + k + 1) as u16,
                    (and_off + k) as u16,
                );
            }
            gb.acc
                .push_s1(&[(and_off + 28) as u16], &[(c_base + 30) as u16], &[]);
        }
    }
    // 1 s2 row enforcing bit 31 == 0 on all 8 a_i, 8 b_i, 8 c_i.
    {
        let er = acc.eq_r2[acc.s2_idx];
        acc.s2_idx += 1;
        if !er.is_zero() {
            acc.acc_col(col_c1 as usize, acc.alpha[2] * er);
            let mut scale = acc.alpha[3] * er;
            for base_w in [2usize, 6, 10] {
                for lane in 0..8usize {
                    let msb_col = (base_w + (lane >> 1)) * 64 + (lane & 1) * 32 + 31;
                    acc.acc_col(msb_col, scale);
                    scale = gf128_mul_x(scale);
                }
            }
        }
    }
    let inactive = [col_c1, col_en];
    for pair in 0..6usize {
        let start_w = 2 + 2 * pair;
        acc.push_s2_packed_eq(&inactive, start_w * 64, 128, None, &[]);
    }
    acc.finish_comb()
}

#[inline(never)]
pub fn eval_ntt_bfly8_matrices_comb(
    r_row_1: &[GuestGf128],
    r_row_2: &[GuestGf128],
    alpha: &[GuestGf128; 5],
    gamma: GuestGf128,
) -> R1csCombResult {
    let row_bits = 1usize << NTT_BFLY8_ROW_LOG_BITS;
    let col_c1 = row_bits as u16;
    let col_en = (W_COPROC_CTRL * 64 + BIT_COPROC_EN) as u16;
    let col_m = (14 * 64) as u16;
    let mut acc = R1csCombAccum::new(row_bits, row_bits, r_row_1, r_row_2, *alpha, gamma);
    let mut lt_cols = [0u16; 32];
    {
        let mut gb = GuestBitAdder {
            next_bit: 23 * 64,
            acc: &mut acc,
            col_c1,
        };
        let em = gb.emit_and(col_en, col_m);
        let dm_en = dm_gated_bits(col_en, em);
        let mut u_bits = [BitRef::Zero; 28];
        let mut uo_bits = [BitRef::Zero; 28];
        let mut vo_bits = [BitRef::Zero; 28];
        let mut prod_bits = [BitRef::Zero; 56];
        let mut quo_bits = [BitRef::Zero; 29];
        let mut v_bits = [BitRef::Zero; 28];
        let mut mq_bits = [BitRef::Zero; 29];
        for lane in 0..8usize {
            let off = (lane >> 1) * 64 + (lane & 1) * 32;
            fill_col_refs(&mut u_bits, 2 * 64 + off);
            fill_col_refs(&mut uo_bits, 15 * 64 + off);
            fill_col_refs(&mut vo_bits, 19 * 64 + off);

            let (l3_0, l3_1) = gb.emit_mul_tree(6 * 64 + off, 10 * 64 + off, 28);
            let prod_off = gb.alloc(56);
            fill_col_refs(&mut prod_bits, prod_off);
            gb.emit_add_shifted(&l3_0, &l3_1, 16, Some((&prod_bits, true)));

            let quo_off = gb.alloc(29);
            let v_off = gb.alloc(28);
            fill_col_refs(&mut quo_bits, quo_off);
            fill_col_refs(&mut v_bits, v_off);
            for i in 0..29 {
                mq_bits[i] = BitRef::Col(gb.emit_and(col_m, (quo_off + i) as u16));
            }
            let qv = gb.emit_add_shifted(&quo_bits, &v_bits, 0, None);
            let rhs = gb.emit_add_shifted(&qv, &quo_bits, 28, None);
            let lhs1 = gb.emit_add_shifted(&prod_bits, &quo_bits, 16, None);
            gb.emit_add_shifted(&lhs1, &mq_bits, 13, Some((&rhs, true)));

            lt_cols[lane * 4] = gb.emit_lt_q(&u_bits, &dm_en);
            lt_cols[lane * 4 + 1] = gb.emit_lt_q(&v_bits, &dm_en);
            lt_cols[lane * 4 + 2] = gb.emit_lt_q(&uo_bits, &dm_en);
            lt_cols[lane * 4 + 3] = gb.emit_lt_q(&vo_bits, &dm_en);

            let c_add = gb.alloc(1) as u16;
            let c_sub = gb.alloc(1) as u16;
            gb.emit_bfly_mod(&u_bits, &v_bits, &uo_bits, c_add, col_m);
            gb.emit_bfly_mod(&vo_bits, &v_bits, &u_bits, c_sub, col_m);
        }
    }

    // 1. Single s2 row enforcing all 32 range checks + 2 s2 rows for upper-4-bit & limb zero guards.
    let mut guards = [0u16; 223];
    let mut ng = 0usize;
    for w in 2..23usize {
        if w == 14 {
            continue;
        }
        for half in 0..2usize {
            for bit in 28..32usize {
                guards[ng] = (w * 64 + half * 32 + bit) as u16;
                ng += 1;
            }
        }
    }
    for bit in 1..64usize {
        guards[ng] = (14 * 64 + bit) as u16;
        ng += 1;
    }
    for cols in [&lt_cols[..], &guards[..128], &guards[128..ng]] {
        let er = acc.eq_r2[acc.s2_idx];
        acc.s2_idx += 1;
        if !er.is_zero() {
            acc.acc_col(col_c1 as usize, acc.alpha[2] * er);
            let mut scale = acc.alpha[3] * er;
            for &c in cols {
                acc.acc_col(c as usize, scale);
                scale = gf128_mul_x(scale);
            }
        }
    }
    // 3. 11 s2 rows enforcing inactive-row guards on all 21 I/O words (w[2..23]).
    let inactive = [col_c1, col_en];
    let mut w = 2usize;
    while w < 23 {
        let bits = if w + 1 < 23 { 128 } else { 64 };
        acc.push_s2_packed_eq(&inactive, w * 64, bits, None, &[]);
        w += 2;
    }
    acc.finish_comb()
}

// ============================================================================
// 5. Streaming BLAKE3 & UINT256_MODMUL Direct Evaluators (O(48 KiB) guest RAM!)
// ============================================================================

#[cfg(not(feature = "verifier_core_only"))]
const BLAKE3_MSG_PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

#[cfg(not(feature = "verifier_core_only"))]
#[inline(never)]
pub fn blake3_c_const(r_row_2: &[GuestGf128], alpha: &[GuestGf128; 5]) -> GuestGf128 {
    let eq_r2 = eq_table(r_row_2);
    let mut sum = GuestGf128::ZERO;
    for &e in &eq_r2[..100] {
        sum += e;
    }
    alpha[2] * sum
}

#[cfg(not(feature = "verifier_core_only"))]
struct Blake3EvalStream {
    next_bit: usize,
    eq_col: Vec<GuestGf128>,
    eq_r1_lo: [GuestGf128; 16],
    eq_r1_hi: Vec<GuestGf128>,
    eq_r2: Vec<GuestGf128>,
    pow2_32: [GuestGf128; 32],
    slot_scales: [GuestGf128; 4],
    s1_idx: usize,
    s2_idx: usize,
    s2_slot: usize,
    s2_row_b: GuestGf128,
    buf_a: [GuestGf128; 16],
    buf_b: [GuestGf128; 16],
    buf_c: [GuestGf128; 16],
    acc_a1: GuestGf128,
    acc_b1: GuestGf128,
    acc_c1: GuestGf128,
    acc_s2_b: GuestGf128,
}

#[cfg(not(feature = "verifier_core_only"))]
impl Blake3EvalStream {
    #[inline(always)]
    fn alloc_bits(&mut self, n: usize) -> usize {
        let off = self.next_bit;
        self.next_bit += n;
        off
    }

    #[inline(always)]
    fn push_s1(&mut self, va: GuestGf128, vb: GuestGf128, vc: GuestGf128) {
        let slot = self.s1_idx & 15;
        self.buf_a[slot] = va;
        self.buf_b[slot] = vb;
        self.buf_c[slot] = vc;
        self.s1_idx += 1;
        if slot == 15 {
            self.flush_n(16);
        }
    }

    #[inline(never)]
    fn flush_n(&mut self, n: usize) {
        let hi = self.eq_r1_hi[(self.s1_idx - n) >> 4];
        let eq_lo = &self.eq_r1_lo[..n];
        for (buf, acc) in [
            (&self.buf_a, &mut self.acc_a1),
            (&self.buf_b, &mut self.acc_b1),
            (&self.buf_c, &mut self.acc_c1),
        ] {
            let mut p = crate::field::dot(&buf[..n], eq_lo);
            crate::sys_gf128_mul(&mut p.0, &hi.0);
            *acc += p;
        }
    }

    fn flush_s1(&mut self) {
        let rem = self.s1_idx & 15;
        if rem > 0 {
            self.flush_n(rem);
        }
    }

    #[inline(never)]
    fn push_s2_zero_w32(&mut self, diff: &Word32Val) {
        let mut word_val = crate::field::dot(diff, &self.pow2_32);
        if self.s2_slot != 0 {
            let sc = self.slot_scales[self.s2_slot];
            crate::sys_gf128_mul(&mut word_val.0, &sc.0);
        }
        self.s2_row_b += word_val;
        self.s2_slot += 1;
        if self.s2_slot == 4 {
            self.flush_s2();
        }
    }

    fn flush_s2(&mut self) {
        if self.s2_slot == 0 {
            return;
        }
        let mut term = self.eq_r2[self.s2_idx];
        crate::sys_gf128_mul(&mut term.0, &self.s2_row_b.0);
        self.acc_s2_b += term;
        self.s2_idx += 1;
        self.s2_slot = 0;
        self.s2_row_b = GuestGf128::ZERO;
    }

    fn emit_csa(&mut self, x: &Word32Val, y: &Word32Val, z: &Word32Val) -> (Word32Val, Word32Val) {
        let mut u = [GuestGf128::ZERO; 32];
        for i in 0..32 {
            u[i] = x[i] + y[i] + z[i];
        }
        let v_off = self.alloc_bits(31);
        for i in 0..31 {
            let xi = x[i];
            let vi = self.eq_col[v_off + i];
            self.push_s1(xi + y[i], z[i] + xi, xi + vi);
        }
        let mut v_shifted = [GuestGf128::ZERO; 32];
        v_shifted[1..32].copy_from_slice(&self.eq_col[v_off..v_off + 31]);
        (u, v_shifted)
    }

    fn emit_ripple_add(&mut self, x: &Word32Val, y: &Word32Val) -> Word32Val {
        let car_off = self.alloc_bits(31);
        let out_off = self.alloc_bits(32);
        let mut out = [GuestGf128::ZERO; 32];
        out.copy_from_slice(&self.eq_col[out_off..out_off + 32]);
        let mut diff = [GuestGf128::ZERO; 32];
        let mut cin = GuestGf128::ZERO;
        for i in 0..31 {
            let co = self.eq_col[car_off + i];
            self.push_s1(x[i] + cin, y[i] + cin, co + cin);
            diff[i] = out[i] + x[i] + y[i] + cin;
            cin = co;
        }
        diff[31] = out[31] + x[31] + y[31] + cin;
        self.push_s2_zero_w32(&diff);
        out
    }

    fn emit_add3(&mut self, x: &Word32Val, y: &Word32Val, z: &Word32Val) -> Word32Val {
        let (u, v) = self.emit_csa(x, y, z);
        self.emit_ripple_add(&u, &v)
    }

    fn materialize_w32(&mut self, expr: &Word32Val) -> Word32Val {
        let out_off = self.alloc_bits(32);
        let mut out = [GuestGf128::ZERO; 32];
        out.copy_from_slice(&self.eq_col[out_off..out_off + 32]);
        let mut diff = [GuestGf128::ZERO; 32];
        for i in 0..32 {
            diff[i] = out[i] + expr[i];
        }
        self.push_s2_zero_w32(&diff);
        out
    }

    fn rotr_xor(x: &Word32Val, y: &Word32Val, r: usize) -> Word32Val {
        let mut out = [GuestGf128::ZERO; 32];
        for b in 0..32 {
            let src = (b + r) & 31;
            out[b] = x[src] + y[src];
        }
        out
    }

    fn emit_g(
        &mut self,
        v: &mut [Word32Val; 16],
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        mx: &Word32Val,
        my: &Word32Val,
    ) {
        let a1 = self.emit_add3(&v[a], &v[b], mx);
        let d1 = Self::rotr_xor(&v[d], &a1, 16);
        let c1 = self.emit_ripple_add(&v[c], &d1);
        let b1 = Self::rotr_xor(&v[b], &c1, 12);
        let a2 = self.emit_add3(&a1, &b1, my);
        let d2 = self.materialize_w32(&Self::rotr_xor(&d1, &a2, 8));
        let c2 = self.emit_ripple_add(&c1, &d2);
        let b2 = self.materialize_w32(&Self::rotr_xor(&b1, &c2, 7));
        v[a] = a2;
        v[b] = b2;
        v[c] = c2;
        v[d] = d2;
    }
}

#[cfg(not(feature = "verifier_core_only"))]
#[inline(never)]
pub fn eval_blake3_at(
    r_row_1: &[GuestGf128],
    r_row_2: &[GuestGf128],
    r_col: &[GuestGf128],
    alpha: &[GuestGf128; 5],
) -> GuestGf128 {
    let col_en = W_COPROC_CTRL * 64 + BIT_COPROC_EN;
    let eq_col = eq_table(r_col);
    let mut eq_r1_lo = [GuestGf128::ZERO; 16];
    crate::field::eq_table_into(&r_row_1[..4], &mut eq_r1_lo);
    let eq_r1_hi = eq_table(&r_row_1[4..]);
    let eq_r2 = eq_table(r_row_2);
    let mut pow2_32 = [GuestGf128::ONE; 32];
    for i in 1..32 {
        pow2_32[i] = GuestGf128::from_u128(1u128 << i);
    }
    let slot_scales = [
        GuestGf128::ONE,
        GuestGf128::from_u128(1u128 << 32),
        GuestGf128::from_u128(1u128 << 64),
        GuestGf128::from_u128(1u128 << 96),
    ];
    let en_val = eq_col[col_en];

    let mut init_state = [[GuestGf128::ZERO; 32]; 16];
    let mut m = [[GuestGf128::ZERO; 32]; 16];
    let mut out_words = [[GuestGf128::ZERO; 32]; 16];
    for i in 0..16 {
        init_state[i].copy_from_slice(&eq_col[2 * 64 + i * 32..2 * 64 + (i + 1) * 32]);
        m[i].copy_from_slice(&eq_col[10 * 64 + i * 32..10 * 64 + (i + 1) * 32]);
        out_words[i].copy_from_slice(&eq_col[18 * 64 + i * 32..18 * 64 + (i + 1) * 32]);
    }

    let mut s = Blake3EvalStream {
        next_bit: 26 * 64,
        eq_col,
        eq_r1_lo,
        eq_r1_hi,
        eq_r2,
        pow2_32,
        slot_scales,
        s1_idx: 0,
        s2_idx: 0,
        s2_slot: 0,
        s2_row_b: GuestGf128::ZERO,
        buf_a: [GuestGf128::ZERO; 16],
        buf_b: [GuestGf128::ZERO; 16],
        buf_c: [GuestGf128::ZERO; 16],
        acc_a1: GuestGf128::ZERO,
        acc_b1: GuestGf128::ZERO,
        acc_c1: GuestGf128::ZERO,
        acc_s2_b: GuestGf128::ZERO,
    };

    let mut v = init_state;
    for round in 0..7 {
        s.emit_g(&mut v, 0, 4, 8, 12, &m[0], &m[1]);
        s.emit_g(&mut v, 1, 5, 9, 13, &m[2], &m[3]);
        s.emit_g(&mut v, 2, 6, 10, 14, &m[4], &m[5]);
        s.emit_g(&mut v, 3, 7, 11, 15, &m[6], &m[7]);
        s.emit_g(&mut v, 0, 5, 10, 15, &m[8], &m[9]);
        s.emit_g(&mut v, 1, 6, 11, 12, &m[10], &m[11]);
        s.emit_g(&mut v, 2, 7, 8, 13, &m[12], &m[13]);
        s.emit_g(&mut v, 3, 4, 9, 14, &m[14], &m[15]);
        if round < 6 {
            let mut next_m = [[GuestGf128::ZERO; 32]; 16];
            for i in 0..16 {
                next_m[i] = m[BLAKE3_MSG_PERM[i]];
            }
            m = next_m;
        }
    }

    for i in 0..8 {
        let mut diff = [GuestGf128::ZERO; 32];
        for b in 0..32 {
            diff[b] = out_words[i][b] + v[i][b] + v[i + 8][b];
        }
        s.push_s2_zero_w32(&diff);
    }
    for i in 0..8 {
        let mut diff = [GuestGf128::ZERO; 32];
        for b in 0..32 {
            diff[b] = out_words[i + 8][b] + v[i + 8][b] + init_state[i][b];
        }
        s.push_s2_zero_w32(&diff);
    }
    s.flush_s2();

    // 12 inactive-row guards (`w[2..26]`): `a = [c1, en]`, `b = sum_{bit=0..128} X^bit * w_bit`.
    let mut acc_s2_a = GuestGf128::ZERO;
    for pair in 0..12usize {
        let er = s.eq_r2[s.s2_idx];
        s.s2_idx += 1;
        acc_s2_a += er;
        let start_col = (2 + 2 * pair) * 64;
        let mut row_b = GuestGf128::ZERO;
        for chunk in 0..4usize {
            let mut sub = crate::field::dot(
                &s.eq_col[start_col + chunk * 32..start_col + (chunk + 1) * 32],
                &s.pow2_32,
            );
            if chunk != 0 {
                let sc = s.slot_scales[chunk];
                crate::sys_gf128_mul(&mut sub.0, &sc.0);
            }
            row_b += sub;
        }
        let mut term = er;
        crate::sys_gf128_mul(&mut term.0, &row_b.0);
        s.acc_s2_b += term;
    }

    s.flush_s1();
    alpha[0] * s.acc_a1
        + alpha[1] * s.acc_b1
        + alpha[4] * s.acc_c1
        + alpha[2] * (acc_s2_a * en_val)
        + alpha[3] * s.acc_s2_b
}

// --- UINT256_MODMUL (O(32 KiB) Carry-Save + Kronecker s2 streaming split-eq evaluator!) ---

#[cfg(not(feature = "verifier_core_only"))]
const UINT256_S2_ACTIVE_ROWS: usize = 135;

#[cfg(not(feature = "verifier_core_only"))]
#[inline(never)]
pub fn uint256_c_const(r_row_2: &[GuestGf128], alpha: &[GuestGf128; 5]) -> GuestGf128 {
    let eq_r2 = eq_table(r_row_2);
    let mut sum = GuestGf128::ZERO;
    for &e in &eq_r2[..UINT256_S2_ACTIVE_ROWS] {
        sum += e;
    }
    alpha[2] * sum
}

/// Precomputed powers `[X^0, X^1, ..., X^127]` in `GF(2^128)` for `SYS_GF128_DOT16`-accelerated
/// 128-bit `s2` linear/Kronecker row evaluations.
#[cfg(not(feature = "verifier_core_only"))]
const POW_X_128: [GuestGf128; 128] = {
    let mut arr = [GuestGf128::ZERO; 128];
    let mut k = 0usize;
    while k < 64 {
        arr[k] = GuestGf128([1u64 << k, 0]);
        arr[64 + k] = GuestGf128([0, 1u64 << k]);
        k += 1;
    }
    arr
};

/// Precomputed powers `[X^0, X^8, X^16, ..., X^120]` in `GF(2^128)` for 16-row Kronecker `row_b`.
#[cfg(not(feature = "verifier_core_only"))]
const POW_X8_16: [GuestGf128; 16] = {
    let mut arr = [GuestGf128::ZERO; 16];
    let mut v = 0usize;
    while v < 8 {
        arr[v] = GuestGf128([1u64 << (v * 8), 0]);
        arr[8 + v] = GuestGf128([0, 1u64 << (v * 8)]);
        v += 1;
    }
    arr
};

/// Unified branchless 32-bit virtual wire handle `(arena_idx << 8) | fanin`:
/// - `arena[0..131_072]` = `eq_col[0..131_072]`
/// - `arena[131_072]` = `GuestGf128::ZERO` (`U256_WIRE_ZERO = 131_072 << 8`, `fanin == 0`)
/// - `arena[131_073..180_224]` = multi-fanin virtual XOR wire values (`2 <= fanin <= 12`).
/// Both `(w & 0xff)` (fanin) and `arena[(w >> 8) as usize]` (value) are completely branchless!
#[cfg(not(feature = "verifier_core_only"))]
type U256WireId = u32;

#[cfg(not(feature = "verifier_core_only"))]
const U256_ZERO_IDX: usize = 1 << 17; // 131,072
#[cfg(not(feature = "verifier_core_only"))]
const U256_ARENA_CAP: usize = 1 << 18; // 262,144 (131,071 XOR wire slots > 2x max ~58k)
#[cfg(not(feature = "verifier_core_only"))]
const U256_WIRE_ZERO: U256WireId = (U256_ZERO_IDX as u32) << 8;

#[cfg(not(feature = "verifier_core_only"))]
#[inline(always)]
const fn col_wire_id(col: usize) -> U256WireId {
    ((col as u32) << 8) | 1
}

/// Power-of-two strided scratchpad for 19x19 Dadda tree reduction (zero RV64I `__muldi3` indexing
/// and zero 32-byte struct `memcpy` during column sorting and shifting).
#[cfg(not(feature = "verifier_core_only"))]
struct DaddaLeafScratch {
    pp: [[U256WireId; 32]; 32],
    cols: [[U256WireId; 64]; 64],
    col_len: [usize; 64],
    nc: [[U256WireId; 32]; 64],
    nc_len: [usize; 64],
}

#[cfg(not(feature = "verifier_core_only"))]
struct Uint256EvalStream {
    next_bit: usize,
    xor_top: usize,
    arena: Vec<GuestGf128>, // Unified `eq_col` + `ZERO` + multi-fanin XOR arena (`U256_ARENA_CAP`)
    eq_r1_lo: [GuestGf128; 16],
    eq_r1_hi: Vec<GuestGf128>, // 2^12 = 4,096 (64 KiB, 0 per-flush mul!)
    eq_r2: Vec<GuestGf128>,    // 2^10 = 1,024 (16 KiB)
    s1_idx: usize,
    s2_lin_idx: usize,
    s2_kron_idx: usize,
    s2_bit_pos: usize,
    s2_buf: [GuestGf128; 128],
    buf_a: [GuestGf128; 16],
    buf_b: [GuestGf128; 16],
    buf_c: [GuestGf128; 16],
    acc_a1: GuestGf128,
    acc_b1: GuestGf128,
    acc_c1: GuestGf128,
    acc_s2_a: GuestGf128,
    acc_s2_b: GuestGf128,
    acc_s2_c: GuestGf128,
    dadda: alloc::boxed::Box<DaddaLeafScratch>,
}

#[cfg(not(feature = "verifier_core_only"))]
impl Uint256EvalStream {
    #[inline(always)]
    fn col_val(&self, c: usize) -> GuestGf128 {
        unsafe { *self.arena.get_unchecked(c) }
    }

    #[inline(always)]
    fn wire_val(&self, w: U256WireId) -> GuestGf128 {
        unsafe { *self.arena.get_unchecked((w >> 8) as usize) }
    }

    #[inline(always)]
    fn make_xor_wire(&mut self, val: GuestGf128, fanin: u8) -> U256WireId {
        let idx = self.xor_top;
        debug_assert!(idx < U256_ARENA_CAP);
        unsafe {
            *self.arena.get_unchecked_mut(idx) = val;
        }
        self.xor_top = idx + 1;
        ((idx as u32) << 8) | (fanin as u32)
    }

    #[inline(always)]
    fn alloc_one_col(&mut self) -> usize {
        let c = self.next_bit;
        self.next_bit = c + 1;
        c
    }

    #[inline(always)]
    fn alloc_wires_into(&mut self, out: &mut [U256WireId]) {
        let off = self.next_bit;
        self.next_bit = off + out.len();
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = col_wire_id(off + i);
        }
    }

    #[inline(always)]
    fn push_s1(&mut self, va: GuestGf128, vb: GuestGf128, vc: GuestGf128) {
        let slot = self.s1_idx & 15;
        self.buf_a[slot] = va;
        self.buf_b[slot] = vb;
        self.buf_c[slot] = vc;
        self.s1_idx += 1;
        if slot == 15 {
            self.flush_n(16);
        }
    }

    #[inline(never)]
    fn flush_n(&mut self, n: usize) {
        let hi = self.eq_r1_hi[(self.s1_idx - n) >> 4];
        let eq_lo = &self.eq_r1_lo[..n];
        for (buf, acc) in [
            (&self.buf_a, &mut self.acc_a1),
            (&self.buf_b, &mut self.acc_b1),
            (&self.buf_c, &mut self.acc_c1),
        ] {
            let mut p = crate::field::dot(&buf[..n], eq_lo);
            crate::sys_gf128_mul(&mut p.0, &hi.0);
            *acc += p;
        }
    }

    fn flush_s1(&mut self) {
        let rem = self.s1_idx & 15;
        if rem > 0 {
            self.flush_n(rem);
        }
    }

    #[inline(always)]
    fn push_s2_zero_bit(&mut self, sum_val: GuestGf128) {
        if self.s2_bit_pos == 128 {
            self.flush_s2_lin();
        }
        self.s2_buf[self.s2_bit_pos] = sum_val;
        self.s2_bit_pos += 1;
    }

    #[inline(never)]
    fn flush_s2_lin(&mut self) {
        let n = self.s2_bit_pos;
        if n == 0 {
            return;
        }
        let row_b = crate::field::dot(&self.s2_buf[..n], &POW_X_128[..n]);
        let mut term = self.eq_r2[self.s2_lin_idx];
        crate::sys_gf128_mul(&mut term.0, &row_b.0);
        self.acc_s2_b += term;
        self.s2_lin_idx += 1;
        self.s2_bit_pos = 0;
    }

    #[inline(always)]
    fn finish_xor(&mut self, v_sum: GuestGf128, f_sum: u32) -> U256WireId {
        if f_sum == 0 {
            U256_WIRE_ZERO
        } else if f_sum > 12 {
            let col = self.alloc_one_col();
            let w = self.col_val(col);
            self.push_s2_zero_bit(w + v_sum);
            col_wire_id(col)
        } else {
            self.make_xor_wire(v_sum, f_sum as u8)
        }
    }

    /// Fused Full-Adder (`emit_carry(a, b, c, keep_cout)` + `xor_wires_3(a, b, c)`):
    /// loads `va, vb, vc` once and preserves exact wire-allocation & `s1`/`s2` ordering.
    #[inline(always)]
    fn emit_full_adder(
        &mut self,
        a: U256WireId,
        b: U256WireId,
        c: U256WireId,
        keep_cout: bool,
    ) -> (U256WireId, U256WireId) {
        let fa = a & 0xff;
        let fb = b & 0xff;
        let fc = c & 0xff;
        let f_sum = fa + fb + fc;
        if f_sum == 0 {
            return (U256_WIRE_ZERO, U256_WIRE_ZERO);
        }
        let va = self.wire_val(a);
        let vb = self.wire_val(b);
        let vc = self.wire_val(c);
        let nz = (fa != 0) as u32 + (fb != 0) as u32 + (fc != 0) as u32;
        let cout = if nz >= 2 {
            let (cw, cv) = if keep_cout {
                let col = self.alloc_one_col();
                (col_wire_id(col), self.col_val(col))
            } else {
                (U256_WIRE_ZERO, GuestGf128::ZERO)
            };
            self.push_s1(va + vc, vb + vc, cv + vc);
            cw
        } else {
            U256_WIRE_ZERO
        };
        let sw = self.finish_xor(va + vb + vc, f_sum);
        (cout, sw)
    }

    /// Fused Half-Adder (`emit_carry(a, b, ZERO, true)` + `xor_wires_2(a, b)`).
    #[inline(always)]
    fn emit_half_adder(&mut self, a: U256WireId, b: U256WireId) -> (U256WireId, U256WireId) {
        let fa = a & 0xff;
        let fb = b & 0xff;
        let f_sum = fa + fb;
        if f_sum == 0 {
            return (U256_WIRE_ZERO, U256_WIRE_ZERO);
        }
        let va = self.wire_val(a);
        let vb = self.wire_val(b);
        let cout = if fa != 0 && fb != 0 {
            let col = self.alloc_one_col();
            let cv = self.col_val(col);
            self.push_s1(va, vb, cv);
            col_wire_id(col)
        } else {
            U256_WIRE_ZERO
        };
        let sw = self.finish_xor(va + vb, f_sum);
        (cout, sw)
    }

    #[inline(always)]
    fn materialize_1bit(&mut self, wire: U256WireId) -> GuestGf128 {
        let f = wire & 0xff;
        if f == 0 {
            GuestGf128::ZERO
        } else if f == 1 {
            self.wire_val(wire)
        } else {
            let col = self.alloc_one_col();
            let w = self.col_val(col);
            self.push_s2_zero_bit(w + self.wire_val(wire));
            w
        }
    }

    fn add_virtual_into(
        &mut self,
        a: &[U256WireId],
        b: &[U256WireId],
        cin: U256WireId,
        keep_cout: bool,
        out: &mut [U256WireId],
    ) {
        let w = a.len().max(b.len());
        debug_assert_eq!(out.len(), w + usize::from(keep_cout));
        let mut c = cin;
        for i in 0..w {
            let ai = if i < a.len() { a[i] } else { U256_WIRE_ZERO };
            let bi = if i < b.len() { b[i] } else { U256_WIRE_ZERO };
            let (nc, sw) = self.emit_full_adder(ai, bi, c, keep_cout || i + 1 < w);
            out[i] = sw;
            c = nc;
        }
        if keep_cout {
            out[w] = c;
        }
    }

    fn check_eq_add(
        &mut self,
        a: &[U256WireId],
        b: &[U256WireId],
        target: &[U256WireId],
        cin: U256WireId,
    ) {
        let w = target.len();
        let mut c = cin;
        for i in 0..w {
            let ai = if i < a.len() { a[i] } else { U256_WIRE_ZERO };
            let bi = if i < b.len() { b[i] } else { U256_WIRE_ZERO };
            let ti = target[i];
            let fa = ai & 0xff;
            let fb = bi & 0xff;
            let fc = c & 0xff;
            let ft = ti & 0xff;
            if (fa | fb | fc | ft) != 0 {
                let va = self.wire_val(ai);
                let vb = self.wire_val(bi);
                let vc = self.wire_val(c);
                let nz = (fa != 0) as u32 + (fb != 0) as u32 + (fc != 0) as u32;
                let nc = if nz >= 2 {
                    let (cw, cv) = if i + 1 < w {
                        let col = self.alloc_one_col();
                        (col_wire_id(col), self.col_val(col))
                    } else {
                        (U256_WIRE_ZERO, GuestGf128::ZERO)
                    };
                    self.push_s1(va + vc, vb + vc, cv + vc);
                    cw
                } else {
                    U256_WIRE_ZERO
                };
                self.push_s2_zero_bit(va + vb + vc + self.wire_val(ti));
                c = nc;
            } else {
                c = U256_WIRE_ZERO;
            }
        }
    }

    fn check_eq_add3(
        &mut self,
        a: &[U256WireId],
        b: &[U256WireId],
        d: &[U256WireId],
        target: &[U256WireId],
    ) {
        let w = target.len();
        debug_assert!(w <= 268);
        let mut sums = [U256_WIRE_ZERO; 268];
        let mut carries = [U256_WIRE_ZERO; 268];
        for i in 0..w {
            let ai = if i < a.len() { a[i] } else { U256_WIRE_ZERO };
            let bi = if i < b.len() { b[i] } else { U256_WIRE_ZERO };
            let di = if i < d.len() { d[i] } else { U256_WIRE_ZERO };
            let (nc, sw) = self.emit_full_adder(ai, bi, di, i + 1 < w);
            sums[i] = sw;
            if i + 1 < w {
                carries[i + 1] = nc;
            }
        }
        self.check_eq_add(&sums[..w], &carries[..w], target, U256_WIRE_ZERO);
    }

    fn emit_dadda_leaf_into(
        &mut self,
        x_in: &[U256WireId],
        y_in: &[U256WireId],
        out: &mut [U256WireId],
    ) {
        let w = x_in.len();
        debug_assert!(w <= 19);
        let mut x = [GuestGf128::ZERO; 24];
        let mut y = [GuestGf128::ZERO; 32];
        for i in 0..w {
            x[i] = self.materialize_1bit(x_in[i]);
        }
        for i in 0..w {
            y[i] = self.materialize_1bit(y_in[i]);
        }

        let mut i0 = 0usize;
        while i0 < w {
            let nx = (w - i0).min(8);
            let mut j0 = 0usize;
            while j0 < w {
                let ny = (w - j0).min(16);
                let er = self.eq_r2[self.s2_kron_idx];
                self.s2_kron_idx += 1;

                let row_c = if nx == 8 {
                    let base_c = self.next_bit;
                    let count = ny << 3;
                    self.next_bit = base_c + count;
                    for v in 0..ny {
                        let c_row = base_c + (v << 3);
                        let jv = j0 + v;
                        for u in 0..8 {
                            self.dadda.pp[i0 + u][jv] = col_wire_id(c_row + u);
                        }
                    }
                    if !er.is_zero() {
                        crate::field::dot(&self.arena[base_c..base_c + count], &POW_X_128[..count])
                    } else {
                        GuestGf128::ZERO
                    }
                } else {
                    let mut tile_vals = [GuestGf128::ZERO; 128];
                    let base_c = self.next_bit;
                    self.next_bit = base_c + nx * ny;
                    let mut c = base_c;
                    for v in 0..ny {
                        let v8 = v << 3;
                        let jv = j0 + v;
                        for u in 0..nx {
                            tile_vals[v8 | u] = self.col_val(c);
                            self.dadda.pp[i0 + u][jv] = col_wire_id(c);
                            c += 1;
                        }
                    }
                    if !er.is_zero() {
                        let span = ny << 3;
                        crate::field::dot(&tile_vals[..span], &POW_X_128[..span])
                    } else {
                        GuestGf128::ZERO
                    }
                };

                if !er.is_zero() {
                    let row_a = crate::field::dot(&x[i0..i0 + nx], &POW_X_128[..nx]);
                    let row_b = crate::field::dot(&y[j0..j0 + ny], &POW_X8_16[..ny]);
                    let mut ta = er;
                    crate::sys_gf128_mul(&mut ta.0, &row_a.0);
                    self.acc_s2_a += ta;
                    let mut tb = er;
                    crate::sys_gf128_mul(&mut tb.0, &row_b.0);
                    self.acc_s2_b += tb;
                    let mut tc = er;
                    crate::sys_gf128_mul(&mut tc.0, &row_c.0);
                    self.acc_s2_c += tc;
                }
                j0 += 16;
            }
            i0 += 8;
        }

        let two_w = 2 * w;
        for k in 0..two_w {
            self.dadda.col_len[k] = 0;
        }
        for i in 0..w {
            for j in 0..w {
                let k = i + j;
                let cl = self.dadda.col_len[k];
                self.dadda.cols[k][cl] = self.dadda.pp[i][j];
                self.dadda.col_len[k] = cl + 1;
            }
        }

        const DADDA_DESC: [usize; 7] = [19, 13, 9, 6, 4, 3, 2];
        let max_h = w;
        let mut first_active_stage = true;
        for &th in &DADDA_DESC {
            if th >= max_h {
                continue;
            }
            for k in 0..=two_w {
                self.dadda.nc_len[k] = 0;
            }
            for k in 0..two_w {
                let mut clen = self.dadda.col_len[k];
                // At the first active stage, all partial products have `fanin == 1`, so
                // `cols[k]` is already sorted! Only sort after multi-fanin sums exist.
                if !first_active_stage && clen > 1 {
                    let col = &mut self.dadda.cols[k];
                    let mut idx = 1usize;
                    while idx < clen {
                        let cur = col[idx];
                        let cur_f = cur & 0xff;
                        let mut j = idx;
                        while j > 0 && (col[j - 1] & 0xff) > cur_f {
                            col[j] = col[j - 1];
                            j -= 1;
                        }
                        col[j] = cur;
                        idx += 1;
                    }
                }
                let mut head = 0usize;
                let nck_len = self.dadda.nc_len[k];
                while (clen - head) + nck_len > th {
                    let avail = clen - head;
                    let rem = avail + nck_len - th;
                    if rem >= 2 && avail >= 3 {
                        let a = self.dadda.cols[k][head];
                        let b = self.dadda.cols[k][head + 1];
                        let c = self.dadda.cols[k][head + 2];
                        head += 3;
                        let (cout, sw) = self.emit_full_adder(a, b, c, true);
                        let n1 = self.dadda.nc_len[k + 1];
                        self.dadda.nc[k + 1][n1] = cout;
                        self.dadda.nc_len[k + 1] = n1 + 1;
                        self.dadda.cols[k][clen] = sw;
                        clen += 1;
                    } else if avail >= 2 {
                        let a = self.dadda.cols[k][head];
                        let b = self.dadda.cols[k][head + 1];
                        head += 2;
                        let (cout, sw) = self.emit_half_adder(a, b);
                        let n1 = self.dadda.nc_len[k + 1];
                        self.dadda.nc[k + 1][n1] = cout;
                        self.dadda.nc_len[k + 1] = n1 + 1;
                        self.dadda.cols[k][clen] = sw;
                        clen += 1;
                    } else {
                        break;
                    }
                }
                let rem_col = clen - head;
                {
                    let col = &mut self.dadda.cols[k];
                    if head > 0 {
                        for m in 0..rem_col {
                            col[m] = col[head + m];
                        }
                    }
                    let nck = &self.dadda.nc[k];
                    for m in 0..nck_len {
                        col[rem_col + m] = nck[m];
                    }
                }
                self.dadda.col_len[k] = rem_col + nck_len;
            }
            first_active_stage = false;
        }

        let mut r0 = [U256_WIRE_ZERO; 40];
        let mut r1 = [U256_WIRE_ZERO; 40];
        for k in 0..two_w {
            let clen = self.dadda.col_len[k];
            if clen >= 1 {
                r0[k] = self.dadda.cols[k][0];
            }
            if clen >= 2 {
                r1[k] = self.dadda.cols[k][1];
            }
        }
        self.add_virtual_into(
            &r0[..two_w],
            &r1[..two_w],
            U256_WIRE_ZERO,
            false,
            &mut out[..two_w],
        );
    }

    fn emit_karatsuba_mul_into(
        &mut self,
        x: &[U256WireId],
        y: &[U256WireId],
        out: &mut [U256WireId],
    ) {
        let w = x.len();
        debug_assert_eq!(out.len(), 2 * w);
        if w <= 19 {
            self.emit_dadda_leaf_into(x, y, out);
            return;
        }
        let lo = w / 2;
        let hi = w - lo;
        let (x_lo, x_hi) = x.split_at(lo);
        let (y_lo, y_hi) = y.split_at(lo);

        let s_len = hi + 1;
        let mut sx = [U256_WIRE_ZERO; 136];
        let mut sy = [U256_WIRE_ZERO; 136];
        self.add_virtual_into(x_lo, x_hi, U256_WIRE_ZERO, true, &mut sx[..s_len]);
        self.add_virtual_into(y_lo, y_hi, U256_WIRE_ZERO, true, &mut sy[..s_len]);

        let mut p0 = [U256_WIRE_ZERO; 260];
        let mut p2 = [U256_WIRE_ZERO; 260];
        let mut p1 = [U256_WIRE_ZERO; 272];
        self.emit_karatsuba_mul_into(x_lo, y_lo, &mut p0[..2 * lo]);
        self.emit_karatsuba_mul_into(x_hi, y_hi, &mut p2[..2 * hi]);
        self.emit_karatsuba_mul_into(&sx[..s_len], &sy[..s_len], &mut p1[..2 * s_len]);

        let mid_len = w + 1;
        let mut mid = [U256_WIRE_ZERO; 260];
        self.alloc_wires_into(&mut mid[..mid_len]);
        self.check_eq_add3(
            &p0[..2 * lo],
            &p2[..2 * hi],
            &mid[..mid_len],
            &p1[..2 * s_len],
        );

        let hi_span = 2 * w - lo;
        let mut p02_hi = [U256_WIRE_ZERO; 392];
        p02_hi[..lo].copy_from_slice(&p0[lo..2 * lo]);
        p02_hi[lo..lo + 2 * hi].copy_from_slice(&p2[..2 * hi]);
        self.add_virtual_into(
            &p02_hi[..hi_span],
            &mid[..mid_len],
            U256_WIRE_ZERO,
            false,
            &mut out[lo..2 * w],
        );
        out[..lo].copy_from_slice(&p0[..lo]);
    }
}

#[cfg(not(feature = "verifier_core_only"))]
#[inline(never)]
pub fn eval_uint256_at(
    r_row_1: &[GuestGf128],
    r_row_2: &[GuestGf128],
    r_col: &[GuestGf128],
    alpha: &[GuestGf128; 5],
    gamma: GuestGf128,
) -> GuestGf128 {
    let col_en = W_COPROC_CTRL * 64 + BIT_COPROC_EN;
    debug_assert_eq!(r_col.len(), 17);
    let mut arena = Vec::with_capacity(U256_ARENA_CAP);
    unsafe {
        crate::field::eq_table_raw_ptr(r_col, arena.as_mut_ptr());
        arena.as_mut_ptr().add(U256_ZERO_IDX).write(GuestGf128::ZERO);
        arena.set_len(U256_ARENA_CAP);
    }
    let mut eq_r1_lo = [GuestGf128::ZERO; 16];
    crate::field::eq_table_into(&r_row_1[..4], &mut eq_r1_lo);
    let eq_r1_hi = eq_table(&r_row_1[4..16]);
    let eq_r2 = eq_table(r_row_2);

    // Allocate `DaddaLeafScratch` without redundant 28 KiB pre-zeroing (`col_len`/`nc_len` bound all reads).
    let dadda = unsafe {
        let layout = core::alloc::Layout::new::<DaddaLeafScratch>();
        let ptr = alloc::alloc::alloc(layout) as *mut DaddaLeafScratch;
        if ptr.is_null() {
            alloc::alloc::handle_alloc_error(layout);
        }
        alloc::boxed::Box::from_raw(ptr)
    };

    let mut s = Uint256EvalStream {
        next_bit: 26 * 64,
        xor_top: U256_ZERO_IDX + 1,
        arena,
        eq_r1_lo,
        eq_r1_hi,
        eq_r2,
        s1_idx: 0,
        s2_lin_idx: 0,
        s2_kron_idx: UINT256_S2_ACTIVE_ROWS,
        s2_bit_pos: 0,
        s2_buf: [GuestGf128::ZERO; 128],
        buf_a: [GuestGf128::ZERO; 16],
        buf_b: [GuestGf128::ZERO; 16],
        buf_c: [GuestGf128::ZERO; 16],
        acc_a1: GuestGf128::ZERO,
        acc_b1: GuestGf128::ZERO,
        acc_c1: GuestGf128::ZERO,
        acc_s2_a: GuestGf128::ZERO,
        acc_s2_b: GuestGf128::ZERO,
        acc_s2_c: GuestGf128::ZERO,
        dadda,
    };

    let en_val = s.col_val(col_en);
    let load_256 = |start_w: usize| -> [U256WireId; 256] {
        let mut arr = [U256_WIRE_ZERO; 256];
        let base = start_w * 64;
        for i in 0..256 {
            arr[i] = col_wire_id(base + i);
        }
        arr
    };
    let a_cols = load_256(2);
    let b_cols = load_256(6);
    let m_cols = load_256(10);
    let r_cols = load_256(14);
    let q_cols = load_256(18);
    let diff_cols = load_256(22);

    let mut prod_ab = [U256_WIRE_ZERO; 512];
    let mut prod_qm = [U256_WIRE_ZERO; 512];
    s.emit_karatsuba_mul_into(&a_cols, &b_cols, &mut prod_ab);
    s.emit_karatsuba_mul_into(&q_cols, &m_cols, &mut prod_qm);
    s.check_eq_add(&prod_qm, &r_cols, &prod_ab, U256_WIRE_ZERO);
    s.check_eq_add(&r_cols, &diff_cols, &m_cols, col_wire_id(col_en));
    s.flush_s2_lin();

    // 8 inactive-row guards (`w[2..18]`): `a = [c1, en]`, `b = sum_{bit=0..128} X^bit * w_bit`.
    let mut acc_guard_er = GuestGf128::ZERO;
    for pair in 0..8usize {
        let er = s.eq_r2[s.s2_lin_idx];
        s.s2_lin_idx += 1;
        acc_guard_er += er;
        let start_col = (2 + 2 * pair) * 64;
        let row_b = crate::field::dot(&s.arena[start_col..start_col + 128], &POW_X_128);
        let mut t = er;
        crate::sys_gf128_mul(&mut t.0, &row_b.0);
        s.acc_s2_b += t;
    }

    s.flush_s1();
    let a4_gamma = alpha[4] * gamma;
    alpha[0] * s.acc_a1
        + alpha[1] * s.acc_b1
        + alpha[4] * s.acc_c1
        + alpha[2] * (s.acc_s2_a + acc_guard_er * en_val)
        + alpha[3] * s.acc_s2_b
        + a4_gamma * s.acc_s2_c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_keccak_at_matches_dense_eval_keccak_matrices_exact() {
        let r_row_1: Vec<GuestGf128> = (0..16)
            .map(|i| GuestGf128::from_u128(0x1357_9bdf_2468_ace1u128.wrapping_mul(i as u128 + 3)))
            .collect();
        let r_row_2: Vec<GuestGf128> = Vec::new();
        let r_col: Vec<GuestGf128> = (0..KECCAK_ROW_LOG_BITS)
            .map(|i| GuestGf128::from_u128(0xfedc_ba98_7654_3211u128.wrapping_mul(i as u128 + 7)))
            .collect();
        let alpha = [
            GuestGf128::from_u128(0x1111_2222_3333_4444_5555_6666_7777_8889),
            GuestGf128::from_u128(0x9999_aaaa_bbbb_cccc_dddd_eeee_ffff_0003),
            GuestGf128::from_u128(0x1234_5678_9abc_def0_0fed_cba9_8765_4321),
            GuestGf128::from_u128(0x0102_0304_0506_0708_090a_0b0c_0d0e_0f11),
            GuestGf128::from_u128(0xdead_beef_cafe_babe_feed_face_1234_5679),
        ];
        let gamma = GuestGf128::from_u128(0x4242_4242_1337_1337_9999_8888_7777_6665);

        let dense = R1csCombResult::from_dense(
            eval_keccak_matrices(&r_row_1, &r_row_2, &alpha, gamma),
            alpha,
        );
        let fast_c = keccak_c_const(&r_row_1, &alpha);
        let fast_m = eval_keccak_at(&r_row_1, &r_col, &alpha);

        assert_eq!(fast_c, dense.c_const, "keccak_c_const mismatch");
        assert_eq!(fast_m, dense.eval_at(&r_col), "eval_keccak_at mismatch");
    }

    #[test]
    fn eval_uint256_at_runs_within_arena_bounds() {
        let r_row_1: Vec<GuestGf128> = (0..16)
            .map(|i| GuestGf128::from_u128(0x1357_9bdf_2468_ace1u128.wrapping_mul(i as u128 + 3)))
            .collect();
        let r_row_2: Vec<GuestGf128> = (0..10)
            .map(|i| GuestGf128::from_u128(0x2468_ace1_1357_9bdfu128.wrapping_mul(i as u128 + 5)))
            .collect();
        let r_col: Vec<GuestGf128> = (0..UINT256_ROW_LOG_BITS)
            .map(|i| GuestGf128::from_u128(0xfedc_ba98_7654_3211u128.wrapping_mul(i as u128 + 7)))
            .collect();
        let alpha = [
            GuestGf128::from_u128(11),
            GuestGf128::from_u128(23),
            GuestGf128::from_u128(37),
            GuestGf128::from_u128(41),
            GuestGf128::from_u128(59),
        ];
        let _v = eval_uint256_at(&r_row_1, &r_row_2, &r_col, &alpha, GuestGf128::from_u128(73));
    }
}
